"""JAXA CEOS Level 1.1 (ALOS-1 PALSAR, ALOS-2 PALSAR-2, ALOS-4 PALSAR-3) -> polsartools.

One framework for every JAXA CEOS L1.1 product:

* stripmap (one ``IMG-<POL>-<scene>`` file per polarisation) and
* ScanSAR (one file per polarisation AND sub-swath: ``IMG-<POL>-<scene>-F<n>``).

What it gives
-------------
``find_alos_ceos_files``    VOL / LED / TRL / IMG files of a product folder, grouped by sub-swath.
``read_alos_leader``        dataset summary, orbit (platform position), calibration factor.
``read_img_descriptor``     image size and record layout of one IMG file (prefix length from the file).
``read_alos_ceos_meta``     -> (meta, aux) for ``polsartools.json`` (one sub-swath, or the image).
``import_alos_scansar_l11`` streaming, parallel multilook of all sub-swaths (Sxy / C2 / T2), each
                            sub-swath to its own folder with ``polsartools.json``; optionally geocodes
                            and mosaics them (``polsartools.geocoding.mosaic.geocode_mosaic``).
``check_alos_ceos``         geometry / timing / calibration report from the headers (no full read).
``write_alos_ceos_meta``    hook for the existing single-image readers (alos2.py ...).

Geometry (checked on ALOS2585533150-250327-WBDR1.1__D, see ``check_alos_ceos``)
-----------------------------------------------------------------------------
* line time: JAXA's own geolocation decides. The record prefixes carry lat/lon of the first, mid and
  last pixel; their zero-Doppler times (h = 0) are fitted linearly against the line number over 17
  records spread over the whole file. On the real WBD scene this gives exactly 1/PRF (PRF field),
  while the record time tags (microseconds of day, int64 at bytes 85-92) advance at the radar PRI,
  a multiple of 64 ns that differs from 1/PRF by up to 70 ppm (10 lines at the end of F5). The
  first record time is the start time.
* slant range: data-record window position (ns, bytes 121-124) x c/2, cross-checked with the integer
  "slant range to first pixel" (bytes 117-120); spacing c / (2 x range sampling rate) from the leader.
* zero-Doppler: the first / mid / last pixel lat/lon of every record (bytes 193-216, micro-degrees)
  fall on the zero-Doppler plane of the leader orbit within 0.03 line.
* orbit: leader platform position record, Earth-fixed ("ECR"), 60 s spacing, UTC seconds of day.
* calibration: sigma0 = |DN|^2 x 10^((CF + offset)/10), CF from the radiometric record (-83 dB).
  ScanSAR L1.1 needs offset 0 dB (the stripmap SLC formula has -32 dB): the measured DN power of the
  WBD scene is 56-72 dB, which with -32 dB would put even the noise floor at -48 dB, far below the
  PALSAR-2 NESZ (about -26 to -29 dB). ``check_alos_ceos`` prints both so it can be confirmed.
"""
from __future__ import annotations

import glob
import json
import os
import re
import struct
import time as _time

import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]

C = 299792458.0
POLS = ("HH", "HV", "VH", "VV")
# record type codes (byte 6) of the leader records
_LED_TYPES = {"dataset_summary": 10, "map_projection": 20, "platform_position": 30, "attitude": 40,
              "radiometric": 50, "data_quality": 60, "facility": 200}
# default "slc offset" in dB added to CF (sigma0 = 10 log10(|DN|^2) + CF + offset)
CAL_OFFSET_DB = {"scansar": 0.0, "stripmap": -32.0}


# ----------------------------------------------------------------------------- low level
def _s(buf, a, b):
    """Bytes a..b (1-based, inclusive, as in the format description) as stripped text."""
    return buf[a - 1:b].decode("ascii", "replace").strip()


def _f(buf, a, b, default=np.nan):
    t = _s(buf, a, b)
    try:
        return float(t)
    except ValueError:
        return default


def _i(buf, a, b, default=0):
    t = _s(buf, a, b)
    try:
        return int(t)
    except ValueError:
        return default


def ceos_records(path, max_records=64):
    """[(offset, seq, (subtype1, type, subtype2, subtype3), length)] of a CEOS file."""
    out = []
    with open(path, "rb") as fp:
        off = 0
        for _ in range(max_records):
            fp.seek(off)
            h = fp.read(12)
            if len(h) < 12:
                break
            seq, s1, t, s2, s3, ln = struct.unpack(">IBBBBI", h)
            if ln < 12 or ln > 1 << 26:
                break
            out.append((off, seq, (s1, t, s2, s3), ln))
            off += ln
    return out


_E = re.compile(rb"[-+]?\d\.\d+E[-+]\d\d")


def leader_geo_poly(path):
    """PALSAR-1 L1.1 leader, last facility-related record (no. 11): JAXA's image -> geographic
    conversion. lat, lon = sum a_ij (pixel - P0)^(4-i) (line - L0)^(4-j), i, j = 0..4 (25 coefficients
    each), then the origin (P0, L0). Its length field says 1024 bytes but it runs to the end of the
    file (5000 bytes). None if absent (PALSAR-2/3 carry corner coordinates in the IMG records)."""
    recs = ceos_records(path)
    fac = [r for r in recs if r[2][1] == 200]
    if not fac:
        return None
    with open(path, "rb") as fp:
        fp.seek(fac[-1][0])
        raw = fp.read(8192)
    nums = [float(x) for x in _E.findall(raw)]
    if len(nums) < 52 or not (-90 <= nums[24] <= 90 and -180 <= nums[49] <= 360):
        return None
    a, b = np.array(nums[:25]), np.array(nums[25:50])
    return {"lat": a, "lon": b, "pixel0": nums[50], "line0": nums[51]}


def geo_poly_eval(poly, line, pixel):
    p = np.asarray(pixel, float) - poly["pixel0"]
    q = np.asarray(line, float) - poly["line0"]
    lat = np.zeros(np.broadcast(p, q).shape)
    lon = np.zeros_like(lat)
    for i in range(5):
        for j in range(5):
            m = p ** (4 - i) * q ** (4 - j)
            lat += poly["lat"][i * 5 + j] * m
            lon += poly["lon"][i * 5 + j] * m
    return lat, lon


# ----------------------------------------------------------------------------- files
_IMG_RE = re.compile(r"^IMG-(HH|HV|VH|VV)-(.+?)(?:-F(\d+))?$")


def find_alos_ceos_files(in_dir):
    """{'vol', 'led', 'trl', 'scene', 'img': {swath: {pol: path}}, 'scansar': bool}.

    swath is 0 for stripmap products (one IMG per polarisation) and 1..N for ScanSAR
    (``-F<n>`` suffix)."""
    files = sorted(os.listdir(in_dir))
    img = {}
    scene = None
    for f in files:
        m = _IMG_RE.match(f)
        if not m or not os.path.isfile(os.path.join(in_dir, f)):
            continue
        pol, sc, sw = m.group(1), m.group(2), int(m.group(3) or 0)
        scene = scene or sc
        img.setdefault(sw, {})[pol] = os.path.join(in_dir, f)
    if not img:
        raise FileNotFoundError(f"No IMG-<POL>-... CEOS image files in {in_dir}")

    def one(prefix):
        c = [os.path.join(in_dir, f) for f in files if f.startswith(prefix + "-")]
        if scene:
            c = [p for p in c if scene.split("-F")[0] in os.path.basename(p)] or c
        return c[0] if c else None

    return {"vol": one("VOL"), "led": one("LED"), "trl": one("TRL"), "scene": scene, "img": img,
            "scansar": any(sw > 0 for sw in img)}


# ----------------------------------------------------------------------------- leader
def read_alos_leader(path):
    """Dataset summary, platform position (orbit), radiometric and data-quality records."""
    with open(path, "rb") as fp:
        raw = fp.read()
    recs = ceos_records(path)
    by_type = {}
    for off, seq, typ, ln in recs[1:]:
        by_type.setdefault(typ[1], (off, ln))

    def rec(name):
        t = _LED_TYPES[name]
        if t not in by_type:
            return None
        off, ln = by_type[t]
        return raw[off:off + ln]

    ds = rec("dataset_summary")
    if ds is None:
        raise ValueError(f"{os.path.basename(path)}: no dataset summary record")
    out = {
        "file": os.path.basename(path),
        "scene_id": _s(ds, 21, 52),
        "scene_center_time": _s(ds, 69, 100),
        "ellipsoid": _s(ds, 165, 180),
        "semi_major_km": _f(ds, 181, 196), "semi_minor_km": _f(ds, 197, 212),
        "mission": _s(ds, 397, 412),
        "sensor": _s(ds, 413, 444),
        "wavelength": _f(ds, 501, 516),
        "range_sampling_rate_hz": _f(ds, 711, 726) * 1e6,
        "range_pulse_length_us": _f(ds, 743, 758),
        "prf_hz": _f(ds, 935, 950) / 1000.0,
        "processing_level": _s(ds, 1095, 1110),
        "pass_direction": _s(ds, 1535, 1550),
        "line_spacing_m": _f(ds, 1687, 1702),
        "pixel_spacing_m": _f(ds, 1703, 1718),
        "doppler_const_hz": _f(ds, 1735, 1750),
        "doppler_linear": _f(ds, 1751, 1766),
        "incidence_poly_srange_km": [_f(ds, 1887 + 20 * k, 1906 + 20 * k) for k in range(6)],
    }
    out["platform"] = (out["mission"] or "").replace(" ", "")
    pp = rec("platform_position")
    if pp is not None:
        n = _i(pp, 141, 144)
        y, mo, d = _i(pp, 145, 148), _i(pp, 149, 152), _i(pp, 153, 156)
        t0, dt = _f(pp, 161, 182), _f(pp, 183, 204)
        sv = np.array([[_f(pp, 387 + 132 * i + 22 * k, 386 + 132 * i + 22 * (k + 1)) for k in range(6)]
                       for i in range(n)])
        out["orbit"] = {"n": n, "date": f"{y:04d}-{mo:02d}-{d:02d}", "day_of_year": _i(pp, 157, 160),
                        "t0_sec_of_day": t0, "interval_s": dt, "frame": _s(pp, 205, 268) or "ECR",
                        "designator": _s(pp, 13, 44), "pos": sv[:, :3], "vel": sv[:, 3:]}
    rad = rec("radiometric")
    out["cf_db"] = _f(rad, 21, 36) if rad is not None else np.nan
    dq = rec("data_quality")
    if dq is not None:
        out["data_quality"] = {"islr_db": _f(dq, 31, 46), "pslr_db": _f(dq, 47, 62), "nesz_db": _f(dq, 95, 110)}
    return out


def leader_orbit(led):
    """polsartools Orbit (Earth-fixed, seconds since the orbit date 00:00 UTC)."""
    from polsartools.geocoding.orbit import Orbit
    o = led["orbit"]
    frame = o["frame"].upper()
    if frame and not frame.startswith(("ECR", "EARTH", "ECEF", "ITRF", "WGS")):
        raise ValueError(f"leader orbit frame {frame!r} is not Earth-fixed (ECR) - not supported")
    t = o["t0_sec_of_day"] + o["interval_s"] * np.arange(o["n"])
    return Orbit(np.datetime64(o["date"], "ns"), t, o["pos"], o["vel"], order=8, frame=o["frame"] or "ECR")


# ----------------------------------------------------------------------------- image file
def read_img_descriptor(path):
    with open(path, "rb") as fp:
        fd = fp.read(720)
    if _s(fd, 17, 28)[:4] != "CEOS":
        raise ValueError(f"{os.path.basename(path)} is not a CEOS SAR data file")
    d = {"n_records": _i(fd, 181, 186), "record_length": _i(fd, 187, 192),
         "n_lines": _i(fd, 237, 244), "left_border": _i(fd, 245, 248), "n_pixels": _i(fd, 249, 256),
         "right_border": _i(fd, 257, 260), "prefix": _i(fd, 277, 280), "data_bytes": _i(fd, 281, 288),
         "suffix": _i(fd, 289, 292), "format": _s(fd, 401, 428), "format_code": _s(fd, 429, 432),
         "header": 720}
    if d["data_bytes"] <= 0:
        d["data_bytes"] = d["record_length"] - d["prefix"] - d["suffix"]
    if d["format_code"] not in ("C*8", "") or d["data_bytes"] != 8 * d["n_pixels"]:
        raise NotImplementedError(f"{os.path.basename(path)}: sample format {d['format']!r} "
                                  f"({d['data_bytes']} bytes for {d['n_pixels']} pixels); only L1.1 complex "
                                  "float (C*8) is supported")
    if d["prefix"] + d["data_bytes"] + d["suffix"] != d["record_length"]:
        raise ValueError(f"{os.path.basename(path)}: prefix+data+suffix != record length")
    size = os.path.getsize(path)
    d["complete"] = size >= 720 + d["n_lines"] * d["record_length"]
    d["n_available"] = min(d["n_lines"], max(0, (size - 720) // d["record_length"]))
    return d


def record_dtype(desc):
    f = [("prefix", f"V{desc['prefix']}"), ("data", ">c8", (desc["n_pixels"],))]
    if desc["suffix"]:
        f.append(("suffix", f"V{desc['suffix']}"))
    return np.dtype(f)


def open_img(path, desc=None):
    """Memory map of the signal records (no data read until indexed)."""
    desc = desc or read_img_descriptor(path)
    return np.memmap(path, dtype=record_dtype(desc), mode="r", offset=720, shape=(desc["n_available"],))


def read_prefix(path, desc, k):
    """Parsed signal-data-record prefix of line k (0-based)."""
    with open(path, "rb") as fp:
        fp.seek(720 + k * desc["record_length"])
        p = fp.read(min(desc["prefix"], 544))
    I = struct.unpack(">%di" % (len(p) // 4), p[:len(p) // 4 * 4])
    ms = I[11]
    us = struct.unpack(">q", p[84:92])[0] if len(p) >= 92 else None
    if us is None or abs(us - 1000 * ms) >= 1000:    # PALSAR-2/3 only; ALOS-1: milliseconds
        us = 1000 * ms + 500 if ms else None
        t_res = "ms"
    else:
        t_res = "us"
    out = {"line": I[3], "year": I[9], "doy": I[10], "ms_of_day": ms,
           "sec_of_day": us / 1e6 if us is not None else np.nan, "time_resolution": t_res,
           "tx_pol": struct.unpack(">h", p[52:54])[0], "rx_pol": struct.unpack(">h", p[54:56])[0],
           "prf_hz": I[14] / 1000.0, "scan_id": I[15], "slant_range_first_m": float(I[29]),
           "window_ns": I[30]}
    if len(I) > 53 and any(I[48:54]):
        out["lat"] = np.array(I[48:51], float) / 1e6
        out["lon"] = np.array(I[51:54], float) / 1e6
    return out


def line_timing(path, desc, n_samples=17):
    """Fit t(line) = t0 + line * dt to the record times of n_samples lines over the file.

    With only the first lines present (header excerpt) the fit falls back to 1/PRF and says so."""
    n = desc["n_available"]
    ks = np.unique(np.linspace(0, n - 1, min(n, n_samples)).round().astype(int))
    P = [read_prefix(path, desc, int(k)) for k in ks]
    t = np.array([p["sec_of_day"] for p in P])
    prf = P[0]["prf_hz"]
    res = {"lines": ks.tolist(), "prf_hz": prf, "time_resolution": P[0]["time_resolution"],
           "year": P[0]["year"], "doy": P[0]["doy"], "prefix": P}
    if n == desc["n_lines"] and len(ks) >= 2:
        A = np.stack([np.ones(len(ks)), ks], 1)
        (t0, dt), *_ = np.linalg.lstsq(A, t, rcond=None)
        res.update(t0=float(t0), dt=float(dt), source="record times (whole file)",
                   resid_max_s=float(np.max(np.abs(A @ [t0, dt] - t))))
    else:
        res.update(t0=float(t[0]), dt=1.0 / prf, source="1/PRF (file incomplete: header excerpt)",
                   resid_max_s=np.nan)
    res["dt_vs_prf_ppm"] = (res["dt"] * prf - 1.0) * 1e6
    return res


# ----------------------------------------------------------------------------- geometry
def _look_side(orbit, t, lat, lon):
    from polsartools.geocoding.body import EARTH
    X = np.array(EARTH.llh_to_xyz(np.array([lat]), np.array([lon]), np.array([0.0]))).reshape(3)
    S, V, _ = orbit.interpolate(np.array([t]))
    return "left" if np.dot(np.cross(V[0], X - S[0]), S[0]) > 0 else "right"


def read_alos_ceos_meta(in_dir, swath=None, pol=None, files=None, cal_offset_db=None, timing="auto",
                        verbose=False):
    """One sub-swath (ScanSAR) or the image (stripmap) -> (meta, aux) for polsartools.json.

    timing: "auto" (= "corners" when JAXA's corner coordinates cover the file, else 1/PRF),
    "corners", "prf" (1/PRF field), "records" (record time tags).

    The original radar grid is the full-resolution IMG file: line = record, pixel = sample."""
    from polsartools.geocoding.body import EARTH
    from polsartools.geocoding.geometry import SARGeometry
    from polsartools.geocoding.rangedoppler import geo2rdr
    from polsartools.meta.sidecar import new_meta

    files = files or find_alos_ceos_files(in_dir)
    if swath is None:
        swath = min(files["img"])
    if swath not in files["img"]:
        raise ValueError(f"sub-swath {swath} not found; available {sorted(files['img'])}")
    pols = files["img"][swath]
    pol = pol or next(p for p in POLS if p in pols)
    img = pols[pol]
    if not files["led"]:
        raise FileNotFoundError("LED- leader file is needed for the orbit")
    led = read_alos_leader(files["led"])
    orbit = leader_orbit(led)
    desc = read_img_descriptor(img)
    tim = line_timing(img, desc)
    p0 = tim["prefix"][0]
    notes = []

    # times: seconds of day of the record date -> seconds since the orbit date
    rec_date = np.datetime64(f"{p0['year']:04d}-01-01") + np.timedelta64(p0["doy"] - 1, "D")
    day_off = float((rec_date - np.datetime64(led["orbit"]["date"])) / np.timedelta64(1, "s"))
    t0 = tim["t0"] + day_off
    dt = tim["dt"]
    if not np.isfinite(tim["resid_max_s"]):
        notes.append("line interval = 1/PRF (only the header of the IMG file was available)")
    elif tim["resid_max_s"] > max(0.25 * dt, 6e-4 if tim["time_resolution"] == "ms" else 0.0):
        # PALSAR-1 tags are whole milliseconds: up to 0.5 ms is rounding
        notes.append(f"CHECK: record times deviate from a straight line by {tim['resid_max_s'] * 1e3:.3f} ms")

    near_int = p0["slant_range_first_m"]
    near_win = p0["window_ns"] * 1e-9 * C / 2
    # integer "slant range to first sample": metres on PALSAR-1/2, centimetres on PALSAR-3 (ALOS-4)
    near_int_m = near_int / 100.0 if near_int > 5e6 else near_int
    if p0["window_ns"] > 0 and 1e5 < near_win < 5e6:
        near = near_win
        if abs(near_win - near_int_m) > 1.5:
            notes.append(f"CHECK: slant range from the window position {near_win:.2f} m differs from the "
                         f"integer field {near_int_m:.2f} m; using the window position")
    else:
        near = near_int_m
    fs = led["range_sampling_rate_hz"]
    dr = C / (2 * fs) if fs > 0 else led["pixel_spacing_m"]
    nl, npx = desc["n_lines"], desc["n_pixels"]
    wl = led["wavelength"]

    # corner lat/lon of the records -> look side and a range-spacing / zero-Doppler cross-check
    tp = []
    for k, p in zip(tim["lines"], tim["prefix"]):
        if "lat" in p:
            for j, px in enumerate((0, (npx - 1) / 2, npx - 1)):
                tp.append((k, px, p["lat"][j], p["lon"][j], 0.0))
    tp = np.array(tp) if tp else None
    tp_source = "JAXA record corner coordinates (first/mid/last pixel, h = 0)"
    span_rec = (np.ptp(tp[:, 0]) / max(nl - 1, 1)) if tp is not None else 0.0
    if tp is None or span_rec <= 0.5:
        poly = leader_geo_poly(files["led"])
        if poly is not None:       # PALSAR-1: no coordinates in the records, a polynomial in the leader
            L, P = np.meshgrid(np.linspace(0, nl - 1, 17), np.linspace(0, npx - 1, 5), indexing="ij")
            la, lo = geo_poly_eval(poly, L, P)
            tp = np.stack([L.ravel(), P.ravel(), la.ravel(), lo.ravel(), np.zeros(L.size)], 1)
            tp_source = "JAXA leader geolocation polynomial (facility record 11, h = 0)"
    side = "right"
    if tp is not None:
        side = _look_side(orbit, t0, tp[0, 2], tp[0, 3])
    geom = SARGeometry(orbit, t0, dt, near, dr, nl, npx, wl, side, True, body=EARTH)
    t_rec, dt_rec = t0, dt
    timing_info = {"dt_records": dt_rec, "dt_prf": 1.0 / tim["prf_hz"], "t0_records": t_rec,
                   "records_vs_prf_ppm": (dt_rec * tim["prf_hz"] - 1) * 1e6}
    used = "records" if np.isfinite(tim["resid_max_s"]) else "prf"
    chk = {}
    if tp is not None:
        # Line timing from JAXA's own geolocation: zero-Doppler time of every corner coordinate
        # (h = 0), fitted linearly against the record index. On the real WBD scene the record time
        # tags advance at the radar PRI (multiples of 64 ns) while the image lines are spaced by
        # 1/PRF (PRF field): up to 70 ppm, i.e. up to 10 lines at the end of a sub-swath.
        def corner_fit(g):
            o = geo2rdr(g, tp[:, 2:3].T, tp[:, 3:4].T, tp[:, 4:5].T)
            tz = t0 + o["line"][0] * dt
            k = tp[:, 0]
            ok = np.isfinite(tz)
            span = (k[ok].max() - k[ok].min()) / max(nl - 1, 1) if ok.any() else 0.0
            if ok.sum() < 6 or span <= 0.5:
                return None
            A = np.stack([np.ones(ok.sum()), k[ok]], 1)
            (a, b), *_ = np.linalg.lstsq(A, tz[ok], rcond=None)
            return a, b, float(np.sqrt(np.mean((A @ [a, b] - tz[ok]) ** 2)) / b)

        fit = corner_fit(geom)
        dop_info = None
        fdc0, fdc1 = led.get("doppler_const_hz", np.nan), led.get("doppler_linear", np.nan)
        if fit is not None and fit[2] > 0.25 and np.isfinite(fdc0) and np.isfinite(fdc1) and fdc0 != 0:
            # PALSAR-1 L1.1 is focused to the Doppler centroid, not to zero Doppler. The leader's
            # cross-track Doppler terms: f = c0 + c1 * (2 (R - R_near) / 1 km), i.e. per km of two-way
            # range. Fitting c1 to JAXA's geolocation gave 2.0x the leader value per km of slant range
            # to 1 % on an FBD and a PLR scene; the fit then drops from 1.6-6 lines rms to 0.02.
            gd = SARGeometry(orbit, t0, dt, near, dr, nl, npx, wl, side, True, body=EARTH,
                             doppler_t0=2 * near / C, doppler_coeffs=np.array([fdc0, fdc1 * 1e-3 * C]))
            fd = corner_fit(gd)
            if fd is not None and fd[2] < 0.5 * fit[2]:
                notes.append(f"Doppler-centroid geometry (leader Doppler {fdc0:.1f} Hz {fdc1:+.4f} Hz/km of 2R): "
                             f"corner fit {fit[2]:.2f} -> {fd[2]:.2f} line rms")
                dop_info = {"const_hz": fdc0, "linear_hz_per_km": fdc1, "zero_doppler_rms_line": fit[2]}
                timing_info["doppler"] = dop_info
                geom, fit = gd, fd
        if fit is not None:
            a, b, rms = fit
            timing_info.update(t0_corners=float(a), dt_corners=float(b), corners_rms_line=rms,
                               corners_vs_prf_ppm=(b * tim["prf_hz"] - 1) * 1e6)
            if timing in ("auto", "corners") and (rms < 0.25 or timing == "corners"):
                t0, dt, used = float(a), float(b), (("JAXA corner coordinates (" if tp_source.startswith("JAXA record")
                                                     else "JAXA leader geolocation polynomial (")
                                                    + ("leader Doppler" if dop_info else "zero-Doppler") + ", h=0)")
            elif timing == "auto":
                notes.append(f"CHECK: corner coordinates do not fit one line timing (rms {rms:.2f} line); "
                             "using the record times")
        elif timing in ("auto", "corners"):
            # header excerpt: the corners span too few lines to fit the interval; 1/PRF from the first record
            dt, used = 1.0 / tim["prf_hz"], "1/PRF (corner coordinates span too few lines)"
            t0 = t_rec
        if timing == "prf":
            dt, used = 1.0 / tim["prf_hz"], "1/PRF"
        elif timing == "records":
            t0, dt, used = t_rec, dt_rec, "record times"
        geom = SARGeometry(orbit, t0, dt, near, dr, nl, npx, wl, side, True, body=EARTH,
                           doppler_t0=geom.doppler_t0, doppler_coeffs=geom.doppler_coeffs)
        o = geo2rdr(geom, tp[:, 2:3].T, tp[:, 3:4].T, tp[:, 4:5].T)
        dl = o["line"][0] - tp[:, 0]
        dp = o["pixel"][0] - tp[:, 1]
        chk = {"n": int(len(tp)), "line_median": float(np.median(dl)), "line_maxabs": float(np.max(np.abs(dl))),
               "pixel_median": float(np.median(dp)), "pixel_maxabs": float(np.max(np.abs(dp))),
               "timing": used}
        far = tp[:, 1] == npx - 1
        if far.any():
            R_far = np.median(o["R"][0][far])
            dr_c = (R_far - near) / (npx - 1)
            chk["range_spacing_from_corners"] = float(dr_c)
            from_records = tp_source.startswith("JAXA record")
            if abs(dr_c / dr - 1) > (2e-4 if from_records else 1e-3):
                notes.append(f"CHECK: range spacing from corner coordinates {dr_c:.5f} m differs from "
                             f"c/(2 fs) = {dr:.5f} m" + ("; using the corner value" if from_records else ""))
                if from_records:      # the leader polynomial is only a fit: never override the spacing
                    geom.range_pixel_spacing = dr = float(dr_c)
        if chk["line_maxabs"] > 0.5:
            notes.append(f"CHECK: JAXA corner coordinates are up to {chk['line_maxabs']:.2f} lines off the "
                         f"zero-Doppler plane with the {used} timing")
    elif timing == "prf":
        dt, used = 1.0 / tim["prf_hz"], "1/PRF"
        geom = SARGeometry(orbit, t0, dt, near, dr, nl, npx, wl, side, True, body=EARTH)
    timing_info["used"] = used

    # ellipsoid incidence near / far (for auto spacing)
    S, _, _ = orbit.interpolate(np.array([t0 + 0.5 * (nl - 1) * dt]))
    rs = np.linalg.norm(S[0])
    re = EARTH.a

    def inc(R):
        # law of cosines at the target: cos(incidence) = (rs^2 - R^2 - re^2) / (2 R re)
        return float(np.degrees(np.arccos(np.clip((rs ** 2 - R ** 2 - re ** 2) / (2 * R * re), -1, 1))))

    scansar = swath > 0
    cal_off = CAL_OFFSET_DB["scansar" if scansar else "stripmap"] if cal_offset_db is None else cal_offset_db
    meta = new_meta(nl, npx, sensor=f"{led['platform'] or 'ALOS'} CEOS L1.1", geometry_status="full")
    meta.update(geom.to_meta())
    meta["radar_grid"].update({
        "prf": tim["prf_hz"], "timing_source": timing_info["used"],
        "dt_vs_prf_ppm": (geom.line_time_interval * tim["prf_hz"] - 1) * 1e6, "timing": timing_info,
        "incidence_near_deg": inc(near), "incidence_far_deg": inc(near + (npx - 1) * dr),
        "swath": int(swath), "scan_id": int(p0["scan_id"]),
        "geometry_note": ("Doppler-centroid" if geom.doppler_coeffs is not None else "zero-Doppler") +
                         " slant range (JAXA geolocation checked against the orbit)",
    })
    meta["source"] = {
        "sensor": meta["source"]["sensor"], "platform": led["platform"], "scene": files["scene"],
        "product_dir": os.path.abspath(in_dir), "led": os.path.basename(files["led"]),
        "img": {p: os.path.basename(v) for p, v in pols.items()}, "swath": int(swath),
        "mode": "ScanSAR" if scansar else "stripmap", "pass_direction": led["pass_direction"],
        "look_side": side, "processing_level": led["processing_level"], "orbit_frame": led["orbit"]["frame"],
        "orbit_interval_s": led["orbit"]["interval_s"], "notes": notes, "corner_check": chk,
    }
    meta["calibration"] = {"cf_db": led["cf_db"], "offset_db": cal_off,
                           "sigma0": "|DN|^2 * 10^((cf_db + offset_db)/10)",
                           "nesz_db": (led.get("data_quality") or {}).get("nesz_db")}
    meta["geolocation"] = {"tie_points": "aux:tie_points" if tp is not None else None,
                           "tie_point_columns": ["line", "pixel", "lat", "lon", "height"],
                           "tie_point_note": tp_source}
    if verbose:
        for n in notes:
            print(f"ALOS CEOS F{swath}:", n)
    return meta, ({"tie_points": tp} if tp is not None else {})


def write_alos_ceos_meta(in_dir, out_dir, azlks=1, rglks=1, swath=None, step="import_alos_ceos",
                         single_look=False):
    """Hook for the existing readers: write polsartools.json next to their outputs so that
    ``pst.geocode`` can terrain-correct them. Never raises."""
    try:
        from polsartools.meta.history import propagate
        meta, aux = read_alos_ceos_meta(in_dir, swath=swath)
        outs = sorted(os.path.join(out_dir, f) for f in os.listdir(out_dir) if f.endswith((".tif", ".bin")))
        effect = None if single_look else {"kind": "multilook", "azlks": int(azlks or 1), "rglks": int(rglks or 1)}
        src = os.path.join(in_dir, meta["source"]["led"])
        propagate([src], outs, effect=effect, step=step, meta_override=meta, aux_override=aux)
        for n in meta["source"]["notes"]:
            print("ALOS geometry:", n)
        return meta
    except Exception as e:
        print(f"Warning: ALOS geometry metadata not written ({e}); pst.geocode will fall back to GCP warp")
        return None


# ----------------------------------------------------------------------------- streaming multilook
@njit(cache=True)
def _ml_dual(s1, s2, az, rg, mode, cal, o11, o12r, o12i, o22, min_frac):
    """Block multilook of two complex channels (zeros = no data). mode 0: C2, 1: T2 (as convert_S)."""
    nr, nc = o11.shape
    need = min_frac * az * rg
    for i in range(nr):
        for j in range(nc):
            a11 = 0.0
            a22 = 0.0
            ar = 0.0
            ai = 0.0
            n = 0
            for y in range(i * az, (i + 1) * az):
                for x in range(j * rg, (j + 1) * rg):
                    u = s1[y, x]
                    v = s2[y, x]
                    if (u.real == 0.0 and u.imag == 0.0) or (v.real == 0.0 and v.imag == 0.0):
                        continue
                    if mode == 1:
                        u, v = u + v, u - v
                    a11 += u.real * u.real + u.imag * u.imag
                    a22 += v.real * v.real + v.imag * v.imag
                    ar += u.real * v.real + u.imag * v.imag
                    ai += u.imag * v.real - u.real * v.imag
                    n += 1
            if n < need or n == 0:
                o11[i, j] = np.nan
                o22[i, j] = np.nan
                o12r[i, j] = np.nan
                o12i[i, j] = np.nan
            else:
                k = cal / n
                o11[i, j] = a11 * k
                o22[i, j] = a22 * k
                o12r[i, j] = ar * k
                o12i[i, j] = ai * k


@njit(cache=True)
def _ml_single(s1, az, rg, cal, o11, min_frac):
    nr, nc = o11.shape
    need = min_frac * az * rg
    for i in range(nr):
        for j in range(nc):
            a = 0.0
            n = 0
            for y in range(i * az, (i + 1) * az):
                for x in range(j * rg, (j + 1) * rg):
                    u = s1[y, x]
                    if u.real == 0.0 and u.imag == 0.0:
                        continue
                    a += u.real * u.real + u.imag * u.imag
                    n += 1
            o11[i, j] = a * cal / n if (n >= need and n > 0) else np.nan


_OUT_NAMES = {"C2": ["C11", "C12_real", "C12_imag", "C22"], "T2": ["T11", "T12_real", "T12_imag", "T22"]}


def _ml_task(job):
    """Read lines [l0, l1) of the given IMG files and return multilooked blocks (or calibrated SLC)."""
    paths, descs, l0, l1, mat, az, rg, cal_pow, min_frac = job
    blocks = []
    for p, d in zip(paths, descs):
        mm = open_img(p, d)
        blocks.append(np.ascontiguousarray(mm["data"][l0:l1]).astype(np.complex64))
        del mm
    if mat == "Sxy":
        amp = np.float32(np.sqrt(cal_pow))
        return [b * amp for b in blocks]
    nr = (l1 - l0) // az
    nc = blocks[0].shape[1] // rg
    if len(blocks) == 1:
        o = np.empty((nr, nc), np.float32)
        _ml_single(blocks[0], az, rg, cal_pow, o, min_frac)
        return [o]
    outs = [np.empty((nr, nc), np.float32) for _ in range(4)]
    _ml_dual(blocks[0], blocks[1], az, rg, 0 if mat == "C2" else 1, cal_pow, *outs, min_frac)
    return outs


def _ml_task_keyed(key, job):
    return key, _ml_task(job)


def _create_tif(path, rows, cols, dtype, comp, tile=512, nodata=None):
    from osgeo import gdal
    opts = ["TILED=YES", f"BLOCKXSIZE={tile}", f"BLOCKYSIZE={tile}", "BIGTIFF=IF_SAFER"]
    if comp:
        opts += ["COMPRESS=DEFLATE", "PREDICTOR=" + ("3" if dtype == gdal.GDT_Float32 else "1")]
    ds = gdal.GetDriverByName("GTiff").Create(path, cols, rows, 1, dtype, options=opts)
    if nodata is not None:
        ds.GetRasterBand(1).SetNoDataValue(nodata)
    return ds


def _write_config(folder, rows, cols, pol_type):
    with open(os.path.join(folder, "config.txt"), "w") as f:
        f.write(f"Nrow\n{rows}\n---------\nNcol\n{cols}\n---------\nPolarCase\nmonostatic\n---------\n"
                f"PolarType\n{pol_type}")


def import_alos_scansar_l11(in_dir, mat="C2", azlks=None, rglks=None, swaths="all", pols=None,
                            out_dir=None, cf_db=None, cal_offset_db=None, block_lines=None,
                            max_workers=None, executor=None, comp=False, min_valid_frac=0.5,
                            mosaic=False, verbose=True, **mosaic_kwargs):
    """Stream every sub-swath of a JAXA CEOS L1.1 product (ALOS-2 WBD/WBS, ALOS-4 ScanSAR; also a
    stripmap product, treated as one "swath") into multilooked polsartools folders.

    The IMG files (5-12 GB each) are memory-mapped and read in blocks of ``block_lines`` lines;
    blocks of all sub-swaths are processed in parallel (``max_workers`` processes, or any
    ``concurrent.futures`` executor, e.g. ``dask.distributed.Client().get_executor()`` or
    ``mpi4py.futures.MPIPoolExecutor()`` on a cluster). Memory per worker ~ 2 x block_lines x
    n_pixels x 8 bytes (about 100 MB for 1024 lines of a 6000-pixel sub-swath).

    Parameters
    ----------
    mat : "C2" | "T2" | "Sxy" | "C11"
        C2/T2 need two polarisations (HH+HV); "C11" writes the multilooked intensity of the first
        polarisation (single-pol WBS). "Sxy" writes calibrated single-look s11 (+ s12).
    azlks, rglks : multilook factors (default: about 25 x 5 for ScanSAR, 1 x 1 for Sxy).
    swaths : "all" or e.g. [1, 2, 3]
    cf_db : calibration factor (default from the leader radiometric record, -83 dB)
    cal_offset_db : added to cf_db (default 0 for ScanSAR, -32 for stripmap SLC; see module docs)
    mosaic : False | True
        True: geocode and mosaic the sub-swaths onto one map grid
        (``geocode_mosaic(**mosaic_kwargs)``, e.g. ``dem="COP30", spacing=50``).

    Output
    ------
    ``<out_dir or in_dir>/<mat>_F<n>/`` per sub-swath (``<mat>/`` for stripmap), each with
    ``config.txt`` and ``polsartools.json``. Returns {"swath_dirs": [...], "mosaic": result|None}.
    """
    from osgeo import gdal
    from polsartools.meta.history import propagate

    t_start = _time.time()
    files = find_alos_ceos_files(in_dir)
    sws = sorted(files["img"]) if swaths in ("all", None) else [int(s) for s in np.atleast_1d(swaths)]
    if mat not in ("C2", "T2", "Sxy", "C11"):
        raise ValueError("mat must be 'C2', 'T2', 'Sxy' or 'C11'")
    if mat == "Sxy":
        azlks = rglks = 1
    azlks = int(azlks or (25 if files["scansar"] else 4))
    rglks = int(rglks or (5 if files["scansar"] else 2))
    out_root = out_dir or in_dir
    led = read_alos_leader(files["led"])
    cf = led["cf_db"] if cf_db is None else cf_db
    if not np.isfinite(cf):
        cf = -83.0
    if cal_offset_db is None:
        cal_offset_db = CAL_OFFSET_DB["scansar" if files["scansar"] else "stripmap"]
    cal_pow = float(10 ** ((cf + cal_offset_db) / 10))

    jobs, sinks, plan = [], {}, []
    for sw in sws:
        avail = files["img"][sw]
        use = [p for p in (pols or POLS) if p in avail]
        if mat in ("C2", "T2"):
            if len(use) < 2:
                raise ValueError(f"{mat} needs two polarisations, F{sw} has {sorted(avail)}")
            use = use[:2]
        elif mat == "C11":
            use = use[:1]
        else:
            use = use[:2]
        descs = [read_img_descriptor(avail[p]) for p in use]
        for p, d in zip(use, descs):
            if not d["complete"]:
                raise ValueError(f"{os.path.basename(avail[p])} is truncated ({d['n_available']} of "
                                 f"{d['n_lines']} lines)")
        nl = min(d["n_lines"] for d in descs)
        npx = descs[0]["n_pixels"]
        rows, cols = nl // azlks, npx // rglks
        name = mat if sw == 0 else f"{mat}_F{sw}"
        sdir = os.path.join(out_root, name)
        os.makedirs(sdir, exist_ok=True)
        if mat == "Sxy":
            names = ["s11", "s12"][:len(use)]
            dtype = gdal.GDT_CFloat32
        elif mat == "C11":
            names, dtype = ["C11"], gdal.GDT_Float32
        else:
            names, dtype = _OUT_NAMES[mat], gdal.GDT_Float32
        dss = [_create_tif(os.path.join(sdir, n + ".tif"), rows, cols, dtype, comp,
                           nodata=None if dtype == gdal.GDT_CFloat32 else float("nan")) for n in names]
        sinks[sw] = dss
        plan.append((sw, sdir, [os.path.join(sdir, n + ".tif") for n in names], use, rows, cols))
        bl = block_lines or max(azlks, (int(max(64, 2 ** 26 // (8 * npx * len(use)))) // azlks) * azlks)
        for l0 in range(0, rows * azlks, bl):
            l1 = min(rows * azlks, l0 + bl)
            jobs.append(((sw, l0 // azlks), ([avail[p] for p in use], descs, l0, l1, mat, azlks, rglks,
                                            cal_pow, float(min_valid_frac))))
    if verbose:
        print(f"{led['platform']} {'ScanSAR' if files['scansar'] else 'stripmap'}: swaths {sws}, {mat} "
              f"{azlks}x{rglks} looks, {len(jobs)} blocks, CF {cf:+.1f} dB offset {cal_offset_db:+.1f} dB")

    def write(key, arrs):
        sw, r0 = key
        for ds, a in zip(sinks[sw], arrs):
            ds.GetRasterBand(1).WriteArray(a, 0, r0)

    from polsartools.geocoding.parallel import run_tasks
    run_tasks(_ml_task_keyed, [(k, j) for k, j in jobs], lambda r: write(*r), max_workers=max_workers,
              executor=executor, desc="read+multilook", verbose=verbose)
    for sw in sinks:
        for i in range(len(sinks[sw])):
            sinks[sw][i].FlushCache()
            sinks[sw][i] = None

    dirs = []
    for sw, sdir, outs, use, rows, cols in plan:
        _write_config(sdir, rows, cols, "pp1" if len(use) == 2 else "full")
        try:
            meta, aux = read_alos_ceos_meta(in_dir, swath=sw, pol=use[0], files=files,
                                            cal_offset_db=cal_offset_db)
            meta["calibration"].update(cf_db=cf, offset_db=cal_offset_db, applied=True,
                                       polarisations=use)
            effect = None if mat == "Sxy" else {"kind": "multilook", "azlks": azlks, "rglks": rglks}
            propagate([os.path.join(in_dir, meta["source"]["led"])], outs, effect=effect,
                      step="import_alos_scansar_l11", meta_override=meta, aux_override=aux,
                      extra={"params": {"mat": mat, "azlks": azlks, "rglks": rglks, "swath": sw}})
            for n in meta["source"]["notes"]:
                print(f"F{sw}:", n)
        except Exception as e:
            print(f"Warning: geometry metadata for F{sw} not written ({e})")
        dirs.append(sdir)
    if verbose:
        print(f"Wrote {len(dirs)} folder(s) in {_time.time() - t_start:.1f} s")
    res = {"swath_dirs": dirs, "mosaic": None}
    if mosaic:
        from polsartools.geocoding.mosaic import geocode_mosaic
        mosaic_kwargs.setdefault("max_workers", max_workers)
        mosaic_kwargs.setdefault("executor", executor)
        mosaic_kwargs.setdefault("out_dir", os.path.join(out_root, f"{mat}_geo"))
        res["mosaic"] = geocode_mosaic(dirs, verbose=verbose, **mosaic_kwargs)
    return res


# ----------------------------------------------------------------------------- check
def check_alos_ceos(in_dir, out_json=None, n_cal_lines=2048, verbose=True):
    """Geometry, timing, sub-swath overlap and calibration report from the headers.

    Reads only the record prefixes (17 per IMG file) plus ``n_cal_lines`` lines from the middle of
    each IMG file for the calibration statistics. Works on a header excerpt too (then the line
    interval falls back to 1/PRF and the calibration lines are the ones present)."""
    files = find_alos_ceos_files(in_dir)
    led = read_alos_leader(files["led"])
    rep = {"product": os.path.abspath(in_dir), "scene": files["scene"], "platform": led["platform"],
           "mode": "ScanSAR" if files["scansar"] else "stripmap", "leader": {
               k: led[k] for k in ("scene_center_time", "ellipsoid", "wavelength", "range_sampling_rate_hz",
                                   "prf_hz", "pass_direction", "line_spacing_m", "pixel_spacing_m",
                                   "doppler_const_hz", "cf_db", "processing_level")},
           "orbit": {k: led["orbit"][k] for k in ("n", "date", "t0_sec_of_day", "interval_s", "frame")},
           "swaths": []}
    o = led["orbit"]
    sp = np.linalg.norm(o["vel"], axis=1)
    alt = np.linalg.norm(o["pos"], axis=1) - 6371e3
    rep["orbit"].update(speed_mps=[float(sp.min()), float(sp.max())], altitude_km=float(alt.mean() / 1e3))
    # finite-difference velocity check over the 8-point Lagrange fit
    orb = leader_orbit(led)
    tm = orb.t[len(orb.t) // 2]
    P = orb.interpolate(np.array([tm - 0.5, tm + 0.5]))[0]
    V = orb.interpolate(np.array([tm]))[1][0]
    rep["orbit"]["v_minus_dPdt_mps"] = float(np.linalg.norm((P[1] - P[0]) - V))
    lines = []
    log = print if verbose else (lambda *a, **k: None)
    for sw in sorted(files["img"]):
        meta, aux = read_alos_ceos_meta(in_dir, swath=sw, files=files)
        rg = meta["radar_grid"]
        s = {"swath": sw, "n_lines": rg["n_lines"], "n_pixels": rg["n_pixels"], "prf_hz": rg["prf"],
             "line_interval_s": rg["line_time_interval"], "timing_source": rg["timing_source"],
             "dt_vs_prf_ppm": rg["dt_vs_prf_ppm"], "first_line_utc": rg["first_line_time_utc"],
             "timing": rg["timing"],
             "duration_s": rg["line_time_interval"] * (rg["n_lines"] - 1),
             "near_range_m": rg["near_range"], "far_range_m": rg["near_range"] + (rg["n_pixels"] - 1) *
             rg["range_pixel_spacing"], "range_spacing_m": rg["range_pixel_spacing"],
             "incidence_deg": [rg["incidence_near_deg"], rg["incidence_far_deg"]],
             "look_side": meta["source"]["look_side"], "corner_check": meta["source"]["corner_check"],
             "notes": meta["source"]["notes"], "calibration": {}}
        for pol, path in files["img"][sw].items():
            d = read_img_descriptor(path)
            n = d["n_available"]
            l0 = max(0, n // 2 - n_cal_lines // 2)
            mm = open_img(path, d)
            a = np.asarray(mm["data"][l0:min(n, l0 + n_cal_lines)]).astype(np.complex64)
            del mm
            pw = (a.real.astype(np.float64) ** 2 + a.imag.astype(np.float64) ** 2)
            pw = pw[pw > 0]
            if pw.size:
                dn = 10 * np.log10(np.median(pw))
                dmean = 10 * np.log10(pw.mean())
                s["calibration"][pol] = {
                    "lines": [int(l0), int(l0 + a.shape[0])], "dn_power_median_db": float(dn),
                    "dn_power_mean_db": float(dmean),
                    "sigma0_mean_db_offset0": float(dmean + led["cf_db"]),
                    "sigma0_mean_db_offset-32": float(dmean + led["cf_db"] - 32)}
        rep["swaths"].append(s)
        lines.append((sw, s["near_range_m"], s["far_range_m"]))
    lines.sort(key=lambda x: x[1])
    rep["overlaps_m"] = [{"swaths": [a[0], b[0]], "slant_range_overlap_m": float(a[2] - b[1]),
                          "pixels": float((a[2] - b[1]) / rep["swaths"][0]["range_spacing_m"])}
                         for a, b in zip(lines[:-1], lines[1:])]
    nesz = (led.get("data_quality") or {}).get("nesz_db")
    rep["nesz_db_leader"] = nesz
    # verdicts
    v = []
    zd = [s["timing"].get("corners_rms_line", np.nan) for s in rep["swaths"]]
    dop = any("doppler" in s["timing"] for s in rep["swaths"])
    v.append(((f"Doppler-centroid geometry (leader Doppler): JAXA geolocation fits one line timing" if dop else
               "zero-Doppler: JAXA corner coordinates fit one zero-Doppler line timing"),
              bool(np.nanmax(zd) < (0.5 if dop else 0.25)), f"max rms {np.nanmax(zd):.3f} line"))
    cp = [s["timing"].get("corners_vs_prf_ppm", np.nan) for s in rep["swaths"]]
    # slope precision of the corner fit: ~rms / n_lines (corner coordinates are given to 1e-6 deg)
    tol = [max(2.0, 4e6 * s["timing"].get("corners_rms_line", np.nan) / s["n_lines"]) for s in rep["swaths"]]
    v.append(("line interval from the corners = 1/PRF", bool(np.all(np.abs(np.array(cp)) < np.array(tol))),
              "; ".join(f"F{s['swath']}: corners {s['timing'].get('corners_vs_prf_ppm', np.nan):+.1f} ppm, record "
                        f"tags {s['timing']['records_vs_prf_ppm']:+.1f} ppm" for s in rep["swaths"])))
    v.append(("orbit Earth-fixed", rep["orbit"]["frame"].upper().startswith("ECR"), rep["orbit"]["frame"]))
    if any(s["calibration"] for s in rep["swaths"]):
        off = CAL_OFFSET_DB["scansar" if files["scansar"] else "stripmap"]
        key = "sigma0_mean_db_offset0" if off == 0 else "sigma0_mean_db_offset-32"
        rep["calibration_offset_db_default"] = off
        hh = np.array([s["calibration"].get("HH", {}).get(key, np.nan) for s in rep["swaths"]], float)
        hv = np.array([s["calibration"].get("HV", {}).get(key, np.nan) for s in rep["swaths"]], float)
        ok = None
        if np.isfinite(hh).any():   # scene means: wide bounds (water / urban scenes shift them)
            ok = bool(np.nanmax(np.abs(hh + 10)) < 8 and (not np.isfinite(hv).any() or np.nanmax(np.abs(hv + 17)) < 8))
        v.append((f"calibration: {'ScanSAR' if files['scansar'] else 'stripmap'} default offset {off:+.0f} dB gives "
                  "plausible L-band sigma0 (scene mean HH ~ -18..-2 dB, HV ~ -25..-9 dB)", ok,
                  f"HH {np.round(hh, 1).tolist()} HV {np.round(hv, 1).tolist()}"))
    rep["verdicts"] = [{"check": a, "ok": b, "detail": c} for a, b, c in v]
    log(f"{rep['platform']} {rep['mode']} {files['scene']}  orbit {rep['orbit']['frame']} "
        f"{rep['orbit']['n']} x {rep['orbit']['interval_s']:g} s")
    for s in rep["swaths"]:
        cc = s["corner_check"]
        log(f"  F{s['swath']}: {s['n_lines']} x {s['n_pixels']}  PRF {s['prf_hz']:.3f} Hz  dt {s['line_interval_s'] * 1e6:.4f} us "
            f"({s['timing_source']})  R {s['near_range_m']:.1f}-{s['far_range_m']:.1f} m  "
            f"inc {s['incidence_deg'][0]:.1f}-{s['incidence_deg'][1]:.1f}  corners: line {cc.get('line_median', np.nan):+.3f} "
            f"pixel {cc.get('pixel_median', np.nan):+.3f}")
        for pol, c in s["calibration"].items():
            log(f"      {pol}: mean sigma0 {c['sigma0_mean_db_offset0']:+.1f} dB (offset 0) / "
                f"{c['sigma0_mean_db_offset-32']:+.1f} dB (offset -32), lines {c['lines']}")
        for n in s["notes"]:
            log("      " + n)
    for ov in rep["overlaps_m"]:
        log(f"  overlap F{ov['swaths'][0]}/F{ov['swaths'][1]}: {ov['slant_range_overlap_m']:.0f} m "
            f"({ov['pixels']:.0f} px)")
    for x in rep["verdicts"]:
        log(f"  [{'OK' if x['ok'] else ('--' if x['ok'] is None else 'CHECK')}] {x['check']}: {x['detail']}")
    if out_json:
        with open(out_json, "w") as f:
            json.dump(rep, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    return rep
