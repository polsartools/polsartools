"""RISAT-1 / RISAT-1A (EOS-04) Level-1 SLC in NRSC CEOS layout -> polsartools geometry metadata.

Product layout (FRS-1 compact-pol, e.g. 163791211, San Francisco, 2016-08-09)::

    BAND_META.txt
    <id>_<pol>_L1_SlantRange_grid.txt      lat, lon, slant range, incidence every 32 lines / pixels
    scene_<pol>/lea_01.001                 CEOS leader (dataset summary, orbit, attitude, ...)
    scene_<pol>/dat_01.001                 CEOS image: 16252-byte header record, then one record per
                                           line: 12-byte record header + 180-byte prefix + CI*4 samples
    scene_<pol>/vdf_dat.001, nul_vdf.001   volume directory / null volume

What the real product showed (``check_risat_geolocation``):

* orbit: leader platform-position record (type 30), 15 vectors every 0.36 s covering the scene,
  INERTIAL frame (true of date) with the Greenwich hour angle of the first vector (348.9307 deg; the
  IAU GMST is 348.9317 deg, the leader value is the one that matches NRSC's geolocation).
  Rotated to Earth-fixed here.
* geometry: zero-Doppler. NRSC's first / mid / last pixel lat/lon in every line prefix lie on the
  zero-Doppler plane of the orbit with one constant time offset (0.0000 line spread over 9 points),
  although the prefix also carries a Doppler centroid of ~2850 Hz (focusing only).
* line time: zero-Doppler time of NRSC's line coordinates, fitted over the scene: 0.07 line rms,
  interval = 1/PRF to 1.4 ppm. SceneCenterTime / SceneEndTime are the same zero-Doppler times rounded
  to 1 ms (fallback); SceneStartTime and the line-prefix times are 0.88 s later (raw data start). Line time increases with the line number, although BAND_META says
  LineTimeDirectionIndicator=DECREASE.
* slant range: prefix floats (first / mid / last pixel); spacing 1.79896 m (c / 2 fs = 1.79947 m
  would put the far range 4.5 m off).
* look side: from the geometry. The scene is RIGHT-looking (satellite west of the scene on an
  ascending pass) although BAND_META says SensorOrientation=LEFT.
* lat/lon in the grid and the prefixes are on the terrain (with geoid), not on the ellipsoid.
* calibration (harsha's import_risat_l11): sigma0 = |DN|^2 / 10^(K_pol/10) * sin(inc) / sin(inc_centre).
"""
from __future__ import annotations

import glob
import json
import os
import struct

import numpy as np

C = 299792458.0
OMEGA_EARTH = 7.2921158553e-5
DEFAULT_WAVELENGTH = C / 5.35e9
_MON = {m: i + 1 for i, m in enumerate(("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP",
                                         "OCT", "NOV", "DEC"))}


# ----------------------------------------------------------------------------- small helpers
def _s(buf, a, b):
    return buf[a - 1:b].decode("ascii", "replace").strip()


def _f(buf, a, b, default=np.nan):
    try:
        return float(_s(buf, a, b))
    except ValueError:
        return default


def _i(buf, a, b, default=0):
    try:
        return int(float(_s(buf, a, b)))
    except ValueError:
        return default


def read_band_meta(in_dir):
    d = {}
    with open(os.path.join(in_dir, "BAND_META.txt"), encoding="latin-1") as f:
        for line in f:
            if "=" in line:
                k, v = line.split("=", 1)
                d[k.strip()] = v.strip()
    return d


def bm_time(s):
    """'09-AUG-2016 02:03:45.398' -> numpy datetime64[ns]."""
    d, t = s.strip().split()
    dd, mon, yy = d.split("-")
    hh, mm, ss = t.split(":")
    base = np.datetime64(f"{int(yy):04d}-{_MON[mon.upper()[:3]]:02d}-{int(dd):02d}T{int(hh):02d}:{int(mm):02d}", "ns")
    return base + np.timedelta64(int(round(float(ss) * 1e9)), "ns")


def ceos_records(path, max_records=64):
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
            out.append((off, seq, t, ln))
            off += ln
    return out


# ----------------------------------------------------------------------------- files
def find_risat_files(in_dir):
    """{'pols': [...], 'scene': {pol: {'lea', 'dat', 'vdf'}}, 'grid': {pol: path}, 'band_meta': dict}."""
    bm = read_band_meta(in_dir)
    n = int(bm.get("NoOfPolarizations", 0) or 0)
    pols = [bm[f"TxRxPol{i + 1}"].upper() for i in range(n) if f"TxRxPol{i + 1}" in bm]
    scenes = {}
    for d in sorted(glob.glob(os.path.join(in_dir, "scene_*"))):
        p = os.path.basename(d)[6:].upper()
        dat = sorted(glob.glob(os.path.join(d, "dat_*")))
        lea = sorted(glob.glob(os.path.join(d, "lea_*")))
        if dat and lea:
            scenes[p] = {"dat": dat[0], "lea": lea[0],
                         "vdf": (sorted(glob.glob(os.path.join(d, "vdf_*"))) or [None])[0]}
    if not pols:
        pols = sorted(scenes)
    missing = [p for p in pols if p not in scenes]
    if missing:
        raise FileNotFoundError(f"scene_<pol>/dat_01.001 + lea_01.001 missing for {missing} in {in_dir}")
    grids = {}
    for g in sorted(glob.glob(os.path.join(in_dir, "*SlantRange_grid*.txt"))):
        for p in pols:
            if f"_{p}_" in os.path.basename(g).upper():
                grids[p] = g
    return {"pols": pols, "scene": scenes, "grid": grids, "band_meta": bm}


# ----------------------------------------------------------------------------- leader
def read_risat_leader(path):
    """Dataset summary (a few fields), platform position (orbit) of an NRSC CEOS leader."""
    with open(path, "rb") as fp:
        raw = fp.read()
    recs = ceos_records(path)
    by_type = {}
    for off, seq, t, ln in recs[1:]:
        by_type.setdefault(t, (off, ln))
    out = {"file": os.path.basename(path), "records": [(seq, t, ln) for _, seq, t, ln in recs]}
    if 10 in by_type:
        off, ln = by_type[10]
        ds = raw[off:off + ln]
        out.update(scene_id=_s(ds, 21, 52), mission=_s(ds, 397, 412), sensor=_s(ds, 413, 444),
                   wavelength=_f(ds, 501, 516))
        fs = _f(ds, 711, 726)
        out["range_sampling_rate_hz"] = fs * 1e6 if np.isfinite(fs) and fs < 1e4 else fs
    pp_off = by_type.get(30)
    if pp_off is None:
        raise ValueError(f"{os.path.basename(path)}: no platform position record (type 30)")
    off, ln = pp_off
    pp = raw[off:off + ln]
    n = _i(pp, 141, 144)
    if n < 2:
        raise ValueError(f"{os.path.basename(path)}: platform position record has {n} state vectors")
    sv = np.array([[_f(pp, 387 + 132 * i + 22 * k, 386 + 132 * i + 22 * (k + 1)) for k in range(6)]
                   for i in range(n)])
    y = _i(pp, 145, 148)
    y = y + 2000 if y < 100 else y
    frame = _s(pp, 205, 268).upper()
    out["orbit"] = {"n": n, "year": y, "month": _i(pp, 149, 152), "day": _i(pp, 153, 156),
                    "day_of_year": _i(pp, 157, 160), "t0_sec_of_day": _f(pp, 161, 182),
                    "interval_s": _f(pp, 183, 204), "frame": frame, "gmha_deg": _f(pp, 269, 290),
                    "pos": sv[:, :3], "vel": sv[:, 3:]}
    return out


def inertial_to_ecef(pos, vel, t, t_ref, gmha_deg):
    """True-of-date inertial -> Earth-fixed with the Greenwich hour angle at t_ref.
    r_e = Rz(theta) r_i, v_e = Rz(theta) v_i - omega x r_e. Polar motion ignored (< 15 m)."""
    th = np.radians(gmha_deg) + OMEGA_EARTH * (np.asarray(t, float) - t_ref)
    c, s = np.cos(th), np.sin(th)
    P = np.stack([c * pos[:, 0] + s * pos[:, 1], -s * pos[:, 0] + c * pos[:, 1], pos[:, 2]], 1)
    V = np.stack([c * vel[:, 0] + s * vel[:, 1], -s * vel[:, 0] + c * vel[:, 1], vel[:, 2]], 1)
    V[:, 0] += OMEGA_EARTH * P[:, 1]
    V[:, 1] -= OMEGA_EARTH * P[:, 0]
    return P, V


def leader_orbit(led):
    """polsartools Orbit (Earth-fixed, seconds since the orbit date 00:00 UTC)."""
    from polsartools.geocoding.orbit import Orbit
    o = led["orbit"]
    t = o["t0_sec_of_day"] + o["interval_s"] * np.arange(o["n"])
    pos, vel = o["pos"], o["vel"]
    frame = o["frame"] or "ECR"
    if frame.startswith(("INERT", "ECI", "J2000", "TOD", "MOD")):
        if not np.isfinite(o["gmha_deg"]):
            raise ValueError("inertial orbit without Greenwich hour angle")
        pos, vel = inertial_to_ecef(pos, vel, t, t[0], o["gmha_deg"])
        frame = f"ECEF (from {o['frame']} with leader GMHA {o['gmha_deg']:.6f} deg)"
    date = np.datetime64(f"{o['year']:04d}-{o['month']:02d}-{o['day']:02d}", "ns")
    return Orbit(date, t, pos, vel, order=min(8, o["n"] - 1), frame=frame)


# ----------------------------------------------------------------------------- image file
def read_dat_descriptor(path):
    with open(path, "rb") as fp:
        fd = fp.read(720)
    hdr = struct.unpack(">I", fd[8:12])[0]
    d = {"header": int(hdr), "record_length": _i(fd, 187, 192), "n_lines": _i(fd, 237, 244),
         "n_pixels": _i(fd, 249, 256), "prefix": _i(fd, 277, 280), "bytes_per_pixel": _i(fd, 225, 228) or 4,
         "format": _s(fd, 401, 428), "format_code": _s(fd, 429, 432)}
    if d["format_code"] not in ("CI*4", "") or d["bytes_per_pixel"] != 4:
        raise NotImplementedError(f"{os.path.basename(path)}: sample format {d['format']!r}; only complex "
                                  "int16 (CI*4) SLC is supported")
    d["data_offset"] = d["record_length"] - 4 * d["n_pixels"]   # 12-byte record header + prefix
    if d["data_offset"] != 12 + d["prefix"]:
        raise ValueError(f"{os.path.basename(path)}: record {d['record_length']} B is not 12 + prefix "
                         f"{d['prefix']} + 4 x {d['n_pixels']} pixels")
    size = os.path.getsize(path)
    d["n_available"] = int(min(d["n_lines"], max(0, (size - hdr) // d["record_length"])))
    d["complete"] = d["n_available"] == d["n_lines"]
    return d


def record_dtype(desc):
    return np.dtype([("prefix", f"V{desc['data_offset']}"), ("data", ">i2", (desc["n_pixels"], 2))])


def open_dat(path, desc=None):
    desc = desc or read_dat_descriptor(path)
    return np.memmap(path, dtype=record_dtype(desc), mode="r", offset=desc["header"],
                     shape=(desc["n_available"],))


def read_prefix(path, desc, k):
    """Line prefix (NRSC layout, from the real product):
    int 10/11 year/day, float 12 ms since the first line, float 15 PRF, int 16 ms of day of the first
    line, floats 17-19 slant range first/mid/last pixel, floats 23-25 Doppler centroid first/mid/last,
    ints 34-39 lat/lon first/mid/last pixel (micro-degrees). (1-based 4-byte words.)"""
    with open(path, "rb") as fp:
        fp.seek(desc["header"] + k * desc["record_length"])
        p = fp.read(min(desc["data_offset"], 192))
    n = len(p) // 4
    I = struct.unpack(f">{n}i", p[:4 * n])
    F = struct.unpack(f">{n}f", p[:4 * n])
    return {"record": I[0], "line": I[3], "year": I[9], "doy": I[10], "ms_since_first": F[11],
            "prf_hz": F[14], "ms_of_day_first": I[15], "slant_range": np.array(F[16:19], float),
            "doppler_hz": np.array(F[22:25], float),
            "lat": np.array(I[33:36], float) / 1e6, "lon": np.array(I[36:39], float) / 1e6}


# ----------------------------------------------------------------------------- slant range grid
def read_slant_range_grid(path):
    hdr = {}
    with open(path, encoding="latin-1") as f:
        for line in f:
            if not line.startswith("#"):
                break
            if ":" in line:
                k, v = line[1:].split(":", 1)
                hdr[k.strip().lower()] = v.strip()
    d = np.loadtxt(path, comments="#", usecols=(0, 1, 2, 3), ndmin=2)

    def num(key, default):
        for k, v in hdr.items():
            if key in k:
                try:
                    return int(float(v))
                except ValueError:
                    pass
        return default

    nr, ns = num("records", None), num("samples", None)
    if nr is None or ns is None or nr * ns != len(d):
        raise ValueError(f"{os.path.basename(path)}: header says {nr} x {ns}, file has {len(d)} points")
    d = d.reshape(nr, ns, 4)
    return {"file": os.path.basename(path), "lat": d[..., 0], "lon": d[..., 1], "slant_range": d[..., 2],
            "incidence": d[..., 3], "line_step": num("scan direction", 32), "pixel_step": num("pix direction", 32)}


def grid_interp(values, line_step, pixel_step, lines, pixels):
    """Bilinear interpolation of a grid value at (line, pixel) (grid node (i, j) = line i*step, pixel j*step)."""
    v = np.asarray(values, np.float64)
    y = np.clip(np.asarray(lines, float) / line_step, 0, v.shape[0] - 1)
    x = np.clip(np.asarray(pixels, float) / pixel_step, 0, v.shape[1] - 1)
    y0 = np.minimum(np.floor(y).astype(int), v.shape[0] - 2)
    x0 = np.minimum(np.floor(x).astype(int), v.shape[1] - 2)
    fy, fx = y - y0, x - x0
    return (v[y0, x0] * (1 - fy) * (1 - fx) + v[y0, x0 + 1] * (1 - fy) * fx
            + v[y0 + 1, x0] * fy * (1 - fx) + v[y0 + 1, x0 + 1] * fy * fx)


def _lin_weights(x, step, n):
    """(len(x), n) matrix of linear-interpolation weights onto grid nodes 0, step, 2 step, ..."""
    y = np.clip(np.asarray(x, float) / step, 0, n - 1)
    i0 = np.minimum(np.floor(y).astype(int), n - 2)
    f = y - i0
    W = np.zeros((len(y), n))
    W[np.arange(len(y)), i0] = 1 - f
    W[np.arange(len(y)), i0 + 1] += f
    return W


def grid_interp_block(values, line_step, pixel_step, lines, pixels):
    """Same as grid_interp on the outer product lines x pixels (1-D), separable and fast."""
    v = np.asarray(values, np.float64)
    A = _lin_weights(lines, line_step, v.shape[0])
    B = _lin_weights(pixels, pixel_step, v.shape[1])
    return (A @ v) @ B.T


# ----------------------------------------------------------------------------- geometry
def _look_side(orbit, t, lat, lon):
    from polsartools.geocoding.body import EARTH
    X = np.array(EARTH.llh_to_xyz(np.array([lat]), np.array([lon]), np.array([0.0]))).reshape(3)
    S, V, _ = orbit.interpolate(np.array([t]))
    return "left" if np.dot(np.cross(V[0], X - S[0]), S[0]) > 0 else "right"


def read_risat_meta(in_dir, pol=None, files=None, timing="auto", verbose=False):
    """-> (meta, aux) for polsartools.json; the radar grid is the full-resolution dat_01.001.

    timing: "auto" (SceneCenterTime + 1/PRF, direction from NRSC's line coordinates),
            "center" (same, direction from BAND_META), "corners" (fit to the prefix coordinates, h=0).
    """
    from polsartools.geocoding.body import EARTH
    from polsartools.geocoding.geometry import SARGeometry
    from polsartools.geocoding.rangedoppler import geo2rdr
    from polsartools.meta.sidecar import new_meta

    files = files or find_risat_files(in_dir)
    bm = files["band_meta"]
    pol = (pol or files["pols"][0]).upper()
    sc = files["scene"][pol]
    led = read_risat_leader(sc["lea"])
    orbit = leader_orbit(led)
    desc = read_dat_descriptor(sc["dat"])
    nl, npx = desc["n_lines"], desc["n_pixels"]
    notes = []

    picks = sorted({0, nl // 4, nl // 2, (3 * nl) // 4, nl - 1}) if desc["complete"] else [0, 1, 2]
    pre, kk = [], []
    for k in picks:
        p = read_prefix(sc["dat"], desc, k)
        if p["year"] > 0 and np.all(np.abs(p["lat"]) > 0):
            pre.append(p)
            kk.append(k)
    if not pre:
        raise ValueError(f"{os.path.basename(sc['dat'])}: no valid line prefix")
    picks = kk
    prf = float(pre[0]["prf_hz"]) or float(bm.get("PRFBeamNumber1", "nan"))

    # --- range
    sr = pre[0]["slant_range"]
    near = float(sr[0])
    dr = float((sr[2] - sr[0]) / (npx - 1))
    fs = led.get("range_sampling_rate_hz", np.nan)
    if np.isfinite(fs) and fs > 0:
        dr_fs = C / (2 * fs)
        if abs(dr / dr_fs - 1) > 1e-4:
            notes.append(f"range spacing from the prefix slant ranges {dr:.5f} m (c/2fs = {dr_fs:.5f} m, "
                         f"{(dr_fs - dr) * (npx - 1):+.1f} m at far range); using the prefix value")
    wl = led.get("wavelength", np.nan)
    if not (np.isfinite(wl) and 0.01 < wl < 1):
        wl = DEFAULT_WAVELENGTH
        notes.append(f"wavelength not in the leader, {wl:.6f} m (5.35 GHz) assumed")

    # --- time: zero-Doppler, centred on SceneCenterTime
    ref = orbit.ref_time
    tc = None
    if "SceneCenterTime" in bm:
        tc = float((bm_time(bm["SceneCenterTime"]) - ref) / np.timedelta64(1, "ns")) * 1e-9
    t_rec0 = pre[0]["ms_of_day_first"] / 1e3 + pre[0]["ms_since_first"] / 1e3
    rec_date = np.datetime64(f"{pre[0]['year']:04d}-01-01", "ns") + np.timedelta64(pre[0]["doy"] - 1, "D")
    t_rec0 += float((rec_date - ref) / np.timedelta64(1, "s"))

    # NRSC line coordinates (terrain heights unknown -> h = 0) for direction, timing and look side
    tp = np.array([(k, px, p["lat"][j], p["lon"][j], 0.0) for k, p in zip(picks, pre)
                   for j, px in enumerate((0.0, (npx - 1) / 2, npx - 1.0))])
    side = _look_side(orbit, tc if tc is not None else t_rec0, tp[len(tp) // 2, 2], tp[len(tp) // 2, 3])
    bm_side = (bm.get("SensorOrientation") or "").strip().lower()
    if bm_side and bm_side != side:
        notes.append(f"look side '{side}' from the orbit and NRSC's coordinates (BAND_META says "
                     f"SensorOrientation={bm.get('SensorOrientation')}, ignored)")
    o0, o1 = orbit.time_span
    g0 = SARGeometry(orbit, o0, 1.0, near, dr, int(o1 - o0) + 3, npx, wl, side, True, body=EARTH)
    o = geo2rdr(g0, tp[:, 2:3].T, tp[:, 3:4].T, tp[:, 4:5].T)
    tz = np.ravel(o["t"])             # zero-Doppler time (the solver searches the whole orbit span)
    ok = np.isfinite(tz)
    fit = None
    if ok.sum() >= 6 and np.ptp(tp[ok, 0]) > 0.5 * (nl - 1) and np.ptp(tz[ok]) > 0:
        A = np.stack([np.ones(ok.sum()), tp[ok, 0]], 1)
        (a, b), *_ = np.linalg.lstsq(A, tz[ok], rcond=None)
        fit = {"t0": float(a), "dt": float(b), "rms_line": float(np.sqrt(np.mean((A @ [a, b] - tz[ok]) ** 2)) / abs(b)),
               "dt_vs_prf_ppm": float((abs(b) * prf - 1) * 1e6)}
    sign = 1.0
    if fit is not None and fit["dt"] != 0:
        sign = float(np.sign(fit["dt"]))
    elif bm.get("LineTimeDirectionIndicator", "").upper().startswith("DEC"):
        sign = -1.0
    if timing == "center":
        sign = -1.0 if bm.get("LineTimeDirectionIndicator", "").upper().startswith("DEC") else 1.0
    bm_dir = bm.get("LineTimeDirectionIndicator", "").upper()
    if bm_dir and ((sign > 0) != bm_dir.startswith("INC")) and timing != "center":
        notes.append(f"line time increases {'with' if sign > 0 else 'against'} the line number (from NRSC's "
                     f"line coordinates); BAND_META LineTimeDirectionIndicator={bm_dir} ignored")
    dt = sign / prf
    if fit is not None and (timing == "corners" or (timing == "auto" and fit["rms_line"] < 0.25)):
        # NRSC's line coordinates: sub-line precision (SceneCenterTime is rounded to 1 ms = 3 lines).
        # Their terrain height barely moves the zero-Doppler time (radial velocity ~ 0): h = 0 is fine.
        t0, dt, used = fit["t0"], fit["dt"], "zero-Doppler fit to NRSC line coordinates (first/mid/last pixel)"
    elif tc is not None:
        t0, used = tc - 0.5 * (nl - 1) * dt, "BAND_META SceneCenterTime (zero-Doppler) + 1/PRF"
    elif fit is not None:
        t0, dt, used = fit["t0"], fit["dt"], "fit to NRSC line coordinates (h = 0)"
        notes.append("SceneCenterTime missing: timing fitted to the line coordinates")
    else:
        raise ValueError("cannot determine line timing (no SceneCenterTime, no line coordinates)")
    timing_info = {"used": used, "prf": prf, "record_time_first_line": t_rec0,
                   "record_minus_zero_doppler_s": t_rec0 - t0}
    if fit is not None:
        timing_info["corner_fit"] = fit
        if tc is not None:
            d_c = (tc - (fit["t0"] + 0.5 * (nl - 1) * fit["dt"])) / abs(fit["dt"])
            timing_info["scene_center_time_minus_fit_lines"] = float(d_c)
            if abs(d_c) > 2:
                notes.append(f"CHECK: BAND_META SceneCenterTime is {d_c:+.1f} lines from NRSC's line coordinates "
                             "(expected < 1.5 lines: it is rounded to 1 ms)")
        if fit["rms_line"] >= 0.25:
            notes.append(f"CHECK: NRSC line coordinates do not fit one zero-Doppler line timing "
                         f"(rms {fit['rms_line']:.2f} line)")
    if abs(t_rec0 - t0) > 0.01:
        notes.append(f"line-prefix times are {t_rec0 - t0:+.3f} s from zero-Doppler time (raw data start); "
                     "not used")
    geom = SARGeometry(orbit, float(t0), float(dt), near, dr, nl, npx, wl, side, True, body=EARTH)

    t_first, t_last = sorted((geom.first_line_time, geom.last_line_time))
    o0, o1 = orbit.time_span
    if t_first < o0 or t_last > o1:
        notes.append(f"CHECK: orbit ({o0:.2f}-{o1:.2f} s) does not cover the scene ({t_first:.2f}-{t_last:.2f} s); "
                     "extrapolated")

    # --- tie points from the slant-range grid
    aux = {}
    tie_note = None
    gpath = files["grid"].get(pol) or next(iter(files["grid"].values()), None)
    if gpath:
        g = read_slant_range_grid(gpath)
        rr, cc = np.meshgrid(np.arange(g["lat"].shape[0]), np.arange(g["lat"].shape[1]), indexing="ij")
        L, P = rr * g["line_step"], cc * g["pixel_step"]
        aux["tie_points"] = np.stack([L.ravel(), P.ravel(), g["lat"].ravel(), g["lon"].ravel(),
                                      np.full(L.size, np.nan), g["slant_range"].ravel(),
                                      g["incidence"].ravel()], 1)
        tie_note = (f"{g['file']}: every {g['line_step']} lines / {g['pixel_step']} pixels; lat/lon on the "
                    "terrain (height not given)")
        dR = g["slant_range"][0, 0] - near
        if abs(dR) > 1.0:
            notes.append(f"CHECK: grid slant range at (0, 0) differs from the prefix near range by {dR:+.2f} m")

    # --- ellipsoid incidence near / far
    S, _, _ = orbit.interpolate(np.array([geom.line_to_time(0.5 * (nl - 1))]))
    rs = np.linalg.norm(S[0])

    def inc(R):
        return float(np.degrees(np.arccos(np.clip((rs ** 2 - R ** 2 - EARTH.a ** 2) / (2 * R * EARTH.a), -1, 1))))

    sat = bm.get("SatID") or led.get("mission") or "RISAT"
    meta = new_meta(nl, npx, sensor=f"{sat} {bm.get('ImagingMode', '')} L1 SLC (NRSC CEOS)".replace("  ", " "),
                    geometry_status="full")
    meta.update(geom.to_meta())
    meta["radar_grid"].update({
        "prf": prf, "timing_source": used, "timing": timing_info,
        "incidence_near_deg": inc(near), "incidence_far_deg": inc(near + (npx - 1) * dr),
        "doppler_centroid_hz_first_mid_last": pre[0]["doppler_hz"].tolist(),
        "geometry_note": "zero-Doppler slant range (NRSC line coordinates checked against the orbit)",
        "line_time_ordering": "Increasing" if dt > 0 else "Decreasing",
    })
    o = led["orbit"]
    meta["source"] = {
        "sensor": sat, "product_id": bm.get("ProductID"), "mode": bm.get("ImagingMode"),
        "product_type": bm.get("ProductType"), "date_of_pass": bm.get("DateOfPass"),
        "pass_direction": bm.get("Node"), "look_side": side, "look_side_band_meta": bm.get("SensorOrientation"),
        "polarizations": files["pols"], "product_dir": os.path.abspath(in_dir),
        "lea": os.path.relpath(sc["lea"], in_dir), "dat": {p: os.path.relpath(v["dat"], in_dir)
                                                           for p, v in files["scene"].items()},
        "orbit_frame": o["frame"], "orbit_gmha_deg": o["gmha_deg"], "orbit_interval_s": o["interval_s"],
        "orbit_source": bm.get("SourceOfOrbit"), "notes": notes,
    }
    K = {p: float(bm[f"Calibration_Constant_{p}"]) for p in files["pols"] if f"Calibration_Constant_{p}" in bm}
    meta["calibration"] = {"k_sigma0_db": K, "incidence_centre_deg": float(bm.get("IncidenceAngle", "nan")),
                           "sigma0": "|DN|^2 / 10^(K_pol/10) * sin(inc) / sin(inc_centre)",
                           "k_beta0_db": {p: float(bm[f"Calibration_Constant_Beta0_{p}"]) for p in files["pols"]
                                          if f"Calibration_Constant_Beta0_{p}" in bm},
                           "k_gamma0_db": {p: float(bm[f"Calibration_Constant_Gamma0_{p}"]) for p in files["pols"]
                                           if f"Calibration_Constant_Gamma0_{p}" in bm}}
    meta["geolocation"] = {"tie_points": "aux:tie_points" if "tie_points" in aux else None,
                           "tie_point_columns": ["line", "pixel", "lat", "lon", "height", "slant_range", "incidence"],
                           "tie_point_note": tie_note,
                           "scene_center": [float(bm["SceneCenterLat"]), float(bm["SceneCenterLon"])]
                           if "SceneCenterLat" in bm else None}
    if verbose:
        for n in notes:
            print("RISAT geometry:", n)
    return meta, aux


def write_risat_meta(in_dir, out_dir, azlks=1, rglks=1, step="import_risat_l11", single_look=False,
                     extra_meta=None, params=None):
    """Hook for the reader: write polsartools.json next to its outputs. Never raises."""
    try:
        from polsartools.meta.history import propagate
        meta, aux = read_risat_meta(in_dir)
        if extra_meta:
            for k, v in extra_meta.items():
                if isinstance(v, dict) and isinstance(meta.get(k), dict):
                    meta[k].update(v)
                else:
                    meta[k] = v
        outs = sorted(os.path.join(out_dir, f) for f in os.listdir(out_dir) if f.endswith((".tif", ".bin")))
        effect = None if single_look else {"kind": "multilook", "azlks": int(azlks or 1), "rglks": int(rglks or 1)}
        src = os.path.join(in_dir, meta["source"]["lea"])
        propagate([src], outs, effect=effect, step=step, meta_override=meta, aux_override=aux,
                  extra={"params": params} if params else None)
        for n in meta["source"]["notes"]:
            print("RISAT geometry:", n)
        return meta
    except Exception as e:
        print(f"Warning: RISAT geometry metadata not written ({e}); pst.geocode will fall back to GCP warp")
        return None


# ----------------------------------------------------------------------------- check
def check_risat_geolocation(in_dir, dem=None, pol=None, step=8, geoid="auto", out_json=None, verbose=True):
    """Geometry check against NRSC's own geolocation (SlantRange grid + line-prefix coordinates).

    dem=None : implied terrain height of every grid point (height at which the orbit gives NRSC's
               slant range) and the along-track residual at that height. Should look like terrain
               (+ geoid, about -32 m around San Francisco).
    dem="COP30" (or any DEM pst.geocode accepts): heights from the DEM + geoid; line / pixel residuals
               of NRSC's grid against our geometry, in lines, pixels and metres.
    geoid : "auto" (COP30 -> egm2008, files -> egm96), a geoid raster path or a number in metres.
    """
    from polsartools.geocoding.rangedoppler import geo2rdr
    from polsartools.geocoding.geometry import SARGeometry

    files = find_risat_files(in_dir)
    pol = (pol or files["pols"][0]).upper()
    meta, aux = read_risat_meta(in_dir, pol=pol, files=files)
    geom = SARGeometry.from_meta(meta)
    rep = {"in_dir": os.path.abspath(in_dir), "pol": pol, "notes": meta["source"]["notes"],
           "timing": meta["radar_grid"]["timing"], "look_side": meta["source"]["look_side"],
           "near_range": geom.near_range, "range_spacing": geom.range_pixel_spacing,
           "line_time_interval": geom.line_time_interval, "orbit_frame": meta["orbit"].get("frame")}
    verdict = []

    def flag(ok, text):
        verdict.append(("[OK]   " if ok else "[CHECK] ") + text)

    tp = aux.get("tie_points")
    if tp is None:
        flag(False, "no SlantRange_grid file: grid check skipped")
    else:
        # subsample: every `step`-th grid row / column, inside the image
        g = tp[(tp[:, 0] <= geom.n_lines - 1) & (tp[:, 1] <= geom.n_pixels - 1)]
        rows = np.unique(g[:, 0])[::step]
        cols = np.unique(g[:, 1])[::step]
        g = g[np.isin(g[:, 0], rows) & np.isin(g[:, 1], cols)]
        lat, lon, R = g[:, 2], g[:, 3], g[:, 5]
        # range of the grid vs our pixel -> range
        dR_grid = R - geom.pixel_to_range(g[:, 1])
        rep["grid_slant_range_minus_model_m"] = _stats(dR_grid)
        flag(np.max(np.abs(dR_grid)) < 3.0, f"grid slant range vs near range + spacing: "
             f"median {np.median(dR_grid):+.2f} m, max |{np.max(np.abs(dR_grid)):.2f}| m")
        # implied heights (no DEM)
        h = np.zeros_like(lat)
        for _ in range(4):
            o = geo2rdr(geom, lat[None], lon[None], h[None])
            Rm = np.ravel(o["R"])
            S, _, _ = geom.orbit.interpolate(np.ravel(o["t"]))
            P = np.stack(geom.body.llh_to_xyz(lat, lon, h), -1)
            los = S - P
            los /= np.linalg.norm(los, axis=1, keepdims=True)
            la_, lo_ = np.radians(lat), np.radians(lon)
            n = np.stack([np.cos(la_) * np.cos(lo_), np.cos(la_) * np.sin(lo_), np.sin(la_)], -1)
            h = h + (Rm - R) / np.sum(los * n, 1)
        o = geo2rdr(geom, lat[None], lon[None], h[None])
        dl = np.ravel(o["line"]) - g[:, 0]
        rep["implied_height_m"] = _stats(h)
        rep["line_residual_at_implied_height"] = _stats(dl)
        az_sp = _az_spacing(geom)
        flag(np.max(np.abs(dl - np.median(dl))) < 0.5 and abs(np.median(dl)) < 2,
             f"NRSC grid on the zero-Doppler plane: line residual median {np.median(dl):+.3f}, spread "
             f"{np.ptp(dl):.3f} line ({np.median(dl) * az_sp:+.1f} m along track)")
        flag(-150 < np.percentile(h, 5) and np.percentile(h, 95) < 3000,
             f"implied heights (terrain + geoid if the range is right): 5/50/95 % "
             f"{np.percentile(h, 5):.1f} / {np.median(h):.1f} / {np.percentile(h, 95):.1f} m")
        if dem is not None:
            from polsartools.sensors.eos04_meta import sample_heights
            he, H, N, gname = sample_heights(dem, lat, lon, geoid=geoid)
            ok = np.isfinite(he)
            o = geo2rdr(geom, lat[None], lon[None], np.where(ok, he, 0)[None])
            dl = np.ravel(o["line"]) - g[:, 0]
            dp = np.ravel(o["pixel"]) - g[:, 1]
            dh = h - he
            rep["dem"] = {"geoid": str(gname), "geoid_N_m": _stats(N[ok]), "dem_height_m": _stats(H[ok]),
                          "implied_minus_dem_height_m": _stats(dh[ok]),
                          "line_residual": _stats(dl[ok]), "pixel_residual": _stats(dp[ok]),
                          "along_track_m": _stats(dl[ok] * az_sp),
                          "slant_range_m": _stats(dp[ok] * geom.range_pixel_spacing)}
            flag(abs(np.median(dp[ok])) < 3, f"vs DEM: pixel residual median {np.median(dp[ok]):+.2f} px "
                 f"({np.median(dp[ok]) * geom.range_pixel_spacing:+.1f} m slant), line {np.median(dl[ok]):+.2f} "
                 f"({np.median(dl[ok]) * az_sp:+.1f} m)")
            flag(np.nanpercentile(np.abs(dh[ok] - np.median(dh[ok])), 90) < 15,
                 f"implied - DEM height: median {np.median(dh[ok]):+.1f} m, 90 % within "
                 f"{np.nanpercentile(np.abs(dh[ok] - np.median(dh[ok])), 90):.1f} m of it")
        rep["n_grid_points"] = int(len(g))
    for n in meta["source"]["notes"]:
        verdict.append("[note] " + n)
    rep["verdict"] = verdict
    if verbose:
        print(f"RISAT geolocation check: {os.path.basename(os.path.abspath(in_dir))} ({pol})")
        print(f"  timing: {rep['timing']['used']}; dt {geom.line_time_interval * 1e3:+.6f} ms, "
              f"near range {geom.near_range:.2f} m, spacing {geom.range_pixel_spacing:.5f} m, look {rep['look_side']}")
        for v in verdict:
            print(" ", v)
    out_json = out_json or os.path.join(in_dir, "risat_geolocation_check.json")
    try:
        with open(out_json, "w") as f:
            json.dump(rep, f, indent=1, default=float)
        if verbose:
            print("  wrote", out_json)
    except OSError:
        pass
    return rep


def _az_spacing(geom):
    S, V, _ = geom.orbit.interpolate(np.array([geom.line_to_time(0.5 * (geom.n_lines - 1))]))
    return float(np.linalg.norm(V[0]) * geom.body.a / np.linalg.norm(S[0]) * abs(geom.line_time_interval))


def _stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    return {"min": float(x.min()), "median": float(np.median(x)), "max": float(x.max()),
            "rms": float(np.sqrt(np.mean(x ** 2))), "n": int(len(x))}
