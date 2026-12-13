"""Sentinel-1 IW SLC (SAFE) -> annotation, calibration, noise, orbit and the deburst / merge plan.

Used by ``import_s1_slc`` (sensors/s1_slc.py). Product layout::

    <name>.SAFE/manifest.safe
    <name>.SAFE/annotation/s1?-iw<n>-slc-<pol>-<start>-<stop>-<orbit>-<dtid>-<img>.xml
    <name>.SAFE/annotation/calibration/calibration-<same>.xml, noise-<same>.xml
    <name>.SAFE/measurement/<same>.tiff        CInt16, one file per swath and polarisation,
                                               bursts stacked line after line (uncompressed strips)

What the real product showed (S1C IW SLC DV, 2026-11-05, relative orbit 129, Andhra Pradesh, IPF 004.03):

* all three swaths share the line interval (2.0555563 ms) and the range sampling rate
  (64.345 MHz, 2.329562 m); swath near ranges differ by whole samples (IW2 +19951, IW3 +43831)
  -> the swaths merge onto one zero-Doppler (time, range) grid without range resampling;
* burst start times are not on a common line raster: placing every burst on the merged grid moves
  it by at most half a line (<= 7 m along track, recorded per burst in the sidecar);
* first / last valid sample and line per burst from firstValidSample / lastValidSample
  (lines outside them hold low-level non-zero data, so they must be masked, not just "!= 0");
* burst k of IW1, IW2 and IW3 carry the same ESA burstId (same along-track position);
* calibration vectors (sigma0 / beta0 / gamma / dn every 40 samples, irregular lines, some negative)
  and noise range vectors (one per burst start line) are in the line / sample frame of the swath
  TIFF; one noise azimuth vector per swath (IPF >= 2.9);
* ESA's "gamma" LUT is sigma0 / cos(ellipsoid incidence) (checked: ratio to sigma0 = 1/cos(30.8 deg)
  at IW1 near range), i.e. the ellipsoid gamma0; terrain-flattened gamma0 is a separate (RTC) step;
* the measurement TIFF stores line 0 of burst k at annotation byteOffset (no compression), so the
  data are memory-mapped directly (GDAL is the fallback).
"""
from __future__ import annotations

import datetime as _dt
import glob
import io
import os
import re
import urllib.request
import warnings
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

C = 299792458.0
_ANN_RE = re.compile(r"^(s1[a-d])-(iw[1-3])-slc-(hh|hv|vh|vv)-(\d{8}t\d{6})-(\d{8}t\d{6})-(\d{6})-([0-9a-f]{6})-(\d{3})",
                     re.I)


# ----------------------------------------------------------------------------- small helpers
def _t64(s):
    return np.datetime64(s.strip().rstrip("Z"), "ns")


def _floats(text):
    return np.array(text.split(), float)


def _ints(text):
    return np.array(text.split(), np.int64)


def _sec(t, ref):
    return float((np.asarray(t, "datetime64[ns]") - ref) / np.timedelta64(1, "ns")) * 1e-9


# ----------------------------------------------------------------------------- files
def find_s1_files(in_dir):
    """Locate annotation / calibration / noise / measurement files of a Sentinel-1 IW SLC SAFE.

    in_dir: the .SAFE folder (or a folder holding exactly one .SAFE, or manifest.safe itself).
    -> {"safe", "mission", "swaths": {"IW1": {"VV": {"ann", "cal", "noise", "tiff"}, ...}}, "pols"}
    """
    p = os.path.abspath(in_dir)
    if os.path.isfile(p):
        p = os.path.dirname(p)
    if not os.path.isdir(os.path.join(p, "annotation")):
        cands = [d for d in glob.glob(os.path.join(p, "*.SAFE")) if os.path.isdir(d)]
        if len(cands) == 1:
            p = cands[0]
        elif str(in_dir).lower().endswith(".zip"):
            raise ValueError("zipped SAFE: please unzip it first")
        else:
            raise FileNotFoundError(f"{in_dir}: no annotation/ folder (expected a Sentinel-1 .SAFE folder)")
    swaths = {}
    mission = None
    for ann in sorted(glob.glob(os.path.join(p, "annotation", "*.xml"))):
        name = os.path.basename(ann)
        m = _ANN_RE.match(name)
        if not m:
            continue
        mission = mission or m.group(1).upper()
        sw, pol = m.group(2).upper(), m.group(3).upper()
        stem = os.path.splitext(name)[0]
        rec = {"ann": ann,
               "cal": os.path.join(p, "annotation", "calibration", "calibration-" + name),
               "noise": os.path.join(p, "annotation", "calibration", "noise-" + name),
               "tiff": None}
        for ext in (".tiff", ".tif"):
            f = os.path.join(p, "measurement", stem + ext)
            if os.path.isfile(f):
                rec["tiff"] = f
                break
        for k in ("cal", "noise"):
            if not os.path.isfile(rec[k]):
                rec[k] = None
        swaths.setdefault(sw, {})[pol] = rec
    if not swaths:
        if glob.glob(os.path.join(p, "annotation", "s1*-ew*-slc-*.xml")):
            raise ValueError("EW SLC is not supported yet (IW only)")
        raise FileNotFoundError(f"{p}: no IW SLC annotation files (s1?-iw?-slc-*.xml)")
    pols = sorted({q for v in swaths.values() for q in v}, key=lambda q: ("HH", "VV", "HV", "VH").index(q))
    return {"safe": p, "mission": mission, "swaths": dict(sorted(swaths.items())), "pols": pols}


# ----------------------------------------------------------------------------- annotation
def read_annotation(path):
    """Product annotation XML -> dict (times as datetime64[ns])."""
    r = ET.parse(path).getroot()
    g = r.findtext
    ii = r.find("imageAnnotation/imageInformation")
    pi = r.find("generalAnnotation/productInformation")
    d = {
        "file": os.path.basename(path),
        "mission": g("adsHeader/missionId"), "mode": g("adsHeader/mode"), "swath": g("adsHeader/swath"),
        "pol": g("adsHeader/polarisation"), "product_type": g("adsHeader/productType"),
        "abs_orbit": int(g("adsHeader/absoluteOrbitNumber") or 0),
        "start": _t64(g("adsHeader/startTime")), "stop": _t64(g("adsHeader/stopTime")),
        "pass": pi.findtext("pass"), "heading_deg": float(pi.findtext("platformHeading")),
        "fs": float(pi.findtext("rangeSamplingRate")), "f0": float(pi.findtext("radarFrequency")),
        "first_line_time": _t64(ii.findtext("productFirstLineUtcTime")),
        "slant_range_time": float(ii.findtext("slantRangeTime")),
        "range_spacing": float(ii.findtext("rangePixelSpacing")),
        "azimuth_spacing": float(ii.findtext("azimuthPixelSpacing")),
        "dt": float(ii.findtext("azimuthTimeInterval")),
        "n_samples": int(ii.findtext("numberOfSamples")), "n_lines": int(ii.findtext("numberOfLines")),
        "inc_mid_deg": float(ii.findtext("incidenceAngleMidSwath")),
        "pixel_value": ii.findtext("pixelValue"), "output_pixels": ii.findtext("outputPixels"),
        "lines_per_burst": int(g("swathTiming/linesPerBurst")),
        "samples_per_burst": int(g("swathTiming/samplesPerBurst")),
    }
    proc = r.find("imageAnnotation/processingInformation")
    if proc is not None:
        d["processing"] = {k: proc.findtext(k) for k in (
            "thermalNoiseCorrectionPerformed", "bistaticDelayCorrectionApplied", "orbitSource",
            "rangeSpreadingLossCompensationApplied", "topsFilterConvention")}
    d["wavelength"] = C / d["f0"]
    bursts = []
    for i, b in enumerate(r.find("swathTiming/burstList")):
        fvs = _ints(b.findtext("firstValidSample"))
        lvs = _ints(b.findtext("lastValidSample"))
        valid = np.nonzero(fvs >= 0)[0]
        bid = b.findtext("burstId")
        bursts.append({"index": i + 1, "az_time": _t64(b.findtext("azimuthTime")),
                       "byte_offset": int(b.findtext("byteOffset")),
                       "first_valid_sample": fvs, "last_valid_sample": lvs,
                       "first_valid_line": int(valid[0]) if len(valid) else -1,
                       "last_valid_line": int(valid[-1]) if len(valid) else -1,
                       "burst_id": int(bid) if bid not in (None, "") else None})
    d["bursts"] = bursts
    orb = []
    for o in r.find("generalAnnotation/orbitList"):
        orb.append((_t64(o.findtext("time")),
                    [float(o.findtext(f"position/{c}")) for c in "xyz"],
                    [float(o.findtext(f"velocity/{c}")) for c in "xyz"],
                    o.findtext("frame")))
    d["orbit"] = orb
    gl = []
    for p in r.find("geolocationGrid/geolocationGridPointList"):
        gl.append((_t64(p.findtext("azimuthTime")), float(p.findtext("slantRangeTime")),
                   float(p.findtext("line")), float(p.findtext("pixel")), float(p.findtext("latitude")),
                   float(p.findtext("longitude")), float(p.findtext("height")),
                   float(p.findtext("incidenceAngle"))))
    d["geogrid"] = gl
    th = r.find("generalAnnotation/terrainHeightList")
    d["terrain_heights"] = [float(t.findtext("value")) for t in th] if th is not None else []
    return d


def read_calibration(path):
    """calibration-*.xml -> {"lines", "pixels", "sigma0", "beta0", "gamma0", "dn", "abs_const"} on a
    common pixel grid (vectors whose pixel lists differ are interpolated onto the first one)."""
    r = ET.parse(path).getroot()
    vecs = list(r.find("calibrationVectorList"))
    lines = np.array([int(v.findtext("line")) for v in vecs], float)
    px0 = _floats(vecs[0].findtext("pixel"))
    out = {"lines": lines, "pixels": px0,
           "abs_const": float(r.findtext("calibrationInformation/absoluteCalibrationConstant") or 1.0)}
    for key, tag in (("sigma0", "sigmaNought"), ("beta0", "betaNought"), ("gamma0", "gamma"), ("dn", "dn")):
        rows = []
        for v in vecs:
            px = _floats(v.findtext("pixel"))
            val = _floats(v.findtext(tag))
            rows.append(val if np.array_equal(px, px0) else np.interp(px0, px, val))
        out[key] = np.array(rows)
    o = np.argsort(lines, kind="stable")
    for k in ("lines", "sigma0", "beta0", "gamma0", "dn"):
        out[k] = out[k][o]
    return out


def read_noise(path):
    """noise-*.xml -> {"range": {"lines", "pixels", "lut"}, "azimuth": [blocks]} (IPF >= 2.9), or the
    old single noiseVectorList (range only)."""
    r = ET.parse(path).getroot()
    rl = r.find("noiseRangeVectorList")
    old = rl is None
    if old:
        rl = r.find("noiseVectorList")
    vecs = list(rl)
    lines = np.array([int(v.findtext("line")) for v in vecs], float)
    # pixel lists can differ between vectors: interpolate onto the union grid
    pxs = [_floats(v.findtext("pixel")) for v in vecs]
    vals = [_floats(v.findtext("noiseLut" if old else "noiseRangeLut")) for v in vecs]
    px0 = np.unique(np.concatenate(pxs))
    lut = np.array([v if np.array_equal(p, px0) else np.interp(px0, p, v) for p, v in zip(pxs, vals)])
    o = np.argsort(lines, kind="stable")
    rng = {"lines": lines[o], "pixels": px0, "lut": lut[o]}
    az = []
    al = r.find("noiseAzimuthVectorList")
    if al is not None:
        for v in al:
            az.append({"first_line": int(v.findtext("firstAzimuthLine")),
                       "last_line": int(v.findtext("lastAzimuthLine")),
                       "first_sample": int(v.findtext("firstRangeSample")),
                       "last_sample": int(v.findtext("lastRangeSample")),
                       "lines": _floats(v.findtext("line")), "lut": _floats(v.findtext("noiseAzimuthLut"))})
    return {"range": rng, "azimuth": az, "old_format": old}


def read_manifest(safe):
    f = os.path.join(safe, "manifest.safe")
    out = {}
    if not os.path.isfile(f):
        return out
    txt = open(f, encoding="utf-8", errors="replace").read()
    for key, pat in (("ipf_version", r'name="Sentinel-1 IPF" version="([^"]+)"'),
                     ("pass", r"<s1:pass>([^<]+)<"),
                     ("relative_orbit", r"<safe:relativeOrbitNumber type=\"start\">(\d+)<"),
                     ("absolute_orbit", r"<safe:orbitNumber type=\"start\">(\d+)<"),
                     ("mission_number", r"<safe:number>([^<]+)<"),
                     ("product_class", r"<s1sarl1:productClass>([^<]+)<"),
                     ("timeliness", r"<s1sarl1:productTimelinessCategory>([^<]+)<"),
                     ("mission_datatake_id", r"<s1sarl1:missionDataTakeID>(\d+)<"),
                     ("footprint", r"<gml:coordinates>([^<]+)<")):
        m = re.search(pat, txt)
        if m:
            out[key] = m.group(1).strip()
    return out


# ----------------------------------------------------------------------------- orbit
ORBIT_SOURCES = ("s1orbits_github", "asf_s3", "esa_step")
_GITHUB = "https://raw.githubusercontent.com/InSARdev/S1orbits/master/{m}/{y:04d}/{mo:02d}/{d:02d}/"
_ASF = "https://s1-orbits.s3.us-west-2.amazonaws.com/"
_STEP = "https://step.esa.int/auxdata/orbits/Sentinel-1/{kind}/{m}/{y:04d}/{mo:02d}/"
_EOF_RE = re.compile(r"(S1[A-D])_OPER_AUX_(POEORB|RESORB)_OPOD_(\d{8}T\d{6})_V(\d{8}T\d{6})_(\d{8}T\d{6})\.EOF",
                     re.I)


def default_orbit_dir():
    return os.environ.get("POLSARTOOLS_ORBIT_DIR") or os.path.join(os.path.expanduser("~"), ".polsartools",
                                                                    "orbits")


def _parse_eof_name(name):
    m = _EOF_RE.search(os.path.basename(name))
    if not m:
        return None
    f = lambda s: np.datetime64(_dt.datetime.strptime(s, "%Y%m%dT%H%M%S"), "ns")
    return {"name": m.group(0), "mission": m.group(1).upper(), "kind": m.group(2).upper(),
            "produced": f(m.group(3)), "v0": f(m.group(4)), "v1": f(m.group(5))}


def _covering(names, mission, t0, t1, margin_s=120.0):
    """EOF names that cover [t0 - margin, t1 + margin], best first (POEORB, then newest)."""
    mg = np.timedelta64(int(margin_s * 1e9), "ns")
    out = []
    for n in names:
        p = _parse_eof_name(n)
        if p and p["mission"] == mission and p["v0"] <= t0 - mg and p["v1"] >= t1 + mg:
            out.append((n, p))
    out.sort(key=lambda x: (x[1]["kind"] != "POEORB", -x[1]["produced"].astype(np.int64)))
    return out


def _http_get(url, timeout):
    req = urllib.request.Request(url, headers={"User-Agent": "polsartools-orbit/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _save_eof(content, name, cache_dir):
    """content: EOF bytes or a zip holding one EOF. -> path in cache_dir (validated XML)."""
    if content[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            members = [m for m in z.namelist() if m.upper().endswith(".EOF")]
            if not members:
                raise ValueError("zip without .EOF")
            content = z.read(members[0])
    ET.fromstring(content)                              # valid XML or raise
    if b"<OSV>" not in content and b"<OSV " not in content:
        raise ValueError("no <OSV> state vectors")
    os.makedirs(cache_dir, exist_ok=True)
    name = os.path.basename(name)
    if name.lower().endswith(".zip"):
        name = name[:-4]
    path = os.path.join(cache_dir, name)
    tmp = path + f".part{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(content)
    os.replace(tmp, path)
    return path


def _days(t0, t1):
    d0 = (t0 - np.timedelta64(1, "D")).astype("datetime64[D]")
    d1 = (t1 + np.timedelta64(1, "D")).astype("datetime64[D]")
    days = [d0 + np.timedelta64(i, "D") for i in range(int((d1 - d0) / np.timedelta64(1, "D")) + 1)]
    mid = (t0 + (t1 - t0) // 2).astype("datetime64[D]")
    return sorted(days, key=lambda d: abs(int((d - mid) / np.timedelta64(1, "D"))))   # scene day first


def _ymd(d):
    y, m, dd = str(d).split("-")
    return int(y), int(m), int(dd)


def _from_github(mission, t0, t1, cache_dir, timeout, log):
    for day in _days(t0, t1):
        y, mo, d = _ymd(day)
        base = _GITHUB.format(m=mission, y=y, mo=mo, d=d)
        try:
            names = _http_get(base + "index.csv", timeout).decode().split()
        except Exception as e:
            log.append(f"s1orbits_github {y:04d}-{mo:02d}-{d:02d}: {e}")
            continue
        for n, p in _covering(names, mission, t0, t1):
            try:
                return _save_eof(_http_get(base + n, timeout), n, cache_dir), p, base + n
            except Exception as e:
                log.append(f"s1orbits_github {n}: {e}")
    return None


def _from_asf(mission, t0, t1, cache_dir, timeout, log):
    # ASF's open bucket (no login): keys AUX_POEORB/<name>.EOF, AUX_RESORB/<name>.EOF.
    # Listing prefix = production date: POEORB ~20 days after the scene, RESORB within hours.
    scene_day = t0.astype("datetime64[D]")
    for kind, offs in (("POEORB", range(17, 26)), ("RESORB", range(0, 2))):
        names = []
        for k in offs:
            pd_ = str(scene_day + np.timedelta64(k, "D")).replace("-", "")
            url = (f"{_ASF}?list-type=2&max-keys=1000&prefix=AUX_{kind}/{mission}_OPER_AUX_{kind}_OPOD_{pd_}")
            try:
                xml = _http_get(url, timeout).decode()
            except Exception as e:
                log.append(f"asf_s3 list {kind} {pd_}: {e}")
                if k == offs[0]:
                    break           # host unreachable: do not try every day
                continue
            names += re.findall(r"<Key>(AUX_[A-Z]+/[^<]+\.EOF)</Key>", xml)
            if _covering([os.path.basename(n) for n in names], mission, t0, t1):
                break
        cov = _covering([os.path.basename(n) for n in names], mission, t0, t1)
        for n, p in cov:
            url = f"{_ASF}AUX_{kind}/{n}"
            try:
                return _save_eof(_http_get(url, timeout), n, cache_dir), p, url
            except Exception as e:
                log.append(f"asf_s3 {n}: {e}")
    return None


def _from_step(mission, t0, t1, cache_dir, timeout, log):
    for kind in ("POEORB", "RESORB"):
        months = sorted({str(d)[:7] for d in _days(t0, t1)})
        for ym in months:
            y, mo = map(int, ym.split("-"))
            base = _STEP.format(kind=kind, m=mission, y=y, mo=mo)
            try:
                html = _http_get(base, timeout).decode(errors="replace")
            except Exception as e:
                log.append(f"esa_step {kind} {ym}: {e}")
                if kind == "POEORB" and ym == months[0]:
                    continue
                continue
            names = sorted(set(re.findall(r'href="([^"]+\.EOF(?:\.zip)?)"', html)))
            for n, p in _covering(names, mission, t0, t1):
                try:
                    return _save_eof(_http_get(base + n, timeout), n, cache_dir), p, base + n
                except Exception as e:
                    log.append(f"esa_step {n}: {e}")
    return None


def find_orbit_file(mission, t0, t1, orbit_dir=None, sources=ORBIT_SOURCES, download=True, timeout=30,
                    verbose=True):
    """Precise (POEORB) or restituted (RESORB) orbit file covering [t0, t1] (datetime64).

    Looks in orbit_dir first (default ~/.polsartools/orbits or $POLSARTOOLS_ORBIT_DIR), then downloads,
    in order: the InSARdev/S1orbits GitHub mirror, ASF's open S3 bucket (s1-orbits), ESA's STEP
    auxdata server. None of them needs a login. -> (path, info) or (None, info) with the errors.
    """
    orbit_dir = orbit_dir or default_orbit_dir()
    t0, t1 = np.datetime64(t0, "ns"), np.datetime64(t1, "ns")
    log = []
    local = glob.glob(os.path.join(orbit_dir, "*.EOF")) + glob.glob(os.path.join(orbit_dir, "**", "*.EOF"),
                                                                     recursive=True)
    cov = _covering(sorted(set(local)), mission, t0, t1)
    if cov and (cov[0][1]["kind"] == "POEORB" or not download):
        n, p = cov[0]
        return n, {"kind": p["kind"], "source": "local", "file": os.path.basename(n), "errors": log}
    if download:
        fns = {"s1orbits_github": _from_github, "asf_s3": _from_asf, "esa_step": _from_step}
        for s in sources:
            if s not in fns:
                raise ValueError(f"unknown orbit source {s!r}; choose from {ORBIT_SOURCES}")
            try:
                got = fns[s](mission, t0, t1, orbit_dir, timeout, log)
            except Exception as e:     # never fail the import because of the download
                log.append(f"{s}: {e}")
                got = None
            if got:
                path, p, url = got
                if verbose:
                    print(f"Orbit: {p['kind']} {os.path.basename(path)} ({s})")
                return path, {"kind": p["kind"], "source": s, "url": url, "file": os.path.basename(path),
                              "errors": log}
    if cov:                                            # a local RESORB is still better than the annotation
        n, p = cov[0]
        return n, {"kind": p["kind"], "source": "local", "file": os.path.basename(n), "errors": log}
    return None, {"errors": log}


def read_eof(path, t0=None, t1=None, margin_s=300.0):
    """Orbit state vectors (UTC, Earth-fixed) of an EOF file, optionally within [t0 - m, t1 + m]."""
    r = ET.parse(path).getroot()
    tt, pos, vel = [], [], []
    for o in r.iter("OSV"):
        tt.append(_t64(o.findtext("UTC").split("=", 1)[1]))
        pos.append([float(o.findtext(c)) for c in ("X", "Y", "Z")])
        vel.append([float(o.findtext(c)) for c in ("VX", "VY", "VZ")])
    tt = np.array(tt, "datetime64[ns]")
    pos, vel = np.array(pos), np.array(vel)
    if t0 is not None:
        mg = np.timedelta64(int(margin_s * 1e9), "ns")
        k = (tt >= np.datetime64(t0, "ns") - mg) & (tt <= np.datetime64(t1, "ns") + mg)
        tt, pos, vel = tt[k], pos[k], vel[k]
    if len(tt) < 4:
        raise ValueError(f"{os.path.basename(path)}: fewer than 4 state vectors around the scene")
    return tt, pos, vel


def make_orbit(ann, orbit="auto", orbit_dir=None, sources=ORBIT_SOURCES, timeout=30, verbose=True):
    """-> (Orbit, info). orbit: "auto" (find / download POEORB, then RESORB, else annotation),
    "annotation", or a path to an .EOF (or a folder of them)."""
    from polsartools.geocoding.orbit import Orbit
    ref = ann["first_line_time"].astype("datetime64[s]").astype("datetime64[ns]")
    t0, t1 = ann["start"], ann["stop"]
    t_a = np.array([o[0] for o in ann["orbit"]], "datetime64[ns]")
    pa = np.array([o[1] for o in ann["orbit"]])
    va = np.array([o[2] for o in ann["orbit"]])
    o_ann = Orbit(ref, (t_a - ref) / np.timedelta64(1, "s"), pa, va, frame="ITRF (annotation orbitList)")
    info = {"requested": orbit if isinstance(orbit, str) else str(orbit)}
    if orbit is None or (isinstance(orbit, str) and orbit.lower() in ("annotation", "ann", "none")):
        info.update(kind="annotation", source="annotation")
        return o_ann, info
    path = None
    if isinstance(orbit, str) and orbit.lower() == "auto":
        path, inf = find_orbit_file(ann["mission"], t0, t1, orbit_dir, sources, True, timeout, verbose)
        info.update(inf)
    else:
        p = os.fspath(orbit)
        if os.path.isdir(p):
            path, inf = find_orbit_file(ann["mission"], t0, t1, p, sources, False, timeout, verbose)
            info.update(inf)
        elif os.path.isfile(p):
            path = p
            info.update(kind=(_parse_eof_name(p) or {}).get("kind", "user"), source="user", file=os.path.basename(p))
        else:
            raise FileNotFoundError(f"orbit file {p} not found")
    if path is None:
        msg = ("WARNING: no precise / restituted orbit file found or downloaded (" +
               "; ".join(info.get("errors", [])[-4:]) + "). Using the annotation orbit (geolocation "
               "can be off by metres to tens of metres; refinement in pst.geocode corrects most of it).")
        warnings.warn(msg)
        print(msg)
        info.update(kind="annotation", source="annotation (fallback)")
        return o_ann, info
    try:
        tt, pos, vel = read_eof(path, t0, t1)
    except Exception as e:
        msg = f"WARNING: orbit file {os.path.basename(path)} unusable ({e}); using the annotation orbit."
        warnings.warn(msg)
        print(msg)
        info.update(kind="annotation", source="annotation (fallback)", eof_error=str(e))
        return o_ann, info
    o = Orbit(ref, (tt - ref) / np.timedelta64(1, "s"), pos, vel, frame=f"ITRF ({info.get('kind')} EOF)")
    # agreement with the annotation orbit over the scene (POEORB vs annotation: metres)
    ts = np.linspace(_sec(t0, ref), _sec(t1, ref), 7)
    pe, _, _ = o.interpolate(ts)
    pn, _, _ = o_ann.interpolate(ts)
    d = np.linalg.norm(pe - pn, axis=1)
    info["eof_minus_annotation_m"] = {"max": float(d.max()), "mean": float(d.mean())}
    info["path"] = os.path.abspath(path)
    if d.max() > 100:
        msg = (f"WARNING: orbit file {os.path.basename(path)} differs from the annotation orbit by "
               f"{d.max():.0f} m: wrong file? Using the annotation orbit.")
        warnings.warn(msg)
        print(msg)
        info.update(kind="annotation", source="annotation (EOF rejected)")
        return o_ann, info
    return o, info


# ----------------------------------------------------------------------------- merge plan
def _norm_swaths(swaths, available):
    if swaths is None:
        return list(available)
    if isinstance(swaths, (str, int)):
        swaths = [swaths]
    out = []
    for s in swaths:
        s = f"IW{int(s)}" if isinstance(s, (int, np.integer)) or str(s).isdigit() else str(s).upper()
        if s not in available:
            raise ValueError(f"swath {s} not in the product ({list(available)})")
        out.append(s)
    return sorted(set(out))


def _burst_sel(bursts, sw, anns):
    """-> list of 0-based burst indices of swath sw to use."""
    nb = len(anns[sw]["bursts"])
    if bursts is None:
        return list(range(nb))
    sel = bursts.get(sw, bursts.get(sw.lower(), bursts.get(int(sw[-1]), None))) if isinstance(bursts, dict) else bursts
    if sel is None:
        return list(range(nb)) if not isinstance(bursts, dict) else []
    if isinstance(sel, (int, np.integer)):
        sel = [sel]
    if isinstance(sel, tuple) and len(sel) == 2 and not isinstance(bursts, dict):
        sel = list(range(sel[0], sel[1] + 1))
    out = []
    ids = [b["burst_id"] for b in anns[sw]["bursts"]]
    for k in sel:
        k = int(k)
        if k >= 1000:                                  # ESA burst ID (same number in IW1/2/3)
            if k in ids:
                out.append(ids.index(k))
        elif 1 <= k <= nb:                             # 1-based burst number within the swath
            out.append(k - 1)
        else:
            raise ValueError(f"burst {k} not in {sw} (1..{nb} or ESA burst IDs {ids[0]}..{ids[-1]})")
    return sorted(set(out))


def merge_plan(anns, swaths=None, bursts=None):
    """Deburst + merge layout on one zero-Doppler grid.

    anns: {swath: annotation dict} of ONE polarisation. Returns a plan with the merged grid
    (t0 [datetime64], dt, srt0 [s], fs, n_lines, n_cols) and per swath: column offset, column range
    used, and for every merged line the TIFF line it takes (-1 = none).
    """
    sws = _norm_swaths(swaths, anns.keys())
    a0 = anns[sws[0]]
    dt, fs = a0["dt"], a0["fs"]
    notes = []
    for s in sws:
        a = anns[s]
        if abs(a["dt"] / dt - 1) > 1e-9 or abs(a["fs"] / fs - 1) > 1e-9:
            raise ValueError(f"{s}: line interval / sampling rate differ from {sws[0]}: cannot merge on one grid")
    # burst selection and valid time spans
    sel = {s: _burst_sel(bursts, s, anns) for s in sws}
    sws = [s for s in sws if sel[s]]
    if not sws:
        raise ValueError("no bursts selected")
    ref_t = min(anns[s]["bursts"][sel[s][0]]["az_time"] for s in sws)
    spans = {}
    for s in sws:
        sp = []
        for k in sel[s]:
            b = anns[s]["bursts"][k]
            tb = _sec(b["az_time"], ref_t)
            sp.append((k, tb, tb + b["first_valid_line"] * dt, tb + b["last_valid_line"] * dt))
        spans[s] = sp
    T0 = min(sp[0][2] for sp in spans.values())
    # lines: [first valid, last valid] per burst; cut at mid-overlap between consecutive bursts
    n_lines = int(round((max(sp[-1][3] for sp in spans.values()) - T0) / dt)) + 1
    src = {}
    frac = {}
    for s in sws:
        lpb = anns[s]["lines_per_burst"]
        m = np.full(n_lines, -1, np.int64)
        sp = spans[s]
        for j, (k, tb, tv0, tv1) in enumerate(sp):
            lo = tv0 if j == 0 or sp[j - 1][0] != k - 1 else 0.5 * (tv0 + sp[j - 1][3])
            hi = tv1 if j == len(sp) - 1 or sp[j + 1][0] != k + 1 else 0.5 * (sp[j + 1][2] + tv1)
            o0 = int(np.ceil((lo - T0) / dt - 1e-6)) if j == 0 or sp[j - 1][0] != k - 1 else int(round((lo - T0) / dt))
            o1 = int(np.floor((hi - T0) / dt + 1e-6)) + 1 if j == len(sp) - 1 or sp[j + 1][0] != k + 1 \
                else int(round((hi - T0) / dt))
            o = np.arange(max(o0, 0), min(o1, n_lines))
            i = np.rint((T0 + o * dt - tb) / dt).astype(np.int64)
            b = anns[s]["bursts"][k]
            ok = (i >= b["first_valid_line"]) & (i <= b["last_valid_line"])
            m[o[ok]] = k * lpb + i[ok]
            frac[(s, k + 1)] = float(((tb - T0) / dt) - np.rint((tb - T0) / dt))
        src[s] = m
    # columns: absolute sample = sample index counted from the near range of the first swath
    srt_ref = anns[sws[0]]["slant_range_time"]
    col = {}
    for s in sws:
        a = anns[s]
        off = (a["slant_range_time"] - srt_ref) * fs
        offi = int(round(off))
        if abs(off - offi) > 1e-3:
            notes.append(f"{s}: near range is {off - offi:+.3f} samples off the merged grid (placed at nearest sample)")
        fv = np.concatenate([b["first_valid_sample"][b["first_valid_sample"] >= 0]
                             for k, b in enumerate(a["bursts"]) if k in sel[s]])
        lv = np.concatenate([b["last_valid_sample"][b["last_valid_sample"] >= 0]
                             for k, b in enumerate(a["bursts"]) if k in sel[s]])
        col[s] = {"offset": offi, "first_valid": int(fv.max()), "last_valid": int(lv.min()),
                  "first_valid_min": int(fv.min()), "last_valid_max": int(lv.max())}
    # range cuts at mid-overlap of adjacent swaths; outer edges keep every valid sample
    cuts = {}
    for j, s in enumerate(sws):
        c = col[s]
        lo = c["offset"] + (c["first_valid_min"] if j == 0 else c["first_valid"])
        hi = c["offset"] + (c["last_valid_max"] if j == len(sws) - 1 else c["last_valid"]) + 1
        cuts[s] = [lo, hi]
    for j in range(len(sws) - 1):
        a, b = sws[j], sws[j + 1]
        if cuts[b][0] < cuts[a][1]:                    # overlap -> middle
            mid = (cuts[b][0] + cuts[a][1]) // 2
            cuts[a][1], cuts[b][0] = mid, mid
        else:
            notes.append(f"gap of {cuts[b][0] - cuts[a][1]} samples between {a} and {b} (no data there)")
    S0 = cuts[sws[0]][0]
    n_cols = cuts[sws[-1]][1] - S0
    swath_plan = {}
    for s in sws:
        swath_plan[s] = {"col_offset": col[s]["offset"] - S0,           # merged col of swath sample 0
                         "cols": [cuts[s][0] - S0, cuts[s][1] - S0],    # merged cols this swath fills
                         "src_line": src[s], "bursts": [k + 1 for k in sel[s]],
                         "burst_ids": [anns[s]["bursts"][k]["burst_id"] for k in sel[s]]}
    fr = np.array(list(frac.values()))
    return {"swaths": sws, "t0": ref_t + np.timedelta64(int(round(T0 * 1e9)), "ns"), "dt": dt, "fs": fs,
            "srt0": srt_ref + S0 / fs, "n_lines": n_lines, "n_cols": n_cols, "swath": swath_plan,
            "burst_line_shift": {f"{k[0]}_b{k[1]}": v for k, v in frac.items()},
            "max_burst_line_shift": float(np.max(np.abs(fr))) if len(fr) else 0.0, "notes": notes}


def plan_geometry(plan, orbit, wavelength, look_side="right", r0=0, c0=0, n_lines=None, n_cols=None):
    """SARGeometry of the merged grid (or of a window [r0, r0+n_lines) x [c0, c0+n_cols) of it)."""
    from polsartools.geocoding.body import EARTH
    from polsartools.geocoding.geometry import SARGeometry
    t_first = _sec(plan["t0"], orbit.ref_time) + r0 * plan["dt"]
    near = 0.5 * C * (plan["srt0"] + c0 / plan["fs"])
    return SARGeometry(orbit, t_first, plan["dt"], near, 0.5 * C / plan["fs"],
                       int(n_lines or plan["n_lines"]), int(n_cols or plan["n_cols"]), wavelength, look_side,
                       True, body=EARTH)


def look_side_from_orbit(orbit, t, lat, lon):
    from polsartools.geocoding.body import EARTH
    S, V, _ = orbit.interpolate(np.array([t]))
    P = np.array(EARTH.llh_to_xyz(np.array([lat]), np.array([lon]), np.array([0.0]))).reshape(3)
    return "right" if np.dot(np.cross(V[0], P - S[0]), S[0]) < 0 else "left"


def tie_points(anns, plan, orbit, r0=0, c0=0):
    """Annotation geolocation grids of all used swaths on the (window of the) merged grid:
    columns line, pixel, lat, lon, height, slant_range, incidence."""
    rows = []
    for s in plan["swaths"]:
        for (ta, srt, _l, _p, lat, lon, h, inc) in anns[s]["geogrid"]:
            line = _sec(ta, plan["t0"]) / plan["dt"] - r0
            pix = (srt - plan["srt0"]) * plan["fs"] - c0
            rows.append((line, pix, lat, lon, h, 0.5 * C * srt, inc))
    return np.array(rows, float)


# ----------------------------------------------------------------------------- clip
def clip_to_lonlat_polygon(clip, clip_crs=None):
    """clip: (xmin, ymin, xmax, ymax) in clip_crs (default EPSG:4326) or a vector file.
    -> list of (lon, lat) rings (exterior rings of all features), densified."""
    from osgeo import ogr, osr
    tgt = osr.SpatialReference()
    tgt.ImportFromEPSG(4326)
    tgt.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    rings = []
    if isinstance(clip, (list, tuple, np.ndarray)) and len(clip) == 4 and np.isscalar(clip[0]):
        x0, y0, x1, y1 = map(float, clip)
        if x1 <= x0 or y1 <= y0:
            raise ValueError("clip bbox must be (xmin, ymin, xmax, ymax)")
        ring = ogr.Geometry(ogr.wkbLinearRing)
        for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)):
            ring.AddPoint_2D(x, y)
        geom = ogr.Geometry(ogr.wkbPolygon)
        geom.AddGeometry(ring)
        src = osr.SpatialReference()
        src.ImportFromEPSG(int(clip_crs or 4326))
        src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        geom.Segmentize(max(x1 - x0, y1 - y0) / 50)
        geom.Transform(osr.CoordinateTransformation(src, tgt))
        geoms = [geom]
    else:
        ds = ogr.Open(os.fspath(clip))
        if ds is None:
            raise FileNotFoundError(f"cannot open clip vector {clip}")
        geoms = []
        for li in range(ds.GetLayerCount()):
            lyr = ds.GetLayer(li)
            srs = lyr.GetSpatialRef()
            if srs is None and clip_crs:
                srs = osr.SpatialReference()
                srs.ImportFromEPSG(int(clip_crs))
            if srs is None:
                raise ValueError(f"{clip}: no CRS (give clip_crs)")
            srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
            ct = osr.CoordinateTransformation(srs, tgt)
            for f in lyr:
                g = f.GetGeometryRef()
                if g is None:
                    continue
                g = g.Clone()
                env = g.GetEnvelope()
                g.Segmentize(max(env[1] - env[0], env[3] - env[2]) / 50 or 1.0)
                g.Transform(ct)
                geoms.append(g)
    for g in geoms:
        gt = ogr.GT_Flatten(g.GetGeometryType())
        parts = [g] if gt == ogr.wkbPolygon else [g.GetGeometryRef(i) for i in range(g.GetGeometryCount())]
        for p in parts:
            if ogr.GT_Flatten(p.GetGeometryType()) != ogr.wkbPolygon:
                continue
            r = p.GetGeometryRef(0)
            rings.append(np.array([(r.GetX(i), r.GetY(i)) for i in range(r.GetPointCount())]))
    if not rings:
        raise ValueError("clip: no polygon found")
    return rings


def points_in_rings(lon, lat, rings):
    """Even-odd point-in-polygon for (lon, lat) arrays against a list of rings."""
    inside = np.zeros(np.shape(lon), bool)
    for ring in rings:
        x, y = ring[:, 0], ring[:, 1]
        ins = np.zeros(np.shape(lon), bool)
        j = len(x) - 1
        for i in range(len(x)):
            c = ((y[i] > lat) != (y[j] > lat)) & \
                (lon < (x[j] - x[i]) * (lat - y[i]) / np.where(y[j] != y[i], y[j] - y[i], 1e-300) + x[i])
            ins ^= c
            j = i
        inside |= ins
    return inside


def clip_window(geom, rings, heights=(0.0,), margin=16):
    """Merged-grid window (r0, r1, c0, c1) covering the clip polygons (all heights), or None if outside."""
    from polsartools.geocoding.rangedoppler import geo2rdr
    pts = np.concatenate(rings)
    L, P = [], []
    for h in heights:
        o = geo2rdr(geom, pts[None, :, 1], pts[None, :, 0], np.full((1, len(pts)), float(h)))
        L.append(np.ravel(o["line"]))
        P.append(np.ravel(o["pixel"]))
    L, P = np.concatenate(L), np.concatenate(P)
    ok = np.isfinite(L) & np.isfinite(P)
    if not ok.any():
        return None
    r0 = int(np.floor(L[ok].min())) - margin
    r1 = int(np.ceil(L[ok].max())) + margin + 1
    c0 = int(np.floor(P[ok].min())) - margin
    c1 = int(np.ceil(P[ok].max())) + margin + 1
    r0, c0 = max(r0, 0), max(c0, 0)
    r1, c1 = min(r1, geom.n_lines), min(c1, geom.n_pixels)
    if r1 <= r0 or c1 <= c0:
        return None
    return r0, r1, c0, c1


# ----------------------------------------------------------------------------- metadata
def build_s1_meta(files, anns, plan, orbit, orbit_info, win, azlks=1, rglks=1, extra_notes=()):
    """(meta, aux) for polsartools.json of the merged (and clipped) full-resolution grid."""
    from polsartools.meta.sidecar import new_meta
    r0, r1, c0, c1 = win
    a0 = anns[plan["swaths"][0]]
    sw0 = plan["swaths"][len(plan["swaths"]) // 2]
    gg = anns[sw0]["geogrid"]
    mid = gg[len(gg) // 2]
    side = look_side_from_orbit(orbit, _sec(mid[0], orbit.ref_time), mid[4], mid[5])
    geom = plan_geometry(plan, orbit, a0["wavelength"], side, r0, c0, r1 - r0, c1 - c0)
    man = read_manifest(files["safe"])
    tp = tie_points(anns, plan, orbit, r0, c0)
    notes = list(plan["notes"]) + list(extra_notes)
    if side != "right":
        notes.append("CHECK: left-looking geometry from the orbit (Sentinel-1 is right-looking)")
    meta = new_meta(r1 - r0, c1 - c0, sensor=f"{a0['mission']} IW SLC (deburst, swaths merged)",
                    geometry_status="full")
    meta.update(geom.to_meta())
    meta["radar_grid"].update({
        "timing_source": "annotation zero-Doppler burst times on one merged line raster",
        "line_time_ordering": "Increasing", "range_sampling_rate": plan["fs"],
        "max_burst_line_shift": plan["max_burst_line_shift"],
        "geometry_note": ("zero-Doppler slant range; bursts placed at the nearest line of the merged "
                          f"raster (<= {plan['max_burst_line_shift']:.2f} line), swaths at whole samples"),
        "merged_window": {"row0": int(r0), "col0": int(c0), "rows": int(r1 - r0), "cols": int(c1 - c0),
                          "full_rows": int(plan["n_lines"]), "full_cols": int(plan["n_cols"])},
    })
    meta["source"] = {
        "sensor": a0["mission"], "mode": "IW", "product_type": "SLC", "safe": os.path.basename(files["safe"]),
        "product_dir": files["safe"], "pass_direction": a0["pass"], "look_side": side,
        "polarizations": files["pols"], "swaths": plan["swaths"],
        "bursts": {s: plan["swath"][s]["bursts"] for s in plan["swaths"]},
        "burst_ids": {s: plan["swath"][s]["burst_ids"] for s in plan["swaths"]},
        "swath_columns": {s: plan["swath"][s]["cols"] for s in plan["swaths"]},
        "absolute_orbit": a0["abs_orbit"], "relative_orbit": man.get("relative_orbit"),
        "ipf_version": man.get("ipf_version"), "timeliness": man.get("timeliness"),
        "start": str(a0["start"]) + "Z", "stop": str(a0["stop"]) + "Z",
        "orbit": {k: v for k, v in orbit_info.items() if k != "errors"},
        "processing": a0.get("processing"), "notes": notes,
    }
    meta["geolocation"] = {"tie_points": "aux:tie_points",
                           "tie_point_columns": ["line", "pixel", "lat", "lon", "height", "slant_range", "incidence"],
                           "tie_point_note": "ESA geolocation grids of all used swaths (azimuth / slant-range time "
                                             "mapped onto the merged grid; heights given)",
                           "footprint": man.get("footprint")}
    return meta, {"tie_points": tp}


# ----------------------------------------------------------------------------- check
def _stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    return {"min": float(x.min()), "median": float(np.median(x)), "max": float(x.max()),
            "rms": float(np.sqrt(np.mean(x ** 2))), "n": int(len(x))}


def check_s1_geolocation(in_dir, orbit="auto", orbit_dir=None, pol=None, out_json=None, verbose=True,
                         compare_annotation=True):
    """Geometry check: ESA's geolocation grids (lat, lon, height -> azimuth time, slant-range time)
    against our merged geometry (geo2rdr), with the chosen orbit and with the annotation orbit.
    Also reports the merge plan (swath offsets, burst shifts) and the orbit download.
    """
    import json
    from polsartools.geocoding.rangedoppler import geo2rdr
    files = find_s1_files(in_dir)
    pol = (pol or files["pols"][0]).upper()
    anns = {s: read_annotation(v[pol]["ann"]) for s, v in files["swaths"].items() if pol in v}
    plan = merge_plan(anns)
    a0 = anns[plan["swaths"][0]]
    rep = {"safe": files["safe"], "pol": pol, "swaths": plan["swaths"],
           "merged_grid": {"lines": plan["n_lines"], "cols": plan["n_cols"], "dt": plan["dt"],
                           "range_spacing": 0.5 * C / plan["fs"], "near_range": 0.5 * C * plan["srt0"]},
           "swath_columns": {s: plan["swath"][s]["cols"] for s in plan["swaths"]},
           "swath_offsets": {s: plan["swath"][s]["col_offset"] for s in plan["swaths"]},
           "max_burst_line_shift": plan["max_burst_line_shift"], "notes": plan["notes"],
           "measurement": {s: bool(files["swaths"][s][pol]["tiff"]) for s in plan["swaths"]}}
    verdict = []

    def flag(ok, text):
        verdict.append(("[OK]   " if ok else "[CHECK] ") + text)

    runs = [("orbit", orbit)]
    if compare_annotation and not (isinstance(orbit, str) and orbit.lower() == "annotation"):
        runs.append(("annotation", "annotation"))
    for tag, orb in runs:
        o, info = make_orbit(a0, orb, orbit_dir, verbose=verbose)
        rep[f"{tag}_info"] = {k: v for k, v in info.items()}
        geom = plan_geometry(plan, o, a0["wavelength"])
        tp = tie_points(anns, plan, o)
        out = geo2rdr(geom, tp[None, :, 2], tp[None, :, 3], tp[None, :, 4])
        dl = np.ravel(out["line"]) - tp[:, 0]
        dp = np.ravel(out["pixel"]) - tp[:, 1]
        az_m = dl * a0["azimuth_spacing"]
        rg_m = dp * 0.5 * C / plan["fs"]
        rep[f"{tag}_grid_residual"] = {"line": _stats(dl), "pixel": _stats(dp), "azimuth_m": _stats(az_m),
                                       "slant_range_m": _stats(rg_m)}
        per = {}
        k0 = 0
        for s in plan["swaths"]:
            n = len(anns[s]["geogrid"])
            per[s] = {"azimuth_m_median": float(np.median(az_m[k0:k0 + n])),
                      "slant_range_m_median": float(np.median(rg_m[k0:k0 + n]))}
            k0 += n
        rep[f"{tag}_grid_residual_per_swath"] = per
        flag(np.nanmax(np.abs(az_m)) < 5 and np.nanmax(np.abs(rg_m)) < 3,
             f"{tag} ({info.get('kind')}): ESA geolocation grid vs our geometry: azimuth median "
             f"{np.nanmedian(az_m):+.2f} m (max |{np.nanmax(np.abs(az_m)):.2f}|), slant range median "
             f"{np.nanmedian(rg_m):+.2f} m (max |{np.nanmax(np.abs(rg_m)):.2f}|)")
        if "eof_minus_annotation_m" in info:
            rep["eof_minus_annotation_m"] = info["eof_minus_annotation_m"]
            flag(info["eof_minus_annotation_m"]["max"] < 20,
                 f"{info.get('kind')} vs annotation orbit: max {info['eof_minus_annotation_m']['max']:.2f} m")
    flag(plan["max_burst_line_shift"] <= 0.5 + 1e-6,
         f"bursts on the merged line raster: max shift {plan['max_burst_line_shift']:.3f} line "
         f"({plan['max_burst_line_shift'] * a0['azimuth_spacing']:.1f} m)")
    for s in plan["swaths"]:
        if files["swaths"][s][pol]["cal"] is None or files["swaths"][s][pol]["noise"] is None:
            flag(False, f"{s} {pol}: calibration / noise XML missing")
    rep["verdict"] = verdict
    if verbose:
        print("\n".join(verdict))
    if out_json:
        with open(out_json, "w") as f:
            json.dump(rep, f, indent=2, default=str)
    return rep
