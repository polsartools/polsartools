"""EOS-04 ScanSAR L1 (product.xml + BAND_META.txt) -> polsartools geometry metadata.

The EOS-04 reader (``eos04.import_eos04_l1``) debursts every beam and mosaics all
beams onto ONE common grid:

    row = (t - t_ref) * prf          col = (R - r_ref) / range_spacing

so the whole mosaic is a single zero-Doppler slant-range grid. This module
describes exactly that grid for the geocoding core (``SARGeometry``): orbit state
vectors, t_ref, 1/prf, r_ref, range spacing, wavelength, look side. Per-burst and
per-beam timing is already resolved by the reader (each burst is placed from its
own ``firstValidLineTime`` / ``firstSampleRange``); the burst placement table is
kept in the aux file for diagnostics.

Three public helpers, used in this order when bringing up a new product:

    eos04_field_map(in_dir)                     # 1. where each needed field lives
    read_eos04_meta(in_dir)                     #    -> (meta, aux), used by the reader
    check_eos04_geolocation(in_dir, mosaic_dir) # 2. reader output sanity, 3. geolocation

Assumptions that real data must confirm (all are checked by
``check_eos04_geolocation`` and reported):
* bursts are focused to zero-Doppler (no Doppler term applied),
* state vectors are Earth-fixed (WGS84 ECEF), not inertial,
* numeric times (firstValidLineTime, azimuthTime) share one epoch; it is detected
  by matching them against the state-vector times.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import xml.etree.ElementTree as ET

import numpy as np

C = 299792458.0
DEFAULT_WAVELENGTH = 0.05607          # EOS-04 C-band (data format document, CEOS summary)
EOS04_ALTITUDE_RANGE = (450e3, 650e3)  # nominal ~529 km sun-synchronous

# candidate tag names (namespace and case ignored); the first one found wins
TAGS = {
    # EOS-04 product.xml carries BOTH <StateVector> (inertial, with <siderealangle>) and
    # <StateVectorECEF> (Earth-fixed). The Earth-fixed set must win (see read_state_vectors).
    "state_vector_ecef": ("stateVectorECEF", "stateVectorEcef", "orbitStateVectorECEF",
                          "ecefStateVector", "stateVectorEarthFixed"),
    "state_vector": ("stateVector", "orbitStateVector"),
    "sidereal": ("siderealangle", "siderealAngle", "gmst", "greenwichSiderealAngle"),
    "sv_time": ("timeStamp", "time", "utcTime", "UTC"),
    "frequency": ("radarCenterFrequency", "radarFrequency", "centerFrequency", "carrierFrequency"),
    "look_side": ("antennaPointing", "lookDirection", "lookSide", "antennaLookDirection"),
    "pass_direction": ("passDirection", "pass", "orbitDirection"),
    "orbit_source": ("orbitDataSource", "orbitSource", "orbitType"),
    "doppler": ("dopplerCentroidCoefficients", "dopplerCentroid", "dopplerCentroidValues",
                "dopplerCentroidPolynomial"),
    "zero_doppler": ("zeroDopplerTimeFirstLine", "zeroDopplerTime", "zeroDopplerAzimuthTime"),
    "tie_grid": ("GeolocationGrid", "geolocationGrid"),
    "tie_point": ("imageTiePoint",),
}
BAND_META_KEYS = {
    "date": ("DateOfPass", "SceneStartTime", "ImagingStartTime"),
    "look_side": ("SensorOrientation", "LookDirection", "AntennaPointing"),
    "pass_direction": ("Node", "PassDirection"),
    "scene_center": ("SceneCenterLat", "SceneCenterLon"),
    "scene_center_time": ("SceneCenterTime",),
    "corners": ("ProdULLat", "ProdULLon", "ProdURLat", "ProdURLon",
                "ProdLRLat", "ProdLRLon", "ProdLLLat", "ProdLLLon"),
    "image_corners": ("ImageULLat", "ImageULLon", "ImageURLat", "ImageURLon",
                      "ImageLRLat", "ImageLRLon", "ImageLLLat", "ImageLLLon"),
    "incidence": ("IncidenceAngle",),
    "altitude": ("SatelliteAltitude",),
}

_EPOCHS = {  # candidate epochs for numeric times (unix seconds of the epoch)
    "unix (1970-01-01 UTC)": 0.0,
    "GPS (1980-01-06)": 315964800.0,
    "2000-01-01 00:00": 946684800.0,
    "J2000 (2000-01-01 12:00)": 946728000.0,
}


# ----------------------------------------------------------------------------- xml helpers
def _local(tag):
    return tag.rsplit("}", 1)[-1]


def _paths(root):
    """{element: 'a/b/c'} for the whole tree (namespace prefixes removed)."""
    out = {root: _local(root.tag)}
    stack = [root]
    while stack:
        el = stack.pop()
        for ch in el:
            out[ch] = out[el] + "/" + _local(ch.tag)
            stack.append(ch)
    return out


def _find_all(node, names):
    names = {n.lower() for n in names}
    return [el for el in node.iter() if _local(el.tag).lower() in names]


def _child(node, names):
    names = {n.lower() for n in names}
    for ch in node:
        if _local(ch.tag).lower() in names:
            return ch
    return None


def _child_text(node, names):
    ch = _child(node, names)
    return None if ch is None or ch.text is None else ch.text.strip()


def _first_text(root, names):
    els = _find_all(root, names)
    for el in els:
        if el.text and el.text.strip():
            return el.text.strip(), el
    return None, None


# ----------------------------------------------------------------------------- band meta / times
def read_band_meta(in_dir):
    path = os.path.join(in_dir, "BAND_META.txt")
    meta = {}
    if not os.path.isfile(path):
        return meta
    with open(path, encoding="latin-1") as f:
        for line in f:
            if "=" in line:
                k, v = line.split("=", 1)
                meta[k.strip()] = v.strip()
    return meta


_MONTHS = {m: i + 1 for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])}


def parse_datetime(s):
    """Date/time string -> unix seconds (float). Accepts ISO 8601, 'DD-MON-YYYY[ hh:mm:ss.f]',
    'YYYY-MM-DD hh:mm:ss', 'DD/MM/YYYY', with or without a trailing Z."""
    s = s.strip().rstrip("Z").strip()
    m = re.match(r"^(\d{1,2})[-/ ]([A-Za-z]{3})[-/ ](\d{4})(?:[ T]+(\d{1,2}):(\d{2}):(\d{2}(?:\.\d*)?))?$", s)
    if m:
        d, mon, y = int(m.group(1)), _MONTHS[m.group(2).upper()], int(m.group(3))
        hh, mm, ss = (int(m.group(4) or 0), int(m.group(5) or 0), float(m.group(6) or 0))
        base = _dt.datetime(y, mon, d, tzinfo=_dt.timezone.utc).timestamp()
        return base + hh * 3600 + mm * 60 + ss
    m = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{4})$", s)
    if m:
        return _dt.datetime(int(m.group(3)), int(m.group(2)), int(m.group(1)),
                            tzinfo=_dt.timezone.utc).timestamp()
    s = s.replace(" ", "T", 1) if re.match(r"^\d{4}-\d{2}-\d{2} ", s) else s
    t = np.datetime64(s, "ns")
    return float((t - np.datetime64("1970-01-01T00:00:00", "ns")) / np.timedelta64(1, "ns")) * 1e-9


def _is_number(s):
    try:
        float(s)
        return True
    except (TypeError, ValueError):
        return False


def _day_start(band_meta):
    for k in BAND_META_KEYS["date"]:
        if band_meta.get(k):
            try:
                t = parse_datetime(band_meta[k])
                return float(np.floor(t / 86400.0) * 86400.0)
            except Exception:
                pass
    return None


def unix_to_datetime64(t):
    return np.datetime64(int(round(t * 1e9)), "ns")


# ----------------------------------------------------------------------------- orbit
OMEGA_EARTH = 7.2921158553e-5   # rad/s


def _inertial_to_ecef(pos, vel, theta_deg):
    """Rotate inertial (true-of-date) state vectors to Earth-fixed with the Greenwich
    sidereal angle given per vector: r_ecef = Rz(theta) r_eci,
    v_ecef = Rz(theta) (v_eci - omega x r_eci). Polar motion is ignored (< 15 m)."""
    th = np.radians(np.asarray(theta_deg, float))
    c, s = np.cos(th), np.sin(th)
    w = np.array([0.0, 0.0, OMEGA_EARTH])
    v_rel = vel - np.cross(w, pos)
    out_p, out_v = np.empty_like(pos), np.empty_like(vel)
    out_p[:, 0] = c * pos[:, 0] + s * pos[:, 1]
    out_p[:, 1] = -s * pos[:, 0] + c * pos[:, 1]
    out_p[:, 2] = pos[:, 2]
    out_v[:, 0] = c * v_rel[:, 0] + s * v_rel[:, 1]
    out_v[:, 1] = -s * v_rel[:, 0] + c * v_rel[:, 1]
    out_v[:, 2] = v_rel[:, 2]
    return out_p, out_v


def read_state_vectors(root, band_meta=None):
    """Earth-fixed state vectors -> (times, pos (N,3), vel (N,3), info).

    Times are unix seconds when the timestamps are absolute strings, else the raw
    numbers (epoch resolved later). Order of preference:
      1. <StateVectorECEF> (EOS-04 writes these next to the inertial ones),
      2. <StateVector> with a sidereal angle -> treated as inertial and rotated to ECEF,
      3. <StateVector> without one -> assumed Earth-fixed (checked later against the
         scene centre).
    """
    svs = [sv for sv in _find_all(root, TAGS["state_vector_ecef"]) if _child(sv, ("xPosition",)) is not None]
    frame = "ECEF (WGS84) [StateVectorECEF]"
    if not svs:
        svs = [sv for sv in _find_all(root, TAGS["state_vector"]) if _child(sv, ("xPosition",)) is not None]
        frame = None
    if not svs:
        raise KeyError("no <StateVectorECEF>/<StateVector> with <xPosition> found in product.xml")
    raw_t, pos, vel, sid = [], [], [], []
    for sv in svs:
        ts = _child_text(sv, TAGS["sv_time"])
        if ts is None:
            raise KeyError("<stateVector> without <timeStamp>")
        raw_t.append(ts)
        pos.append([float(_child_text(sv, (f"{c}Position",))) for c in "xyz"])
        vel.append([float(_child_text(sv, (f"{c}Velocity",))) for c in "xyz"])
        st = _child_text(sv, TAGS["sidereal"])
        sid.append(float(st) if _is_number(st) else np.nan)
    pos, vel, sid = np.asarray(pos, float), np.asarray(vel, float), np.asarray(sid, float)
    if frame is None:
        if np.isfinite(sid).all():
            pos, vel = _inertial_to_ecef(pos, vel, sid)
            frame = "ECEF (WGS84) [inertial StateVector rotated with siderealangle]"
        else:
            frame = "ECEF (WGS84) [assumed: StateVector without frame tag]"
    numeric = all(_is_number(t) for t in raw_t)
    t = np.array([float(x) for x in raw_t]) if numeric else np.array([parse_datetime(x) for x in raw_t])
    t, idx = np.unique(t, return_index=True)          # drop duplicated vectors
    pos, vel = pos[idx], vel[idx]
    paths = _paths(root)
    info = {"n": int(len(t)), "path": paths.get(svs[0], "stateVector"), "frame": frame,
            "time_format": "numeric" if numeric else "string", "example_time": raw_t[0],
            "spacing_s": float(np.median(np.diff(t))) if len(t) > 1 else None}
    return t, pos, vel, info


def resolve_epoch(numeric_times, sv_unix=None, day0=None):
    """Find the epoch of numeric times (burst / tie-point times).

    Returns (offset_seconds, label): unix = value + offset. With absolute state-vector
    times the epoch whose result falls inside the orbit span (+-60 s) wins. Without them,
    values > 1e8 are unix seconds and smaller values seconds of the day of pass.
    """
    v = np.asarray(numeric_times, float)
    cands = dict(_EPOCHS)
    if day0 is not None:
        cands["seconds of day (DateOfPass)"] = day0
    if sv_unix is not None:
        lo, hi = float(np.min(sv_unix)) - 60.0, float(np.max(sv_unix)) + 60.0
        for label, off in cands.items():
            if lo <= v.min() + off and v.max() + off <= hi:
                return off, label
        raise ValueError(
            "burst/tie-point times do not fall inside the state-vector time span for any known "
            f"epoch (times {v.min():.3f}..{v.max():.3f}, orbit {lo + 60:.3f}..{hi - 60:.3f} unix s). "
            "Check the time reference of firstValidLineTime in the format document.")
    if v.min() > 1e8:
        return 0.0, "unix (1970-01-01 UTC) [assumed]"
    if day0 is not None and v.max() < 2 * 86400:
        return day0, "seconds of day (DateOfPass) [assumed]"
    raise ValueError("cannot decide the epoch of the numeric times")


# ----------------------------------------------------------------------------- tie points
def read_tie_points_full(root):
    """GeolocationGrid tie points -> (array (n, 6), numeric_times). Columns: swath,
    azimuth time (raw number, or unix seconds when given as a date string), slant range,
    lat, lon, height (NaN when absent)."""
    rows, numeric = [], True
    for grid in _find_all(root, TAGS["tie_grid"]):
        for sw in grid:
            sid = sw.get("swathId", sw.get("swath", "-1"))
            for tp in _find_all(sw, TAGS["tie_point"]):
                ic = _child(tp, ("imageCoordinate",))
                gc = _child(tp, ("geodeticCoordinate",))
                if ic is None or gc is None:
                    continue
                at = _child_text(ic, ("azimuthTime",))
                sr = _child_text(ic, ("slantRange",))
                if at is None or sr is None:
                    continue
                h = _child_text(gc, ("height",))
                numeric &= _is_number(at)
                rows.append([float(sid), float(at) if _is_number(at) else parse_datetime(at), float(sr),
                             float(_child_text(gc, ("latitude",))), float(_child_text(gc, ("longitude",))),
                             float(h) if h is not None else np.nan])
        break
    return np.asarray(rows, float).reshape(-1, 6), numeric


def read_slant_range_grid(in_dir, pol=None):
    """``<id>_<pol>_L1_SlantRange_grid.txt`` (product folder, or scene_<pol>/) -> dict.

    Header: number of records (rows) and samples (columns), grid interval in scan
    (lines) and pixel direction; then Latitude Longitude Slant_Range Incidence_Angle
    per point, row by row. Rows are on the product's own L1 grid that starts at
    BAND_META SceneStartTime; heights are terrain (DEMSource_Grid), not 0.
    Returns None when no such file exists.
    """
    import glob
    cands = sorted(glob.glob(os.path.join(in_dir, "*SlantRange_grid*.txt"))
                   + glob.glob(os.path.join(in_dir, "scene_*", "*SlantRange_grid*.txt")))
    if pol:
        cands = [c for c in cands if f"_{pol.upper()}_" in os.path.basename(c).upper()] or cands
    if not cands:
        return None
    path = cands[0]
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
            if key in k and _is_number(v):
                return int(float(v))
        return default

    nr, ns = num("records", None), num("samples", None)
    if nr is None or ns is None or nr * ns != len(d):
        raise ValueError(f"{os.path.basename(path)}: header says {nr} x {ns}, file has {len(d)} points")
    d = d.reshape(nr, ns, 4)
    return {"file": os.path.basename(path), "lat": d[..., 0], "lon": d[..., 1], "slant_range": d[..., 2],
            "incidence": d[..., 3], "line_step": num("scan direction", 32), "pixel_step": num("pix direction", 32)}


# ----------------------------------------------------------------------------- field map
def eos04_field_map(in_dir, verbose=True):
    """Check 1: where every field the geocoder needs lives in this EOS-04 product.

    Returns a list of dicts {need, field, where, value, status} and prints a table.
    status: 'found' | 'fallback' | 'MISSING'.
    """
    from polsartools.sensors.eos04 import read_swaths

    root = ET.parse(os.path.join(in_dir, "product.xml")).getroot()
    paths = _paths(root)
    bm = read_band_meta(in_dir)
    rows = []

    def add(need, field, where, value, status="found"):
        rows.append({"need": need, "field": field, "where": where, "value": value, "status": status})

    def xml(need, key, required=True, fallback=None):
        txt, el = _first_text(root, TAGS[key])
        if el is not None:
            add(need, _local(el.tag), "product.xml:" + paths[el], txt[:60])
        elif fallback is not None:
            add(need, "/".join(TAGS[key][:2]), "product.xml (not found)", fallback, "fallback")
        else:
            add(need, "/".join(TAGS[key][:2]), "product.xml (not found)", None,
                "MISSING" if required else "absent (optional)")

    def band(need, keys, required=False):
        hit = [k for k in keys if k in bm]
        if hit:
            add(need, ",".join(hit), "BAND_META.txt", ", ".join(bm[k] for k in hit)[:60])
        else:
            add(need, ",".join(keys[:2]), "BAND_META.txt (not found)", None,
                "MISSING" if required else "absent (optional)")

    # orbit
    try:
        t, pos, vel, info = read_state_vectors(root, bm)
        add("orbit state vectors", info["path"].rsplit("/", 1)[-1] + "/timeStamp,x|y|zPosition,x|y|zVelocity",
            "product.xml:" + info["path"], f"{info['n']} vectors every {info['spacing_s']} s, "
                                           f"time e.g. {info['example_time']}, frame {info['frame']}")
    except KeyError as e:
        add("orbit state vectors", "stateVector", "product.xml", str(e), "MISSING")
    xml("orbit source", "orbit_source", required=False)
    xml("pass direction", "pass_direction", required=False)
    band("pass direction", BAND_META_KEYS["pass_direction"])
    # radar
    xml("wavelength", "frequency", fallback=f"{DEFAULT_WAVELENGTH} m (format doc)")
    xml("look side", "look_side", required=False)
    band("look side", BAND_META_KEYS["look_side"])
    # timing
    try:
        beams = read_swaths(in_dir)
        b0 = next(iter(beams.values()))[0]
        add("azimuth time per burst", "swathTiming/burstList/burst/firstValidLineTime",
            "product.xml", f"{b0.bursts[0].first_line_time} (beam {b0.index}, burst 0)")
        add("line interval", "swathTiming/swathPRF", "product.xml", f"{b0.prf} Hz -> {1 / b0.prf:.6e} s")
        add("near range per burst", "swathTiming/burstList/burst/firstSampleRange", "product.xml",
            f"{b0.bursts[0].first_sample_range} m")
        add("range pixel spacing", "swathTiming/swathRangeSampling", "product.xml", f"{b0.range_spacing} m")
        add("valid burst window", "firstValidLine,numValidLines,firstValidSample,numvalidSamples",
            "product.xml", f"{len(beams)} pol(s) x {len(next(iter(beams.values())))} beams")
    except Exception as e:
        add("burst timing", "swathTiming", "product.xml", str(e), "MISSING")
    xml("Doppler centroid (not applied)", "doppler", required=False)
    xml("zero-Doppler time tags", "zero_doppler", required=False)
    # geolocation references
    tp, _ = read_tie_points_full(root)
    if len(tp):
        hnote = "with height" if np.isfinite(tp[:, 5]).all() else "NO height (0 assumed)"
        add("tie points (check 3)", "GeolocationGrid/swath/imageTiePoint", "product.xml",
            f"{len(tp)} points, {len(np.unique(tp[:, 0]))} swaths, {hnote}")
    else:
        add("tie points (check 3)", "GeolocationGrid/imageTiePoint", "product.xml", None, "MISSING")
    band("date of pass", BAND_META_KEYS["date"])
    band("product corners (check 3)", BAND_META_KEYS["corners"])
    band("scene centre (check 3)", BAND_META_KEYS["scene_center"])
    band("scene centre time", BAND_META_KEYS["scene_center_time"])
    band("incidence (info)", BAND_META_KEYS["incidence"])
    band("satellite altitude (info)", BAND_META_KEYS["altitude"])
    band("calibration", tuple(k for k in bm if k.startswith("Calibration_Constant")) or ("Calibration_Constant_HH",))

    if verbose:
        print("Check 1 - EOS-04 metadata field map")
        w = max(len(r["need"]) for r in rows)
        for r in rows:
            print(f"  [{r['status']:>8}] {r['need']:<{w}}  {r['field']}  @ {r['where']}"
                  + (f"  = {r['value']}" if r["value"] is not None else ""))
    return rows


# ----------------------------------------------------------------------------- main reader
def _check_earth_fixed(orbit, band_meta, max_km=1500.0):
    """Stop early if the orbit is not Earth-fixed: an inertial orbit puts the scene
    ~100+ degrees of longitude away (wrong UTM zone, wrong geocode)."""
    try:
        lat_c, lon_c = float(band_meta["SceneCenterLat"]), float(band_meta["SceneCenterLon"])
    except (KeyError, TypeError, ValueError):
        return
    from polsartools.geocoding.body import EARTH
    S, _, _ = orbit.interpolate(np.array([0.5 * (orbit.t[0] + orbit.t[-1])]))
    la, lo, _ = EARTH.xyz_to_llh(S[:, 0], S[:, 1], S[:, 2])
    d = float(_haversine_m(lat_c, lon_c, la[0], lo[0])) / 1e3
    if d > max_km:
        raise ValueError(
            f"orbit is not Earth-fixed: sub-satellite point ({la[0]:.2f}, {lo[0]:.2f}) is {d:.0f} km from "
            f"the scene centre ({lat_c:.2f}, {lon_c:.2f}). Orbit frame used: {orbit.frame}. "
            "product.xml should contain <StateVectorECEF>.")


def _implied_heights(geom, lat, lon, R, h0=None, n_iter=4):
    """Ellipsoidal height at which (lat, lon) has slant range R (zero-Doppler).

    EOS-04 tie points and the SlantRange grid say height 0 but were computed on the
    terrain (BAND_META DEMSource_Grid, e.g. COPERNICUS30 + geoid). This recovers that
    height: if it looks like terrain + geoid, range geometry is right."""
    from polsartools.geocoding.rangedoppler import geo2rdr
    lat, lon, R = (np.asarray(x, float).ravel() for x in (lat, lon, R))
    h = np.zeros_like(lat) if h0 is None else np.asarray(h0, float).ravel().copy()
    for _ in range(n_iter):
        g = geo2rdr(geom, lat, lon, h)
        t = np.ravel(g["t"])
        S, _, _ = geom.orbit.interpolate(t)
        P = np.stack(geom.body.llh_to_xyz(lat, lon, h), -1)
        los = S - P
        los /= np.linalg.norm(los, axis=1, keepdims=True)
        la_, lo_ = np.radians(lat), np.radians(lon)
        n = np.stack([np.cos(la_) * np.cos(lo_), np.cos(la_) * np.sin(lo_), np.sin(la_)], -1)
        cos_inc = np.sum(los * n, 1)
        h = h + (np.ravel(g["R"]) - R) / cos_inc     # dR/dh = -cos(incidence)
    return h


def sample_heights(dem, lat, lon, geoid="auto", work_dir=None):
    """Ellipsoidal heights at points from a DEM (anything ``pst.geocode`` accepts).

    geoid "auto" follows the DEM source (COP30 -> egm2008, files -> egm96); a raster path
    or a number in metres are accepted too. Returns (h_ellipsoid, H_dem, N_geoid, geoid_used).
    """
    import tempfile
    from osgeo import gdal
    from polsartools.geocoding.body import EARTH
    from polsartools.geocoding.dem import geoid_on_grid, resolve_dem
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    m = 0.02
    bbox = (float(lon.min()) - m, float(lat.min()) - m, float(lon.max()) + m, float(lat.max()) + m)
    work_dir = work_dir or tempfile.mkdtemp(prefix="eos04_dem_")
    src = resolve_dem(dem, bbox, work_dir, EARTH)

    def _bilinear(gsrc, la, lo):
        ds = gdal.Warp("", gsrc, format="MEM", outputBounds=bbox, dstSRS="EPSG:4326",
                       outputType=gdal.GDT_Float32, dstNodata=np.nan, resampleAlg="bilinear")
        a = ds.GetRasterBand(1).ReadAsArray().astype(float)
        gt = ds.GetGeoTransform()
        ds = None
        a[a < -1e4] = np.nan
        x = (lo - gt[0]) / gt[1] - 0.5
        y = (la - gt[3]) / gt[5] - 0.5
        x0 = np.clip(np.floor(x).astype(int), 0, a.shape[1] - 2)
        y0 = np.clip(np.floor(y).astype(int), 0, a.shape[0] - 2)
        fx, fy = x - x0, y - y0
        return (a[y0, x0] * (1 - fx) * (1 - fy) + a[y0, x0 + 1] * fx * (1 - fy)
                + a[y0 + 1, x0] * (1 - fx) * fy + a[y0 + 1, x0 + 1] * fx * fy)

    H = np.full(lat.shape, src.constant, float) if src.constant is not None else _bilinear(src.gdal_source(), lat, lon)
    if geoid == "auto":
        geoid = src.vertical.split(":", 1)[1] if src.vertical.startswith("geoid") else None
    if geoid is None:
        N = np.zeros_like(H)
    elif isinstance(geoid, (int, float)):
        N = np.full_like(H, float(geoid))
    elif os.path.isfile(str(geoid)):
        N = _bilinear(str(geoid), lat, lon)
    else:
        N = np.asarray(geoid_on_grid(geoid, lat, lon), float)
    return H + N, H, N, geoid


def _look_side_from_text(s):
    if not s:
        return None
    s = s.strip().lower()
    if s.startswith("r"):
        return "right"
    if s.startswith("l"):
        return "left"
    return None


def _ellipsoid_incidence(geom, line, pixel):
    from polsartools.geocoding.rangedoppler import rdr2geo
    lat, lon, h = rdr2geo(geom, line, pixel, 0.0)
    P = np.stack(geom.body.llh_to_xyz(lat, lon, h), -1)
    S, _, _ = geom.orbit.interpolate(geom.line_to_time(line))
    los = S - P
    los /= np.linalg.norm(los, axis=-1, keepdims=True)
    la, lo = np.radians(lat), np.radians(lon)
    n = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    return np.degrees(np.arccos(np.clip(np.sum(los * n, -1), -1, 1)))


def read_eos04_meta(in_dir, grid=None, pols=None, look_side=None):
    """product.xml + BAND_META.txt -> (meta, aux) for the reader's mosaic grid.

    grid       the ``eos04.Grid`` the reader used (recomputed with ``make_grid`` if None)
    pols       polarisations mosaicked (default: all in the product)
    look_side  force 'right' / 'left' (default: product.xml, BAND_META, else from tie points)
    """
    from polsartools.geocoding.body import EARTH
    from polsartools.geocoding.geometry import SARGeometry
    from polsartools.geocoding.orbit import Orbit
    from polsartools.meta.sidecar import new_meta
    from polsartools.sensors.eos04 import burst_table, make_grid, read_swaths

    root = ET.parse(os.path.join(in_dir, "product.xml")).getroot()
    bm = read_band_meta(in_dir)
    beams = read_swaths(in_dir)
    pols = [p.upper() for p in (pols or list(beams))]
    if grid is None:
        grid = make_grid({p: beams[p] for p in pols})
    notes = []

    # --- times: state vectors (absolute) and the epoch of the numeric burst times
    sv_t, pos, vel, sv_info = read_state_vectors(root, bm)
    day0 = _day_start(bm)
    burst_times = np.array([b.first_line_time for p in pols for bmx in beams[p] for b in bmx.bursts])
    if sv_info["time_format"] == "string":
        off, epoch = resolve_epoch(burst_times, sv_t, day0)
        sv_unix = sv_t
    else:  # numeric state vectors: assume the same epoch as the bursts
        off, epoch = resolve_epoch(np.r_[burst_times, sv_t], None, day0)
        sv_unix = sv_t + off
    if not epoch.startswith("unix"):
        notes.append(f"numeric times use epoch: {epoch}")

    ref = unix_to_datetime64(float(sv_unix[0]))
    ref_unix = float(sv_unix[0])
    orbit = Orbit(ref, sv_unix - ref_unix, pos, vel, order=min(8, len(sv_unix) - 1),
                  frame=sv_info["frame"])
    _check_earth_fixed(orbit, bm)

    # --- radar constants
    ftxt, _ = _first_text(root, TAGS["frequency"])
    if ftxt and _is_number(ftxt):
        f0 = float(ftxt)
        f0 = f0 * 1e9 if f0 < 100 else (f0 * 1e6 if f0 < 1e5 else f0)   # GHz / MHz / Hz
        wavelength = C / f0
    else:
        wavelength = DEFAULT_WAVELENGTH
        notes.append(f"radar frequency not found, wavelength {DEFAULT_WAVELENGTH} m assumed")
    ls_src = None
    if look_side is None:
        txt, _ = _first_text(root, TAGS["look_side"])
        look_side = _look_side_from_text(txt)
        ls_src = "product.xml" if look_side else None
        if look_side is None:
            for k in BAND_META_KEYS["look_side"]:
                look_side = _look_side_from_text(bm.get(k))
                if look_side:
                    ls_src = f"BAND_META {k}"
                    break
    else:
        ls_src = "user"

    t_first = grid.t_ref + off - ref_unix
    geom = SARGeometry(orbit, float(t_first), 1.0 / grid.prf, float(grid.r_ref), float(grid.range_spacing),
                       int(grid.rows), int(grid.cols), float(wavelength), look_side or "right", True,
                       body=EARTH)

    # --- tie points on the mosaic grid: line, pixel, lat, lon, height, swath, t_unix, R
    tp, tp_numeric = read_tie_points_full(root)
    tie = np.zeros((0, 8))
    if len(tp):
        # numeric tie-point times share the burst epoch; date strings are unix already
        t_unix = tp[:, 1] + off if tp_numeric else tp[:, 1]
        line = (t_unix - off - grid.t_ref) * grid.prf
        pix = (tp[:, 2] - grid.r_ref) / grid.range_spacing
        h = np.where(np.isfinite(tp[:, 5]), tp[:, 5], 0.0)
        tie = np.c_[line, pix, tp[:, 3], tp[:, 4], h, tp[:, 0], t_unix, tp[:, 2]]
        if not np.isfinite(tp[:, 5]).all():
            notes.append("tie points carry no height: 0 m above the ellipsoid assumed")

    if look_side is None:
        if len(tie):
            from polsartools.geocoding.rangedoppler import rdr2geo
            sel = tie[np.linspace(0, len(tie) - 1, min(len(tie), 50)).astype(int)]
            err = {}
            for side in ("right", "left"):
                geom.look_side = side
                la, lo, _ = rdr2geo(geom, sel[:, 0], sel[:, 1], sel[:, 4])
                err[side] = float(np.median(np.hypot(la - sel[:, 2], (lo - sel[:, 3]) * np.cos(np.radians(la)))))
            look_side = min(err, key=err.get)
            ls_src = "tie points"
            notes.append(f"look side '{look_side}' derived from tie points")
        else:
            look_side = "right"
            ls_src = "assumed"
            notes.append("look side not in metadata, 'right' assumed")
    geom.look_side = look_side

    # --- burst placement (what the reader did with each burst)
    place = []
    for p in pols[:1]:
        for beam in beams[p]:
            for b, row in zip(beam.bursts, burst_table(beam)):
                r_exact = float(grid.row_of(b.first_line_time))
                c_exact = float(grid.col_of(b.first_sample_range))
                place.append([beam.index, b.burst_id, b.first_line_time + off, r_exact, round(r_exact),
                              c_exact, round(c_exact), b.num_valid_lines, row.overlap_next])
    place = np.asarray(place, float).reshape(-1, 9)

    meta = new_meta(grid.rows, grid.cols, sensor="EOS-04", geometry_status="full")
    meta.update(geom.to_meta())
    mid = 0.5 * (grid.rows - 1)
    try:
        inc = _ellipsoid_incidence(geom, np.array([mid, mid]), np.array([0.0, grid.cols - 1.0]))
    except Exception:
        inc = [np.nan, np.nan]
    pass_dir, _ = _first_text(root, TAGS["pass_direction"])
    pass_dir = pass_dir or next((bm[k] for k in BAND_META_KEYS["pass_direction"] if k in bm), None)
    meta["radar_grid"].update({
        "prf": grid.prf, "t_ref_unix": grid.t_ref + off, "t_ref_raw": grid.t_ref, "time_epoch": epoch,
        "azimuth_spacing": None, "range_spacing_nominal": grid.range_spacing,
        "line_time_ordering": "Increasing", "pixel_time_ordering": "Increasing",
        "incidence_near_deg": float(inc[0]), "incidence_far_deg": float(inc[1]),
        "mosaic": "deburst + beam mosaic on one (azimuth time, slant range) grid; bursts placed at "
                  "round((t_burst - t_ref) * prf), round((R_burst - r_ref) / spacing)",
        "burst_rounding_max_lines": float(np.max(np.abs(place[:, 3] - place[:, 4]))) if len(place) else None,
        "doppler_assumption": "zero-Doppler",
    })
    S, V, _ = orbit.interpolate(np.array([geom.line_to_time(mid)]))
    meta["radar_grid"]["azimuth_spacing"] = float(np.linalg.norm(V) * EARTH.a / np.linalg.norm(S) / grid.prf)
    meta["source"] = {
        "sensor": "EOS-04", "product_id": bm.get("ProductID"), "product_type": "ScanSAR L1 SLC mosaic",
        "date_of_pass": bm.get("DateOfPass"), "pass_direction": pass_dir, "look_side": look_side,
        "look_side_source": ls_src, "orbit_source": _first_text(root, TAGS["orbit_source"])[0],
        "polarizations": pols, "beams": len(beams[pols[0]]), "product_dir": os.path.abspath(in_dir),
        "notes": notes,
    }
    meta["geolocation"] = {
        "tie_points": "aux:tie_points" if len(tie) else None,
        "tie_point_columns": ["line", "pixel", "lat", "lon", "height", "swath", "t_unix", "slant_range"],
        "scene_center": ([float(bm["SceneCenterLat"]), float(bm["SceneCenterLon"])]
                         if "SceneCenterLat" in bm and "SceneCenterLon" in bm else
                         ([float(np.mean(tie[:, 2])), float(np.mean(tie[:, 3]))] if len(tie) else None)),
        "burst_placement_columns": ["beam", "burst", "t_unix", "row_exact", "row0", "col_exact", "col0",
                                    "valid_lines", "overlap_next"],
    }
    aux = {"burst_placement": place}
    if len(tie):
        aux["tie_points"] = tie
    return meta, aux


# ----------------------------------------------------------------------------- checks 2 and 3
def _haversine_m(lat1, lon1, lat2, lon2):
    la1, la2 = np.radians(lat1), np.radians(lat2)
    dla, dlo = la2 - la1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dla / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dlo / 2) ** 2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "mean": float(np.mean(x)), "median": float(np.median(x)),
            "max_abs": float(np.max(np.abs(x))), "std": float(np.std(x))}


def check_eos04_geolocation(in_dir, mosaic_dir=None, pols=None, tol_px=1.0, out_json=None, verbose=True,
                            dem=None, geoid="auto"):
    """Checks 2 and 3 for an EOS-04 product (run ``eos04_field_map`` first).

    Check 2 - reader output sanity: orbit (Earth-fixed frame, altitude, span covers the
      scene, velocity vs d(position)/dt), grid vs ``mosaic_info.json``, burst placement
      rounding and overlaps, raster sizes and polsartools.json in ``mosaic_dir``.
    Check 3 - geolocation against the product's own coordinates:
      * tie points (product.xml) inverse (lat/lon -> line/pixel) and forward,
      * the ``*_SlantRange_grid.txt`` lat/lon grid (forward and inverse, row timing),
      * BAND_META product corners and scene centre,
      * the mosaic GeoTIFF GCPs.

    EOS-04 tie points, grid and corners are on the terrain (BAND_META ``DEMSource_Grid``,
    COPERNICUS30) although their height says 0. Pass ``dem`` (e.g. ``"COP30"`` or a DEM
    file, plus ``geoid``) to compare at the true heights. Without a DEM the range check
    uses the height each point implies instead; that height should look like terrain +
    geoid (about -60..+100 m in India), not like an error.

    Returns a dict (also written to ``out_json`` or ``<mosaic_dir>/eos04_geolocation_check.json``).
    """
    from polsartools.geocoding.geometry import SARGeometry
    from polsartools.geocoding.rangedoppler import geo2rdr, rdr2geo

    meta, aux = read_eos04_meta(in_dir, pols=pols)
    geom = SARGeometry.from_meta(meta)
    rg = meta["radar_grid"]
    log = print if verbose else (lambda *a, **k: None)
    rep = {"product": meta["source"].get("product_id"), "notes": list(meta["source"]["notes"]),
           "check2": {}, "check3": {}, "verdict": []}
    c2, c3 = rep["check2"], rep["check3"]

    def flag(ok, text):
        rep["verdict"].append({True: "OK    ", False: "CHECK ", None: "INFO  "}[ok] + text)
        return ok

    # ---------------- check 2: orbit
    o = geom.orbit
    t0, t1 = geom.first_line_time, geom.last_line_time
    S, V, _ = o.interpolate(np.array([t0, 0.5 * (t0 + t1), t1]))
    lat_s, lon_s, alt = geom.body.xyz_to_llh(S[:, 0], S[:, 1], S[:, 2])
    span = o.time_span
    c2["orbit"] = {"n_vectors": int(len(o.t)), "span_s": [span[0], span[1]], "scene_s": [t0, t1],
                   "margin_s": [t0 - span[0], span[1] - t1], "altitude_km": (alt / 1e3).tolist(),
                   "speed_m_s": np.linalg.norm(V, axis=1).tolist(),
                   "subsatellite_mid": [float(lat_s[1]), float(lon_s[1])]}
    c2["orbit"]["frame"] = o.frame
    flag(None, f"orbit frame: {o.frame}")
    sv_dt = float(np.median(np.diff(o.t))) if len(o.t) > 1 else 0.0
    covered = t0 - span[0] > 0 and span[1] - t1 > 0
    lines_out = int(max(0.0, span[0] - t0) * rg["prf"]) + int(max(0.0, t1 - span[1]) * rg["prf"])
    flag(True if covered else (None if min(t0 - span[0], span[1] - t1) > -sv_dt else False),
         f"orbit covers the mosaic (margins {t0 - span[0]:.2f} s, {span[1] - t1:.2f} s)"
         + ("" if covered else f"; {lines_out} mosaic lines (burst tails outside the product's scene "
                               "start/end) lie outside the orbit and are left empty by geocode"))
    flag(EOS04_ALTITUDE_RANGE[0] < alt[1] < EOS04_ALTITUDE_RANGE[1], f"altitude {alt[1] / 1e3:.1f} km")
    if len(o.t) > 2:
        dt = np.diff(o.t)
        dpdt = np.diff(o.pos, axis=0) / dt[:, None]
        vmid = 0.5 * (o.vel[1:] + o.vel[:-1])
        # central difference is O(dt^2): only a coarse consistency check
        dv = np.linalg.norm(dpdt - vmid, axis=1)
        c2["orbit"]["vel_minus_dpos_dt_m_s"] = _stats(dv)
        flag(np.median(dv) < 5.0 + 0.02 * np.median(dt) ** 2,
             f"velocities consistent with positions (median |v - dP/dt| {np.median(dv):.2f} m/s "
             f"at {np.median(dt):.2f} s spacing)")
    sc = meta["geolocation"]["scene_center"]
    if sc:
        d = float(_haversine_m(sc[0], sc[1], lat_s[1], lon_s[1]))
        c2["orbit"]["subsatellite_to_scene_center_km"] = d / 1e3
        flag(d < 1200e3, f"Earth-fixed orbit (sub-satellite point {d / 1e3:.0f} km from scene centre; "
                         "an inertial orbit would be thousands of km off)")

    # ---------------- check 2: grid / bursts
    pl = aux["burst_placement"]
    c2["grid"] = {"rows": rg["n_lines"], "cols": rg["n_pixels"], "prf": rg["prf"],
                  "range_spacing": rg["range_pixel_spacing"], "t_ref_utc": rg["first_line_time_utc"],
                  "r_ref": rg["near_range"], "time_epoch": rg["time_epoch"],
                  "incidence_deg": [rg["incidence_near_deg"], rg["incidence_far_deg"]],
                  "azimuth_spacing_m": rg["azimuth_spacing"]}
    c2["bursts"] = {"n": int(len(pl)), "row_rounding": _stats(pl[:, 3] - pl[:, 4]),
                    "col_rounding": _stats(pl[:, 5] - pl[:, 6]),
                    "overlap_lines": _stats(pl[:, 8])}
    flag(np.all(np.abs(pl[:, 5] - pl[:, 6]) < 0.01),
         "burst near ranges sit on the range grid (col rounding "
         f"max {np.max(np.abs(pl[:, 5] - pl[:, 6])):.3f} px)")
    flag(None, f"burst azimuth placement rounding max {np.max(np.abs(pl[:, 3] - pl[:, 4])):.2f} line "
               f"(= {np.max(np.abs(pl[:, 3] - pl[:, 4])) * (rg['azimuth_spacing'] or 0):.1f} m, inherent to the "
               "integer-row mosaic)")
    for beam in np.unique(pl[:, 0]):
        m = pl[:, 0] == beam
        ov = pl[m, 8]
        ov = ov[np.isfinite(ov)]
        if len(ov) and ov.min() < 0:
            flag(False, f"beam {int(beam)}: burst gap of {-ov.min():.1f} lines (negative overlap)")

    if mosaic_dir:
        info_p = os.path.join(mosaic_dir, "mosaic_info.json")
        if os.path.isfile(info_p):
            with open(info_p) as f:
                info = json.load(f)
            same = (info["rows"] == rg["n_lines"] and info["cols"] == rg["n_pixels"]
                    and abs(info["prf"] - rg["prf"]) < 1e-9 and abs(info["r_ref"] - rg["near_range"]) < 1e-6
                    and abs(info["t_ref"] - rg["t_ref_raw"]) < 1e-6)
            c2["mosaic_info_matches"] = bool(same)
            flag(same, "mosaic_info.json grid == metadata grid")
        from polsartools.meta.sidecar import read_meta
        m2, _ = read_meta(mosaic_dir)
        ok = bool(m2 and m2.get("geometry_status") == "full")
        c2["sidecar_full"] = ok
        flag(ok, "polsartools.json with full geometry in the mosaic folder")
        try:
            from osgeo import gdal
            sizes = {}
            for name in (m2 or {}).get("outputs", {}):
                ds = gdal.Open(os.path.join(mosaic_dir, name))
                sizes[name] = [ds.RasterYSize, ds.RasterXSize]
                arr = ds.GetRasterBand(1).ReadAsArray(0, 0, ds.RasterXSize, min(ds.RasterYSize, 4096))
                sizes[name].append(float(np.count_nonzero(arr) / arr.size))
                ds = None
            c2["rasters"] = sizes
            flag(all(s[:2] == [rg["n_lines"], rg["n_pixels"]] for s in sizes.values()),
                 f"raster sizes match the grid ({len(sizes)} files)")
        except Exception as e:
            c2["rasters"] = str(e)

    # ---------------- check 3: reference points and their heights
    # EOS-04 tie points / SlantRange grid / corners are on the terrain but say height 0.
    bm = read_band_meta(in_dir)
    R_, Cc = rg["n_lines"] - 1, rg["n_pixels"] - 1
    tie = aux.get("tie_points")
    tie = tie if tie is not None and len(tie) else None
    sgrid = read_slant_range_grid(in_dir)
    ckeys = [k for k in ("UL", "UR", "LR", "LL") if f"Prod{k}Lat" in bm and f"Prod{k}Lon" in bm]
    clat = np.array([float(bm[f"Prod{k}Lat"]) for k in ckeys])
    clon = np.array([float(bm[f"Prod{k}Lon"]) for k in ckeys])
    sc = ([float(bm["SceneCenterLat"])], [float(bm["SceneCenterLon"])]) \
        if "SceneCenterLat" in bm and "SceneCenterLon" in bm else ([], [])
    gc, gc_file = np.zeros((0, 4)), None
    if mosaic_dir:
        from polsartools.sensors.eos04 import read_gcps
        tifs = [f for f in sorted(os.listdir(mosaic_dir)) if f.endswith(".tif")]
        if tifs:
            gc_file = tifs[0]
            gc = read_gcps(os.path.join(mosaic_dir, gc_file))
    parts = {"tie": (tie[:, 2], tie[:, 3]) if tie is not None else ([], []),
             "grid": (sgrid["lat"].ravel(), sgrid["lon"].ravel()) if sgrid else ([], []),
             "corners": (clat, clon), "centre": sc, "gcps": (gc[:, 3], gc[:, 2])}
    hdem, hsrc = {}, "none"
    if dem is not None:
        alat = np.concatenate([np.asarray(v[0], float) for v in parts.values()])
        alon = np.concatenate([np.asarray(v[1], float) for v in parts.values()])
        h_all, _, N_all, gused = sample_heights(dem, alat, alon, geoid)
        hsrc = f"DEM {dem if isinstance(dem, str) else type(dem).__name__}, geoid {gused}"
        i = 0
        for k, v in parts.items():
            n = len(v[0])
            hdem[k] = h_all[i:i + n]
            i += n
        c3["heights"] = {"source": hsrc, "geoid_N_m": _stats(N_all)}
        if gused is not None and np.nanmax(np.abs(N_all)) < 1e-6:
            rep["notes"].append(f"geoid '{gused}' gave 0 m everywhere: PROJ grid missing? Pass "
                                "geoid=<path to us_nga_egm96_15.tif> or a number in metres")
    else:
        c3["heights"] = {"source": "implied by slant range (no DEM given)"}
    tol_h = (-150.0, 9000.0)   # plausible ellipsoidal terrain heights (geoid -107..+85 m)

    # ---------------- check 3: tie points
    h_tie = None
    if tie is not None:
        h_tie = hdem["tie"] if dem is not None else _implied_heights(geom, tie[:, 2], tie[:, 3], tie[:, 7])
        g = geo2rdr(geom, tie[:, 2], tie[:, 3], h_tie)
        dline = np.asarray(g["line"]).ravel() - tie[:, 0]
        dpix = np.asarray(g["pixel"]).ravel() - tie[:, 1]
        la, lo, _ = rdr2geo(geom, tie[:, 0], tie[:, 1], h_tie)
        dground = _haversine_m(la, lo, tie[:, 2], tie[:, 3])
        c3["tie_points"] = {"n": int(len(tie)), "stated_height_m": _stats(tie[:, 4]),
                            "height_used_m": _stats(h_tie), "height_source": c3["heights"]["source"],
                            "dline": _stats(dline), "dpixel": _stats(dpix),
                            "forward_ground_m": _stats(dground), "per_swath": {}}
        for s in np.unique(tie[:, 5]):
            m = tie[:, 5] == s
            c3["tie_points"]["per_swath"][str(int(s))] = {
                "dline_mean": float(np.mean(dline[m])), "dpixel_mean": float(np.mean(dpix[m])),
                "height_median_m": float(np.median(h_tie[m])), "ground_median_m": float(np.median(dground[m]))}
        if dem is None:
            ok_h = tol_h[0] < np.min(h_tie) and np.max(h_tie) < tol_h[1]
            flag(bool(np.max(np.abs(dline)) < tol_px and ok_h),
                 f"tie points: |dline| max {np.max(np.abs(dline)):.3f}; stated height 0 m but the slant ranges "
                 f"put them at {np.min(h_tie):.0f}..{np.max(h_tie):.0f} m ellipsoidal (terrain + geoid; pass "
                 "dem= to compare with a DEM)")
        else:
            flag(bool(np.max(np.abs(dline)) < tol_px and np.percentile(np.abs(dpix), 95) < tol_px),
                 f"tie points at {hsrc} heights: |dline| max {np.max(np.abs(dline)):.3f}, |dpixel| p95 "
                 f"{np.percentile(np.abs(dpix), 95):.3f} max {np.max(np.abs(dpix)):.3f}; forward ground error "
                 f"median {np.median(dground):.1f} m, max {np.max(dground):.1f} m")
        sw_means = [v["dline_mean"] for v in c3["tie_points"]["per_swath"].values()]
        if len(sw_means) > 1 and np.ptp(sw_means) > 0.5:
            flag(False, f"azimuth offset differs between swaths (mean dline {np.min(sw_means):.2f} .. "
                        f"{np.max(sw_means):.2f}): products may not be zero-Doppler -> Doppler needed")
        else:
            flag(True, "zero-Doppler: same azimuth offset in every swath "
                       f"({min(sw_means):+.3f}..{max(sw_means):+.3f} line)")
    else:
        flag(False, "no tie points: geolocation can only be checked against corners/GCPs")

    # ---------------- check 3: SlantRange grid file (product's own lat/lon grid)
    t_start = parse_datetime(bm["SceneStartTime"]) if "SceneStartTime" in bm else None
    if sgrid is not None:
        lat_g, lon_g, R_g = sgrid["lat"], sgrid["lon"], sgrid["slant_range"]
        h_g = (hdem["grid"].reshape(lat_g.shape) if dem is not None
               else _implied_heights(geom, lat_g, lon_g, R_g).reshape(lat_g.shape))
        g = geo2rdr(geom, lat_g.ravel(), lon_g.ravel(), h_g.ravel())
        t_g = (rg["t_ref_unix"] + np.ravel(g["line"]) / rg["prf"]).reshape(lat_g.shape)
        dR = (np.ravel(g["R"]).reshape(lat_g.shape) - R_g)
        k = np.arange(lat_g.shape[0]) * sgrid["line_step"]
        A = np.c_[np.ones_like(k, dtype=float), k]
        coef = np.linalg.lstsq(A, t_g.mean(1), rcond=None)[0]
        info = {"file": sgrid["file"], "shape": list(lat_g.shape),
                "steps_lines_pixels": [sgrid["line_step"], sgrid["pixel_step"]],
                "height_used_m": _stats(h_g), "range_residual_m": _stats(dR),
                "row_time_spread_within_row_ms": float(np.max(np.ptp(t_g, 1)) * 1e3),
                "line_interval_s": float(coef[1]), "line_interval_vs_1_over_prf_ppm":
                    float((coef[1] * rg["prf"] - 1) * 1e6)}
        t0_fit = float(coef[0])
        if t_start is not None:
            info["row0_minus_SceneStartTime_s"] = t0_fit - t_start
            info["row0_minus_SceneStartTime_lines"] = (t0_fit - t_start) * rg["prf"]
        # forward: the grid's own (time, range) -> lat/lon, against its lat/lon
        fw = {}
        for lab, tz in (("SceneStartTime", t_start), ("fitted row-0 time", t0_fit)):
            if tz is None:
                continue
            line = (tz + k[:, None] / rg["prf"] - rg["t_ref_unix"]) * rg["prf"] + 0 * R_g
            pix = (R_g - rg["near_range"]) / rg["range_pixel_spacing"]
            la, lo, _ = rdr2geo(geom, line, pix, h_g)
            d = _haversine_m(la, lo, lat_g, lon_g)
            fw[lab] = _stats(d)
        info["forward_ground_m"] = fw
        c3["slant_range_grid"] = info
        if dem is not None:
            flag(bool(np.percentile(np.abs(dR), 95) < tol_px * abs(rg["range_pixel_spacing"])),
                 f"SlantRange grid ({lat_g.size} points): slant range residual median {np.median(dR):.2f} m, "
                 f"p95 |.| {np.percentile(np.abs(dR), 95):.2f} m at {hsrc} heights")
        else:
            flag(bool(tol_h[0] < np.min(h_g) and np.max(h_g) < tol_h[1]),
                 f"SlantRange grid ({lat_g.size} points): implied heights {np.min(h_g):.0f}..{np.max(h_g):.0f} m "
                 "(terrain + geoid)")
        flag(bool(abs(info["line_interval_vs_1_over_prf_ppm"]) < 200 and info["row_time_spread_within_row_ms"]
                  < 1e3 / rg["prf"]),
             f"SlantRange grid rows: every {sgrid['line_step']} lines at 1/{1 / coef[1]:.3f} Hz "
             f"(PRF {rg['prf']:.3f} Hz), rows are lines of constant zero-Doppler time")
        if t_start is not None:
            fs = fw.get("fitted row-0 time", {})
            fn = fw.get("SceneStartTime", {})
            flag(None, f"SlantRange grid row 0 = SceneStartTime {info['row0_minus_SceneStartTime_s'] * 1e3:+.1f} ms "
                       f"({info['row0_minus_SceneStartTime_lines']:+.2f} line). Forward geolocation of the grid: "
                       f"median {fn.get('median', np.nan):.1f} m from SceneStartTime, "
                       f"{fs.get('median', np.nan):.1f} m (max {fs.get('max_abs', np.nan):.1f} m) with the fitted "
                       "row-0 time")

    # ---------------- check 3: product corners and scene centre
    h0 = float(np.nanmedian(h_tie)) if h_tie is not None else 0.0
    # without a DEM, points with no slant range take the height implied at the nearest
    # tie / grid point (the product computed all of them on the same terrain)
    ref_pts = [np.c_[tie[:, 2], tie[:, 3], h_tie]] if h_tie is not None else []
    if sgrid is not None:
        ref_pts.append(np.c_[sgrid["lat"].ravel(), sgrid["lon"].ravel(), h_g.ravel()])
    ref_pts = np.concatenate(ref_pts) if ref_pts else None

    def near_h(lat, lon):
        lat, lon = np.atleast_1d(np.asarray(lat, float)), np.atleast_1d(np.asarray(lon, float))
        if ref_pts is None:
            return np.full(lat.shape, h0)
        out = np.empty(lat.shape)
        for i in range(len(lat)):
            d = (ref_pts[:, 0] - lat[i]) ** 2 + ((ref_pts[:, 1] - lon[i]) * np.cos(np.radians(lat[i]))) ** 2
            out[i] = ref_pts[int(np.argmin(d)), 2]
        return out
    if ckeys:
        hc = hdem["corners"] if dem is not None else near_h(clat, clon)
        g = geo2rdr(geom, clat, clon, hc)
        cl_, cp_ = np.ravel(g["line"]), np.ravel(g["pixel"])
        row_s = (t_start - rg["t_ref_unix"]) * rg["prf"] if t_start is not None else None
        t_end = parse_datetime(bm["SceneEndTime"]) if "SceneEndTime" in bm else None
        row_e = (t_end - rg["t_ref_unix"]) * rg["prf"] if t_end is not None else None
        near = _first_text(ET.parse(os.path.join(in_dir, "product.xml")).getroot(), ("slantRangeNearEdge",))[0]
        col_n = (float(near) - rg["near_range"]) / rg["range_pixel_spacing"] if _is_number(near) else None
        cres = {k: {"line": float(a), "pixel": float(b), "height_m": float(h)}
                for k, a, b, h in zip(ckeys, cl_, cp_, hc)}
        c3["product_corners"] = {"mosaic_line_pixel": cres, "scene_start_line": row_s, "scene_end_line": row_e,
                                 "near_edge_pixel": col_n, "height_source": c3["heights"]["source"]
                                 if dem is not None else "implied height of the nearest grid / tie point"}
        msg = []
        exp = {"UL": (row_s, col_n), "UR": (row_s, None), "LR": (row_e, None), "LL": (row_e, col_n)}
        worst = 0.0
        for k in ckeys:
            el, ep = exp[k]
            if el is not None:
                cres[k]["dline_vs_scene_time"] = float(cres[k]["line"] - el)
                worst = max(worst, abs(cres[k]["line"] - el))
            if ep is not None:
                cres[k]["dpixel_vs_near_edge"] = float(cres[k]["pixel"] - ep)
                worst = max(worst, abs(cres[k]["pixel"] - ep))
            msg.append(f"{k} line {cres[k]['line']:.1f} pixel {cres[k]['pixel']:.1f}")
        far = [cres[k]["pixel"] for k in ("UR", "LR") if k in cres]
        if far:
            c3["product_corners"]["far_edge_pixel"] = float(np.mean(far))
        # forward: product corners from (scene start/end time, near edge / far edge range)
        fwd = {}
        for k in ckeys:
            el, ep = exp[k]
            ep = ep if ep is not None else (float(np.mean(far)) if far else None)
            if el is None or ep is None:
                continue
            la, lo, _ = rdr2geo(geom, np.array([el]), np.array([ep]), np.array([cres[k]["height_m"]]))
            fwd[k] = float(_haversine_m(la[0], lo[0], clat[ckeys.index(k)], clon[ckeys.index(k)]))
            cres[k]["forward_ground_m"] = fwd[k]
        flag(bool(worst < 2.0),
             "BAND_META corners in the mosaic: " + ", ".join(msg)
             + (f"; scene start/end lines {row_s:.1f}/{row_e:.1f}, near edge pixel {col_n:.1f}"
                if row_s is not None and row_e is not None and col_n is not None else "")
             + (f"; forward error {', '.join(f'{k} {v:.0f} m' for k, v in fwd.items())}" if fwd else ""))
        if row_s is not None and row_e is not None and (row_s > 0.5 or row_e < R_ - 0.5):
            flag(None, f"the mosaic is larger than the product scene: lines {row_s:.0f}..{row_e:.0f} of 0..{R_} are "
                       "the scene (SceneStartTime..SceneEndTime); the rest are burst tails")
    if sc[0]:
        hs = float(hdem["centre"][0]) if dem is not None else float(near_h(sc[0], sc[1])[0])
        g = geo2rdr(geom, sc[0], sc[1], [hs])
        cl, cp = float(np.ravel(g["line"])[0]), float(np.ravel(g["pixel"])[0])
        c3["scene_center"] = {"line": cl, "pixel": cp, "rel_line": cl / max(R_, 1), "rel_pixel": cp / max(Cc, 1)}
        if "SceneCenterTime" in bm and not _is_number(bm["SceneCenterTime"]):
            lc = (parse_datetime(bm["SceneCenterTime"]) - rg["t_ref_unix"]) * rg["prf"]
            c3["scene_center"]["line_from_SceneCenterTime"] = lc
            c3["scene_center"]["dline_time_vs_position"] = cl - lc
        flag(0.2 < cl / max(R_, 1) < 0.8 and 0.2 < cp / max(Cc, 1) < 0.8,
             f"scene centre falls at line {cl:.0f} / {R_}, pixel {cp:.0f} / {Cc}"
             + (f" (SceneCenterTime gives line {c3['scene_center']['line_from_SceneCenterTime']:.1f})"
                if "line_from_SceneCenterTime" in c3["scene_center"] else ""))

    # ---------------- check 3: mosaic GeoTIFF GCPs
    if len(gc):
        cands = [("DEM", hdem["gcps"])] if dem is not None else \
            [("0 m", np.zeros(len(gc))), ("nearest grid / tie-point height", near_h(gc[:, 3], gc[:, 2]))]
        best = None
        for lab, hh in cands:
            la, lo, _ = rdr2geo(geom, gc[:, 1], gc[:, 0], hh)
            d = _haversine_m(la, lo, gc[:, 3], gc[:, 2])
            if best is None or np.median(d) < np.median(best[1]):
                best = (lab, d)
        lab, d = best
        c3["mosaic_gcps"] = {"file": gc_file, "n": int(len(gc)), "height_used": lab, "ground_m": _stats(d)}
        # the reader places GCPs with the same rounded burst offsets as the pixels
        tol = (rg.get("burst_rounding_max_lines") or 0.5) * (rg["azimuth_spacing"] or 0) \
            + 2 * max(abs(rg["range_pixel_spacing"]), rg["azimuth_spacing"] or 0)
        if dem is None:
            tol += 80.0   # unknown GCP heights: up to ~80 m ground shift at 30-40 deg incidence
        flag(np.median(d) < tol, f"mosaic GCPs: median {np.median(d):.1f} m, max {np.max(d):.1f} m "
                                 f"(heights: {lab})")

    if verbose:
        log("Check 2 - reader output sanity / Check 3 - geolocation")
        for n in rep["notes"]:
            log("  note: " + n)
        for v in rep["verdict"]:
            log("  " + v)
    out_json = out_json or (os.path.join(mosaic_dir, "eos04_geolocation_check.json") if mosaic_dir else None)
    if out_json:
        from polsartools.meta.sidecar import dumps
        with open(out_json, "w") as f:
            f.write(dumps(rep))
    return rep

