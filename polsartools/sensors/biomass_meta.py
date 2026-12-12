"""ESA BIOMASS L1a SCS (P-band, quad-pol) -> polsartools geometry metadata.

Product layout (BIOMASS L1 Products Format Specification, BPS_L1_PFD v1.5)::

    <product>/annotation/<id>_annot.xml            main annotation (timing, range, Doppler, ...)
    <product>/annotation/<id>_lut.nc               LUTs: geometry (lat/lon/height), radiometry,
                                                   ionosphere, denoising, RFI
    <product>/annotation/navigation/<id>_orb.xml   orbit state vectors (EO-CFI, EARTH_FIXED, UTC)
    <product>/annotation/navigation/<id>_att.xml   attitude quaternions (not needed for geometry)
    <product>/measurement/<id>_i_abs.tiff, _i_phase.tiff   4 bands HH HV VH VV (+ GCPs)

What the real product BIO_S3_SCS__1S_20260110T132107_..._T038_F135 showed (and what
``check_biomass_geolocation`` re-checks on every product):

* zero-Doppler slant-range grid: line l at firstLineAzimuthTime + l * azimuthTimeInterval
  (1/1018.8 Hz, the azimuth output rate, not the 1485.9 Hz PRF), pixel p at slant range
  c/2 * (firstSampleSlantRangeTime + p * rangeTimeInterval);
* orbit EARTH_FIXED, UTC, 1 s spacing; velocities = d(position)/dt to 9 mm/s;
* the LUT ``geometry`` grid (lat/lon/WGS84 ellipsoidal height on relativeAzimuthTimeRGC x
  slantRangeTimeRGC, every 12 lines x 2 pixels, wider than the image) is reproduced by this
  geometry to 0.002 line and 0.000 m in range: no range or time offsets are needed;
* ionospheric group delay (~77 m in range at 36 TECU), Faraday rotation and phase screen are
  corrected by the processor (annotation flags); the LUT ``ionosphereCorrection/rangeShifts``
  are what was REMOVED, not something to add again;
* the GeoTIFF GCPs sit about 0.47 line (3 m) earlier than this timing (range exact);
* radiometry LUTs are power ratios on the same grid: sigmaNought = sin(local incidence),
  gammaNought = tan(...): sigma0 = |abs|^2 * sigmaNought (the image is beta-nought amplitude).

Public helpers, in the order used when bringing up a product::

    find_biomass_files(in_dir)
    read_biomass_meta(in_dir)               -> (meta, aux) for polsartools.json, used by the reader
    biomass_lut_on_image(in_dir, "sigmaNought")   LUT interpolated on the image grid (time axes)
    check_biomass_geolocation(in_dir)       -> report (dict / JSON)
"""
from __future__ import annotations

import glob
import json
import os
import xml.etree.ElementTree as ET

import numpy as np

C = 299792458.0


# ----------------------------------------------------------------------------- files / parsing
def _one(pattern, required=True):
    hits = sorted(glob.glob(pattern))
    if not hits:
        if required:
            raise FileNotFoundError(f"BIOMASS: no file matches {pattern}")
        return None
    return hits[0]


def find_biomass_files(in_dir):
    """Paths of the product files (None for optional ones that are missing)."""
    ann = os.path.join(in_dir, "annotation")
    nav = os.path.join(ann, "navigation")
    mea = os.path.join(in_dir, "measurement")
    return {
        "annotation": _one(os.path.join(ann, "*_annot.xml")),
        "lut": _one(os.path.join(ann, "*_lut.nc")),
        "orbit": _one(os.path.join(nav, "*_orb.xml")) or _one(os.path.join(ann, "*_orb.xml"), False),
        "attitude": _one(os.path.join(nav, "*_att.xml"), False),
        "abs": _one(os.path.join(mea, "*_abs.tiff"), False),
        "phase": _one(os.path.join(mea, "*_phase.tiff"), False),
        "header": _one(os.path.join(in_dir, "bio_*.xml"), False),
    }


def _utc(s):
    """'UTC=2026-01-10T13:06:05.937500' or '2026-01-10T13:21:07.409028' -> datetime64[ns]."""
    return np.datetime64(s.strip().split("=")[-1].rstrip("Z"), "ns")


def _sec(a, ref):
    return (np.asarray(a, "datetime64[ns]") - ref) / np.timedelta64(1, "s")


def _txt(node, path, default=None, cast=str):
    el = node.find(path)
    if el is None or el.text is None or not el.text.strip():
        return default
    return cast(el.text.strip())


def read_biomass_annotation(path):
    """Fields of the main annotation that geometry and checks need (plain dict)."""
    r = ET.parse(path).getroot()
    aq, si, ip = r.find("acquisitionInformation"), r.find("sarImage"), r.find("instrumentParameters")
    pp, io, ge = r.find("processingParameters"), r.find("ionosphereCorrection"), r.find("geometry")
    a = {
        "mission": _txt(aq, "mission"), "swath": _txt(aq, "swath"), "product_type": _txt(aq, "productType"),
        "polarisations": [p.text.strip() for p in aq.findall("polarisationList/polarisation")],
        "start_time": _txt(aq, "startTime"), "stop_time": _txt(aq, "stopTime"),
        "mission_phase": _txt(aq, "missionPhaseID"), "orbit_pass": _txt(aq, "orbitPass"),
        "absolute_orbit": _txt(aq, "absoluteOrbitNumber", cast=int),
        "relative_orbit": _txt(aq, "relativeOrbitNumber", cast=int), "frame": _txt(aq, "frame", cast=int),
        "platform_heading_deg": _txt(aq, "platformHeading", cast=float),
        "first_line_time": _txt(si, "firstLineAzimuthTime"), "last_line_time": _txt(si, "lastLineAzimuthTime"),
        "first_sample_tau": _txt(si, "firstSampleSlantRangeTime", cast=float),
        "last_sample_tau": _txt(si, "lastSampleSlantRangeTime", cast=float),
        "range_time_interval": _txt(si, "rangeTimeInterval", cast=float),
        "azimuth_time_interval": _txt(si, "azimuthTimeInterval", cast=float),
        "range_pixel_spacing": _txt(si, "rangePixelSpacing", cast=float),
        "azimuth_pixel_spacing": _txt(si, "azimuthPixelSpacing", cast=float),
        "n_samples": _txt(si, "numberOfSamples", cast=int), "n_lines": _txt(si, "numberOfLines", cast=int),
        "projection": _txt(si, "projection"),
        "geodetic_reference_frame": _txt(si, "datum/geodeticReferenceFrame"),
        "pixel_representation": _txt(si, "pixelRepresentation"), "pixel_quantity": _txt(si, "pixelQuantity"),
        "no_data": _txt(si, "noDataValue", cast=float),
        "footprint": [float(v) for v in (_txt(si, "footprint", "") or "").split()],
        "carrier_frequency": _txt(ip, "radarCarrierFrequency", cast=float),
        "prf": _txt(ip, "prfList/prf/value", cast=float),
        "range_coordinate_conversion": [],
        "dc_method": _txt(pp, "dcMethod") if pp is not None else None,
        "processor_version": _txt(pp, "processorVersion") if pp is not None else None,
        "orbit_source": _txt(pp, "orbitSource") if pp is not None else None,
        "flags": {},
        "ionosphere": {},
        "height_model": None,
        "doppler_geometry": [],
    }
    for cc in si.findall("rangeCoordinateConversion/coordinateConversion"):
        a["range_coordinate_conversion"].append({
            "azimuth_time": _txt(cc, "azimuthTime"), "t0": _txt(cc, "t0", cast=float),
            "sr0": _txt(cc, "sr0", cast=float), "gr0": _txt(cc, "gr0", cast=float),
            "slant_to_ground": [float(v) for v in (_txt(cc, "slantToGroundCoefficients", "") or "").split()],
            "ground_to_slant": [float(v) for v in (_txt(cc, "groundToSlantCoefficients", "") or "").split()]})
    if pp is not None:
        for k in ("bistaticDelayCorrectionFlag", "faradayRotationCorrectionFlag",
                  "ionosphericPhaseScreenCorrectionFlag", "groupDelayCorrectionFlag", "autofocusFlag",
                  "groundProjectionFlag", "detectionFlag", "thermalDenoisingFlag", "polarimetricCorrectionFlag",
                  "rangeSpreadingLossCompensationFlag"):
            v = _txt(pp, k)
            if v is not None:
                a["flags"][k] = v.lower() == "true"
    if io is not None:
        for ch in io:
            t = (ch.text or "").strip()
            try:
                t = float(t)
            except ValueError:
                t = {"true": True, "false": False}.get(t.lower(), t)
            a["ionosphere"][ch.tag] = t
    if ge is not None:
        hm = ge.find("heightModel")
        if hm is not None:
            a["height_model"] = f"{(hm.text or '').strip()} ({hm.get('version', '')})".strip()
    for dc in r.findall("dopplerParameters/dcEstimateList/dcEstimate"):
        a["doppler_geometry"].append({"azimuth_time": _txt(dc, "azimuthTime"), "t0": _txt(dc, "t0", cast=float),
                                      "coeffs": [float(v) for v in (_txt(dc, "geometryDCPolynomial", "") or "").split()]})
    return a


def read_biomass_orbit(path, ref_time):
    """EO-CFI orbit file -> (Orbit with t in s since ref_time, info dict)."""
    from polsartools.geocoding.orbit import Orbit
    r = ET.parse(path).getroot()
    frame = _txt(r, ".//Variable_Header/Ref_Frame", "")
    tref = _txt(r, ".//Variable_Header/Time_Reference", "UTC")
    osv = r.findall(".//List_of_OSVs/OSV")
    if not osv:
        raise ValueError(f"BIOMASS orbit file has no OSV records: {path}")
    if frame and frame.upper() not in ("EARTH_FIXED", "PSEUDO_EARTH_FIXED"):
        raise ValueError(f"BIOMASS orbit Ref_Frame is {frame}; the geocoder needs EARTH_FIXED state vectors")
    t = _sec([_utc(o.find("UTC").text) for o in osv], ref_time)
    P = np.array([[float(o.find(k).text) for k in ("X", "Y", "Z")] for o in osv])
    V = np.array([[float(o.find(k).text) for k in ("VX", "VY", "VZ")] for o in osv])
    orb = Orbit(ref_time, t, P, V, 8, f"WGS84 {frame or 'EARTH_FIXED'} (BIOMASS orbit file, UTC)")
    info = {"ref_frame": frame, "time_reference": tref, "n": int(len(t)),
            "spacing_s": float(np.median(np.diff(orb.t))), "span_s": [float(orb.t[0]), float(orb.t[-1])]}
    return orb, info


def orbit_velocity_check(orbit):
    """|given velocity - d(position)/dt| (central differences)."""
    t, P, V = orbit.t, orbit.pos, orbit.vel
    d = (P[2:] - P[:-2]) / (t[2:] - t[:-2])[:, None] - V[1:-1]
    n = np.linalg.norm(d, axis=1)
    return {"vel_minus_dpos_dt_max": float(n.max()), "vel_minus_dpos_dt_median": float(np.median(n))}


def _derived_velocity_orbit(orbit):
    from polsartools.geocoding.orbit import Orbit
    t, P = orbit.t, orbit.pos
    V = np.gradient(P, t, axis=0, edge_order=2)
    return Orbit(orbit.ref_time, t, P, V, orbit.order, orbit.frame + "; velocities = d(position)/dt")


# ----------------------------------------------------------------------------- LUT
def read_biomass_lut(path, ref_time, groups=("geometry",), step=1):
    """LUT netCDF -> dict with RGC/SLC axes (seconds since ref_time / two-way range time) and
    the requested groups' variables (NaN for fill values)."""
    from netCDF4 import Dataset
    out = {}
    with Dataset(path) as d:
        r0 = _sec(_utc(d.getncattr("referenceAzimuthTime")), ref_time) if "referenceAzimuthTime" in d.ncattrs() else 0.0
        for g in ("RGC", "SLC"):
            if f"relativeAzimuthTime{g}" in d.variables:
                out[f"t_{g}"] = r0 + np.asarray(d[f"relativeAzimuthTime{g}"][:], float)
                out[f"tau_{g}"] = np.asarray(d[f"slantRangeTime{g}"][:], float)
        for grp in groups:
            if grp not in d.groups:
                continue
            for name, v in d.groups[grp].variables.items():
                a = np.ma.filled(v[::step, ::step].astype(float), np.nan) if v.ndim == 2 else np.asarray(v[:])
                a[a == -9999.0] = np.nan
                out[f"{grp}/{name}"] = a
        if step != 1:
            for g in ("RGC", "SLC"):
                if f"t_{g}" in out:
                    out[f"t_{g}"], out[f"tau_{g}"] = out[f"t_{g}"][::step], out[f"tau_{g}"][::step]
    return out


def _interp_weights(x_out, x_in):
    """Linear interpolation indices/weights (clamped at the ends) of x_out on increasing x_in."""
    i = np.clip(np.searchsorted(x_in, x_out) - 1, 0, len(x_in) - 2)
    w = np.clip((x_out - x_in[i]) / (x_in[i + 1] - x_in[i]), 0.0, 1.0)
    return i, w


def lut_on_grid(lut2d, t_lut, tau_lut, t_rows, tau_cols, dtype=np.float32):
    """Bilinear interpolation of a (azimuth x range) LUT on its own time axes onto the image
    rows/cols given as azimuth times and two-way slant range times. Separable, O(rows*cols)."""
    ic, wc = _interp_weights(np.asarray(tau_cols, float), tau_lut)
    tmp = (lut2d[:, ic] * (1 - wc) + lut2d[:, ic + 1] * wc)              # (n_lut_rows, cols)
    ir, wr = _interp_weights(np.asarray(t_rows, float), t_lut)
    out = np.empty((len(ir), tmp.shape[1]), dtype)
    for s in range(0, len(ir), 2048):
        k = slice(s, s + 2048)
        out[k] = tmp[ir[k]] * (1 - wr[k, None]) + tmp[ir[k] + 1] * wr[k, None]
    return out


def biomass_lut_on_image(in_dir, var="sigmaNought", group="radiometry", rows=None, cols=None):
    """A LUT layer interpolated onto the full-resolution image grid using the LUT's own time
    axes (the LUT grid is wider than the image: on the real product it starts 2144 lines
    before line 0 and 23 pixels before pixel 0)."""
    from netCDF4 import Dataset
    f = find_biomass_files(in_dir)
    a = read_biomass_annotation(f["annotation"])
    ref = _utc(a["first_line_time"])
    nl, ns = int(rows or a["n_lines"]), int(cols or a["n_samples"])
    with Dataset(f["lut"]) as d:
        grid = "SLC" if group in ("ionosphereCorrection", "denoising") else "RGC"
        r0 = _sec(_utc(d.getncattr("referenceAzimuthTime")), ref)
        t_lut = r0 + np.asarray(d[f"relativeAzimuthTime{grid}"][:], float)
        tau_lut = np.asarray(d[f"slantRangeTime{grid}"][:], float)
        lut = np.ma.filled(d.groups[group][var][:].astype(np.float64), np.nan)
    t_rows = np.arange(nl) * a["azimuth_time_interval"]
    tau_cols = a["first_sample_tau"] + np.arange(ns) * a["range_time_interval"]
    return lut_on_grid(lut, t_lut, tau_lut, t_rows, tau_cols)


# ----------------------------------------------------------------------------- main
def read_biomass_meta(in_dir, n_lines=None, n_pixels=None, orbit_velocity="given", tie_step=4,
                      verbose=False):
    """BIOMASS L1a SCS product folder -> (meta, aux) for polsartools.json.

    orbit_velocity: "given" (orbit file velocities; default, they equal d(position)/dt to
    9 mm/s on the real product) or "derived" (d(position)/dt).
    tie_step: every n-th node of the LUT geometry grid inside the image is kept as tie point.
    """
    from polsartools.geocoding.body import EARTH
    from polsartools.geocoding.geometry import SARGeometry
    from polsartools.meta.sidecar import new_meta

    files = find_biomass_files(in_dir)
    a = read_biomass_annotation(files["annotation"])
    if (a["product_type"] or "SCS").upper() not in ("SCS", "STA"):
        raise NotImplementedError(f"BIOMASS {a['product_type']} (ground range) geometry is not supported yet; "
                                  "only L1a SCS (and the slant-range L1c STA layout) are")
    if a["projection"] and "slant" not in a["projection"].lower():
        raise NotImplementedError(f"BIOMASS projection '{a['projection']}' is not supported yet")
    ref = _utc(a["first_line_time"])
    if not files["orbit"]:
        raise FileNotFoundError("BIOMASS: annotation/navigation/*_orb.xml is needed for geocoding")
    orbit, oinfo = read_biomass_orbit(files["orbit"], ref)
    vchk = orbit_velocity_check(orbit)
    notes = []
    if orbit_velocity == "derived":
        orbit = _derived_velocity_orbit(orbit)
    elif orbit_velocity != "given":
        raise ValueError(f"orbit_velocity={orbit_velocity!r}")

    nl = int(n_lines or a["n_lines"])
    npx = int(n_pixels or a["n_samples"])
    if nl != a["n_lines"] or npx != a["n_samples"]:
        notes.append(f"image size {nl} x {npx} differs from annotation {a['n_lines']} x {a['n_samples']}")
    dta = float(a["azimuth_time_interval"])
    span = _sec(_utc(a["last_line_time"]), ref)
    if abs(span - (a["n_lines"] - 1) * dta) > 0.5 * dta:
        notes.append(f"CHECK: last line time {span:.6f} s != (n_lines-1)*azimuthTimeInterval "
                     f"{(a['n_lines'] - 1) * dta:.6f} s")
    near = C / 2 * a["first_sample_tau"]
    dr = C / 2 * a["range_time_interval"]
    wl = C / float(a["carrier_frequency"] or 435e6)

    # zero-Doppler check: the annotated geometric Doppler is only a few Hz (attitude steering)
    fdc = [abs(c["coeffs"][0]) for c in a["doppler_geometry"] if c["coeffs"]]
    if fdc:
        notes.append(f"geometry Doppler centroid (used for focusing only) |f_dc| <= {max(fdc):.2f} Hz; "
                     "image grid is zero-Doppler")

    # look side: BIOMASS looks left; confirm with the LUT grid (sign of (v x look) . r)
    lut = read_biomass_lut(files["lut"], ref, ("geometry",))
    side = "left"
    tp = None
    if "geometry/latitude" in lut:
        la, lo, h = lut["geometry/latitude"], lut["geometry/longitude"], lut["geometry/height"]
        i0, j0 = la.shape[0] // 2, la.shape[1] // 2
        X = EARTH.llh_to_xyz(np.array([la[i0, j0]]), np.array([lo[i0, j0]]), np.array([h[i0, j0]]))
        X = np.stack(X, -1).reshape(3) if isinstance(X, tuple) else np.asarray(X).reshape(3)
        S, V, _ = orbit.interpolate(np.array([lut["t_RGC"][i0]]))
        side = "left" if np.dot(np.cross(V[0], X - S[0]), S[0]) > 0 else "right"
        line = (lut["t_RGC"] - 0.0) / dta
        pix = (lut["tau_RGC"] - a["first_sample_tau"]) / a["range_time_interval"]
        ri = np.where((line >= 0) & (line <= nl - 1))[0][::tie_step]
        ci = np.where((pix >= 0) & (pix <= npx - 1))[0][::tie_step]
        L, Pp = np.meshgrid(line[ri], pix[ci], indexing="ij")
        sub = np.ix_(ri, ci)
        tp = np.stack([L.ravel(), Pp.ravel(), la[sub].ravel(), lo[sub].ravel(), h[sub].ravel()], -1)
        tp = tp[np.isfinite(tp).all(1)]

    geom = SARGeometry(orbit, 0.0, dta, near, dr, nl, npx, wl, side, True, body=EARTH)
    meta = new_meta(nl, npx, sensor="BIOMASS P-SAR", geometry_status="full")
    meta.update(geom.to_meta())
    inc = None
    if "geometry/incidenceAngle" in lut:
        inc = lut["geometry/incidenceAngle"]
    meta["radar_grid"].update({
        "prf": a["prf"], "azimuth_spacing": a["azimuth_pixel_spacing"],
        "range_spacing_nominal": a["range_pixel_spacing"],
        "incidence_near_deg": None if inc is None else float(np.nanmedian(inc[:, 0])),
        "incidence_far_deg": None if inc is None else float(np.nanmedian(inc[:, -1])),
        "geometry_note": "zero-Doppler slant range; ionospheric group delay already removed by the processor",
    })
    meta["source"] = {
        "sensor": "BIOMASS P-SAR", "product": a["product_type"], "swath": a["swath"],
        "mission_phase": a["mission_phase"], "orbit_pass": a["orbit_pass"], "look_side": side,
        "absolute_orbit": a["absolute_orbit"], "relative_orbit": a["relative_orbit"], "frame": a["frame"],
        "polarizations": a["polarisations"], "start_utc": a["start_time"], "stop_utc": a["stop_time"],
        "processor_version": a["processor_version"], "orbit_source": a["orbit_source"],
        "pixel_quantity": a["pixel_quantity"], "height_model": a["height_model"],
        "processing_flags": a["flags"], "ionosphere": a["ionosphere"],
        "product_dir": os.path.abspath(in_dir),
        "files": {k: os.path.relpath(v, in_dir) for k, v in files.items() if v},
        "orbit_info": oinfo, "orbit_velocity_check": vchk,
        "orbit_velocity": orbit_velocity, "notes": notes,
    }
    meta["calibration"] = {"pixel_quantity": a["pixel_quantity"],
                           "sigma0": "|abs|^2 * sigmaNought LUT (power ratio = sin(local incidence))",
                           "gamma0": "|abs|^2 * gammaNought LUT"}
    meta["geolocation"] = {
        "tie_points": "aux:tie_points" if tp is not None else None,
        "tie_point_columns": ["line", "pixel", "lat", "lon", "height"],
        "tie_point_note": "LUT geometry grid (WGS84 ellipsoidal heights from the processor's DEM)",
        "footprint": a["footprint"],
    }
    if verbose:
        for n in notes:
            print("BIOMASS:", n)
    aux = {"tie_points": tp} if tp is not None else {}
    return meta, aux


# ----------------------------------------------------------------------------- checks
def _stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return None
    return {"median": float(np.median(x)), "rms": float(np.sqrt(np.mean(x ** 2))),
            "min": float(x.min()), "max": float(x.max()), "n": int(x.size)}


def _gcps(path):
    try:
        from osgeo import gdal
        ds = gdal.Open(path)
        g = ds.GetGCPs() or []
        return np.array([[p.GCPLine, p.GCPPixel, p.GCPY, p.GCPX, p.GCPZ] for p in g], float)
    except Exception:
        return None


def check_biomass_geolocation(in_dir, out_json=None, dem=None, dem_vertical=None, geoid="auto", n_max=20000,
                              verbose=True, **meta_kw):
    """Check the geometry the reader writes against the product's own information.

    1. orbit: frame, spacing, velocity vs d(position)/dt
    2. timing/range bookkeeping of the annotation
    3. LUT geometry grid (lat/lon/height) -> geo2rdr -> line/pixel residuals (all grid nodes
       inside the image, both velocity options)
    4. GeoTIFF GCPs (if the measurement tiff is present)
    5. ionosphere: what the processor corrected, size of the removed range shifts
    6. radiometry LUT: sigmaNought == sin(incidence - terrain slope) (power ratio)
    7. with ``dem`` (same values as for geocode, e.g. "COP30"): the ellipsoidal heights geocode
       will use vs the processor's LUT heights (COP-DEM + EGM2008). A missing geoid grid shows
       up here as ~ -58 m (central India) before any geocoding is run.
    Prints OK / CHECK lines and returns the report (also written to out_json).
    """
    from polsartools.geocoding.geometry import SARGeometry
    from polsartools.geocoding.rangedoppler import geo2rdr

    rep, lines = {"product_dir": os.path.abspath(in_dir)}, []

    def say(ok, text):
        s = ("NOTE  " if ok is None else "OK    " if bool(ok) else "CHECK ") + text
        lines.append(s)
        if verbose:
            print(s)

    files = find_biomass_files(in_dir)
    a = read_biomass_annotation(files["annotation"])
    ref = _utc(a["first_line_time"])
    rep["annotation"] = {k: a[k] for k in ("product_type", "swath", "orbit_pass", "mission_phase", "projection",
                                            "n_lines", "n_samples", "azimuth_time_interval", "range_time_interval",
                                            "first_sample_tau", "carrier_frequency", "prf", "height_model",
                                            "pixel_quantity")}
    orbit, oinfo = read_biomass_orbit(files["orbit"], ref)
    vchk = orbit_velocity_check(orbit)
    rep["orbit"] = {**oinfo, **vchk}
    say(oinfo["ref_frame"].upper() == "EARTH_FIXED", f"orbit frame {oinfo['ref_frame']}, {oinfo['n']} vectors "
        f"every {oinfo['spacing_s']:.3f} s, covers {oinfo['span_s'][0]:.0f}..{oinfo['span_s'][1]:.0f} s around line 0")
    say(vchk["vel_minus_dpos_dt_max"] < 0.05, f"orbit velocities vs d(position)/dt: max {vchk['vel_minus_dpos_dt_max'] * 1e3:.1f} mm/s")
    span = _sec(_utc(a["last_line_time"]), ref)
    say(abs(span - (a["n_lines"] - 1) * a["azimuth_time_interval"]) < 0.5 * a["azimuth_time_interval"],
        f"line timing: {a['n_lines']} lines x {a['azimuth_time_interval'] * 1e3:.6f} ms "
        f"(1/{1 / a['azimuth_time_interval']:.2f} Hz; PRF {a['prf']} Hz) = last line time")
    tau_span = a["last_sample_tau"] - a["first_sample_tau"]
    say(abs(tau_span - (a["n_samples"] - 1) * a["range_time_interval"]) < 0.5 * a["range_time_interval"],
        f"range: near {C / 2 * a['first_sample_tau']:.3f} m, pixel {C / 2 * a['range_time_interval']:.4f} m")

    meta, aux = read_biomass_meta(in_dir, **meta_kw)
    rep["look_side"] = meta["radar_grid"]["look_side"]
    lut = read_biomass_lut(files["lut"], ref, ("geometry", "radiometry", "ionosphereCorrection"))
    la, lo, h = lut["geometry/latitude"], lut["geometry/longitude"], lut["geometry/height"]
    LL = (lut["t_RGC"] / a["azimuth_time_interval"])[:, None] * np.ones((1, la.shape[1]))
    PP = ((lut["tau_RGC"] - a["first_sample_tau"]) / a["range_time_interval"])[None, :] * np.ones((la.shape[0], 1))
    inside = (LL >= 0) & (LL <= a["n_lines"] - 1) & (PP >= 0) & (PP <= a["n_samples"] - 1) & np.isfinite(la)
    idx = np.flatnonzero(inside)
    if idx.size > n_max:
        idx = idx[np.linspace(0, idx.size - 1, n_max).astype(int)]
    rep["lut_grid"] = {"shape": list(la.shape),
                       "line_range": [float(LL[:, 0].min()), float(LL[:, 0].max())],
                       "pixel_range": [float(PP[0].min()), float(PP[0].max())],
                       "line_step": float(np.median(np.diff(LL[:, 0]))), "pixel_step": float(np.median(np.diff(PP[0]))),
                       "height_range_m": [float(np.nanmin(h)), float(np.nanmax(h))]}
    say(True, f"LUT grid {la.shape[0]} x {la.shape[1]} covers lines {LL[0, 0]:.1f}..{LL[-1, 0]:.1f}, pixels "
        f"{PP[0, 0]:.1f}..{PP[0, -1]:.1f} (image 0..{a['n_lines'] - 1}, 0..{a['n_samples'] - 1}); "
        "LUTs must be interpolated on their time axes, not stretched over the image")
    res = {}
    for ov in ("given", "derived"):
        m2, _ = (meta, None) if ov == meta["source"]["orbit_velocity"] else read_biomass_meta(in_dir, orbit_velocity=ov)
        g = SARGeometry.from_meta(m2)
        o = geo2rdr(g, la.ravel()[idx], lo.ravel()[idx], h.ravel()[idx])
        dl = o["line"].ravel() - LL.ravel()[idx]
        dp = o["pixel"].ravel() - PP.ravel()[idx]
        res[ov] = {"dline": _stats(dl), "dpixel": _stats(dp), "dpixel_m": _stats(dp * g.range_pixel_spacing),
                   "dline_m": _stats(dl * (a["azimuth_pixel_spacing"] or 0))}
    rep["lut_grid_fit"] = res
    used = meta["source"]["orbit_velocity"]
    r = res[used]
    say(r["dline"]["rms"] < 0.1 and r["dpixel"]["rms"] < 0.1,
        f"LUT lat/lon/height -> radar ({used} velocities): line rms {r['dline']['rms']:.4f} (max "
        f"{max(abs(r['dline']['min']), abs(r['dline']['max'])):.4f}), pixel rms {r['dpixel']['rms']:.4f} "
        f"({r['dpixel_m']['rms']:.3f} m), {r['dline']['n']} points; with "
        f"{'derived' if used == 'given' else 'given'} velocities line rms "
        f"{res['derived' if used == 'given' else 'given']['dline']['rms']:.4f}")

    if files["abs"]:
        gc = _gcps(files["abs"])
        if gc is not None and len(gc):
            g = SARGeometry.from_meta(meta)
            o = geo2rdr(g, gc[:, 2], gc[:, 3], gc[:, 4])
            dl, dp = o["line"].ravel() - gc[:, 0], o["pixel"].ravel() - gc[:, 1]
            rep["gcps"] = {"dline": _stats(dl), "dpixel": _stats(dp)}
            say(abs(np.median(dl)) < 1 and abs(np.median(dp)) < 1,
                f"GeoTIFF GCPs ({len(gc)}): line {np.median(dl):+.3f} (rms {np.sqrt(np.mean(dl ** 2)):.3f}), "
                f"pixel {np.median(dp):+.3f}; geocode uses the annotation/LUT timing, not the GCPs")

    io = a["ionosphere"]
    fl = a["flags"]
    rs = lut.get("ionosphereCorrection/rangeShifts")
    az = lut.get("ionosphereCorrection/azimuthShifts")
    rep["ionosphere"] = {"annotation": io, "flags": {k: fl.get(k) for k in ("groupDelayCorrectionFlag",
                         "faradayRotationCorrectionFlag", "ionosphericPhaseScreenCorrectionFlag", "autofocusFlag")},
                         "range_shifts_m": _stats(rs) if rs is not None else None,
                         "azimuth_shifts_m": _stats(az) if az is not None else None}
    if rs is not None:
        say(bool(fl.get("groupDelayCorrectionFlag")),
            f"ionospheric range shift {np.nanmedian(rs):.1f} m (min {np.nanmin(rs):.1f}, max {np.nanmax(rs):.1f}); "
            f"group delay correction applied by processor: {fl.get('groupDelayCorrectionFlag')}. "
            + ("Nothing to add in geocoding." if fl.get("groupDelayCorrectionFlag") else
               "NOT applied: expect a range offset of this size (geometry_offsets=(0, shift))."))
    if az is not None:
        med = float(np.nanmedian(az))
        big = abs(med) > (a["azimuth_pixel_spacing"] or 6.7)
        say(None if big else True,
            f"ionospheric azimuth shifts in the LUT: median {med:.1f} m, 5-95% {np.nanpercentile(az, 5):.1f}.."
            f"{np.nanpercentile(az, 95):.1f} m (phase screen correction applied: "
            f"{fl.get('ionosphericPhaseScreenCorrectionFlag')}, autofocus shifts applied: "
            f"{io.get('autofocusShiftsApplied')}). The orbit geometry cannot tell whether the image still "
            "contains this along-track shift; geocode(refine='auto') / check_dem_registration measure it "
            "against the DEM" + (f" (expect about {abs(med) / (a['azimuth_pixel_spacing'] or 6.7):.0f} lines "
                                  "along track if it was not removed)" if big else ""))
    s0, inc = lut.get("radiometry/sigmaNought"), lut.get("geometry/incidenceAngle")
    sl = lut.get("geometry/terrainSlope")
    if s0 is not None and inc is not None and sl is not None:
        ratio = s0 / np.sin(np.radians(inc - sl))
        rep["radiometry"] = {"sigmaNought_over_sin_local_inc": _stats(ratio),
                             "sigmaNought": _stats(s0), "gammaNought": _stats(lut.get("radiometry/gammaNought"))}
        say(abs(np.nanmedian(ratio) - 1) < 0.01,
            f"sigmaNought LUT = sin(incidence - terrain slope) x {np.nanmedian(ratio):.4f}: a power ratio, "
            "so amplitude x sqrt(LUT) gives sigma0 amplitude")
    if dem is not None:
        from polsartools.geocoding.body import EARTH
        from polsartools.geocoding.dem import sample_dem
        k = np.flatnonzero(inside)
        k = k[np.linspace(0, k.size - 1, min(k.size, 5000)).astype(int)]
        hd = sample_dem(dem, la.ravel()[k], lo.ravel()[k], EARTH, dem_vertical=dem_vertical, geoid=geoid)
        dh = np.asarray(hd, float) - h.ravel()[k]
        st = _stats(dh)
        rep["dem_vs_lut_height"] = {"dem": str(dem), "dem_minus_lut_m": st}
        if st is None:
            say(False, f"DEM {dem}: no heights at the LUT points (DEM does not cover the scene?)")
        else:
            inc_m = float(np.nanmedian(lut["geometry/incidenceAngle"])) if "geometry/incidenceAngle" in lut else 33.0
            say(abs(st["median"]) < 5,
                f"DEM {dem} (ellipsoidal, as geocode uses it) - LUT height: median {st['median']:+.1f} m "
                f"(5-95% {np.nanpercentile(dh, 5):+.1f}..{np.nanpercentile(dh, 95):+.1f})"
                + ("" if abs(st["median"]) < 5 else
                   f"; a height error moves geocoded pixels by ~{abs(st['median']) / np.tan(np.radians(inc_m)):.0f} m "
                   "across track (equivalent slant range "
                   f"{-st['median'] * np.cos(np.radians(inc_m)):+.0f} m). Is the geoid grid installed / "
                   "dem_vertical right?"))
    rep["lines"] = lines
    rep["n_check"] = sum(s.startswith("CHECK") for s in lines)
    rep["n_note"] = sum(s.startswith("NOTE") for s in lines)
    if out_json:
        with open(out_json, "w") as f:
            json.dump(rep, f, indent=2, default=float)
    return rep
