"""Sentinel-1 GRD (SAFE, IW / EW) -> calibrated, noise-removed C2 (C11, C22) + polsartools.json.

Reads the measurement TIFFs (uint16 amplitude, ground range) block by block with GDAL, calibrates to
sigma0 / beta0 / gamma0 with ESA's LUTs, removes thermal noise (range LUT x azimuth LUT, IPF >= 2.9
layout, older single noise LUT also read), multilooks (optional) and runs the blocks in parallel.
The geometry is the GRD's own: zero-Doppler azimuth time per line, ground range per pixel mapped to
slant range with ESA's ground-to-slant (grsr) polynomials, which are given about once a second and
interpolated linearly in azimuth time. The output carries polsartools.json (precise orbit, radar grid,
ESA geolocation grid), so it goes straight to ``pst.geocode`` (DEM + orbit, no GCP warp).

What the real product showed (S1A IW GRDH 1SDV, 2025-11-07, descending, IPF 004.00):

* 25534 samples x 16749 lines, 10 m ground range spacing, line interval 1.4926 ms;
* 28 coordinateConversion records (one per second). Taking one polynomial for the whole slice would
  be wrong by up to about 150 m of slant range (the polynomials follow the terrain height used by
  the processor), so they are interpolated in time; gr0 = 0;
* calibration vectors every 670 lines (the last ones past the image end), every 40 pixels;
* noise: 26 range vectors (every 670 lines), the range LUT steps at the IW1/IW2 and IW2/IW3 sample
  boundaries (8468|8469, 17278|17279); one azimuth vector per swath, each over its sample range;
* the measurement TIFF stores the image before its IFD (the IFD is at the end of the file), so the
  first 2 MB carry about 39 image lines and no header: read the full file with GDAL;
* border pixels are 0 (IPF border-noise removal): DN = 0 is treated as no data.
"""
from __future__ import annotations

import glob
import os
import re
import xml.etree.ElementTree as ET

import numpy as np
from osgeo import gdal

from polsartools.utils.utils import time_it

gdal.UseExceptions()

C = 299792458.0
_LUT_KEY = {"sigma0": "sigma0", "beta0": "beta0", "gamma0": "gamma0"}
_GRD_RE = re.compile(r"^(s1[a-d])-(iw|ew|s[1-6])-grd-(hh|hv|vh|vv)-(\d{8}t\d{6})-(\d{8}t\d{6})-(\d{6})-([0-9a-f]{6})-(\d{3})",
                     re.I)
_ORDER = ("HH", "VV", "HV", "VH")


# ----------------------------------------------------------------------------- files / annotation
def find_s1_grd_files(in_dir):
    """Locate annotation / calibration / noise / measurement files of a Sentinel-1 GRD SAFE.
    -> {"safe", "mission", "mode", "pols", "files": {"VV": {"ann", "cal", "noise", "tiff"}, ...}}"""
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
    out, mission, mode = {}, None, None
    for ann in sorted(glob.glob(os.path.join(p, "annotation", "*.xml"))):
        name = os.path.basename(ann)
        m = _GRD_RE.match(name)
        if not m:
            continue
        mission, mode = mission or m.group(1).upper(), mode or m.group(2).upper()
        stem = os.path.splitext(name)[0]
        rec = {"ann": ann,
               "cal": os.path.join(p, "annotation", "calibration", "calibration-" + name),
               "noise": os.path.join(p, "annotation", "calibration", "noise-" + name), "tiff": None}
        for ext in (".tiff", ".tif"):
            f = os.path.join(p, "measurement", stem + ext)
            if os.path.isfile(f):
                rec["tiff"] = f
                break
        for k in ("cal", "noise"):
            if not os.path.isfile(rec[k]):
                rec[k] = None
        out[m.group(3).upper()] = rec
    if not out:
        if glob.glob(os.path.join(p, "annotation", "s1*-slc-*.xml")):
            raise ValueError("this is an SLC product: use import_s1_slc")
        raise FileNotFoundError(f"{p}: no GRD annotation files (s1?-iw-grd-*.xml)")
    pols = sorted(out, key=_ORDER.index)
    return {"safe": p, "mission": mission, "mode": mode, "pols": pols, "files": out}


def read_grd_annotation(path):
    """GRD annotation -> read_annotation() dict + "srgr" (ground-to-slant table) + "gr_spacing"."""
    from polsartools.sensors.s1_meta import _floats, _t64, read_annotation
    d = read_annotation(path)
    r = ET.parse(path).getroot()
    if (d.get("product_type") or "").upper() != "GRD":
        raise ValueError(f"{os.path.basename(path)}: productType {d.get('product_type')} (expected GRD)")
    times, sr0, srgr, gr0, grsr = [], [], [], [], []
    for c in r.iter("coordinateConversion"):
        if c.find("grsrCoefficients") is None:
            continue
        times.append(_t64(c.findtext("azimuthTime")))
        sr0.append(float(c.findtext("sr0")))
        gr0.append(float(c.findtext("gr0")))
        srgr.append(_floats(c.findtext("srgrCoefficients")))
        grsr.append(_floats(c.findtext("grsrCoefficients")))
    if not times:
        raise ValueError(f"{os.path.basename(path)}: no coordinateConversion (ground-to-slant) records")
    n = max(len(g) for g in grsr)
    grsr = np.array([np.pad(g, (0, n - len(g))) for g in grsr])
    d["srgr"] = {"times": np.array(times, "datetime64[ns]"), "sr0": np.array(sr0), "gr0": np.array(gr0),
                 "grsr": grsr, "srgr": [np.asarray(s) for s in srgr]}
    d["gr_spacing"] = d["range_spacing"]
    return d


def grd_geometry(ann, orbit, look_side="right", r0=0, c0=0, n_lines=None, n_cols=None):
    """SARGeometry of the GRD image (or of a window [r0, r0+n_lines) x [c0, c0+n_cols) of it)."""
    from polsartools.geocoding.body import EARTH
    from polsartools.geocoding.geometry import SARGeometry
    from polsartools.sensors.s1_meta import _sec
    sg = ann["srgr"]
    gr0 = sg["gr0"]
    coeffs = sg["grsr"].copy()
    if np.ptp(gr0) > 1e-6:      # bring every polynomial to the same origin (gr0[0])
        for k in range(len(gr0)):
            coeffs[k] = _shift_poly(coeffs[k], gr0[0] - gr0[k])
    t_first = _sec(ann["first_line_time"], orbit.ref_time) + r0 * ann["dt"]
    ts = np.array([_sec(t, orbit.ref_time) for t in sg["times"]]) - t_first
    g = SARGeometry(orbit, t_first, ann["dt"], 0.0, ann["gr_spacing"],
                    int(n_lines or ann["n_lines"]), int(n_cols or ann["n_samples"]), ann["wavelength"],
                    look_side, False, srgr_coeffs=coeffs, srgr_origin=float(gr0[0]) - c0 * ann["gr_spacing"],
                    srgr_times=ts, body=EARTH)
    g.near_range = float(g.pixel_to_range(np.array([0.0]), np.array([0.0]))[0])
    return g


def _shift_poly(c, d):
    """Coefficients of p(x + d) given those of p(x)."""
    out = np.zeros(len(c))
    P = np.polynomial.polynomial
    for k, ck in enumerate(c):
        out[:k + 1] += ck * P.polypow([d, 1.0], k)[:k + 1]
    return out


def grd_tie_points(ann, r0=0, c0=0):
    """ESA geolocation grid: columns line, pixel, lat, lon, height, slant_range, incidence (window coords).
    The line comes from the grid's azimuth time (the grid's own line numbers are rounded to whole lines:
    up to 0.18 line = 1.8 m off on the real product)."""
    from polsartools.sensors.s1_meta import _sec
    t0 = ann["first_line_time"]
    return np.array([(_sec(t, t0) / ann["dt"] - r0, p - c0, lat, lon, h, 0.5 * C * srt, inc)
                     for (t, srt, _l, p, lat, lon, h, inc) in ann["geogrid"]], float)


# ----------------------------------------------------------------------------- noise / calibration
def read_grd_noise(path):
    """noise XML -> range vectors + azimuth blocks (with their sample ranges)."""
    from polsartools.sensors.s1_meta import read_noise
    n = read_noise(path)
    al = ET.parse(path).getroot().find("noiseAzimuthVectorList")
    if al is not None:
        for b, v in zip(n["azimuth"], al):
            b["swath"] = v.findtext("swath")
    return n


def subswath_bounds(noise):
    """Sub-swath sample ranges of the GRD (from the noise azimuth blocks): [{swath, lines, samples}]."""
    return [{"swath": b.get("swath"), "lines": [b["first_line"], b["last_line"]],
             "samples": [b["first_sample"], b["last_sample"]]} for b in noise["azimuth"]]


def _interp_table(lines, pixels, tab, rr, cc):
    """Bilinear interpolation of a (lines x pixels) LUT at rows rr x cols cc (clamped)."""
    from polsartools.sensors.s1_slc import _bracket
    a0, a1, aw = _bracket(lines, rr)
    t = tab[a0] * (1 - aw)[:, None] + tab[a1] * aw[:, None]
    b0, b1, bw = _bracket(pixels, cc)
    return t[:, b0] * (1 - bw)[None, :] + t[:, b1] * bw[None, :]


def _azimuth_noise(blocks, rr, cc):
    f = np.ones((len(rr), len(cc)))
    for b in blocks:
        mr = (rr >= b["first_line"]) & (rr <= b["last_line"])
        mc = (cc >= b["first_sample"]) & (cc <= b["last_sample"])
        if mr.any() and mc.any():
            v = np.interp(rr[mr], b["lines"], b["lut"])
            f[np.ix_(mr, mc)] = v[:, None]
    return f


def _read_rows(tiff, r0, r1, c0, c1):
    ds = gdal.Open(tiff)
    a = ds.GetRasterBand(1).ReadAsArray(int(c0), int(r0), int(c1 - c0), int(r1 - r0))
    ds = None
    return a


def _block_task(job):
    """One block of lines [b0, b1) x [c0, c1) of the GRD image -> calibrated (noise-removed) C11 / C22."""
    (b0, b1, c0, c1, pjobs, azlks, rglks, min_frac, inc_grid, mask) = job
    from polsartools.sensors.s1_slc import _interp_coarse, _polygon_mask
    rr = np.arange(b0, b1, dtype=float)
    cc = np.arange(c0, c1, dtype=float)
    rows, cols = (b1 - b0) // azlks, (c1 - c0) // rglks
    m_in = None if mask is None else _polygon_mask(mask, b0, b1, c0, c1).astype(bool)
    out = {"key": b0, "c": []}
    for pj in pjobs:
        dn = _read_rows(pj["tiff"], b0, b1, c0, c1).astype(np.float64)
        valid = dn > 0
        p = dn * dn
        if pj["noise"] is not None:
            nz = pj["noise"]
            N = _interp_table(nz["lines"], nz["pixels"], nz["lut"], rr, cc)
            if nz["azimuth"]:
                N *= _azimuth_noise(nz["azimuth"], rr, cc)
            p = np.maximum(p - pj["noise_scale"] * N, 0.0)
        A = _interp_table(pj["cal"]["lines"], pj["cal"]["pixels"], pj["cal"]["tab"], rr, cc)
        v = p / (A * A)
        if m_in is not None:
            valid &= m_in
        v[~valid] = np.nan
        out["c"].append(_multilook(v, azlks, rglks, min_frac, rows, cols))
    if inc_grid is not None:
        out["inc"] = _interp_coarse(inc_grid, b0, rows, azlks, c0, cols, rglks)
    return out


def _multilook(v, az, rg, min_frac, rows, cols):
    if az == 1 and rg == 1:
        return v.astype(np.float32)
    v = v[:rows * az, :cols * rg].reshape(rows, az, cols, rg)
    ok = np.isfinite(v)
    n = ok.sum(axis=(1, 3))
    s = np.where(ok, v, 0.0).sum(axis=(1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        m = s / n
    m[n < min_frac * az * rg] = np.nan
    return m.astype(np.float32)


# ----------------------------------------------------------------------------- metadata
def build_s1_grd_meta(files, ann, orbit, orbit_info, win, side, extra_notes=()):
    from polsartools.meta.sidecar import new_meta
    from polsartools.sensors.s1_meta import read_manifest
    r0, r1, c0, c1 = win
    geom = grd_geometry(ann, orbit, side, r0, c0, r1 - r0, c1 - c0)
    man = read_manifest(files["safe"])
    tp = grd_tie_points(ann, r0, c0)
    incs = np.array([g[7] for g in ann["geogrid"]])
    notes = list(extra_notes)
    if side != "right":
        notes.append("CHECK: left-looking geometry from the orbit (Sentinel-1 is right-looking)")
    meta = new_meta(r1 - r0, c1 - c0, sensor=f"{ann['mission']} {files['mode']} GRD", geometry_status="full")
    meta.update(geom.to_meta())
    meta["radar_grid"].update({
        "timing_source": "annotation productFirstLineUtcTime + azimuthTimeInterval (zero Doppler)",
        "line_time_ordering": "Increasing",
        "geometry_note": ("ground range: slant range from ESA's ground-to-slant (grsr) polynomials, "
                          "interpolated linearly in azimuth time between the coordinateConversion records"),
        "incidence_near_deg": float(incs.min()), "incidence_far_deg": float(incs.max()),
        "grd_window": {"row0": int(r0), "col0": int(c0), "rows": int(r1 - r0), "cols": int(c1 - c0),
                       "full_rows": int(ann["n_lines"]), "full_cols": int(ann["n_samples"])},
    })
    meta["source"] = {
        "sensor": ann["mission"], "mode": files["mode"], "product_type": "GRD",
        "safe": os.path.basename(files["safe"]), "product_dir": files["safe"], "pass_direction": ann["pass"],
        "look_side": side, "polarizations": files["pols"], "absolute_orbit": ann["abs_orbit"],
        "relative_orbit": man.get("relative_orbit"), "ipf_version": man.get("ipf_version"),
        "timeliness": man.get("timeliness"), "product_class": man.get("product_class"),
        "start": str(ann["start"]) + "Z", "stop": str(ann["stop"]) + "Z",
        "orbit": {k: v for k, v in orbit_info.items() if k != "errors"},
        "processing": ann.get("processing"), "notes": notes,
    }
    meta["geolocation"] = {"tie_points": "aux:tie_points",
                           "tie_point_columns": ["line", "pixel", "lat", "lon", "height", "slant_range", "incidence"],
                           "tie_point_note": "ESA geolocation grid (GRD line / pixel; heights given)",
                           "footprint": man.get("footprint")}
    return meta, {"tie_points": tp}


def check_s1_grd_geolocation(in_dir, orbit="auto", orbit_dir=None, pol=None, out_json=None, verbose=True,
                             compare_annotation=True):
    """Geometry check of a GRD: ESA's geolocation grid (lat, lon, height -> line, pixel and slant-range
    time) against our geometry (orbit + interpolated ground-to-slant polynomials), with the chosen orbit
    and with the annotation orbit. Also: the error of using one polynomial for the whole slice."""
    import json
    from polsartools.geocoding.rangedoppler import geo2rdr
    from polsartools.sensors.s1_meta import _stats, look_side_from_orbit, make_orbit, _sec
    files = find_s1_grd_files(in_dir)
    pol = (pol or files["pols"][0]).upper()
    ann = read_grd_annotation(files["files"][pol]["ann"])
    rep = {"safe": files["safe"], "pol": pol, "mode": files["mode"],
           "grid": {"lines": ann["n_lines"], "samples": ann["n_samples"], "dt": ann["dt"],
                    "ground_spacing": ann["gr_spacing"], "azimuth_spacing": ann["azimuth_spacing"]},
           "coordinate_conversions": int(len(ann["srgr"]["times"])),
           "measurement": bool(files["files"][pol]["tiff"])}
    verdict = []

    def flag(ok, text):
        verdict.append(("[OK]   " if ok else "[CHECK] ") + text)

    tp = grd_tie_points(ann)
    runs = [("orbit", orbit)]
    if compare_annotation and not (isinstance(orbit, str) and orbit.lower() == "annotation"):
        runs.append(("annotation", "annotation"))
    for tag, orb in runs:
        o, info = make_orbit(ann, orb, orbit_dir, verbose=verbose)
        rep[f"{tag}_info"] = dict(info)
        gg = ann["geogrid"][len(ann["geogrid"]) // 2]
        side = look_side_from_orbit(o, _sec(gg[0], o.ref_time), gg[4], gg[5])
        geom = grd_geometry(ann, o, side)
        out = geo2rdr(geom, tp[None, :, 2], tp[None, :, 3], tp[None, :, 4])
        dl = np.ravel(out["line"]) - tp[:, 0]
        dp = np.ravel(out["pixel"]) - tp[:, 1]
        az_m = dl * ann["azimuth_spacing"]
        gr_m = dp * ann["gr_spacing"]
        rep[f"{tag}_grid_residual"] = {"line": _stats(dl), "pixel": _stats(dp), "azimuth_m": _stats(az_m),
                                       "ground_range_m": _stats(gr_m)}
        flag(np.nanmax(np.abs(az_m)) < 5 and np.nanmax(np.abs(gr_m)) < 5,
             f"{tag} ({info.get('kind')}): ESA geolocation grid vs our geometry: azimuth median "
             f"{np.nanmedian(az_m):+.2f} m (max |{np.nanmax(np.abs(az_m)):.2f}|), ground range median "
             f"{np.nanmedian(gr_m):+.2f} m (max |{np.nanmax(np.abs(gr_m)):.2f}|)")
        if tag == "orbit":
            # polynomial alone: slant range of the grid pixels vs ESA's slant-range time
            R = geom.pixel_to_range(tp[:, 1], tp[:, 0])
            dR = R - tp[:, 5]
            rep["grsr_vs_grid_slant_range_m"] = _stats(dR)
            flag(np.nanmax(np.abs(dR)) < 3.0, f"ground-to-slant polynomials (time-interpolated) vs ESA grid "
                 f"slant range: max |{np.nanmax(np.abs(dR)):.2f}| m")
            one = grd_geometry(dict(ann, srgr=dict(ann["srgr"], grsr=ann["srgr"]["grsr"][len(ann["srgr"]["grsr"]) // 2:][:1],
                                                   times=ann["srgr"]["times"][len(ann["srgr"]["times"]) // 2:][:1],
                                                   gr0=ann["srgr"]["gr0"][:1])), o, side)
            d1 = one.pixel_to_range(tp[:, 1], tp[:, 0]) - tp[:, 5]
            rep["single_polynomial_slant_range_error_m"] = _stats(d1)
            if "eof_minus_annotation_m" in info:
                rep["eof_minus_annotation_m"] = info["eof_minus_annotation_m"]
                flag(info["eof_minus_annotation_m"]["max"] < 20,
                     f"{info.get('kind')} vs annotation orbit: max {info['eof_minus_annotation_m']['max']:.2f} m")
    for p in files["pols"]:
        f = files["files"][p]
        if f["cal"] is None or f["noise"] is None:
            flag(False, f"{p}: calibration / noise XML missing")
        if f["tiff"] is None:
            flag(False, f"{p}: measurement TIFF missing")
    rep["verdict"] = verdict
    if verbose:
        print("\n".join(verdict))
    if out_json:
        with open(out_json, "w") as f:
            json.dump(rep, f, indent=2, default=str)
    return rep


# ----------------------------------------------------------------------------- reader
@time_it
def import_s1_grd(in_dir, mat='C2', bsc='sigma0', azlks=1, rglks=1, noise_removal=True, pols=None,
                  clip=None, clip_crs=None, clip_mode='crop', orbit='auto', orbit_dir=None, orbit_sources=None,
                  inc=True, fmt='tif', cog=False, ovr=[2, 4, 8, 16], comp=False, out_dir=None,
                  block_lines=None, max_workers=None, executor=None, verbose=True, progress_callback=None):
    """
    Sentinel-1 GRD (.SAFE, IW or EW) -> calibrated, noise-removed C2 (C11, C22) ready for pst.geocode.

    Calibrates the detected amplitudes with ESA's LUTs (|DN|^2 / A^2), removes thermal noise
    (range x azimuth noise LUTs), optionally multilooks, and writes polsartools.json with a precise
    orbit (downloaded automatically) and the GRD's ground-to-slant polynomials, so the output is
    geocoded with the DEM and the orbit (``pst.geocode``), not by GCP warping.

    GRD holds detected intensities only, so C2 has the diagonal terms C11 (co-pol VV/HH) and C22
    (cross-pol VH/HV); there is no C12 (no phase). Single-pol products give C11 only.

    Examples
    --------
    >>> c2 = import_s1_grd("S1A_IW_GRDH_1SDV_....SAFE")              # sigma0, noise removed, 10 m
    >>> import_s1_grd(safe, bsc="gamma0", azlks=2, rglks=2)            # ellipsoid gamma0, 20 m
    >>> import_s1_grd(safe, clip=(80.9, 15.6, 81.3, 16.0))            # lon/lat bbox (EPSG:4326)
    >>> pst.geocode(c2, dem="COP30", spacing=20)

    Parameters
    ----------
    in_dir : the .SAFE folder (unzipped), or a folder holding one .SAFE.
    mat : 'C2' (default; C11 / C22 intensities).
    bsc : 'sigma0' (default), 'beta0' or 'gamma0' (ellipsoid gamma0, ESA's gamma LUT; terrain-flattened
        gamma0 is the separate RTC step).
    azlks, rglks : looks (default 1 x 1: the GRD's 10 m pixels; GRDH is already about 4.4 looks).
    noise_removal : subtract ESA's thermal noise from C11 / C22 (default True; negatives set to 0).
    pols : default all.  clip, clip_crs, clip_mode : as in import_s1_slc (bbox or vector file; 'crop' or
        'mask'); only the needed lines and samples are read.
    orbit : 'auto' (default: cache, then POEORB / RESORB from the S1orbits GitHub mirror, ASF's open S3
        bucket, ESA STEP; else a warning and the annotation orbit), 'annotation', or a path to an .EOF.
    orbit_dir, orbit_sources : as in import_s1_slc.
    inc : write the ellipsoid incidence angle <out>/C2/inc.tif (default True).
    fmt, cog, ovr, comp : output format options.  out_dir : default the .SAFE folder (-> <out_dir>/C2).
    block_lines, max_workers, executor : parallel processing (as in import_s1_slc).
    """
    from polsartools.geocoding.parallel import run_tasks
    from polsartools.meta.history import propagate
    from polsartools.sensors import s1_meta as M
    from polsartools.sensors.s1_slc import _coarse_grid, _create

    if mat != 'C2':
        raise ValueError("Sentinel-1 GRD holds intensities only: mat='C2' (C11, C22)")
    if bsc not in _LUT_KEY:
        raise ValueError("bsc must be 'sigma0', 'beta0' or 'gamma0'")
    if clip_mode not in ('crop', 'mask'):
        raise ValueError("clip_mode must be 'crop' or 'mask'")
    files = find_s1_grd_files(in_dir)
    use = [p.upper() for p in (pols or files["pols"])]
    for p in use:
        if p not in files["pols"]:
            raise ValueError(f"polarisation {p} not in the product ({files['pols']})")
    use = sorted(use, key=_ORDER.index)
    if len(use) > 2:
        raise ValueError(f"at most two polarisations, got {use}")
    for p in use:
        f = files["files"][p]
        if f["tiff"] is None:
            raise FileNotFoundError(f"{p}: measurement TIFF missing")
        if f["cal"] is None:
            raise FileNotFoundError(f"{p}: calibration XML missing")
    ann = read_grd_annotation(files["files"][use[0]]["ann"])
    if verbose:
        print(f"Detected {ann['mission']} {files['mode']} GRD {use} {ann['pass']} {str(ann['start'])[:19]}; "
              f"{ann['n_lines']} x {ann['n_samples']} at {ann['gr_spacing']:g} m")
    for p in use[1:]:
        a2 = read_grd_annotation(files["files"][p]["ann"])
        if (a2["n_lines"], a2["n_samples"], a2["first_line_time"]) != \
                (ann["n_lines"], ann["n_samples"], ann["first_line_time"]):
            raise ValueError(f"{use[0]} and {p} grids differ")
    orbit_obj, orbit_info = M.make_orbit(ann, orbit, orbit_dir, orbit_sources or M.ORBIT_SOURCES, verbose=verbose)
    gg = ann["geogrid"][len(ann["geogrid"]) // 2]
    side = M.look_side_from_orbit(orbit_obj, M._sec(gg[0], orbit_obj.ref_time), gg[4], gg[5])
    geom_full = grd_geometry(ann, orbit_obj, side)
    hts = ann["terrain_heights"] or [0.0]
    h_mean = float(np.mean(hts))

    win = (0, ann["n_lines"], 0, ann["n_samples"])
    rings = None
    if clip is not None:
        rings = M.clip_to_lonlat_polygon(clip, clip_crs)
        w = M.clip_window(geom_full, rings, heights=(min(hts) - 300.0, max(hts) + 1500.0))
        if w is None:
            raise ValueError("clip area is outside the product")
        win = w
    azlks, rglks = int(azlks), int(rglks)
    r0, r1, c0, c1 = win
    rows, cols = (r1 - r0) // azlks, (c1 - c0) // rglks
    r1, c1 = r0 + rows * azlks, c0 + cols * rglks
    win = (r0, r1, c0, c1)
    geom = grd_geometry(ann, orbit_obj, side, r0, c0, r1 - r0, c1 - c0)

    pjobs = []
    sub_bounds = None
    for p in use:
        f = files["files"][p]
        cal = M.read_calibration(f["cal"])
        tab = np.ascontiguousarray(cal[_LUT_KEY[bsc]], np.float64)
        nz = None
        if f["noise"] is not None and p == use[0]:
            sub_bounds = subswath_bounds(read_grd_noise(f["noise"]))
        if noise_removal:
            if f["noise"] is None:
                print(f"WARNING: {p}: noise XML missing, thermal noise not removed")
            else:
                n = read_grd_noise(f["noise"])
                nz = {"lines": n["range"]["lines"], "pixels": n["range"]["pixels"],
                      "lut": np.ascontiguousarray(n["range"]["lut"], np.float64), "azimuth": n["azimuth"]}
        pjobs.append({"pol": p, "tiff": f["tiff"], "cal": {"lines": cal["lines"], "pixels": cal["pixels"],
                                                          "tab": tab}, "noise": nz, "noise_scale": 1.0})

    inc_grid = mask = None
    if inc or (rings is not None and clip_mode == 'mask'):
        cg = _coarse_grid(geom, r1 - r0, c1 - c0, height=h_mean)
        cg_r, cg_c = cg["r"] + r0, cg["c"] + c0
        if inc:
            inc_grid = {"r": cg_r, "c": cg_c, "v": cg["inc"]}
        if rings is not None and clip_mode == 'mask':
            mask = {"r": cg_r, "c": cg_c, "lat": cg["lat"], "lon": cg["lon"], "rings": rings}

    out_dir = files["safe"] if out_dir is None else out_dir
    folder = os.path.join(out_dir, mat)
    os.makedirs(folder, exist_ok=True)
    ext = 'bin' if fmt == 'bin' else 'tif'
    names = ['C11', 'C22'][:len(use)]
    for stale in ('C12_real', 'C12_imag'):          # left over from an SLC import into the same folder
        for e in ('tif', 'bin', 'hdr'):
            fp = os.path.join(folder, f'{stale}.{e}')
            if os.path.exists(fp):
                os.remove(fp)
    sinks = {"c": [_create(os.path.join(folder, f'{n}.{ext}'), rows, cols, gdal.GDT_Float32, fmt, cog, comp)
                   for n in names]}
    if inc_grid is not None:
        sinks["inc"] = [_create(os.path.join(folder, f'inc.{ext}'), rows, cols, gdal.GDT_Float32, fmt, cog, comp)]
    bl = block_lines or max(azlks, int(4e6 // max(c1 - c0, 1)))
    bl = max(azlks, (bl // azlks) * azlks)
    jobs = [((b0, min(r1, b0 + bl), c0, c1, pjobs, azlks, rglks, 0.5, inc_grid, mask),)
            for b0 in range(r0, r1, bl)]
    if verbose:
        print(f"S1 GRD {mat} {bsc}: {azlks}x{rglks} looks -> {rows} x {cols}, {len(jobs)} blocks; thermal noise "
              f"{'removed' if noise_removal else 'not removed'}; orbit {orbit_info.get('kind')}")

    def write(res):
        k = (res["key"] - r0) // azlks
        for ds, a in zip(sinks["c"], res["c"]):
            ds.GetRasterBand(1).WriteArray(a, 0, k)
        if "inc" in res and "inc" in sinks:
            sinks["inc"][0].GetRasterBand(1).WriteArray(res["inc"], 0, k)

    run_tasks(_block_task, jobs, write, max_workers=max_workers, executor=executor, desc="calibrate",
              verbose=verbose, progress_callback=progress_callback)
    for name in list(sinks):
        for i in range(len(sinks[name])):
            if fmt != 'bin':
                sinks[name][i].GetRasterBand(1).SetNoDataValue(float("nan"))
            if cog and fmt != 'bin':
                sinks[name][i].BuildOverviews("NEAREST", list(ovr))
            sinks[name][i].FlushCache()
            sinks[name][i] = None
    sinks.clear()
    outs = []
    for k in names + (['inc'] if inc_grid is not None else []):
        f = os.path.join(folder, f'{k}.{ext}')
        if os.path.exists(f):
            outs.append(f)
            print(f"Saved file: {f}")
    with open(os.path.join(folder, 'config.txt'), 'w') as f:
        f.write('Nrow\n%d\n---------\nNcol\n%d\n---------\nPolarCase\nmonostatic\n---------\nPolarType\n%s'
                % (rows, cols, 'pp1' if len(use) == 2 else 'single'))

    try:
        notes = []
        if orbit_info.get("kind") == "annotation":
            notes.append("annotation orbit used (no POEORB / RESORB)")
        meta, aux = build_s1_grd_meta(files, ann, orbit_obj, orbit_info, win, side, notes)
        meta["calibration"] = {"applied": True, "bsc": bsc, "lut": f"ESA calibration {_LUT_KEY[bsc]} LUT",
                               "value": f"{bsc} = DN^2 / A_{bsc}^2" + (" - noise / A^2" if noise_removal else ""),
                               "thermal_noise_removed": bool(noise_removal),
                               "negative_after_noise_removal": "set to 0",
                               "polarisations": {"C11": use[0], "C22": use[1] if len(use) > 1 else None},
                               "terms": "diagonal only (detected GRD: no C12)",
                               "gamma0_note": "ellipsoid gamma0 (sigma0 / cos ellipsoid incidence)"
                               if bsc == "gamma0" else None}
        meta["source"]["subswath_bounds"] = sub_bounds
        meta["source"]["clip"] = None if clip is None else {"clip": str(clip), "clip_crs": clip_crs,
                                                              "mode": clip_mode}
        propagate([files["files"][use[0]]["ann"]], outs, effect={"kind": "multilook", "azlks": azlks, "rglks": rglks},
                  step="import_s1_grd", meta_override=meta, aux_override=aux,
                  extra={"params": {"mat": mat, "bsc": bsc, "azlks": azlks, "rglks": rglks,
                                    "noise_removal": bool(noise_removal), "pols": use,
                                    "orbit": orbit_info.get("kind"), "clip": None if clip is None else str(clip)}})
        for n in meta["source"]["notes"]:
            print("S1 GRD geometry:", n)
    except Exception as e:
        print(f"Warning: Sentinel-1 GRD geometry metadata not written ({e}); pst.geocode will not work on this folder")
    return folder
