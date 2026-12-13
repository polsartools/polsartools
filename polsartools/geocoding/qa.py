"""Geocoding quality checks that use the image itself.

``check_dem_registration``: correlate a geocoded backscatter image with a radar
image simulated from the DEM (local incidence angle written by ``geocode``). A
constant shift means the geometry (timing, range, orbit frame such as lunar ME vs
PA, or a DEM in another frame) is off; the shift is also given along track and
across track, with the matching timing / slant-range correction.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
from osgeo import gdal

gdal.UseExceptions()

_PREFERRED = ("T11", "C11", "span", "s11", "Span", "HH", "hh")


def _pick_image(geo_dir):
    files = sorted(glob.glob(os.path.join(geo_dir, "*.tif")) + glob.glob(os.path.join(geo_dir, "*.bin")))
    skip = ("local_incidence_angle", "incidence_angle_ellipsoid", "layover_shadow_mask", "dem_height_ellipsoid")
    files = [f for f in files if os.path.splitext(os.path.basename(f))[0] not in skip]
    for p in _PREFERRED:
        for f in files:
            if os.path.splitext(os.path.basename(f))[0] == p:
                return f
    if not files:
        raise FileNotFoundError(f"no geocoded image in {geo_dir}")
    return files[0]


def _highpass(a, sigma):
    """High-pass, unit variance, and a weight that tapers to 0 at the data edges:
    the edges of the valid area are the same in the image and the simulation and
    would otherwise pull the correlation peak towards zero shift."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    m = np.isfinite(a)
    a0 = np.where(m, a, 0.0)
    w = gaussian_filter(m.astype(float), sigma)
    lp = gaussian_filter(a0, sigma) / np.maximum(w, 1e-6)
    taper = np.clip(distance_transform_edt(m) / (3.0 * sigma), 0.0, 1.0)
    taper = 0.5 - 0.5 * np.cos(np.pi * taper)
    hp = np.where(m, a0 - lp, 0.0)
    s = np.std(hp[taper > 0.5]) if (taper > 0.5).any() else 1.0
    return hp / (s or 1.0) * taper, taper


def estimate_shift(img, ref, max_shift_px=None, sigma=3.0, ref_margin=None):
    """Shift (dx, dy) in pixels such that img(x, y) ~ ref(x - dx, y - dy).

    Phase correlation of high-passed, NaN-masked, edge-tapered arrays, with a
    parabolic sub-pixel peak. Returns (dx, dy, peak_ratio): peak / second-highest
    local maximum outside the peak (> ~1.5 is a clear match).

    ref_margin: pixels removed from the edges of ``ref``'s valid area (default
    ``max_shift_px``). When image and reference share the same valid area (both made
    with the same lookup table) the shared edges would otherwise pull the peak
    towards zero shift."""
    from scipy.ndimage import binary_erosion, maximum_filter
    ref = np.array(ref, float)
    margin = int(np.ceil(max_shift_px if ref_margin is None else ref_margin or 0))
    if margin > 0:
        from scipy.ndimage import binary_fill_holes
        m = binary_fill_holes(np.isfinite(ref))      # outer footprint only, keep inner holes
        lim = int(0.25 * min(ref.shape))
        m = binary_erosion(m, iterations=min(margin, max(lim, 1)), border_value=0)
        ref[~m] = np.nan
    a, ma = _highpass(np.asarray(img, float), sigma)
    b, mb = _highpass(ref, sigma)
    H, W = a.shape
    sh = (2 * H, 2 * W)
    # phase correlation (whitened cross-power spectrum): a plain cross-correlation is
    # dominated by broad terrain features whose apparent position is biased towards
    # zero shift (measured: 75-85 % of the true shift on a synthetic lunar scene)
    X = np.fft.fft2(a, sh) * np.conj(np.fft.fft2(b, sh))
    mag = np.abs(X)
    F = X / (mag + 1e-3 * mag.max())
    cc = np.fft.fftshift(np.fft.ifft2(F).real)
    cy, cx = H, W
    if max_shift_px:
        r = int(max_shift_px)
        win = np.full(cc.shape, -np.inf)
        win[max(cy - r, 0):cy + r + 1, max(cx - r, 0):cx + r + 1] = \
            cc[max(cy - r, 0):cy + r + 1, max(cx - r, 0):cx + r + 1]
        cc = win
    iy, ix = np.unravel_index(np.argmax(cc), cc.shape)
    peak = cc[iy, ix]
    loc = (cc == maximum_filter(cc, size=7)) & np.isfinite(cc)
    yy, xx = np.nonzero(loc)
    far = (np.abs(yy - iy) > 3) | (np.abs(xx - ix) > 3)
    second = np.max(cc[yy[far], xx[far]]) if far.any() else 0.0
    ratio = float(peak / second) if second > 0 else float("inf")
    # sub-pixel: the correlation upsampled x20 around the peak by a matrix DFT
    # (parabola fits on a sharp phase-correlation peak are biased to whole pixels)
    N, M = sh
    up = 20
    d = np.arange(-1.5, 1.5 + 1e-9, 1.0 / up)
    ys, xs = (iy - cy) + d, (ix - cx) + d
    ky, kx = np.fft.fftfreq(N) * N, np.fft.fftfreq(M) * M
    Ey = np.exp(2j * np.pi * np.outer(ys, ky) / N)
    Ex = np.exp(2j * np.pi * np.outer(kx, xs) / M)
    cu = (Ey @ F @ Ex).real
    u, v = np.unravel_index(np.argmax(cu), cu.shape)
    return float(xs[v]), float(ys[u]), ratio



def _ground_track(meta, crs_wkt):
    """Unit along-track and across-track (towards the look side) vectors in map x/y,
    ground speed, and the scene-centre incidence angle."""
    from pyproj import CRS, Transformer
    from .geometry import SARGeometry
    geom = SARGeometry.from_meta(meta)
    tm = 0.5 * (geom.first_line_time + geom.last_line_time)
    S, V, _ = geom.orbit.interpolate(np.array([tm - 0.5, tm + 0.5]))
    lat, lon, _ = geom.body.xyz_to_llh(S[:, 0], S[:, 1], S[:, 2])
    tr = Transformer.from_crs(CRS.from_user_input(geom.body.geographic_crs), CRS.from_user_input(crs_wkt),
                              always_xy=True)
    x, y = tr.transform(lon, lat)
    along = np.array([x[1] - x[0], y[1] - y[0]])
    vg = float(np.hypot(*along))                    # map metres per second (~ground speed)
    along = along / vg
    left = np.array([-along[1], along[0]])           # 90 deg counter-clockwise
    across = left if geom.look_side == "left" else -left
    rg = meta.get("radar_grid", {})
    inc = np.radians(0.5 * (rg.get("incidence_near_deg", 30.0) + rg.get("incidence_far_deg", 30.0)))
    return along, across, vg, float(inc), geom


def _read_win(path, win, f, alg=None):
    ds = gdal.Open(path)
    x0, y0, w, h = win
    b = ds.GetRasterBand(1)
    if f == 1:
        a = b.ReadAsArray(x0, y0, w, h)
    else:
        a = b.ReadAsArray(x0, y0, w, h, buf_xsize=max(1, w // f), buf_ysize=max(1, h // f),
                          resample_alg=alg if alg is not None else gdal.GRIORA_Average)
    ds = None
    return a


def _reg_arrays(image, lia_f, mask_f, win, f):
    """(image in dB, DEM-simulated image in dB) on a window, optionally block-averaged by f."""
    a = _read_win(image, win, 1 if f == 1 else f)
    if np.iscomplexobj(a):          # GDAL averages complex values: read the power instead
        a = np.abs(_read_win(image, win, 1)) ** 2
        if f > 1:
            h, w = (a.shape[0] // f) * f, (a.shape[1] // f) * f
            a = np.nanmean(a[:h, :w].reshape(h // f, f, w // f, f), axis=(1, 3))
    a = a.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        img = np.where(a > 0, 10 * np.log10(a), np.nan).astype(np.float32)
    lia = _read_win(lia_f, win, f).astype(np.float32)
    if mask_f and os.path.isfile(mask_f):
        m = _read_win(mask_f, win, f).astype(np.float32)
        img = np.where(m == 0, img, np.nan)   # the simulation stays complete (no shared holes)
    with np.errstate(invalid="ignore"):
        sim = (10 * np.log10(np.clip(np.cos(np.radians(lia)), 0.02, None))).astype(np.float32)
    sim[~np.isfinite(lia)] = np.nan
    n = min(img.shape[0], sim.shape[0]), min(img.shape[1], sim.shape[1])
    return img[:n[0], :n[1]], sim[:n[0], :n[1]]


def _textured_windows(sim_coarse, f, H, W, window, n):
    """Full-resolution windows (x0, y0, w, h) where the DEM simulation has the most relief texture."""
    from scipy.ndimage import uniform_filter
    s = np.where(np.isfinite(sim_coarse), sim_coarse, np.nan)
    ws = max(2, window // f)
    v = np.isfinite(s).astype(np.float32)
    s0 = np.where(np.isfinite(s), s, 0.0)
    mean = uniform_filter(s0, ws) / np.maximum(uniform_filter(v, ws), 1e-6)
    var = uniform_filter(s0 * s0, ws) / np.maximum(uniform_filter(v, ws), 1e-6) - mean ** 2
    frac = uniform_filter(v, ws)
    score = np.where(frac > 0.9, var, -1.0)
    out = []
    for _ in range(n):
        i = int(np.argmax(score))
        if score.flat[i] <= 0:
            break
        r, c = np.unravel_index(i, score.shape)
        x0 = int(min(max(0, (c - ws // 2) * f), max(0, W - window)))
        y0 = int(min(max(0, (r - ws // 2) * f), max(0, H - window)))
        out.append((x0, y0, min(window, W), min(window, H)))
        score[max(0, r - ws):r + ws + 1, max(0, c - ws):c + ws + 1] = -1.0
    return out


def check_dem_registration(geo_dir, image=None, max_shift_m=2000.0, sigma_px=3.0, out_json=None,
                           verbose=True, lut_dir=None, max_pixels=2_000_000, window=1024, n_windows=9):
    """Measure the shift between a geocoded image and the DEM-simulated image.

    geo_dir : output folder of ``pst.geocode`` (needs ``local_incidence_angle``; it is
              in the default ``extras``).
    image   : raster in ``geo_dir`` to use (default T11 / C11 / span / s11 / first one).

    Returns dict with the shift of the image relative to the DEM in map metres
    (``dx_m``, ``dy_m``), along track / across track (towards the look direction),
    the matching corrections (``time_correction_s`` to add to the line times,
    ``range_correction_m`` to add to the slant ranges), and ``peak_ratio``
    (> ~1.5: reliable). Written to ``<geo_dir>/dem_registration.json``.
    """
    from polsartools.meta.sidecar import read_meta
    log = print if verbose else (lambda *a, **k: None)
    from polsartools.meta.sidecar import read_meta as _rm
    if lut_dir is None:
        _m, _ = _rm(geo_dir)
        lut_dir = ((_m or {}).get("map_grid") or {}).get("lut")
    lia_f = os.path.join(geo_dir, "local_incidence_angle.tif")
    if not os.path.isfile(lia_f) and lut_dir:
        lia_f = os.path.join(lut_dir, "local_incidence_angle.tif")     # the geocoding cache has it
    if not os.path.isfile(lia_f):
        raise FileNotFoundError("local_incidence_angle.tif missing: geocode with extras=('lia', ...)")
    image = image or _pick_image(geo_dir)
    if not os.path.isabs(image):
        image = os.path.join(geo_dir, image)
    mask_f = os.path.join(geo_dir, "layover_shadow_mask.tif")
    if not os.path.isfile(mask_f) and lut_dir:
        mask_f = os.path.join(lut_dir, "layover_shadow_mask.tif")
    ds = gdal.Open(image)
    gt = ds.GetGeoTransform()
    crs_wkt = ds.GetProjection()
    H, W = ds.RasterYSize, ds.RasterXSize
    ds = None
    px = abs(gt[1])
    # bounded memory: the phase correlation pads to 2H x 2W complex (16 bytes/pixel, several arrays),
    # i.e. ~25 GB for an 80 Mpixel ScanSAR sub-swath. Large grids are matched on a block-averaged
    # copy (<= max_pixels) first, then refined at full resolution in a few textured windows.
    f1 = int(np.ceil(np.sqrt(H * W / float(max_pixels)))) if H * W > max_pixels else 1
    img, sim = _reg_arrays(image, lia_f, mask_f, (0, 0, W, H), f1)
    dx, dy, ratio = estimate_shift(img, sim, max_shift_px=max_shift_m / (px * f1), sigma=sigma_px)
    dx, dy = dx * f1, dy * f1
    method = "full grid" if f1 == 1 else f"block-averaged x{f1}"
    if f1 > 1:
        wins = _textured_windows(sim, f1, H, W, window, n_windows)
        r = int(np.ceil(np.hypot(dx, dy) + 2 * f1 + 4))
        res = []
        for (c0, r0, w, h) in wins:
            m = r + 2
            x0, y0 = max(0, c0 - m), max(0, r0 - m)
            x1, y1 = min(W, c0 + w + m), min(H, r0 + h + m)
            iw, sw = _reg_arrays(image, lia_f, mask_f, (x0, y0, x1 - x0, y1 - y0), 1)
            if np.isfinite(iw).mean() < 0.3 or np.isfinite(sw).mean() < 0.3:
                continue
            try:
                ex, ey, er = estimate_shift(iw, sw, max_shift_px=r, sigma=sigma_px)
            except Exception:
                continue
            if er > 1.5 and np.hypot(ex - dx, ey - dy) <= r:
                res.append((ex, ey, er))
        if len(res) >= 2:
            R = np.array(res)
            dx, dy = float(np.median(R[:, 0])), float(np.median(R[:, 1]))
            ratio = float(np.median(R[:, 2]))
            method += f", refined in {len(res)} full-resolution windows of {window} px"
    dx_m, dy_m = dx * gt[1], dy * gt[5]           # map x east, map y north
    rep = {"image": os.path.basename(image), "pixel_m": px, "dx_m": dx_m, "dy_m": dy_m,
           "shift_m": float(np.hypot(dx_m, dy_m)), "peak_ratio": ratio, "method": method}
    meta, _ = read_meta(geo_dir)
    if meta and meta.get("orbit") and meta.get("radar_grid"):
        along, across, vg, inc, geom = _ground_track(meta, crs_wkt)
        s = np.array([dx_m, dy_m])
        da, dc = float(s @ along), float(s @ across)
        rep.update({"along_track_m": da, "across_track_m": dc,
                    # line times too late by e put every feature vg*e further along track,
                    # slant ranges too long by d put it d/sin(inc) further from the track
                    "time_correction_s": -da / vg,
                    "range_correction_m": -dc * np.sin(inc),
                    "ground_speed_m_s": vg, "incidence_deg": float(np.degrees(inc))})
    rep["reliable"] = bool(ratio > 1.5)
    out_json = out_json or os.path.join(geo_dir, "dem_registration.json")
    try:
        with open(out_json, "w") as f:
            json.dump(rep, f, indent=1)
    except OSError:
        pass
    log(f"Image vs DEM shift: {rep['shift_m']:.1f} m (east {dx_m:+.1f}, north {dy_m:+.1f}), "
        f"peak ratio {ratio:.2f}{'' if rep['reliable'] else ' (weak match)'}")
    if "along_track_m" in rep:
        log(f"  along track {rep['along_track_m']:+.1f} m, across track (look direction) {rep['across_track_m']:+.1f} m"
            f" -> time correction {rep['time_correction_s']:+.4f} s, slant range correction "
            f"{rep['range_correction_m']:+.1f} m")
    return rep


def fit_geometry_offsets(in_dir, dem, image=None, spacing="auto", n_iter=3, max_shift_m=2000.0,
                         work_dir=None, verbose=True, **geocode_kwargs):
    """Find the azimuth-time and slant-range offsets that register the image to the DEM.

    The map shift measured by :func:`check_dem_registration` is not a fixed multiple of
    a timing / range error on rugged terrain (on a synthetic lunar scene a slant-range
    error moved the bright/dark slopes only ~70 % of the flat-ground distance), so the
    response is measured: one raster of ``in_dir`` (radar geometry, with
    polsartools.json) is geocoded with the current geometry and with small time and
    range perturbations, and the 2x2 response is solved; ``n_iter`` rounds.

    Returns dict with ``time_offset_s`` and ``range_offset_m`` to ADD to the geometry
    (for Chandrayaan-2: ``read_ch2_meta(..., timing=<label offset + time_offset_s>,
    range_offset=...)``; see the CH2 instructions), the shift before and after, and
    the history of the rounds.
    """
    import copy
    import shutil
    import tempfile
    from polsartools.meta.sidecar import read_meta, write_meta
    from .api import _list_rasters, geocode
    from .geometry import SARGeometry

    log = print if verbose else (lambda *a, **k: None)
    in_dir = os.path.abspath(in_dir)
    meta, aux = read_meta(in_dir)
    if not (meta and meta.get("orbit") and meta.get("radar_grid")):
        raise ValueError(f"{in_dir} has no full geometry in polsartools.json")
    if image is None:
        files = _list_rasters(in_dir, meta)
        names = {os.path.splitext(os.path.basename(f))[0]: f for f in files}
        image = next((names[p] for p in _PREFERRED if p in names), files[0])
    elif not os.path.isabs(image):
        image = os.path.join(in_dir, image)
    work = work_dir or tempfile.mkdtemp(prefix="pst_fitgeo_")
    geom = SARGeometry.from_meta(meta)
    tm = 0.5 * (geom.first_line_time + geom.last_line_time)
    S, V, _ = geom.orbit.interpolate(np.array([tm]))
    vg = float(np.linalg.norm(V) * geom.body.a / np.linalg.norm(S))
    sp = spacing
    rg0 = meta["radar_grid"]

    def run(dt, dr, tag):
        d = os.path.join(work, tag)
        shutil.rmtree(d, ignore_errors=True)
        shutil.rmtree(d + "_geo", ignore_errors=True)
        os.makedirs(d)
        shutil.copy(image, d)
        m = copy.deepcopy(meta)
        m["radar_grid"]["first_line_time"] = rg0["first_line_time"] + dt
        m["radar_grid"]["near_range"] = rg0["near_range"] + dr
        m["outputs"] = {os.path.basename(image): (meta.get("outputs", {}) or {}).get(os.path.basename(image), {})}
        write_meta(d, m, aux)
        r = geocode(d, dem=dem, spacing=sp, extras=("lia", "mask"), lut_dir=os.path.join(work, "lut"),
                    verbose=False, refine=False, **gkw)
        rep = check_dem_registration(r["out_dir"], max_shift_m=max_shift_m, verbose=False)
        return np.array([rep["dx_m"], rep["dy_m"]]), rep, r["grid"]

    gkw = {k: v for k, v in geocode_kwargs.items() if k not in ("refine", "extras", "lut_dir", "verbose")}
    dt_tot, dr_tot, hist = 0.0, 0.0, []
    s0, rep0, grid = run(0.0, 0.0, "base")
    if sp == "auto":
        sp = abs(grid.gt[1])
    first = rep0
    log(f"start: shift {np.hypot(*s0):.1f} m (peak ratio {rep0['peak_ratio']:.1f})")
    for k in range(n_iter):
        if np.hypot(*s0) < 0.25 * sp:          # already well below a pixel
            break
        h_t = 3.0 * sp / vg                   # ~3 output pixels along track
        h_r = 3.0 * sp * np.sin(np.radians(0.5 * (rg0.get("incidence_near_deg", 30) + rg0.get("incidence_far_deg", 30))))
        s1, _, _ = run(dt_tot + h_t, dr_tot, "dt")
        s2, _, _ = run(dt_tot, dr_tot + h_r, "dr")
        J = np.column_stack([(s1 - s0) / h_t, (s2 - s0) / h_r])
        if not np.all(np.isfinite(J)) or abs(np.linalg.det(J)) < 1e-12 * max(np.abs(J).max(), 1e-30) ** 2:
            log("the image/DEM shift does not respond to timing or range offsets: stopping the fit")
            break
        step = np.linalg.solve(J, -s0)
        dt_tot += float(step[0])
        dr_tot += float(step[1])
        s0, rep0, _ = run(dt_tot, dr_tot, "fit")
        hist.append({"time_offset_s": dt_tot, "range_offset_m": dr_tot, "shift_m": float(np.hypot(*s0)),
                     "peak_ratio": rep0["peak_ratio"]})
        log(f"round {k + 1}: time {dt_tot:+.4f} s ({dt_tot * vg:+.0f} m along track), "
            f"slant range {dr_tot:+.1f} m -> remaining shift {np.hypot(*s0):.1f} m")
    out = {"time_offset_s": dt_tot, "range_offset_m": dr_tot, "along_track_m": dt_tot * vg,
           "shift_before_m": first["shift_m"], "shift_after_m": float(np.hypot(*s0)),
           "peak_ratio": rep0["peak_ratio"], "rounds": hist, "image": os.path.basename(image),
           "spacing": sp}
    try:
        with open(os.path.join(in_dir, "geometry_offsets_fit.json"), "w") as f:
            json.dump(out, f, indent=1)
    except OSError:
        pass
    if not work_dir:
        shutil.rmtree(work, ignore_errors=True)
    return out


def apply_geometry_offsets(folder, time_offset_s=0.0, range_offset_m=0.0, note=None):
    """Add a timing / slant-range offset to the geometry in ``folder``/polsartools.json
    (e.g. the result of :func:`fit_geometry_offsets`). Recorded in the history; the
    geocoding cache key changes, so the next ``geocode`` builds a new lookup table.
    Apply it to the folder you geocode (and before deriving further products from it)."""
    from polsartools.meta.sidecar import read_meta, utcnow, write_meta
    meta, aux = read_meta(folder)
    if not (meta and meta.get("radar_grid")):
        raise ValueError(f"{folder} has no radar geometry in polsartools.json")
    rg = meta["radar_grid"]
    rg["first_line_time"] = float(rg["first_line_time"]) + float(time_offset_s)
    rg["near_range"] = float(rg["near_range"]) + float(range_offset_m)
    rg["applied_offsets"] = rg.get("applied_offsets", []) + [
        {"time_offset_s": float(time_offset_s), "range_offset_m": float(range_offset_m), "note": note}]
    meta.setdefault("history", []).append({
        "step": "apply_geometry_offsets", "function": "apply_geometry_offsets", "time_utc": utcnow(),
        "params": {"time_offset_s": float(time_offset_s), "range_offset_m": float(range_offset_m), "note": note},
        "inputs": [], "outputs": [], "geometry_effect": None})
    write_meta(folder, meta, aux)
    return meta
