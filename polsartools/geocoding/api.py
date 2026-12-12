"""``polsartools.geocode``: DEM + orbit (Range-Doppler) terrain correction of any
polsartools output folder, with GCP/geolocation warp as fallback."""
from __future__ import annotations

import copy
import glob
import json
import os
import warnings

import numpy as np
from osgeo import gdal

from polsartools.meta.history import propagate
from polsartools.meta.index_map import IndexMap
from polsartools.meta.sidecar import read_meta
from polsartools.meta.value_types import COMPLEX, infer_value_type
from polsartools.utils.utils import time_it

from .dem import dem_height_range, geoid_on_grid, resolve_dem, warp_to_grid
from .geometry import SARGeometry
from .grid import OutputGrid, auto_crs, nice_spacing
from .lut import LUT_FILE, _create, compute_lut, lut_key, read_lut
from .masks import ellipsoid_incidence, layover_shadow, local_incidence
from .rangedoppler import rdr2geo
from .resample import resample_files

gdal.UseExceptions()

EXTRAS = {"lia": "local_incidence_angle", "inc": "incidence_angle_ellipsoid",
          "mask": "layover_shadow_mask", "height": "dem_height_ellipsoid"}
_SKIP = ("lat", "lon", "local_incidence_angle", "incidence_angle_ellipsoid", "layover_shadow_mask",
         "dem_height_ellipsoid")


def _list_rasters(folder, meta):
    if meta and meta.get("outputs"):
        files = [os.path.join(folder, f) for f in meta["outputs"] if os.path.isfile(os.path.join(folder, f))]
        if files:
            return sorted(files)
    files = sorted(glob.glob(os.path.join(folder, "*.tif")) + glob.glob(os.path.join(folder, "*.bin")))
    return [f for f in files if os.path.splitext(os.path.basename(f))[0] not in _SKIP]


def footprint(geom: SARGeometry, imap: IndexMap, heights=(0.0,), n_edge=24):
    """lat, lon of the CURRENT raster's border projected to each height."""
    R, C = imap.rows - 1, imap.cols - 1
    s = np.linspace(0, 1, n_edge)
    rows = np.concatenate([s * R, np.full(n_edge, R), s * R, np.zeros(n_edge)])
    cols = np.concatenate([np.zeros(n_edge), s * C, np.full(n_edge, C), s * C])
    line, pix = imap.to_original(rows, cols)
    out = [rdr2geo(geom, line, pix, h)[:2] for h in heights]
    return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])


def auto_spacing(geom: SARGeometry, imap: IndexMap, meta: dict) -> float:
    tmid = 0.5 * (geom.first_line_time + geom.last_line_time)
    S, V, _ = geom.orbit.interpolate(np.array([tmid]))
    vg = np.linalg.norm(V) * geom.body.a / np.linalg.norm(S)
    rg = meta.get("radar_grid", {})
    inc = np.radians(0.5 * (rg.get("incidence_near_deg", 35.0) + rg.get("incidence_far_deg", 35.0)))
    try:
        _, a1, _, b1 = imap.affine()
    except ValueError:
        a1 = b1 = 1.0
    az = abs(geom.line_time_interval * a1) * vg
    gr = abs(geom.range_pixel_spacing * b1) / (np.sin(inc) if geom.is_slant_range else 1.0)
    return nice_spacing(max(az, gr))


def _writable(d):
    try:
        os.makedirs(d, exist_ok=True)
        test = os.path.join(d, ".pst_write_test")
        open(test, "w").close()
        os.remove(test)
        return True
    except OSError:
        return False


@time_it
def geocode(in_dir, dem=None, spacing="auto", crs="auto", files=None, out_dir=None,
            method="auto", resampling="auto", geoid="auto", dem_vertical=None,
            extras=("lia", "mask"), fmt="tif", output_format=None, comp=True,
            cog=False, ovr=[2, 4, 8, 16], tile_size=512, batch_tiles=8, max_workers=None,
            lut_dir=None, reuse_lut=True, bounds=None, progress_callback=None, verbose=True,
            refine="auto", refine_image=None, refine_min_ratio=2.5, refine_min_shift_px=0.5,
            geometry_offsets=None, **dem_kwargs):
    """Terrain-correct (geocode) a polsartools folder or raster.

    Uses the product metadata (``polsartools.json``) written by the sensor reader and
    carried through every processing step: orbit + radar timing + the index map back
    to the original SLC grid. Every cell of the output map grid is projected into the
    radar image with a zero-Doppler (Range-Doppler) solve on the DEM, so any end
    product (T3/C3, filtered matrices, decompositions, indices) can be geocoded.

    Examples
    --------
    >>> import polsartools as pst
    >>> pst.geocode("RS2/T3", dem="dem.tif")                 # DEM file (EGM96 heights)
    >>> pst.geocode("RS2/T3_rlee_5x5/T3", dem="COP30", spacing=20)   # downloaded via prepare_dem
    >>> pst.geocode("RS2/T3", dem=my_get_dem)                # callable(bbox) -> DEM

    Parameters
    ----------
    in_dir : str
        Folder (or a single raster) to geocode.
    dem : None | float | str | callable
        DEM file, folder of tiles, "SRTM1"/"SRTM3"/"COP30"/"COP90" (via ``prepare_dem``),
        ``fn(bbox) -> path | gdal.Dataset | (array, geotransform, crs_wkt[, nodata])``
        with bbox = (west, south, east, north) in degrees, or a constant height.
    spacing : "auto" | float
        Output pixel size in CRS units (m, or degrees for geographic CRS).
    crs : "auto" | EPSG/WKT/PROJ
        "auto": UTM (Earth), polar stereographic beyond 84N / 80S (Earth) or 70 deg (Moon).
    files : list[str] | None
        Rasters to geocode (default: all outputs listed in the metadata).
    out_dir : str | None
        Default ``<in_dir>_geo``.
    method : "auto" | "rd" | "geoloc"
        "rd": Range-Doppler with orbit; "geoloc": GCP / lat-lon warp (fallback used
        automatically when the product has no full geometry).
    resampling : "auto" | "bilinear" | "nearest"
        "auto": nearest for class maps, cos/sin bilinear for phases, bilinear otherwise.
    geoid : "auto" | "egm96" | "egm2008" | path | float | None
        Conversion of DEM heights to ellipsoidal ("auto" follows the DEM source).
    extras : tuple
        Any of "lia", "inc", "mask", "height".
    fmt : "tif" | "bin"
    output_format : None | "cog"
        "cog" additionally writes all bands into one Cloud Optimized GeoTIFF.
    tile_size, batch_tiles, max_workers
        Output tiles of ``tile_size``^2 are grouped ``batch_tiles`` per parallel task.
    lut_dir : str | None
        Cache folder for the lookup table (default ``<product_dir>/geocode_cache``).
    reuse_lut : bool
        Reuse a cached lookup table for the same orbit, grid, DEM and geoid.

    refine : "auto" | True | False
        Image-to-DEM refinement of the geolocation (default "auto"). After geocoding,
        the image is compared with a radar image simulated from the DEM
        (:func:`check_dem_registration`). If it is off by more than
        ``refine_min_shift_px`` output pixels and the match is reliable (peak ratio >=
        ``refine_min_ratio``), the azimuth-time and slant-range offsets that remove the
        shift are fitted (:func:`fit_geometry_offsets`) and everything is geocoded again
        with them. The fit is kept only if it reduces the shift by at least half.
        True: same, but also refines shifts below ``refine_min_shift_px``.
        False: plain DEM + orbit geocoding. The result and the decision are in
        ``<out_dir>/geolocation_refinement.json`` and polsartools.json ``map_grid``.
        Needs a real DEM (not a constant height) and an intensity-like raster
        (T11/C11/span/s11/HH, or ``refine_image``).
    geometry_offsets : None | (time_s, slant_range_m)
        Offsets added to the line times and slant ranges before geocoding (what the
        refinement found; can also be given by hand).

    Returns
    -------
    dict with ``out_dir``, ``files``, ``lut_dir``, ``grid`` (+ ``refinement``).
    """
    call_args = dict(dem=dem, spacing=spacing, crs=crs, files=files, out_dir=out_dir, method=method,
                     resampling=resampling, geoid=geoid, dem_vertical=dem_vertical, extras=extras, fmt=fmt,
                     output_format=output_format, comp=comp, cog=cog, ovr=ovr, tile_size=tile_size,
                     batch_tiles=batch_tiles, max_workers=max_workers, lut_dir=lut_dir, reuse_lut=reuse_lut,
                     bounds=bounds, progress_callback=progress_callback, verbose=verbose, **dem_kwargs)
    in_dir_arg = in_dir
    if os.path.isfile(in_dir):
        files = [in_dir]
        in_dir = os.path.dirname(os.path.abspath(in_dir))
    in_dir = os.path.abspath(in_dir)
    meta, aux = read_meta(in_dir)
    if meta and meta.get("geocoded"):
        raise ValueError(f"{in_dir} is already geocoded")
    if geometry_offsets is not None and meta and meta.get("radar_grid"):
        meta = copy.deepcopy(meta)
        dt_off, dr_off = (float(v) for v in geometry_offsets)
        meta["radar_grid"]["first_line_time"] = float(meta["radar_grid"]["first_line_time"]) + dt_off
        meta["radar_grid"]["near_range"] = float(meta["radar_grid"]["near_range"]) + dr_off
    if files:  # bare names are taken relative to in_dir
        files = [f if os.path.exists(f) or not os.path.isdir(in_dir) else os.path.join(in_dir, f) for f in files]
    files = [os.path.abspath(f) for f in (files or _list_rasters(in_dir, meta))]
    if not files:
        raise FileNotFoundError(f"No rasters to geocode in {in_dir}")
    out_dir = os.path.abspath(out_dir or in_dir.rstrip(os.sep) + "_geo")
    os.makedirs(out_dir, exist_ok=True)

    full = bool(meta and meta.get("geometry_status") == "full" and meta.get("index_map")
                and meta.get("orbit") and meta.get("radar_grid"))
    if method == "auto":
        method = "rd" if full else "geoloc"
    if method == "geoloc":
        from .geoloc import geoloc_warp
        if verbose:
            print("Geocoding with GCP/geolocation warp (no full orbit geometry in metadata)")
        res = "bilinear" if resampling == "auto" else resampling
        outs, gcrs, sp = geoloc_warp(files, out_dir, crs, spacing, res, fmt, comp)
        if meta is not None:
            m = copy.deepcopy(meta)
            m["map_grid"] = {"crs": gcrs.to_wkt(), "spacing": sp, "method": "geoloc"}
            propagate(files, outs, effect={"kind": "geocoded"}, step="geocode", meta_override=m,
                      aux_override=aux, extra={"method": "geoloc"})
        return {"out_dir": out_dir, "files": outs, "lut_dir": None, "grid": None}
    if not full:
        raise ValueError("method='rd' needs full geometry in polsartools.json (orbit, radar_grid, index_map)")

    geom = SARGeometry.from_meta(meta)
    imap = IndexMap.from_dict(meta["index_map"], aux)
    body = geom.body
    for f in files:
        ds = gdal.Open(f)
        shp = (ds.RasterYSize, ds.RasterXSize)
        ds = None
        if shp != (imap.rows, imap.cols):
            raise ValueError(f"{os.path.basename(f)} is {shp}, metadata index map says "
                             f"{(imap.rows, imap.cols)}")

    # ---- work / cache folder
    src_dir = (meta.get("source") or {}).get("product_dir")
    work_dir = lut_dir or (os.path.join(src_dir, "geocode_cache") if src_dir and _writable(src_dir)
                           else os.path.join(os.path.dirname(out_dir), "geocode_cache"))
    os.makedirs(work_dir, exist_ok=True)

    # ---- DEM for the footprint, then the grid sized from the DEM height range
    lat0, lon0 = footprint(geom, imap, (0.0,))
    m = 0.1
    bbox0 = (lon0.min() - m, lat0.min() - m, lon0.max() + m, lat0.max() + m)
    dsrc = resolve_dem(dem, bbox0, work_dir, body, dem_vertical, **dem_kwargs)
    hmin, hmax = dem_height_range(dsrc, bbox0, body)
    if dsrc.vertical.startswith("geoid") or (geoid not in ("auto", None)):
        hmin, hmax = hmin - 110.0, hmax + 90.0
    lat, lon = footprint(geom, imap, (hmin, hmax))
    if isinstance(crs, str) and crs.lower() == "auto":
        crs = auto_crs(body, float(np.mean(lon)), float(np.mean(lat)), (float(lat.min()), float(lat.max())))
    from pyproj import CRS, Transformer
    crs = CRS.from_user_input(crs)
    if spacing == "auto":
        spacing = auto_spacing(geom, imap, meta)
        if crs.is_geographic:
            spacing = spacing / (np.radians(1.0) * body.a)
    if bounds is None:
        x, y = Transformer.from_crs(CRS.from_user_input(body.geographic_crs), crs, always_xy=True).transform(lon, lat)
        bounds = (np.min(x), np.min(y), np.max(x), np.max(y))
    grid = OutputGrid.from_bounds(bounds, spacing, crs)
    if verbose:
        print(f"Output grid {grid.width} x {grid.height} @ {spacing:g} in {crs.name}")

    if geoid == "auto":
        geoid_kind = dsrc.vertical.split(":", 1)[1] if dsrc.vertical.startswith("geoid") else None
    else:
        geoid_kind = geoid
    geoid_tag = str(geoid_kind)
    if isinstance(geoid_kind, str) and geoid_kind.lower() in ("egm96", "egm2008"):
        # the geoid value is part of the cache key: a LUT made while the PROJ grid was
        # missing (N = 0) must not be reused once the grid is installed
        n0 = geoid_on_grid(geoid_kind, np.array([float(np.mean(lat))]), np.array([float(np.mean(lon))]))
        geoid_tag += f"|N0={float(n0[0]):.2f}"
    key = lut_key(meta, grid, dsrc.label, geoid_tag)
    cdir = os.path.join(work_dir, "lut_" + key)
    have = reuse_lut and os.path.isfile(os.path.join(cdir, LUT_FILE)) \
        and os.path.isfile(os.path.join(cdir, "done.json"))
    if not have:
        H = warp_to_grid(dsrc, grid)
        if isinstance(geoid_kind, str) and os.path.isfile(geoid_kind):
            H += geoid_on_grid(geoid_kind, np.zeros(grid.shape), np.zeros(grid.shape), grid)
        elif geoid_kind is not None:
            tr = grid.transformer_to(body.geographic_crs)
            for r0 in range(0, grid.height, 1024):
                r1 = min(grid.height, r0 + 1024)
                gx, gy = grid.xy(r0, r1)
                glon, glat = tr.transform(gx, gy)
                H[r0:r1] += geoid_on_grid(geoid_kind, np.asarray(glat), np.asarray(glon), grid)
        os.makedirs(cdir, exist_ok=True)
        hd = _create(os.path.join(cdir, "height.tif"), grid, 1, names=["height_ellipsoid"])
        hd.GetRasterBand(1).WriteArray(H)
        hd = None
        compute_lut(meta, grid, H, cdir, tile=tile_size, batch_tiles=batch_tiles, max_workers=max_workers,
                    progress_callback=progress_callback, verbose=verbose)
        _write_extras(cdir, grid, body, H)
        with open(os.path.join(cdir, "done.json"), "w") as f:
            json.dump({"key": key, "dem": dsrc.label, "geoid": str(geoid_kind),
                       "grid": {"gt": grid.gt, "w": grid.width, "h": grid.height, "crs": grid.wkt}}, f)
    elif verbose:
        print(f"Reusing cached lookup table {cdir}")

    # ---- resample the products
    ext = ".bin" if fmt == "bin" else ".tif"
    drv = "ENVI" if fmt == "bin" else "GTiff"
    sources, dss, outs = [], [], []
    for f in files:
        ds = gdal.Open(f)
        dt = gdal.GetDataTypeName(ds.GetRasterBand(1).DataType)
        ds = None
        vt = (meta.get("outputs", {}).get(os.path.basename(f), {}) or {}).get("value_type") \
            or infer_value_type(f, dt)
        out = os.path.join(out_dir, os.path.splitext(os.path.basename(f))[0] + ext)
        gdt = gdal.GDT_CFloat32 if (vt == COMPLEX or dt.startswith("C")) else gdal.GDT_Float32
        dss.append(_create(out, grid, 1, dtype=gdt, nodata=np.nan if gdt == gdal.GDT_Float32 else None,
                           fmt=drv, comp=comp, tile=tile_size))
        sources.append((f, vt))
        outs.append(out)
    resample_files(os.path.join(cdir, LUT_FILE), imap, sources, dss, grid, tile=tile_size,
                   batch_tiles=batch_tiles, max_workers=max_workers,
                   method=resampling, progress_callback=progress_callback, verbose=verbose)
    for i in range(len(dss)):  # close every handle before overviews / metadata tags
        dss[i].FlushCache()
        dss[i] = None
    dss = None
    if cog and fmt != "bin":
        for o in outs:
            d = gdal.Open(o, gdal.GA_Update)
            d.BuildOverviews("AVERAGE", ovr)
            d = None

    extra_outs = []
    for e in extras or ():
        name = EXTRAS[e]
        src = os.path.join(cdir, name + ".tif")
        dst = os.path.join(out_dir, name + ext)
        gdal.Translate(dst, src, format=drv)
        extra_outs.append(dst)

    # ---- metadata
    mnew = copy.deepcopy(meta)
    mnew["map_grid"] = {"crs": grid.wkt, "geotransform": list(grid.gt), "width": grid.width,
                        "height": grid.height, "spacing": spacing, "method": "range-doppler",
                        "dem": dsrc.label, "dem_vertical": dsrc.vertical, "geoid": str(geoid_kind),
                        "lut": cdir,
                        "geometry_offsets": None if geometry_offsets is None else
                        {"time_s": float(geometry_offsets[0]), "slant_range_m": float(geometry_offsets[1])}}
    vts = {os.path.basename(o): s[1] for o, s in zip(outs, sources)}
    vts.update({os.path.basename(o): ("class" if "mask" in o else "continuous") for o in extra_outs})
    propagate(files, outs + extra_outs, effect={"kind": "geocoded"}, step="geocode", meta_override=mnew,
              aux_override=aux, value_types=vts, extra={"method": "range-doppler", "lut": cdir})
    if output_format == "cog":
        from polsartools.utils.export_cog import export_cog
        export_cog(out_dir, files=outs)
    if verbose:
        print(f"Geocoded {len(outs)} raster(s) -> {out_dir}")
    result = {"out_dir": out_dir, "files": outs + extra_outs, "lut_dir": cdir, "grid": grid,
              "dem_source": {"path": dsrc.path, "vertical": dsrc.vertical, "label": dsrc.label}}
    if refine and dsrc.constant is None:
        result = _refine(result, in_dir_arg, in_dir, meta, files, call_args, geometry_offsets, refine,
                         refine_image, refine_min_ratio, refine_min_shift_px, extras, verbose)
    return result


_INTENSITY = ("T11", "C11", "span", "Span", "s11", "HH", "hh", "VV", "vv", "C22", "T22")


def _refine(result, in_dir_arg, in_dir, meta, files, call_args, offsets0, refine, refine_image,
            min_ratio, min_shift_px, extras, verbose):
    """Image-to-DEM refinement (see ``geocode(refine=...)``)."""
    from polsartools.meta.sidecar import read_meta as _rm, write_meta as _wm
    from .qa import check_dem_registration, fit_geometry_offsets
    log = print if verbose else (lambda *a, **k: None)
    out_dir, grid = result["out_dir"], result["grid"]
    px = abs(grid.gt[1])
    rep = {"mode": str(refine), "status": "", "pixel_m": px}

    def done(status, **kw):
        rep["status"] = status
        rep.update(kw)
        log("Geolocation refinement: " + status)
        try:
            with open(os.path.join(out_dir, "geolocation_refinement.json"), "w") as f:
                json.dump(rep, f, indent=1, default=float)
            m, a = _rm(out_dir)
            if m is not None:
                m.setdefault("map_grid", {})["refinement"] = {k: v for k, v in rep.items() if k != "fit"}
                _wm(out_dir, m, a)
        except Exception:
            pass
        result["refinement"] = rep
        return result

    names = {os.path.splitext(os.path.basename(f))[0]: f for f in files}
    img = refine_image or next((names[n] for n in _INTENSITY if n in names), None)
    if img is None:
        return done("skipped: no intensity raster (T11/C11/span/s11/HH) among the inputs; "
                    "pass refine_image=")
    img_name = os.path.splitext(os.path.basename(img))[0]
    geo_img = os.path.join(out_dir, os.path.basename(img) if os.path.isabs(img) else img)
    geo_img = os.path.splitext(geo_img)[0] + os.path.splitext(result["files"][0])[1]
    try:
        reg = check_dem_registration(out_dir, image=geo_img, verbose=False, lut_dir=result["lut_dir"])
    except Exception as e:
        return done(f"skipped: registration check failed ({e})")
    rep["before"] = {k: reg.get(k) for k in ("shift_m", "dx_m", "dy_m", "along_track_m", "across_track_m",
                                             "peak_ratio")}
    if reg["peak_ratio"] < min_ratio:
        return done(f"kept DEM+orbit geocoding: image/DEM match too weak to refine (peak ratio "
                    f"{reg['peak_ratio']:.1f} < {min_ratio}); shift estimate {reg['shift_m']:.1f} m")
    if refine == "auto" and reg["shift_m"] < min_shift_px * px:
        return done(f"not needed: image is {reg['shift_m']:.1f} m from the DEM "
                    f"(< {min_shift_px} pixel)")
    log(f"Image is {reg['shift_m']:.1f} m from the DEM (peak ratio {reg['peak_ratio']:.1f}): "
        "fitting timing / range offsets ...")
    kw = {k: v for k, v in call_args.items() if k in ("crs", "resampling", "geoid", "dem_vertical",
                                                       "tile_size", "batch_tiles", "max_workers")}
    dem_fit = call_args["dem"]
    ds_ = result.get("dem_source") or {}
    if isinstance(dem_fit, str) and not os.path.exists(dem_fit) and ds_.get("path") and os.path.isfile(ds_["path"]):
        # "COP30"/"SRTM1"...: reuse the DEM the first pass downloaded (its bbox has a 0.1 deg margin)
        # instead of downloading it again for every trial geocode of the fit
        dem_fit = ds_["path"]
        if kw.get("dem_vertical") is None:
            kw["dem_vertical"] = ds_.get("vertical")
    fit = fit_geometry_offsets(in_dir, dem_fit, image=img if os.path.isabs(img) else
                               os.path.join(in_dir, img), spacing=px, verbose=verbose,
                               geometry_offsets=offsets0, **kw)
    rep["fit"] = fit
    if not (fit["shift_after_m"] < 0.5 * fit["shift_before_m"] and fit["peak_ratio"] >= min_ratio):
        return done(f"kept DEM+orbit geocoding: the fit did not converge (shift {fit['shift_before_m']:.1f} -> "
                    f"{fit['shift_after_m']:.1f} m)")
    o0 = offsets0 or (0.0, 0.0)
    offs = (o0[0] + fit["time_offset_s"], o0[1] + fit["range_offset_m"])
    log(f"Re-geocoding with time {offs[0]:+.4f} s, slant range {offs[1]:+.1f} m ...")
    ca = dict(call_args)
    ca.update(files=files, refine=False, geometry_offsets=offs)
    if dem_fit is not call_args["dem"]:          # same downloaded DEM, no new download
        ca.update(dem=dem_fit, dem_vertical=kw.get("dem_vertical"))
    res2 = geocode(in_dir_arg, **ca)
    result.clear()
    result.update(res2)
    try:
        reg2 = check_dem_registration(out_dir, image=geo_img, verbose=False, lut_dir=res2["lut_dir"])
        after = {k: reg2.get(k) for k in ("shift_m", "dx_m", "dy_m", "peak_ratio")}
    except Exception:
        after = {"shift_m": fit["shift_after_m"]}
    return done(f"applied: time {offs[0]:+.4f} s, slant range {offs[1]:+.1f} m; shift "
                f"{reg['shift_m']:.1f} -> {after['shift_m']:.1f} m",
                geometry_offsets={"time_s": offs[0], "slant_range_m": offs[1],
                                  "along_track_m": fit["along_track_m"]}, after=after)


def _write_extras(cdir, grid, body, H):
    lut = read_lut(cdir)
    valid = np.isfinite(lut["line"])
    look = np.stack([lut["look_e"], lut["look_n"], lut["look_u"]], -1)
    lia = local_incidence(H, look, valid, grid, body)
    inc = ellipsoid_incidence(lut["look_u"], valid)
    mask = layover_shadow(lut["line"], lut["ground_angle"], lut["look_angle"], lut["slant_range"], valid, lia)
    for name, arr, dt, nd in (("local_incidence_angle", lia, gdal.GDT_Float32, np.nan),
                              ("incidence_angle_ellipsoid", inc, gdal.GDT_Float32, np.nan),
                              ("layover_shadow_mask", mask, gdal.GDT_Byte, None),
                              ("dem_height_ellipsoid", np.where(np.isfinite(H), H, np.nan), gdal.GDT_Float32, np.nan)):
        d = _create(os.path.join(cdir, name + ".tif"), grid, 1, dtype=dt, nodata=nd, names=[name])
        d.GetRasterBand(1).WriteArray(arr)
        if name == "layover_shadow_mask":
            d.SetMetadataItem("bits", "1=layover 2=shadow 4=no_data")
        d = None
