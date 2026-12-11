"""Geocoding lookup table (map cell -> original radar line/pixel), computed once per
acquisition + output grid + DEM and cached on disk.

The grid is cut into tiles; tiles are grouped into batches and each batch is one
task for a process pool, which keeps scheduling overhead small. Inside a task a
Numba kernel solves geo2rdr pixel by pixel, seeding each Newton iteration from the
neighbouring pixel.
"""
from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from osgeo import gdal

gdal.UseExceptions()

LUT_BANDS = ["line", "pixel", "slant_range", "look_e", "look_n", "look_u", "look_angle", "ground_angle"]
LUT_FILE = "lut.tif"

_W = {}  # per-process worker state


def lut_key(meta: dict, grid, dem_label: str, geoid) -> str:
    payload = json.dumps({"orbit": meta.get("orbit"), "radar_grid": meta.get("radar_grid"),
                          "body": meta.get("body"), "gt": list(grid.gt), "w": grid.width, "h": grid.height,
                          "crs": grid.wkt, "dem": dem_label, "geoid": str(geoid), "v": 1},
                         sort_keys=True, default=str)
    return hashlib.sha1(payload.encode()).hexdigest()[:16]


def make_tiles(height, width, tile):
    return [(r, min(height, r + tile), c, min(width, c + tile))
            for r in range(0, height, tile) for c in range(0, width, tile)]


def batches(items, n):
    return [items[i:i + n] for i in range(0, len(items), n)]


def _create(path, grid, bands, dtype=gdal.GDT_Float32, nodata=np.nan, names=None, fmt="GTiff",
            comp=True, tile=512):
    if fmt == "ENVI":
        ds = gdal.GetDriverByName("ENVI").Create(path, grid.width, grid.height, bands, dtype)
    else:
        opts = ["TILED=YES", f"BLOCKXSIZE={tile}", f"BLOCKYSIZE={tile}", "BIGTIFF=IF_SAFER"]
        if comp:
            opts += ["COMPRESS=DEFLATE", "PREDICTOR=" + ("3" if dtype == gdal.GDT_Float32 else "1")]
        ds = gdal.GetDriverByName("GTiff").Create(path, grid.width, grid.height, bands, dtype, options=opts)
    ds.SetGeoTransform(grid.gt)
    ds.SetProjection(grid.wkt)
    for i in range(bands):
        b = ds.GetRasterBand(i + 1)
        if nodata is not None:
            b.SetNoDataValue(float(nodata))
        if names:
            b.SetDescription(names[i])
    return ds


# --------------------------------------------------------------------------- workers
def _lut_init(meta, grid_wkt, gt, geo_crs):
    from pyproj import Transformer
    from .geometry import SARGeometry
    _W["geom"] = SARGeometry.from_meta(meta)
    _W["gt"] = gt
    _W["tr"] = Transformer.from_crs(grid_wkt, geo_crs, always_xy=True)


def _lut_task(tiles):
    from .rangedoppler import geo2rdr
    geom, gt, tr = _W["geom"], _W["gt"], _W["tr"]
    out = []
    for (r0, r1, c0, c1, h) in tiles:
        if not np.isfinite(h).any():
            continue
        cols = np.arange(c0, c1) + 0.5
        rows = np.arange(r0, r1) + 0.5
        C, R = np.meshgrid(cols, rows)
        lon, lat = tr.transform(gt[0] + C * gt[1], gt[3] + R * gt[5])
        o = geo2rdr(geom, lat, lon, h)
        line = np.where(o["valid"], o["line"], np.nan)
        pix = np.where(o["valid"], o["pixel"], np.nan)
        arr = np.stack([line, pix, o["R"], o["le"], o["ln"], o["lu"], o["look"], o["gang"]]).astype(np.float32)
        out.append((r0, c0, arr))
    return out


def compute_lut(meta, grid, height, lut_dir, tile=512, batch_tiles=8, max_workers=None,
                progress_callback=None, verbose=True):
    """Compute and write ``lut_dir/lut.tif`` (8 bands, see LUT_BANDS)."""
    from .body import Body
    body = Body.from_dict(meta.get("body"))
    os.makedirs(lut_dir, exist_ok=True)
    tiles = make_tiles(grid.height, grid.width, tile)
    tasks = [[(r0, r1, c0, c1, height[r0:r1, c0:c1].astype(np.float64)) for (r0, r1, c0, c1) in b]
             for b in batches(tiles, batch_tiles)]
    path = os.path.join(lut_dir, LUT_FILE)
    ds = _create(path, grid, len(LUT_BANDS), names=LUT_BANDS, tile=tile)
    init = (meta, grid.wkt, grid.gt, body.geographic_crs)
    if max_workers is None:
        max_workers = max(1, (os.cpu_count() or 2) - 1)
    max_workers = min(max_workers, len(tasks))
    done = 0
    pbar = _pbar(len(tasks), "geo2rdr", verbose and progress_callback is None)

    def _write(res):
        for r0, c0, arr in res:
            for b in range(arr.shape[0]):
                ds.GetRasterBand(b + 1).WriteArray(arr[b], c0, r0)

    if max_workers <= 1:
        _lut_init(*init)
        for t in tasks:
            _write(_lut_task(t))
            done += 1
            _tick(pbar, progress_callback, done, len(tasks))
    else:
        with ProcessPoolExecutor(max_workers=max_workers, initializer=_lut_init, initargs=init) as ex:
            for fut in as_completed([ex.submit(_lut_task, t) for t in tasks]):
                _write(fut.result())
                done += 1
                _tick(pbar, progress_callback, done, len(tasks))
    if pbar:
        pbar.close()
    ds = None
    return path


def read_lut(lut_dir, bands=LUT_BANDS, window=None):
    ds = gdal.Open(os.path.join(lut_dir, LUT_FILE))
    out = {}
    for name in bands:
        b = ds.GetRasterBand(LUT_BANDS.index(name) + 1)
        out[name] = b.ReadAsArray(*window) if window else b.ReadAsArray()
    ds = None
    return out


def _pbar(n, desc, enable):
    if not enable:
        return None
    try:
        from tqdm import tqdm
        return tqdm(total=n, desc=desc, unit="batch")
    except ImportError:
        return None


def _tick(pbar, cb, done, total):
    if cb:
        cb(done / total)
    elif pbar:
        pbar.update(1)
