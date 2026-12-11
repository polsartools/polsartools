"""Resampling of radar-geometry rasters at fractional (row, col) positions."""
from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from osgeo import gdal

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]

from polsartools.meta.index_map import IndexMap
from polsartools.meta.value_types import CLASS, COMPLEX, PHASE

gdal.UseExceptions()


@njit(cache=True)
def bilinear_kernel(src, r, c, out):
    """NaN-aware bilinear; positions within half a pixel of the edge are clamped."""
    nr, nc = src.shape
    for i in range(r.shape[0]):
        for j in range(r.shape[1]):
            y = r[i, j]
            x = c[i, j]
            if not (y >= -0.5 and y <= nr - 0.5 and x >= -0.5 and x <= nc - 0.5):
                out[i, j] = np.nan
                continue
            y = min(max(y, 0.0), nr - 1.0)
            x = min(max(x, 0.0), nc - 1.0)
            y0 = min(int(math.floor(y)), nr - 2) if nr > 1 else 0
            x0 = min(int(math.floor(x)), nc - 2) if nc > 1 else 0
            fy = y - y0
            fx = x - x0
            acc = 0.0
            wsum = 0.0
            for dy in range(2):
                yy = y0 + dy
                if yy >= nr:
                    continue
                wy = fy if dy == 1 else 1.0 - fy
                for dx in range(2):
                    xx = x0 + dx
                    if xx >= nc:
                        continue
                    wx = fx if dx == 1 else 1.0 - fx
                    v = src[yy, xx]
                    w = wy * wx
                    if np.isfinite(v) and w > 0.0:
                        acc += w * v
                        wsum += w
            out[i, j] = acc / wsum if wsum > 1e-12 else np.nan


@njit(cache=True)
def nearest_kernel(src, r, c, out):
    nr, nc = src.shape
    for i in range(r.shape[0]):
        for j in range(r.shape[1]):
            y = r[i, j]
            x = c[i, j]
            if not (y >= -0.5 and y < nr - 0.5 and x >= -0.5 and x < nc - 0.5):
                out[i, j] = np.nan
                continue
            out[i, j] = src[int(math.floor(y + 0.5)), int(math.floor(x + 0.5))]


def sample(src, r, c, value_type, method="auto"):
    """Interpolate the 2-D window ``src`` at (r, c) according to the value type."""
    r = np.ascontiguousarray(r, np.float64)
    c = np.ascontiguousarray(c, np.float64)
    if method == "auto":
        method = "nearest" if value_type == CLASS else "bilinear"
    kern = nearest_kernel if method == "nearest" else bilinear_kernel
    if np.iscomplexobj(src):
        re = np.empty(r.shape)
        im = np.empty(r.shape)
        kern(np.ascontiguousarray(src.real, np.float64), r, c, re)
        kern(np.ascontiguousarray(src.imag, np.float64), r, c, im)
        return (re + 1j * im).astype(np.complex64)
    s = np.ascontiguousarray(src, np.float64)
    if value_type == PHASE and method != "nearest":
        fin = s[np.isfinite(s)]
        deg = fin.size and np.nanmax(np.abs(fin)) > 2 * np.pi + 0.1
        ang = np.radians(s) if deg else s
        cs, sn = np.empty(r.shape), np.empty(r.shape)
        kern(np.cos(ang), r, c, cs)
        kern(np.sin(ang), r, c, sn)
        out = np.arctan2(sn, cs)
        return (np.degrees(out) if deg else out).astype(np.float32)
    out = np.empty(r.shape)
    kern(s, r, c, out)
    return out.astype(np.float32)


# --------------------------------------------------------------------------- workers
_W = {}


def _rs_init(lut_path, imap_dict, imap_aux, sources, method):
    _W["lut"] = lut_path
    _W["imap"] = IndexMap.from_dict(imap_dict, imap_aux)
    _W["sources"] = sources   # list of (path, value_type)
    _W["method"] = method


def _read_window(path, r0, r1, c0, c1):
    ds = gdal.Open(path)
    a = ds.GetRasterBand(1).ReadAsArray(c0, r0, c1 - c0, r1 - r0)
    ds = None
    return a


def _rs_task(tiles):
    imap = _W["imap"]
    ds = gdal.Open(_W["lut"])
    out = []
    for (r0, r1, c0, c1) in tiles:
        line = ds.GetRasterBand(1).ReadAsArray(c0, r0, c1 - c0, r1 - r0).astype(np.float64)
        pix = ds.GetRasterBand(2).ReadAsArray(c0, r0, c1 - c0, r1 - r0).astype(np.float64)
        if not np.isfinite(line).any():
            continue
        rr, cc = imap.from_original(line, pix)
        fin = np.isfinite(rr) & np.isfinite(cc) & (rr >= -0.5) & (rr <= imap.rows - 0.5) \
            & (cc >= -0.5) & (cc <= imap.cols - 0.5)
        if not fin.any():
            continue
        wr0 = max(0, int(np.floor(rr[fin].min())) - 2)
        wr1 = min(imap.rows, int(np.ceil(rr[fin].max())) + 3)
        wc0 = max(0, int(np.floor(cc[fin].min())) - 2)
        wc1 = min(imap.cols, int(np.ceil(cc[fin].max())) + 3)
        rr = np.where(fin, rr - wr0, np.nan)
        cc = np.where(fin, cc - wc0, np.nan)
        arrs = []
        for path, vt in _W["sources"]:
            win = _read_window(path, wr0, wr1, wc0, wc1)
            arrs.append(sample(win, rr, cc, vt, _W["method"]))
        out.append((r0, c0, arrs))
    ds = None
    return out


def resample_files(lut_path, imap: IndexMap, sources, out_datasets, grid, tile=512, batch_tiles=8,
                   max_workers=None, method="auto", progress_callback=None, verbose=True):
    """Resample every (path, value_type) in ``sources`` into the matching GDAL dataset."""
    from .lut import _pbar, _tick, batches, make_tiles
    tiles = make_tiles(grid.height, grid.width, tile)
    tasks = batches(tiles, batch_tiles)
    init = (lut_path, imap.to_dict(), imap.aux_arrays(), sources, method)
    if max_workers is None:
        max_workers = max(1, (os.cpu_count() or 2) - 1)
    max_workers = min(max_workers, len(tasks))
    pbar = _pbar(len(tasks), "resample", verbose and progress_callback is None)
    done = 0

    def _write(res):
        for r0, c0, arrs in res:
            for ds, a in zip(out_datasets, arrs):
                ds.GetRasterBand(1).WriteArray(a, c0, r0)

    if max_workers <= 1:
        _rs_init(*init)
        for t in tasks:
            _write(_rs_task(t))
            done += 1
            _tick(pbar, progress_callback, done, len(tasks))
    else:
        with ProcessPoolExecutor(max_workers=max_workers, initializer=_rs_init, initargs=init) as ex:
            for fut in as_completed([ex.submit(_rs_task, t) for t in tasks]):
                _write(fut.result())
                done += 1
                _tick(pbar, progress_callback, done, len(tasks))
    if pbar:
        pbar.close()
