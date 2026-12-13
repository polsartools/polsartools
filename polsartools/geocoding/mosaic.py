"""Geocode several sub-swaths (ScanSAR) and mosaic them on ONE map grid, tile by tile.

Why geocode-then-merge instead of mosaicking in radar geometry: each sub-swath keeps its own
PRF / line timing and slant-range grid (ALOS-2 WBD: 2270-3315 Hz), so no radar-geometry resampling
is needed, and the seams are decided on the ground where the overlaps are exact.

Speed: all sub-swaths of one acquisition share the orbit and are zero-Doppler, so every map pixel
needs ONE Range-Doppler solve (t, R); the sub-swath and its line / pixel then follow from t and R
directly. The seam between two sub-swaths is at the middle of their slant-range overlap (the same
slant range seen from both, so the seam is consistent on any terrain).

Memory: nothing is held for the whole grid. The DEM is warped to the grid on disk by GDAL, and the
lookup table, the extras and the outputs are computed and written tile by tile (``tile_size``^2
pixels, ``batch_tiles`` per task). Tasks run in local processes or on any executor (cluster).

Layout of the cache (``<product>/geocode_cache/mosaic_<key>/``):
    mosaic_lut.tif   swath, line, pixel (original grid of that swath), slant_range, look_e/n/u,
                     look_angle, ground_angle
    dem_on_grid.tif  DEM heights as delivered (before the geoid), height.tif ellipsoidal heights
    local_incidence_angle.tif, incidence_angle_ellipsoid.tif, layover_shadow_mask.tif
"""
from __future__ import annotations

import copy
import glob
import hashlib
import json
import math
import os
import time as _time

import numpy as np
from osgeo import gdal

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]

from polsartools.meta.index_map import IndexMap
from polsartools.meta.sidecar import read_meta
from polsartools.meta.value_types import CLASS, COMPLEX, infer_value_type

from .geometry import SARGeometry
from .grid import OutputGrid, auto_crs
from .parallel import run_tasks

gdal.UseExceptions()

MLUT_BANDS = ["swath", "line", "pixel", "slant_range", "look_e", "look_n", "look_u", "look_angle",
              "ground_angle"]
MLUT_FILE = "mosaic_lut.tif"
EXTRA_FILES = {"lia": "local_incidence_angle", "inc": "incidence_angle_ellipsoid",
               "mask": "layover_shadow_mask", "height": "height"}
_INTENSITY = ("C11", "T11", "s11", "HH", "hh", "VV", "vv", "span", "Span", "C22", "T22")
LAYOVER, SHADOW, NO_DATA = 1, 2, 4


# ----------------------------------------------------------------------------- inputs
def find_swath_dirs(in_dirs):
    """A list of folders, a glob, or a parent folder holding ``*_F<n>`` folders -> sorted list."""
    if isinstance(in_dirs, (list, tuple)):
        dirs = [os.path.abspath(d) for d in in_dirs]
    elif any(ch in str(in_dirs) for ch in "*?["):
        dirs = sorted(os.path.abspath(d) for d in glob.glob(in_dirs) if os.path.isdir(d))
    else:
        in_dirs = str(in_dirs).rstrip("/\\")
        if os.path.isdir(in_dirs) and not glob.glob(in_dirs + "_F[0-9]*"):
            cand = glob.glob(os.path.join(in_dirs, "*_F[0-9]*"))      # parent folder of the sub-swaths
        else:
            cand = glob.glob(in_dirs + "_F[0-9]*")                      # e.g. "scene/C2" -> scene/C2_F*
        cand = sorted(d for d in cand if os.path.isdir(d) and os.path.isfile(os.path.join(d, "polsartools.json")))
        groups = sorted({os.path.basename(d).rsplit("_F", 1)[0] for d in cand})
        if len(groups) > 1:
            raise ValueError(f"{in_dirs} holds several products {groups}; pass one, e.g. "
                             f"geocode_mosaic('{os.path.join(in_dirs, groups[0])}')")
        dirs = [os.path.abspath(d) for d in cand]
    if not dirs:
        raise FileNotFoundError(f"No sub-swath folders (with polsartools.json) in {in_dirs}")
    return dirs


def _rasters(folder, meta, names=None):
    if names:
        out = {}
        for n in names:
            b = os.path.splitext(os.path.basename(n))[0]
            hits = [os.path.join(folder, b + e) for e in (".tif", ".bin") if os.path.isfile(os.path.join(folder, b + e))]
            if not hits:
                raise FileNotFoundError(f"{b} missing in {folder}")
            out[b] = hits[0]
        return out
    outs = (meta or {}).get("outputs") or {}
    files = [os.path.join(folder, f) for f in outs if os.path.isfile(os.path.join(folder, f))]
    if not files:
        files = sorted(glob.glob(os.path.join(folder, "*.tif")) + glob.glob(os.path.join(folder, "*.bin")))
    return {os.path.splitext(os.path.basename(f))[0]: f for f in sorted(files)}


class Swath:
    def __init__(self, folder, names=None):
        self.dir = folder
        self.meta, self.aux = read_meta(folder)
        if not self.meta or self.meta.get("geometry_status") != "full" or not self.meta.get("index_map"):
            raise ValueError(f"{folder}: no full radar geometry in polsartools.json")
        if self.meta.get("geocoded"):
            raise ValueError(f"{folder} is already geocoded")
        self.geom = SARGeometry.from_meta(self.meta)
        self.imap = IndexMap.from_dict(self.meta["index_map"], self.aux)
        self.files = _rasters(folder, self.meta, names)
        self.id = int((self.meta.get("radar_grid") or {}).get("swath") or 0)
        for n, f in self.files.items():
            ds = gdal.Open(f)
            shp = (ds.RasterYSize, ds.RasterXSize)
            ds = None
            if shp != (self.imap.rows, self.imap.cols):
                raise ValueError(f"{f} is {shp}, index map says {(self.imap.rows, self.imap.cols)}")

    @property
    def far_range(self):
        g = self.geom
        return g.near_range + (g.n_pixels - 1) * g.range_pixel_spacing


def _same_orbit(a, b):
    oa, ob = a.meta["orbit"], b.meta["orbit"]
    return (oa["ref_time"] == ob["ref_time"] and np.allclose(oa["t"], ob["t"]) and
            np.allclose(oa["pos"], ob["pos"]) and np.allclose(oa["vel"], ob["vel"]))


def swath_table(swaths, geometry_offsets=None):
    """Arrays (sorted by near range) used by the kernels + the seams."""
    dt_off, dr_off = (0.0, 0.0) if geometry_offsets is None else (float(v) for v in geometry_offsets)
    g = [s.geom for s in swaths]
    tab = {
        "id": np.array([s.id for s in swaths], np.int64),
        "t0": np.array([x.first_line_time + dt_off for x in g]), "dt": np.array([x.line_time_interval for x in g]),
        "nl": np.array([x.n_lines for x in g], np.int64), "R0": np.array([x.near_range + dr_off for x in g]),
        "dr": np.array([x.range_pixel_spacing for x in g]), "np": np.array([x.n_pixels for x in g], np.int64),
    }
    far = tab["R0"] + (tab["np"] - 1) * tab["dr"]
    tab["cut"] = 0.5 * (far[:-1] + tab["R0"][1:])          # mid-overlap seams
    tab["overlap_m"] = far[:-1] - tab["R0"][1:]
    return tab


def envelope_geometry(swaths, tab):
    """One SARGeometry spanning all sub-swaths in time and range (for the single geo2rdr)."""
    g0 = swaths[0].geom
    ts = np.concatenate([tab["t0"], tab["t0"] + (tab["nl"] - 1) * tab["dt"]])
    rs = np.concatenate([tab["R0"], tab["R0"] + (tab["np"] - 1) * tab["dr"]])
    n = 100001
    t0, t1 = ts.min(), ts.max()
    r0, r1 = rs.min(), rs.max()
    return SARGeometry(g0.orbit, float(t0), float((t1 - t0) / (n - 1)), float(r0), float((r1 - r0) / (n - 1)),
                       n, n, g0.wavelength, g0.look_side, True, doppler_t0=g0.doppler_t0,
                       doppler_coeffs=g0.doppler_coeffs, body=g0.body)


@njit(cache=True)
def assign_kernel(t, R, ok, t0, dt, nl, R0, dr, npx, cut, out_s, out_l, out_p):
    """Sub-swath by the seams (fall back to a neighbour where the chosen one has no line)."""
    ns = t0.shape[0]
    rows, cols = t.shape
    for i in range(rows):
        for j in range(cols):
            out_s[i, j] = -1
            out_l[i, j] = np.nan
            out_p[i, j] = np.nan
            if not ok[i, j]:
                continue
            r = R[i, j]
            k = 0
            while k < ns - 1 and r > cut[k]:
                k += 1
            for d in range(3):
                kk = k if d == 0 else (k - 1 if d == 1 else k + 1)
                if kk < 0 or kk >= ns:
                    continue
                ln = (t[i, j] - t0[kk]) / dt[kk]
                px = (r - R0[kk]) / dr[kk]
                if ln >= -0.5 and ln <= nl[kk] - 0.5 and px >= -0.5 and px <= npx[kk] - 0.5:
                    out_s[i, j] = kk
                    out_l[i, j] = ln
                    out_p[i, j] = px
                    break


# ----------------------------------------------------------------------------- workers
_CACHE = {}


def _ctx_state(ctx):
    st = _CACHE.get(ctx["key"])
    if st is None:
        from pyproj import Transformer
        from .orbit import Orbit
        from .body import Body
        meta = {"orbit": ctx["orbit"], "radar_grid": ctx["env_radar_grid"], "body": ctx["body"]}
        geom = SARGeometry.from_meta(meta)
        st = {"geom": geom, "tr": Transformer.from_crs(ctx["grid_wkt"], Body.from_dict(ctx["body"]).geographic_crs,
                                                         always_xy=True)}
        geom.orbit.tables()
        if len(_CACHE) > 8:
            _CACHE.clear()
        _CACHE[ctx["key"]] = st
    return st


def _geoid_interp(ctx, lat, lon):
    g = ctx.get("geoid")
    if g is None:
        return 0.0
    if np.isscalar(g):
        return float(g)
    glat, glon, N = g
    fy = np.clip((lat - glat[0]) / (glat[1] - glat[0]), 0, len(glat) - 1.000001)
    fx = np.clip((lon - glon[0]) / (glon[1] - glon[0]), 0, len(glon) - 1.000001)
    y0 = np.floor(fy).astype(int)
    x0 = np.floor(fx).astype(int)
    wy = fy - y0
    wx = fx - x0
    return ((1 - wy) * (1 - wx) * N[y0, x0] + (1 - wy) * wx * N[y0, x0 + 1] +
            wy * (1 - wx) * N[y0 + 1, x0] + wy * wx * N[y0 + 1, x0 + 1])


def _read_dem(ctx, r0, r1, c0, c1):
    if ctx["dem_const"] is not None:
        return np.full((r1 - r0, c1 - c0), ctx["dem_const"], np.float64)
    ds = gdal.Open(ctx["dem_path"])
    a = ds.GetRasterBand(1).ReadAsArray(c0, r0, c1 - c0, r1 - r0).astype(np.float64)
    ds = None
    a[~np.isfinite(a) | (a < -1e4)] = np.nan
    return a


def _mlut_task(ctx, tiles):
    from .rangedoppler import geo2rdr
    st = _ctx_state(ctx)
    gt = ctx["gt"]
    H_, W_ = ctx["shape"]
    tab = ctx["tab"]
    out = []
    for (r0, r1, c0, c1) in tiles:
        er0, er1, ec0, ec1 = max(0, r0 - 1), min(H_, r1 + 1), max(0, c0 - 1), min(W_, c1 + 1)
        dem = _read_dem(ctx, er0, er1, ec0, ec1)
        if not np.isfinite(dem).any():
            continue
        C, R = np.meshgrid(np.arange(ec0, ec1) + 0.5, np.arange(er0, er1) + 0.5)
        lon, lat = st["tr"].transform(gt[0] + C * gt[1], gt[3] + R * gt[5])
        lon = np.asarray(lon, np.float64)
        lat = np.asarray(lat, np.float64)
        h = dem + _geoid_interp(ctx, lat, lon)
        o = geo2rdr(st["geom"], lat, lon, h)
        sw = np.empty(lat.shape, np.int64)
        ln = np.empty(lat.shape)
        px = np.empty(lat.shape)
        assign_kernel(o["t"], o["R"], o["valid"], tab["t0"], tab["dt"], tab["nl"], tab["R0"], tab["dr"],
                      tab["np"], tab["cut"], sw, ln, px)
        valid = sw >= 0
        # local incidence (surface normal from the DEM, grid convergence of the tile centre)
        dx, dy = ctx["metric_spacing"]
        dhr, dhc = np.gradient(h) if min(h.shape) > 1 else (np.zeros_like(h), np.zeros_like(h))
        gx, gy = dhc / dx, -dhr / dy
        cg, sg = math.cos(ctx["convergence"]), math.sin(ctx["convergence"])
        gx, gy = gx * cg + gy * sg, -gx * sg + gy * cg
        nrm = np.sqrt(gx * gx + gy * gy + 1.0)
        le, lnn, lu = (o[k].astype(np.float64) for k in ("le", "ln", "lu"))
        cos_lia = (-gx * le - gy * lnn + lu) / nrm
        lia = np.degrees(np.arccos(np.clip(cos_lia, -1, 1)))
        inc = np.degrees(np.arccos(np.clip(lu, -1, 1)))
        # active layover: slant range decreasing away from the sensor on the ground
        Rm = np.where(valid, o["R"], np.nan)
        dRr, dRc = np.gradient(Rm) if min(h.shape) > 1 else (np.zeros_like(h), np.zeros_like(h))
        rx, ry = dRc / dx, -dRr / dy
        rx, ry = rx * cg + ry * sg, -rx * sg + ry * cg
        hz = np.sqrt(le * le + lnn * lnn) + 1e-12
        dRds = -(rx * le + ry * lnn) / hz
        mask = np.zeros(h.shape, np.uint8)
        mask[valid & (dRds < 0)] |= LAYOVER
        mask[valid & (lia >= 90.0)] |= SHADOW
        mask[~valid] |= NO_DATA
        sl = (slice(r0 - er0, r0 - er0 + (r1 - r0)), slice(c0 - ec0, c0 - ec0 + (c1 - c0)))
        v = valid[sl]
        lut = np.stack([np.where(v, sw[sl], np.nan), ln[sl], px[sl], np.where(v, o["R"][sl], np.nan),
                        np.where(v, le[sl], np.nan), np.where(v, lnn[sl], np.nan), np.where(v, lu[sl], np.nan),
                        np.where(v, o["look"][sl], np.nan), np.where(v, o["gang"][sl], np.nan)]).astype(np.float32)
        out.append((r0, c0, lut, h[sl].astype(np.float32), np.where(v, lia[sl], np.nan).astype(np.float32),
                    np.where(v, inc[sl], np.nan).astype(np.float32), mask[sl]))
    return out


def _sample_swath(sctx, path, vt, line, pix, method):
    from .resample import sample
    imap = sctx["imap_obj"]
    rr, cc = imap.from_original(line, pix)
    fin = np.isfinite(rr) & np.isfinite(cc) & (rr >= -0.5) & (rr <= imap.rows - 0.5) \
        & (cc >= -0.5) & (cc <= imap.cols - 0.5)
    if not fin.any():
        return None, fin
    wr0 = max(0, int(np.floor(rr[fin].min())) - 2)
    wr1 = min(imap.rows, int(np.ceil(rr[fin].max())) + 3)
    wc0 = max(0, int(np.floor(cc[fin].min())) - 2)
    wc1 = min(imap.cols, int(np.ceil(cc[fin].max())) + 3)
    ds = gdal.Open(path)
    win = ds.GetRasterBand(1).ReadAsArray(wc0, wr0, wc1 - wc0, wr1 - wr0)
    ds = None
    return sample(win, np.where(fin, rr - wr0, np.nan), np.where(fin, cc - wc0, np.nan), vt, method), fin


def _mres_task(ctx, tiles):
    if "imap_objs" not in ctx:
        ctx["imap_objs"] = [IndexMap.from_dict(d, a) for d, a in ctx["imaps"]]
    tab = ctx["tab"]
    ns = len(tab["t0"])
    names = ctx["names"]
    lut_ds = gdal.Open(ctx["lut"])
    out = []
    qa = np.zeros((max(ns - 1, 1), 3))   # per seam: sum dB, sum dB^2, n
    for (r0, r1, c0, c1) in tiles:
        rd = lambda b: lut_ds.GetRasterBand(b).ReadAsArray(c0, r0, c1 - c0, r1 - r0).astype(np.float64)
        sw = rd(1)
        if not np.isfinite(sw).any():
            continue
        line, pix = rd(2), rd(3)
        s = np.where(np.isfinite(sw), sw, -1).astype(np.int64)
        t = np.full(s.shape, np.nan)
        rng = np.full(s.shape, np.nan)
        for k in np.unique(s[s >= 0]):      # (t, R) in float64 from the stored line / pixel
            m = s == k
            t[m] = tab["t0"][k] + line[m] * tab["dt"][k]
            rng[m] = tab["R0"][k] + pix[m] * tab["dr"][k]
        # every sub-swath that sees each pixel (feather / fallback / seam statistics)
        cand = sorted({int(k) + d for k in np.unique(s[s >= 0]) for d in (-1, 0, 1) if 0 <= int(k) + d < ns})
        vals = {}
        weights = {}
        for k in cand:
            lk = (t - tab["t0"][k]) / tab["dt"][k]
            pk = (rng - tab["R0"][k]) / tab["dr"][k]
            cov = np.isfinite(lk) & (lk >= -0.5) & (lk <= tab["nl"][k] - 0.5) & (pk >= -0.5) & (pk <= tab["np"][k] - 0.5)
            if not cov.any():
                continue
            sctx = {"imap_obj": ctx["imap_objs"][k]}
            vk = []
            for n in names:
                path, vt = ctx["sources"][k][n]
                v, fin = _sample_swath(sctx, path, vt, np.where(cov, lk, np.nan), np.where(cov, pk, np.nan),
                                       ctx["method"])
                if v is None:
                    vk = None
                    break
                vk.append(v)
            if vk is None:
                continue
            vals[k] = vk
            weights[k] = np.where(cov, np.minimum(pk + 0.5, tab["np"][k] - 0.5 - pk), 0.0)
        res = []
        for i, n in enumerate(names):
            vt = ctx["vtypes"][n]
            cplx = vt == COMPLEX or any(np.iscomplexobj(vals[k][i]) for k in vals)
            dtype = np.complex64 if cplx else np.float32
            if ctx["blend"] == "feather" and not cplx and vt != CLASS:
                acc = np.zeros(s.shape)
                wsum = np.zeros(s.shape)
                for k in vals:
                    v = vals[k][i].astype(np.float64)
                    w = np.where(np.isfinite(v), np.maximum(weights[k], 0.0), 0.0)
                    acc += np.where(w > 0, v, 0.0) * w
                    wsum += w
                o = np.where(wsum > 0, acc / np.where(wsum > 0, wsum, 1), np.nan).astype(np.float32)
                res.append(o)
                continue
            o = np.full(s.shape, np.nan, dtype) if not cplx else np.zeros(s.shape, dtype)
            have = np.zeros(s.shape, bool)
            for k in vals:          # chosen sub-swath first
                v = vals[k][i]
                m = (s == k) & (np.isfinite(v) if not cplx else (v != 0))
                o[m] = v[m]
                have |= m
            for k in vals:          # fallback where the chosen one has no data
                v = vals[k][i]
                m = ~have & (np.isfinite(v) if not cplx else (v != 0))
                o[m] = v[m]
                have |= m
            res.append(o)
        # seam statistics (first intensity-like band)
        qi = ctx["qa_index"]
        if qi is not None:
            for k in vals:
                if k + 1 in vals:
                    a, b = vals[k][qi], vals[k + 1][qi]
                    if np.iscomplexobj(a):
                        a, b = np.abs(a) ** 2, np.abs(b) ** 2
                    m = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
                    if m.any():
                        d = 10 * np.log10(a[m] / b[m])
                        qa[k] += (d.sum(), (d * d).sum(), d.size)
        out.append((r0, c0, res))
    lut_ds = None
    return out, qa


# ----------------------------------------------------------------------------- helpers
def _create(path, grid, bands=1, dtype=gdal.GDT_Float32, nodata=np.nan, names=None, comp=True, tile=512,
            fmt="GTiff"):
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


def _tiles(grid, tile, batch):
    t = [(r, min(grid.height, r + tile), c, min(grid.width, c + tile))
         for r in range(0, grid.height, tile) for c in range(0, grid.width, tile)]
    return [t[i:i + batch] for i in range(0, len(t), batch)]


def _geoid_field(kind, bbox, step=0.05):
    from .dem import geoid_on_grid
    if kind is None:
        return None
    if isinstance(kind, (int, float)):
        return float(kind)
    w, s, e, n = bbox
    glat = np.arange(s - step, n + 2 * step, step)
    glon = np.arange(w - step, e + 2 * step, step)
    LO, LA = np.meshgrid(glon, glat)
    if isinstance(kind, str) and os.path.isfile(kind):
        ds = gdal.Warp("", kind, format="MEM", outputBounds=(glon[0] - step / 2, glat[0] - step / 2,
                                                              glon[-1] + step / 2, glat[-1] + step / 2),
                       width=len(glon), height=len(glat), dstSRS="EPSG:4326", resampleAlg="bilinear",
                       outputType=gdal.GDT_Float32)
        N = ds.GetRasterBand(1).ReadAsArray()[::-1].astype(np.float64)
        ds = None
    else:
        N = np.asarray(geoid_on_grid(kind, LA, LO), np.float64)
    return (glat, glon, N)


def _warp_dem_to_file(dsrc, grid, path):
    b = grid.bounds()
    gdal.Warp(path, dsrc.gdal_source(), format="GTiff", outputBounds=b, width=grid.width, height=grid.height,
              dstSRS=grid.wkt, resampleAlg="bilinear", outputType=gdal.GDT_Float32, dstNodata=np.nan,
              multithread=True, creationOptions=["TILED=YES", "BLOCKXSIZE=512", "BLOCKYSIZE=512",
                                                 "BIGTIFF=IF_SAFER", "COMPRESS=DEFLATE", "PREDICTOR=3"])


def _writable(d):
    try:
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, ".pst_write_test")
        open(p, "w").close()
        os.remove(p)
        return True
    except OSError:
        return False


# ----------------------------------------------------------------------------- main
def geocode_mosaic(in_dirs, dem=None, spacing="auto", crs="auto", files=None, out_dir=None, blend="cut",
                   resampling="auto", geoid="auto", dem_vertical=None, extras=("lia", "mask"), fmt="tif",
                   comp=True, cog=False, ovr=(2, 4, 8, 16), tile_size=512, batch_tiles=4, max_workers=None,
                   executor=None, lut_dir=None, reuse_lut=True, bounds=None, geometry_offsets=None,
                   refine="auto", refine_swath=None, refine_spacing="auto", refine_max_pixels=20e6,
                   progress_callback=None, verbose=True, **dem_kwargs):
    """Terrain-correct several sub-swaths of one acquisition and mosaic them on one map grid.

    >>> import polsartools as pst
    >>> pst.import_alos_scansar_l11(scene, mat="C2", azlks=25, rglks=5)       # C2_F1 ... C2_F5
    >>> pst.geocode_mosaic(scene, dem="COP30", spacing=50)                     # -> scene/C2_F_geo

    Parameters (as ``pst.geocode`` unless noted)
    ----------
    in_dirs : list of sub-swath folders, a glob, or the parent folder of ``*_F<n>`` folders.
        Any polsartools product of the sub-swaths works (C2, filtered C2, decompositions ...), as
        long as every folder has the same raster names and its ``polsartools.json``.
    blend : "cut" (default; seam at mid-overlap, each pixel from one sub-swath, the other one fills
        gaps) or "feather" (linear ramp over the overlap; not for complex rasters or class maps).
    extras : any of "lia", "inc", "mask", "height" (tile-wise: active layover / shadow only).
    max_workers, executor : local processes, or any concurrent.futures executor (cluster).
    geometry_offsets : (time_s, slant_range_m) applied to all sub-swaths.
    refine : "auto" | True | False
        Image-to-DEM refinement as in ``pst.geocode``: measured on one sub-swath (``refine_swath``,
        default the middle one), and the offsets found are applied to every sub-swath (they share
        orbit and timing). Needs a real DEM.
    refine_spacing : "auto" | float
        Grid spacing of the refinement geocodes. "auto": the mosaic spacing, coarsened so that the
        sub-swath grid stays below ``refine_max_pixels`` (20 Mpixel: ~50 m for an ALOS-2 WBD
        sub-swath), because ``pst.geocode`` holds its grid in memory.

    Returns dict(out_dir, files, lut_dir, grid, report).
    """
    from pyproj import CRS, Transformer
    from polsartools.meta.history import propagate
    from .api import auto_spacing, footprint
    from .dem import dem_height_range, resolve_dem

    t_start = _time.time()
    log = print if verbose else (lambda *a, **k: None)
    dirs = find_swath_dirs(in_dirs)
    swaths = [Swath(d, files) for d in dirs]
    swaths.sort(key=lambda s: s.geom.near_range)
    names = list(swaths[0].files)
    for s in swaths[1:]:
        if set(s.files) != set(names):
            raise ValueError(f"{s.dir} has rasters {sorted(s.files)}, {swaths[0].dir} has {sorted(names)}")
        if not _same_orbit(swaths[0], s):
            raise NotImplementedError("sub-swaths with different orbits: geocode them separately")
    dops = [s.geom.doppler_coeffs for s in swaths]
    if any(d is not None and np.any(d) for d in dops) and not all(
            d is not None and np.allclose(d, dops[0]) for d in dops):
        raise NotImplementedError("sub-swaths with different Doppler geometry are not supported")
    body = swaths[0].geom.body
    if blend not in ("cut", "feather"):
        raise ValueError("blend must be 'cut' or 'feather'")
    out_dir = os.path.abspath(out_dir or os.path.join(os.path.dirname(dirs[0]),
                                                      os.path.basename(dirs[0]).rsplit("_F", 1)[0] + "_geo"))
    os.makedirs(out_dir, exist_ok=True)
    src_dir = (swaths[0].meta.get("source") or {}).get("product_dir")
    work_dir = lut_dir or (os.path.join(src_dir, "geocode_cache") if src_dir and _writable(src_dir)
                           else os.path.join(os.path.dirname(out_dir), "geocode_cache"))
    os.makedirs(work_dir, exist_ok=True)

    # ---- footprint, DEM, grid
    lat0, lon0 = map(np.concatenate, zip(*[footprint(s.geom, s.imap, (0.0,)) for s in swaths]))
    m = 0.1
    bbox0 = (lon0.min() - m, lat0.min() - m, lon0.max() + m, lat0.max() + m)
    dsrc = resolve_dem(dem, bbox0, work_dir, body, dem_vertical, **dem_kwargs)
    hmin, hmax = dem_height_range(dsrc, bbox0, body)
    if dsrc.vertical.startswith("geoid") or geoid not in ("auto", None):
        hmin, hmax = hmin - 110.0, hmax + 90.0
    lat, lon = map(np.concatenate, zip(*[footprint(s.geom, s.imap, (hmin, hmax)) for s in swaths]))
    if isinstance(crs, str) and crs.lower() == "auto":
        crs = auto_crs(body, float(np.mean(lon)), float(np.mean(lat)), (float(lat.min()), float(lat.max())))
    crs = CRS.from_user_input(crs)
    if spacing == "auto":
        spacing = max(auto_spacing(s.geom, s.imap, s.meta) for s in swaths)
        if crs.is_geographic:
            spacing = spacing / (np.radians(1.0) * body.a)

    # ---- refinement on one sub-swath (offsets shared by all)
    refinement = None
    if refine and dsrc.constant is None and geometry_offsets is None:
        from .api import geocode as _geocode
        k = len(swaths) // 2 if refine_swath is None else next(
            i for i, s in enumerate(swaths) if s.id == int(refine_swath))
        img = next((n for n in _INTENSITY if n in names), None)
        if img is None:
            log("Refinement skipped: no intensity raster (C11/T11/s11...)")
        else:
            log(f"Image-to-DEM refinement on sub-swath F{swaths[k].id} ({img}) ...")
            rdir = os.path.join(out_dir, f"_refine_F{swaths[k].id}")
            try:
                rsp = refine_spacing
                if rsp == "auto":      # bounded memory: the refinement geocodes one sub-swath ~5 times, whole-grid
                    la, lo = footprint(swaths[k].geom, swaths[k].imap, (hmin,))
                    xx, yy = Transformer.from_crs(CRS.from_user_input(body.geographic_crs), crs,
                                                  always_xy=True).transform(lo, la)
                    area = float(np.ptp(xx) * np.ptp(yy))
                    rsp = spacing
                    if area / spacing ** 2 > refine_max_pixels and not crs.is_geographic:
                        # smallest whole multiple of the mosaic spacing (10 % tolerance): 25 m -> 50 m for F3
                        rsp = spacing * max(1, math.ceil(math.sqrt(area / spacing ** 2 / refine_max_pixels) - 0.1))
                log(f"Refinement grid spacing {rsp:g}")
                r = _geocode(swaths[k].files[img], dem=dsrc.path, dem_vertical=dsrc.vertical, spacing=rsp,
                                 crs=crs.to_wkt(), out_dir=rdir, extras=(), refine=refine, geoid=geoid,
                                 max_workers=max_workers, verbose=verbose)
                refinement = r.get("refinement")
            except Exception as e:      # never lose the mosaic because of the refinement
                refinement = {"status": f"skipped: refinement failed ({e})"}
                log("Refinement " + refinement["status"])
            if refinement and str(refinement.get("status", "")).startswith("applied"):
                go = refinement["geometry_offsets"]
                geometry_offsets = (go["time_s"], go["slant_range_m"])
                log(f"Applying time {geometry_offsets[0]:+.4f} s, slant range {geometry_offsets[1]:+.1f} m "
                    "to all sub-swaths")

    tab = swath_table(swaths, geometry_offsets)
    env = envelope_geometry(swaths, tab)
    if bounds is None:
        x, y = Transformer.from_crs(CRS.from_user_input(body.geographic_crs), crs, always_xy=True).transform(lon, lat)
        bounds = (np.min(x), np.min(y), np.max(x), np.max(y))
    grid = OutputGrid.from_bounds(bounds, spacing, crs)
    log(f"Mosaic of {len(swaths)} sub-swaths (F{', F'.join(str(s.id) for s in swaths)}): grid "
        f"{grid.width} x {grid.height} @ {spacing:g} in {crs.name}; seams at slant range "
        f"{', '.join(f'{c / 1e3:.2f} km' for c in tab['cut'])}")

    # ---- geoid
    if geoid == "auto":
        geoid_kind = dsrc.vertical.split(":", 1)[1] if dsrc.vertical.startswith("geoid") else None
    else:
        geoid_kind = geoid
    gfield = _geoid_field(geoid_kind, bbox0)
    geoid_tag = str(geoid_kind)
    if isinstance(gfield, tuple):
        geoid_tag += f"|N0={float(np.median(gfield[2])):.2f}"

    # ---- lookup table (cached)
    payload = json.dumps({"swaths": [{"orbit": s.meta["orbit"], "rg": s.meta["radar_grid"]} for s in swaths],
                          "off": geometry_offsets, "gt": list(grid.gt), "w": grid.width, "h": grid.height,
                          "crs": grid.wkt, "dem": dsrc.label, "geoid": geoid_tag, "v": 1}, sort_keys=True, default=str)
    key = hashlib.sha1(payload.encode()).hexdigest()[:16]
    cdir = os.path.join(work_dir, "mosaic_" + key)
    have = reuse_lut and os.path.isfile(os.path.join(cdir, "done.json"))
    if not have:
        os.makedirs(cdir, exist_ok=True)
        dem_path = None
        if dsrc.constant is None:
            dem_path = os.path.join(cdir, "dem_on_grid.tif")
            log("Warping the DEM to the map grid ...")
            _warp_dem_to_file(dsrc, grid, dem_path)
        ctx = {"key": key, "orbit": swaths[0].meta["orbit"], "body": swaths[0].meta["body"],
               "env_radar_grid": env.to_meta()["radar_grid"], "grid_wkt": grid.wkt, "gt": grid.gt,
               "shape": grid.shape, "tab": tab, "dem_path": dem_path, "dem_const": dsrc.constant,
               "geoid": gfield, "metric_spacing": grid.metric_spacing(body),
               "convergence": grid.grid_convergence(body)}
        lut_ds = _create(os.path.join(cdir, MLUT_FILE), grid, len(MLUT_BANDS), names=MLUT_BANDS, tile=tile_size)
        ext = {n: _create(os.path.join(cdir, f + ".tif"), grid, 1,
                          dtype=gdal.GDT_Byte if n == "mask" else gdal.GDT_Float32,
                          nodata=None if n == "mask" else np.nan, names=[f], tile=tile_size)
               for n, f in EXTRA_FILES.items()}

        def put(res):
            for r0, c0, lut, h, lia, inc, mask in res:
                for b in range(lut.shape[0]):
                    lut_ds.GetRasterBand(b + 1).WriteArray(lut[b], c0, r0)
                ext["height"].GetRasterBand(1).WriteArray(h, c0, r0)
                ext["lia"].GetRasterBand(1).WriteArray(lia, c0, r0)
                ext["inc"].GetRasterBand(1).WriteArray(inc, c0, r0)
                ext["mask"].GetRasterBand(1).WriteArray(mask, c0, r0)

        t1 = _time.time()
        run_tasks(_mlut_task, [(ctx, b) for b in _tiles(grid, tile_size, batch_tiles)], put,
                  max_workers=max_workers, executor=executor, desc="geo2rdr", verbose=verbose,
                  progress_callback=progress_callback)
        ext["mask"].SetMetadataItem("bits", "1=layover 2=shadow 4=no_data (active layover/shadow, tile-wise)")
        lut_ds = None
        for k in list(ext):
            ext[k] = None
        with open(os.path.join(cdir, "done.json"), "w") as f:
            json.dump({"key": key, "dem": dsrc.label, "geoid": geoid_tag, "seconds": _time.time() - t1,
                       "grid": {"gt": grid.gt, "w": grid.width, "h": grid.height}}, f)
    else:
        log(f"Reusing cached mosaic lookup table {cdir}")

    # ---- resample all rasters of all sub-swaths
    vtypes = {}
    for n in names:
        f = swaths[0].files[n]
        ds = gdal.Open(f)
        dt = gdal.GetDataTypeName(ds.GetRasterBand(1).DataType)
        ds = None
        vtypes[n] = ((swaths[0].meta.get("outputs") or {}).get(os.path.basename(f)) or {}).get("value_type") \
            or infer_value_type(f, dt)
    qa_index = next((names.index(n) for n in _INTENSITY if n in names), None)
    ext_ = ".bin" if fmt == "bin" else ".tif"
    drv = "ENVI" if fmt == "bin" else "GTiff"
    outs, dss = [], []
    for n in names:
        _d = gdal.Open(swaths[0].files[n])
        cplx = vtypes[n] == COMPLEX or gdal.GetDataTypeName(_d.GetRasterBand(1).DataType).startswith("C")
        _d = None
        gdt = gdal.GDT_CFloat32 if cplx else gdal.GDT_Float32
        o = os.path.join(out_dir, n + ext_)
        dss.append(_create(o, grid, 1, dtype=gdt, nodata=None if cplx else np.nan, comp=comp, tile=tile_size,
                           fmt=drv))
        outs.append(o)
    rctx = {"lut": os.path.join(cdir, MLUT_FILE), "tab": tab, "names": names, "vtypes": vtypes,
            "imaps": [(s.imap.to_dict(), s.imap.aux_arrays()) for s in swaths],
            "sources": [{n: (s.files[n], vtypes[n]) for n in names} for s in swaths],
            "method": resampling, "blend": blend, "qa_index": qa_index}
    qa = np.zeros((max(len(swaths) - 1, 1), 3))

    def put2(res):
        tiles_out, q = res
        qa[:] += q
        for r0, c0, arrs in tiles_out:
            for ds, a in zip(dss, arrs):
                ds.GetRasterBand(1).WriteArray(a, c0, r0)

    run_tasks(_mres_task, [(rctx, b) for b in _tiles(grid, tile_size, batch_tiles)], put2,
              max_workers=max_workers, executor=executor, desc="resample", verbose=verbose,
              progress_callback=progress_callback)
    for i in range(len(dss)):
        dss[i].FlushCache()
        dss[i] = None
    if cog and fmt != "bin":
        for o in outs:
            d = gdal.Open(o, gdal.GA_Update)
            d.BuildOverviews("AVERAGE", list(ovr))
            d = None
    extra_outs = []
    for e in extras or ():
        dst = os.path.join(out_dir, EXTRA_FILES[e] + ext_)
        gdal.Translate(dst, os.path.join(cdir, EXTRA_FILES[e] + ".tif"), format=drv)
        extra_outs.append(dst)

    # ---- report + metadata
    seams = []
    for k in range(len(swaths) - 1):
        s1, s2, n = qa[k]
        seams.append({"swaths": [int(swaths[k].id), int(swaths[k + 1].id)], "cut_slant_range_m": float(tab["cut"][k]),
                      "overlap_m": float(tab["overlap_m"][k]), "n_overlap_pixels": int(n),
                      "mean_db_difference": float(s1 / n) if n else None,
                      "std_db": float(np.sqrt(max(s2 / n - (s1 / n) ** 2, 0))) if n else None})
    report = {"swaths": [{"id": s.id, "dir": s.dir, "near_range_m": s.geom.near_range, "far_range_m": s.far_range,
                          "prf": (s.meta.get("radar_grid") or {}).get("prf")} for s in swaths],
              "seams": seams, "blend": blend, "grid": {"crs": crs.name, "spacing": spacing,
                                                       "width": grid.width, "height": grid.height},
              "dem": dsrc.label, "dem_vertical": dsrc.vertical, "geoid": geoid_tag,
              "geometry_offsets": None if geometry_offsets is None else list(map(float, geometry_offsets)),
              "refinement": refinement, "lut_dir": cdir, "seconds": round(_time.time() - t_start, 1),
              "qa_band": names[qa_index] if qa_index is not None else None}
    with open(os.path.join(out_dir, "mosaic_report.json"), "w") as f:
        json.dump(report, f, indent=1, default=str)
    if qa_index is not None:
        for sm in seams:
            if sm["mean_db_difference"] is not None:
                log(f"Seam F{sm['swaths'][0]}/F{sm['swaths'][1]}: {names[qa_index]} differs by "
                    f"{sm['mean_db_difference']:+.2f} dB in the overlap ({sm['n_overlap_pixels']} px)")
    mnew = copy.deepcopy(swaths[0].meta)
    mnew["map_grid"] = {"crs": grid.wkt, "geotransform": list(grid.gt), "width": grid.width, "height": grid.height,
                        "spacing": spacing, "method": "range-doppler mosaic", "blend": blend, "dem": dsrc.label,
                        "dem_vertical": dsrc.vertical, "geoid": geoid_tag, "lut": cdir,
                        "geometry_offsets": report["geometry_offsets"]}
    mnew["mosaic"] = {"swaths": [{"id": s.id, "radar_grid": s.meta["radar_grid"], "dir": s.dir} for s in swaths],
                      "seams": seams}
    vts = {os.path.basename(o): vtypes[n] for o, n in zip(outs, names)}
    vts.update({os.path.basename(o): ("class" if "mask" in o else "continuous") for o in extra_outs})
    propagate([swaths[0].files[n] for n in names], outs + extra_outs, effect={"kind": "geocoded"},
              step="geocode_mosaic", meta_override=mnew, aux_override={}, value_types=vts,
              extra={"method": "range-doppler mosaic", "lut": cdir})
    log(f"Mosaicked {len(outs)} raster(s) -> {out_dir} in {_time.time() - t_start:.1f} s")
    return {"out_dir": out_dir, "files": outs + extra_outs, "lut_dir": cdir, "grid": grid, "report": report}
