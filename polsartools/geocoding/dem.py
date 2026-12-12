"""DEM providers and geoid handling (GDAL based).

``dem`` accepted by :func:`polsartools.geocode` can be

* ``None`` or a number      -> flat terrain at that height above the body
* a file path               -> any GDAL raster (GeoTIFF, VRT, .hgt ...)
* a folder                  -> all DEM tiles inside, mosaicked as a VRT
* "SRTM1" | "SRTM3" | "COP30" | "COP90" -> downloaded with ``prepare_dem(bbox)``
* a callable ``fn(bbox)``   -> returns a path, a ``gdal.Dataset`` or
                               ``(array, geotransform, crs_wkt[, nodata])``
  with ``bbox = (west, south, east, north)`` in degrees on the target body.

Band scale/offset are applied (LOLA LDEM int16 x 0.5), and lunar DEMs holding the
radius instead of the height (values > R/2) get the body radius subtracted.
"""
from __future__ import annotations

import glob
import os
import sys
import warnings
from typing import Optional

import numpy as np
from osgeo import gdal, osr

gdal.UseExceptions()

# Downloaded DEMs are kept in their native vertical datum (prepare_dem(..., apply_correction=False))
# and the geoid is added once, by geocode. Letting prepare_dem convert as well applied it twice on
# a BIOMASS run (COP30 heights 58 m too low -> a fitted +40 m slant-range "offset").
DOWNLOADABLE = {"SRTM1": "geoid:egm96", "SRTM3": "geoid:egm96", "COP30": "geoid:egm2008", "COP90": "geoid:egm2008"}
_TILE_EXT = ("*.tif", "*.tiff", "*.hgt", "*.dem", "*.img", "*.bil", "*.vrt")


class DEMSource:
    """Resolved DEM: a GDAL-openable source (or constant) plus its vertical reference."""

    def __init__(self, path=None, dataset=None, constant: Optional[float] = None,
                 vertical: str = "ellipsoid", label: str = ""):
        self.path, self.dataset, self.constant = path, dataset, constant
        self.vertical = vertical          # "ellipsoid" | "body" | "geoid:egm96" | "geoid:egm2008"
        self.label = label or (path or ("const:%s" % constant))

    def gdal_source(self):
        return self.dataset if self.dataset is not None else self.path


def resolve_dem(dem, bbox, work_dir: str, body, dem_vertical: Optional[str] = None, **dem_kwargs) -> DEMSource:
    default_vertical = "geoid:egm96" if body.is_earth else "body"
    if dem_vertical == "radius":      # handled by normalize_heights; heights are then "body"
        norm_vertical, dem_vertical = "radius", "body"
    else:
        norm_vertical = dem_vertical
    if dem is None or isinstance(dem, (int, float)):
        return DEMSource(constant=float(dem or 0.0), vertical="ellipsoid", label=f"constant:{float(dem or 0.0)}")
    if isinstance(dem, str) and dem.upper() in DOWNLOADABLE and not os.path.exists(dem):
        if not body.is_earth:
            raise ValueError(f"{dem} is an Earth DEM")
        from polsartools.preprocess.prepare_dem import prepare_dem
        os.makedirs(work_dir, exist_ok=True)
        w, s, e, n = bbox
        tag = f"{dem.upper()}_{w:.3f}_{s:.3f}_{e:.3f}_{n:.3f}".replace("-", "m")
        # "_native" in the name: never reuse a cached file from before this change (it may be converted)
        out = os.path.join(work_dir, f"dem_{tag}_native.tif")
        if not os.path.isfile(out):
            kw = dict(dem_kwargs)
            kw["apply_correction"] = False
            prepare_dem((w, s, e, n), out_path=out, dem_type=dem.upper(),
                        hgt_dir=os.path.join(work_dir, "dem_tiles"), **kw)
        return DEMSource(path=out, vertical=dem_vertical or DOWNLOADABLE[dem.upper()], label=dem.upper())
    if isinstance(dem, str) or hasattr(dem, "__fspath__"):
        dem = str(dem)
        if os.path.isdir(dem):
            tiles = sorted({t for e in _TILE_EXT for t in glob.glob(os.path.join(dem, "**", e), recursive=True)})
            if not tiles:
                raise FileNotFoundError(f"No DEM tiles {_TILE_EXT} under {dem}")
            os.makedirs(work_dir, exist_ok=True)
            vrt = os.path.join(work_dir, "dem_tiles.vrt")
            gdal.BuildVRT(vrt, tiles)
            lab = "tiles|" + "|".join(f"{t}:{os.path.getsize(t)}" for t in tiles)
            path, note = normalize_heights(vrt, body, work_dir, norm_vertical)
            return DEMSource(path=path, vertical=dem_vertical or default_vertical, label=lab + note)
        if not os.path.isfile(dem):
            raise FileNotFoundError(dem)
        st = os.stat(dem)
        lab = f"{os.path.abspath(dem)}|{st.st_size}|{int(st.st_mtime)}"
        path, note = normalize_heights(dem, body, work_dir, norm_vertical)
        return DEMSource(path=path, vertical=dem_vertical or default_vertical, label=lab + note)
    if isinstance(dem, gdal.Dataset):
        lab = "dataset|%s|%s|%d" % (dem.GetDescription(), dem.GetGeoTransform(), dem.GetRasterBand(1).Checksum())
        path, note = normalize_heights(dem, body, work_dir, norm_vertical)
        if isinstance(path, str):
            return DEMSource(path=path, vertical=dem_vertical or default_vertical, label=lab + note)
        return DEMSource(dataset=dem, vertical=dem_vertical or default_vertical, label=lab)
    if callable(dem):
        out = dem(tuple(bbox))
        return resolve_dem(out if not isinstance(out, tuple) else _array_to_ds(*out),
                           bbox, work_dir, body, norm_vertical)
    raise TypeError(f"Unsupported DEM input {type(dem)}")


_NOTED = set()


def normalize_heights(src, body, work_dir, dem_vertical=None):
    """Return (gdal source, note) with heights in metres above the body's reference.

    * applies the band scale/offset (e.g. LOLA LDEM int16 with scale 0.5) - gdal.Warp
      ignores them otherwise;
    * lunar/planetary DEMs that store the RADIUS (offset 1737400 in the PDS label, or
      values > half the body radius) get the body radius subtracted. Pass
      ``dem_vertical="radius"`` to force it, or ``"body"`` to skip the check.
    Returns the input unchanged (note "") when nothing is needed.
    """
    ds = src if isinstance(src, gdal.Dataset) else gdal.Open(src)
    b = ds.GetRasterBand(1)
    scale, offset = b.GetScale(), b.GetOffset()
    scale = 1.0 if scale in (None, 0) else float(scale)
    offset = 0.0 if offset is None else float(offset)
    sub = 0.0
    if dem_vertical == "radius":
        sub = body.a
    elif dem_vertical is None and not body.is_earth:
        try:
            mn, mx = b.ComputeRasterMinMax(True)
            nd = b.GetNoDataValue()
            v = np.array([mn, mx], float) * scale + offset
            if nd is not None and mn == nd:
                v = np.array([mx * scale + offset] * 2)
            if np.all(v > 0.5 * body.a):
                sub = body.a
        except RuntimeError:
            pass
    if scale == 1.0 and offset == 0.0 and sub == 0.0:
        return (src, "")
    os.makedirs(work_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(ds.GetDescription() or "dem"))[0] or "dem"
    vrt0 = os.path.join(work_dir, f"{name}_scaled.vrt")
    gdal.Translate(vrt0, ds, format="VRT")
    v = gdal.Open(vrt0, gdal.GA_Update)
    vb = v.GetRasterBand(1)
    vb.SetScale(scale)
    vb.SetOffset(offset - sub)
    v = None
    vrt = os.path.join(work_dir, f"{name}_heights.vrt")
    gdal.Translate(vrt, vrt0, format="VRT", unscale=True, outputType=gdal.GDT_Float32)
    note = f"|scale={scale:g},offset={offset:g},minus_radius={sub:g}"
    msg = f"DEM {name}: heights = value * {scale:g} + {offset:g}" + (f" - {sub:g} (radius -> height)" if sub else "")
    if msg not in _NOTED:
        _NOTED.add(msg)
        print("NOTE: " + msg, flush=True)
    return vrt, note


def sample_dem(dem, lat, lon, body, work_dir=None, dem_vertical=None, geoid="auto"):
    """Heights above the body reference (Earth: ellipsoidal) at points from a DEM.

    Works on any body: the DEM is warped to a local projected grid around the points
    (polar stereographic near the poles) and sampled bilinearly. NaN outside the DEM."""
    import tempfile
    from .grid import auto_crs
    from pyproj import CRS, Transformer
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    work_dir = work_dir or tempfile.mkdtemp(prefix="pst_dem_")
    m = 0.05
    lon_c = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(lon))))))
    w, e = float(np.min(lon)) - m, float(np.max(lon)) + m
    if e - w > 180:  # dateline / pole: take the whole longitude range
        w, e = -180.0, 180.0
    bbox = (w, max(-90.0, float(np.min(lat)) - m), e, min(90.0, float(np.max(lat)) + m))
    src = resolve_dem(dem, bbox, work_dir, body, dem_vertical)
    if src.constant is not None:
        H = np.full(lat.shape, src.constant, float)
    else:
        crs = auto_crs(body, lon_c, float(np.mean(lat)), (float(np.min(lat)), float(np.max(lat))))
        x, y = Transformer.from_crs(CRS.from_user_input(body.geographic_crs), crs, always_xy=True).transform(lon, lat)
        x, y = np.asarray(x, float), np.asarray(y, float)
        pad = 500.0
        xmin, xmax, ymin, ymax = x.min() - pad, x.max() + pad, y.min() - pad, y.max() + pad
        res = max(5.0, max(xmax - xmin, ymax - ymin) / 4000.0)
        ds = gdal.Warp("", src.gdal_source(), format="MEM", outputBounds=(xmin, ymin, xmax, ymax),
                       xRes=res, yRes=res, dstSRS=crs.to_wkt(), outputType=gdal.GDT_Float32,
                       dstNodata=np.nan, resampleAlg="bilinear")
        a = ds.GetRasterBand(1).ReadAsArray().astype(float)
        gt = ds.GetGeoTransform()
        ds = None
        a[a < -1e5] = np.nan
        c = (x - gt[0]) / gt[1] - 0.5
        r = (y - gt[3]) / gt[5] - 0.5
        c0 = np.clip(np.floor(c).astype(int), 0, a.shape[1] - 2)
        r0 = np.clip(np.floor(r).astype(int), 0, a.shape[0] - 2)
        fc, fr = c - c0, r - r0
        H = (a[r0, c0] * (1 - fc) * (1 - fr) + a[r0, c0 + 1] * fc * (1 - fr)
             + a[r0 + 1, c0] * (1 - fc) * fr + a[r0 + 1, c0 + 1] * fc * fr)
    if geoid == "auto":
        geoid = src.vertical.split(":", 1)[1] if src.vertical.startswith("geoid") else None
    if geoid is not None and body.is_earth:
        H = H + geoid_on_grid(geoid, lat, lon)
    return H


def _array_to_ds(array, geotransform, crs, nodata=None):
    arr = np.asarray(array, np.float32)
    ds = gdal.GetDriverByName("MEM").Create("", arr.shape[1], arr.shape[0], 1, gdal.GDT_Float32)
    ds.SetGeoTransform(tuple(geotransform))
    srs = osr.SpatialReference()
    srs.SetFromUserInput(crs if isinstance(crs, str) else crs.to_wkt())
    ds.SetProjection(srs.ExportToWkt())
    b = ds.GetRasterBand(1)
    b.WriteArray(arr)
    if nodata is not None:
        b.SetNoDataValue(float(nodata))
    return ds


def warp_to_grid(src: DEMSource, grid, resampling: str = "bilinear") -> np.ndarray:
    """DEM heights on the output grid (float32, NaN where no data)."""
    if src.constant is not None:
        return np.full(grid.shape, src.constant, np.float32)
    b = grid.bounds()
    ds = gdal.Warp("", src.gdal_source(), format="MEM", outputBounds=b, width=grid.width, height=grid.height,
                   dstSRS=grid.wkt, resampleAlg=resampling, outputType=gdal.GDT_Float32,
                   dstNodata=np.nan, multithread=True)
    arr = ds.GetRasterBand(1).ReadAsArray().astype(np.float32)
    ds = None
    arr[arr < -1e4] = np.nan  # common nodata values (-32768, -9999 ...)
    return arr


def dem_height_range(src: DEMSource, bbox, body) -> tuple:
    if src.constant is not None:
        return src.constant, src.constant
    w, s, e, n = bbox
    ds = gdal.Warp("", src.gdal_source(), format="MEM", outputBounds=(w, s, e, n), width=256, height=256,
                   dstSRS=_geo_wkt(body),
                   resampleAlg="max", outputType=gdal.GDT_Float32, dstNodata=np.nan)
    a = ds.GetRasterBand(1).ReadAsArray()
    ds = None
    a = a[np.isfinite(a) & (a > -1e4)]
    if a.size == 0:
        raise ValueError("DEM does not cover the scene footprint")
    return float(a.min()), float(a.max())


def _geo_wkt(body):
    from pyproj import CRS
    return CRS.from_user_input(body.geographic_crs).to_wkt()


# ----------------------------------------------------------------------------- geoid
def geoid_on_grid(geoid, lat: np.ndarray, lon: np.ndarray, grid=None) -> np.ndarray:
    """Undulation N (h_ellipsoid = H + N) at lat/lon.

    geoid: "egm96" | "egm2008" (PROJ grids, network enabled on demand), a raster path,
    a float, or None (0).
    """
    if geoid is None:
        return np.zeros(lat.shape, np.float32)
    if isinstance(geoid, (int, float)):
        return np.full(lat.shape, float(geoid), np.float32)
    key = str(geoid).lower()
    if key in ("egm96", "egm2008"):
        return _proj_geoid(key, lat, lon)
    if os.path.isfile(geoid) and grid is not None:
        ds = gdal.Warp("", geoid, format="MEM", outputBounds=grid.bounds(), width=grid.width,
                       height=grid.height, dstSRS=grid.wkt, resampleAlg="bilinear",
                       outputType=gdal.GDT_Float32)
        n = ds.GetRasterBand(1).ReadAsArray().astype(np.float32)
        return n
    raise ValueError(f"Unknown geoid {geoid!r}")


_GEOID_GRIDS = {"egm96": "us_nga_egm96_15.tif", "egm2008": "us_nga_egm08_25.tif"}
_GEOID_WARNED = set()


def _proj_geoid(key, lat, lon):
    """Geoid undulation from PROJ. Ballpark (no-grid) transformations are refused:
    without the grid PROJ silently returns N = 0, i.e. no geoid correction at all
    (tens of metres in height, tens of metres of geolocation error)."""
    from pyproj import Transformer
    from pyproj.exceptions import ProjError
    import pyproj
    crs = {"egm96": "EPSG:4326+5773", "egm2008": "EPSG:4326+3855"}[key]
    fin = np.isfinite(lat) & np.isfinite(lon)
    out = np.zeros(lat.shape, np.float32)
    if not fin.any():
        return out
    step = 0.05
    la, lo = lat[fin], lon[fin]
    glat = np.arange(la.min() - step, la.max() + 2 * step, step)
    glon = np.arange(lo.min() - step, lo.max() + 2 * step, step)
    LO, LA = np.meshgrid(glon, glat)
    h = None
    net0 = pyproj.network.is_network_enabled()
    try:
        for net in (False, True):
            pyproj.network.set_network_enabled(net)
            try:
                tr = Transformer.from_crs(crs, "EPSG:4979", always_xy=True, allow_ballpark=False)
                _, _, hh = tr.transform(LO, LA, np.zeros_like(LO))
            except ProjError:
                continue
            if np.all(np.isfinite(hh)) and np.any(hh != 0):
                h = hh
                break
    finally:
        pyproj.network.set_network_enabled(net0)
    if h is None:
        msg = (f"PROJ could not evaluate the {key} geoid ({_GEOID_GRIDS[key]} not installed and not "
               "downloadable); continuing WITHOUT geoid correction, heights may be off by tens of metres "
               "(tens of metres of geolocation error). "
               f"Fix: `projsync --file {_GEOID_GRIDS[key]}` or `conda install proj-data`, or pass "
               f"geoid=<path to {_GEOID_GRIDS[key]}> or a number in metres.")
        if key not in _GEOID_WARNED:      # polsartools silences warnings globally: print as well
            _GEOID_WARNED.add(key)
            print("WARNING: " + msg, file=sys.stderr, flush=True)
        warnings.warn(msg)
        return out
    from scipy.interpolate import RegularGridInterpolator
    f = RegularGridInterpolator((glat, glon), h)
    out[fin] = f(np.stack([la, lo], -1))
    return out
