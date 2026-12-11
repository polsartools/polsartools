"""DEM providers and geoid handling (GDAL based).

``dem`` accepted by :func:`polsartools.geocode` can be

* ``None`` or a number      -> flat terrain at that height above the body
* a file path               -> any GDAL raster (GeoTIFF, VRT, .hgt ...)
* a folder                  -> all DEM tiles inside, mosaicked as a VRT
* "SRTM1" | "SRTM3" | "COP30" | "COP90" -> downloaded with ``prepare_dem(bbox)``
* a callable ``fn(bbox)``   -> returns a path, a ``gdal.Dataset`` or
                               ``(array, geotransform, crs_wkt[, nodata])``
  with ``bbox = (west, south, east, north)`` in degrees on the target body.
"""
from __future__ import annotations

import glob
import os
import warnings
from typing import Optional

import numpy as np
from osgeo import gdal, osr

gdal.UseExceptions()

DOWNLOADABLE = {"SRTM1": "ellipsoid", "SRTM3": "ellipsoid", "COP30": "geoid:egm2008", "COP90": "geoid:egm2008"}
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
    if dem is None or isinstance(dem, (int, float)):
        return DEMSource(constant=float(dem or 0.0), vertical="ellipsoid", label=f"constant:{float(dem or 0.0)}")
    if isinstance(dem, str) and dem.upper() in DOWNLOADABLE and not os.path.exists(dem):
        if not body.is_earth:
            raise ValueError(f"{dem} is an Earth DEM")
        from polsartools.preprocess.prepare_dem import prepare_dem
        os.makedirs(work_dir, exist_ok=True)
        w, s, e, n = bbox
        tag = f"{dem.upper()}_{w:.3f}_{s:.3f}_{e:.3f}_{n:.3f}".replace("-", "m")
        out = os.path.join(work_dir, f"dem_{tag}.tif")
        if not os.path.isfile(out):
            prepare_dem((w, s, e, n), out_path=out, dem_type=dem.upper(),
                        hgt_dir=os.path.join(work_dir, "dem_tiles"), **dem_kwargs)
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
            return DEMSource(path=vrt, vertical=dem_vertical or default_vertical, label=lab)
        if not os.path.isfile(dem):
            raise FileNotFoundError(dem)
        st = os.stat(dem)
        return DEMSource(path=dem, vertical=dem_vertical or default_vertical,
                         label=f"{os.path.abspath(dem)}|{st.st_size}|{int(st.st_mtime)}")
    if isinstance(dem, gdal.Dataset):
        lab = "dataset|%s|%s|%d" % (dem.GetDescription(), dem.GetGeoTransform(), dem.GetRasterBand(1).Checksum())
        return DEMSource(dataset=dem, vertical=dem_vertical or default_vertical, label=lab)
    if callable(dem):
        out = dem(tuple(bbox))
        return resolve_dem(out if not isinstance(out, tuple) else _array_to_ds(*out),
                           bbox, work_dir, body, dem_vertical)
    raise TypeError(f"Unsupported DEM input {type(dem)}")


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


def _proj_geoid(key, lat, lon):
    from pyproj import Transformer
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
    for net in (False, True):
        if net:
            pyproj.network.set_network_enabled(True)
        tr = Transformer.from_crs(crs, "EPSG:4979", always_xy=True)
        _, _, hh = tr.transform(LO, LA, np.zeros_like(LO))
        if np.all(np.isfinite(hh)):
            h = hh
            break
    if h is None:
        warnings.warn(f"PROJ could not evaluate the {key} geoid grid (install proj-data or allow network "
                      "access); continuing WITHOUT geoid correction. Pass geoid=<raster|metres> to override.")
        return out
    from scipy.interpolate import RegularGridInterpolator
    f = RegularGridInterpolator((glat, glon), h)
    out[fin] = f(np.stack([la, lo], -1))
    return out
