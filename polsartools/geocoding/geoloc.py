"""Fallback geocoding for products without full orbit geometry:
GCP (thin-plate spline) warp, or GDAL geolocation arrays (lat/lon rasters)."""
from __future__ import annotations

import os

import numpy as np
from osgeo import gdal, osr

gdal.UseExceptions()


def _find_latlon(folder):
    for ext in (".tif", ".bin"):
        la, lo = os.path.join(folder, "lat" + ext), os.path.join(folder, "lon" + ext)
        if os.path.isfile(la) and os.path.isfile(lo):
            return la, lo
    return None


def geoloc_available(path) -> bool:
    ds = gdal.Open(path)
    ok = ds.GetGCPCount() > 0
    ds = None
    return ok or _find_latlon(os.path.dirname(os.path.abspath(path))) is not None


def _center_and_extent(path):
    ds = gdal.Open(path)
    if ds.GetGCPCount():
        g = ds.GetGCPs()
        x = np.array([p.GCPX for p in g])
        y = np.array([p.GCPY for p in g])
        gcp_wkt = ds.GetGCPProjection() or osr.SRS_WKT_WGS84_LAT_LONG
        ds_shape = (ds.RasterYSize, ds.RasterXSize)
        ds = None
        from pyproj import CRS, Transformer
        src_crs = CRS.from_user_input(gcp_wkt)
        if not src_crs.is_geographic:
            x, y = Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True).transform(x, y)
            x, y = np.asarray(x), np.asarray(y)
        return float(x.mean()), float(y.mean()), (x.min(), y.min(), x.max(), y.max()), ds_shape
    ll = _find_latlon(os.path.dirname(os.path.abspath(path)))
    shape = (ds.RasterYSize, ds.RasterXSize)
    ds = None
    lat = gdal.Open(ll[0]).ReadAsArray()
    lon = gdal.Open(ll[1]).ReadAsArray()
    m = np.isfinite(lat) & np.isfinite(lon) & (lat != 0)
    return float(lon[m].mean()), float(lat[m].mean()), (lon[m].min(), lat[m].min(), lon[m].max(), lat[m].max()), shape


def geoloc_warp(files, out_dir, crs="auto", spacing="auto", resampling="bilinear", fmt="tif", comp=False):
    from .body import EARTH
    from .grid import auto_crs, nice_spacing
    os.makedirs(out_dir, exist_ok=True)
    lon0, lat0, ext, shape = _center_and_extent(files[0])
    if crs == "auto":
        crs = auto_crs(EARTH, lon0, lat0, (ext[1], ext[3]))
    from pyproj import CRS
    crs = CRS.from_user_input(crs)
    if spacing == "auto":
        dlat = (ext[3] - ext[1]) * 110574.0
        dlon = (ext[2] - ext[0]) * 111320.0 * np.cos(np.radians(lat0))
        spacing = nice_spacing(max(np.hypot(dlat, dlon) / np.hypot(*shape), 1.0))
        if crs.is_geographic:
            spacing = spacing / 111320.0
    outs = []
    ll = _find_latlon(os.path.dirname(os.path.abspath(files[0])))
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        out = os.path.join(out_dir, name + (".bin" if fmt == "bin" else ".tif"))
        src = gdal.Open(f)
        kw = dict(format="ENVI" if fmt == "bin" else "GTiff", dstSRS=crs.to_wkt(), xRes=spacing, yRes=spacing,
                  resampleAlg="near" if "class" in name.lower() or "cluster" in name.lower() else resampling,
                  dstNodata=np.nan, outputType=gdal.GDT_Float32 if src.GetRasterBand(1).DataType < 10 else None,
                  multithread=True)
        if fmt != "bin":
            kw["creationOptions"] = ["TILED=YES", "BIGTIFF=IF_SAFER"] + (["COMPRESS=DEFLATE"] if comp else [])
        kw = {k: v for k, v in kw.items() if v is not None}
        if src.GetGCPCount():
            gdal.Warp(out, src, tps=True, **kw)
        elif ll:
            vrt = os.path.join(out_dir, f".{name}_geoloc.vrt")
            gdal.Translate(vrt, src, format="VRT")
            v = gdal.Open(vrt, gdal.GA_Update)
            v.SetMetadata({"X_DATASET": os.path.abspath(ll[1]), "X_BAND": "1",
                           "Y_DATASET": os.path.abspath(ll[0]), "Y_BAND": "1",
                           "PIXEL_OFFSET": "0", "LINE_OFFSET": "0", "PIXEL_STEP": "1", "LINE_STEP": "1",
                           "SRS": osr.SRS_WKT_WGS84_LAT_LONG}, "GEOLOCATION")
            v = None
            gdal.Warp(out, vrt, geoloc=True, **kw)
            os.remove(vrt)
        else:
            raise ValueError(f"{f}: no orbit geometry, GCPs or lat/lon rasters to geocode with")
        src = None
        outs.append(out)
    return outs, crs, spacing
