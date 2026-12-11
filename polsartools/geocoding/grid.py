"""Output map grid and automatic projection choice (Earth: UTM / polar stereographic;
Moon: polar stereographic / equirectangular)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .body import Body


def _crs(obj):
    from pyproj import CRS
    return CRS.from_user_input(obj)


def auto_crs(body: Body, lon: float, lat: float, lat_extent=(None, None)):
    """Pick a projected CRS for a scene centred at (lon, lat)."""
    lat_min, lat_max = lat_extent
    if body.is_earth:
        if lat >= 84.0 or (lat_max is not None and lat_max >= 89.0):
            return _crs("EPSG:3413")           # NSIDC polar stereographic north
        if lat <= -80.0 or (lat_min is not None and lat_min <= -89.0):
            return _crs("EPSG:3031")           # Antarctic polar stereographic
        zone = int(np.floor((lon + 180.0) / 6.0)) % 60 + 1
        return _crs((32600 if lat >= 0 else 32700) + zone)
    R = body.a
    if abs(lat) >= 70.0:
        lat0 = 90 if lat > 0 else -90
        if body.name.lower() == "moon" and abs(R - 1737400.0) < 1:
            try:   # named IAU CRS (Moon (2015) - Sphere / Ocentric / North|South Polar): GIS friendly
                return _crs("IAU_2015:30130" if lat > 0 else "IAU_2015:30135")
            except Exception:
                pass
        return _crs(f"+proj=stere +lat_0={lat0} +lon_0=0 +k=1 +x_0=0 +y_0=0 +R={R} +units=m +no_defs +type=crs")
    if body.name.lower() == "moon" and abs(R - 1737400.0) < 1:
        try:   # named equirectangular on the IAU Moon sphere (GIS shows a name, not "unknown")
            from pyproj.crs import ProjectedCRS
            from pyproj.crs.coordinate_operation import EquidistantCylindricalConversion
            return ProjectedCRS(
                conversion=EquidistantCylindricalConversion(latitude_first_parallel=round(lat, 4),
                                                            longitude_natural_origin=round(lon, 4)),
                geodetic_crs=_crs("IAU_2015:30100"),
                name=f"Moon (2015) - Sphere / Ocentric / Equirectangular, lat_ts={lat:.4f} lon_0={lon:.4f}")
        except Exception:
            pass
    return _crs(f"+proj=eqc +lat_ts={lat:.4f} +lat_0=0 +lon_0={lon:.4f} +x_0=0 +y_0=0 +R={R} "
                "+units=m +no_defs +type=crs")


def nice_spacing(x: float) -> float:
    """Round up to 1, 2, 2.5 or 5 x 10^k."""
    if x <= 0 or not np.isfinite(x):
        return 10.0
    k = 10 ** np.floor(np.log10(x))
    for m in (1, 2, 2.5, 5, 10):
        if x <= m * k * 1.0001:
            return float(m * k)
    return float(10 * k)


@dataclass
class OutputGrid:
    crs: object          # pyproj.CRS
    gt: Tuple[float, ...]  # GDAL geotransform (x0, dx, 0, y0, 0, -dy)
    width: int
    height: int

    @property
    def shape(self):
        return self.height, self.width

    @property
    def wkt(self):
        return self.crs.to_wkt()

    @classmethod
    def from_bounds(cls, bounds, spacing, crs):
        dx, dy = (spacing, spacing) if np.isscalar(spacing) else spacing
        xmin = np.floor(bounds[0] / dx) * dx
        ymin = np.floor(bounds[1] / dy) * dy
        xmax = np.ceil(bounds[2] / dx) * dx
        ymax = np.ceil(bounds[3] / dy) * dy
        return cls(_crs(crs), (float(xmin), float(dx), 0.0, float(ymax), 0.0, -float(dy)),
                   int(round((xmax - xmin) / dx)), int(round((ymax - ymin) / dy)))

    def xy(self, r0, r1, c0=0, c1=None):
        c1 = self.width if c1 is None else c1
        cols = np.arange(c0, c1) + 0.5
        rows = np.arange(r0, r1) + 0.5
        C, R = np.meshgrid(cols, rows)
        return self.gt[0] + C * self.gt[1], self.gt[3] + R * self.gt[5]

    def transformer_to(self, crs):
        from pyproj import Transformer
        return Transformer.from_crs(self.crs, _crs(crs), always_xy=True)

    def bounds(self):
        return (self.gt[0], self.gt[3] + self.gt[5] * self.height,
                self.gt[0] + self.gt[1] * self.width, self.gt[3])

    def metric_spacing(self, body: Body):
        dx, dy = self.gt[1], -self.gt[5]
        if self.crs.is_geographic:
            b = self.bounds()
            lat0 = np.radians(0.5 * (b[1] + b[3]))
            m = np.radians(1.0) * body.a
            return dx * m * np.cos(lat0), dy * m
        return dx, dy

    def grid_convergence(self, body: Body) -> float:
        """Angle [rad] of grid north east of true north at the grid centre."""
        if self.crs.is_geographic:
            return 0.0
        tr = self.transformer_to(self.crs.geodetic_crs)
        xc = self.gt[0] + self.gt[1] * self.width / 2
        yc = self.gt[3] + self.gt[5] * self.height / 2
        lon, lat = tr.transform(xc, yc)
        # numerically: direction of +y (grid north) expressed in lon/lat
        lon2, lat2 = tr.transform(xc, yc + 100.0)
        de = np.radians(lon2 - lon) * np.cos(np.radians(lat))
        dn = np.radians(lat2 - lat)
        return float(np.arctan2(de, dn))

    def grid_convergence_field(self, body: Body, step: int = 32) -> np.ndarray:
        """Per-pixel grid convergence [rad] (grid north east of true north).

        One value for the whole grid is fine in UTM, but near a pole it changes by the
        longitude span of the scene (about 30 deg on a polar lunar scene), so the
        local incidence angle and layover/shadow need it per pixel. Computed every
        ``step`` pixels and interpolated (as unit vectors, no wrap problems)."""
        if self.crs.is_geographic:
            return np.zeros(self.shape)
        tr = self.transformer_to(self.crs.geodetic_crs)
        rows = np.unique(np.r_[np.arange(0, self.height, step), self.height - 1])
        cols = np.unique(np.r_[np.arange(0, self.width, step), self.width - 1])
        C, R = np.meshgrid(cols + 0.5, rows + 0.5)
        x = self.gt[0] + C * self.gt[1]
        y = self.gt[3] + R * self.gt[5]
        dy = 0.25 * abs(self.gt[5])
        lon, lat = tr.transform(x, y)
        lon2, lat2 = tr.transform(x, y + dy)
        lon, lat, lon2, lat2 = (np.asarray(v, float) for v in (lon, lat, lon2, lat2))
        dlon = (lon2 - lon + 180.0) % 360.0 - 180.0
        de = np.radians(dlon) * np.cos(np.radians(lat))
        dn = np.radians(lat2 - lat)
        g = np.arctan2(de, dn)
        if np.ptp(np.unwrap(g.ravel())) < 1e-6:
            return np.full(self.shape, float(g.flat[0]))
        from scipy.interpolate import RegularGridInterpolator
        rr, cc = np.arange(self.height), np.arange(self.width)
        out_c = np.empty(self.shape)
        out_s = np.empty(self.shape)
        for src, out in ((np.cos(g), out_c), (np.sin(g), out_s)):
            f = RegularGridInterpolator((rows, cols), src, bounds_error=False, fill_value=None)
            for r0 in range(0, self.height, 1024):
                r1 = min(self.height, r0 + 1024)
                CC, RR = np.meshgrid(cc, rr[r0:r1])
                out[r0:r1] = f(np.stack([RR, CC], -1))
        return np.arctan2(out_s, out_c)

