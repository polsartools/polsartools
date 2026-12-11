"""Reference bodies (Earth ellipsoid, Moon sphere) and geodetic <-> body-fixed XYZ."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Body:
    name: str
    a: float                 # equatorial radius [m]
    b: float                 # polar radius [m]
    geographic_crs: str      # CRS string for lat/lon on this body
    frame: str = ""          # body-fixed frame name of orbits/DEMs (informational)

    @property
    def e2(self) -> float:
        return 1.0 - (self.b / self.a) ** 2

    @property
    def ep2(self) -> float:
        return (self.a / self.b) ** 2 - 1.0

    @property
    def mean_radius(self) -> float:
        return (2 * self.a + self.b) / 3.0

    @property
    def is_earth(self) -> bool:
        return self.name.lower() == "earth"

    def llh_to_xyz(self, lat, lon, h):
        lat = np.radians(lat)
        lon = np.radians(lon)
        sl, cl = np.sin(lat), np.cos(lat)
        n = self.a / np.sqrt(1.0 - self.e2 * sl * sl)
        return (n + h) * cl * np.cos(lon), (n + h) * cl * np.sin(lon), (n * (1.0 - self.e2) + h) * sl

    def xyz_to_llh(self, x, y, z):
        x, y, z = np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)
        p = np.hypot(x, y)
        lon = np.arctan2(y, x)
        if self.e2 == 0.0:
            lat = np.arctan2(z, p)
            return np.degrees(lat), np.degrees(lon), np.sqrt(p * p + z * z) - self.a
        theta = np.arctan2(z * self.a, p * self.b)
        lat = np.arctan2(z + self.ep2 * self.b * np.sin(theta) ** 3, p - self.e2 * self.a * np.cos(theta) ** 3)
        for _ in range(2):
            n = self.a / np.sqrt(1.0 - self.e2 * np.sin(lat) ** 2)
            h = p / np.cos(lat) - n
            lat = np.arctan2(z, p * (1.0 - self.e2 * n / (n + h)))
        n = self.a / np.sqrt(1.0 - self.e2 * np.sin(lat) ** 2)
        return np.degrees(lat), np.degrees(lon), p / np.cos(lat) - n

    def to_dict(self):
        return {"name": self.name, "a": self.a, "b": self.b,
                "geographic_crs": self.geographic_crs, "frame": self.frame}

    @classmethod
    def from_dict(cls, d):
        if d is None:
            return EARTH
        if isinstance(d, str):
            return get_body(d)
        return cls(d["name"], float(d["a"]), float(d["b"]), d.get("geographic_crs", "EPSG:4326"),
                   d.get("frame", ""))


EARTH = Body("Earth", 6378137.0, 6356752.314245179, "EPSG:4326", "ITRF/WGS84")
# IAU 2015 Moon sphere. Lunar DEMs (LOLA/SLDEM) are referenced to this radius in the
# Moon Mean-Earth frame; the geographic CRS is IAU_2015:30100 where PROJ knows it.
MOON = Body("Moon", 1737400.0, 1737400.0,
            "+proj=longlat +R=1737400 +no_defs +type=crs", "MOON_ME (confirm per sensor)")


def get_body(name: str) -> Body:
    n = name.lower()
    if n in ("earth", "wgs84"):
        return EARTH
    if n == "moon":
        return MOON
    raise ValueError(f"Unknown body {name!r}")
