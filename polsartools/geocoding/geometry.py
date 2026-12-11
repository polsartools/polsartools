"""Sensor-agnostic SAR acquisition geometry, (de)serialised from product metadata.

Conventions (original, full-resolution radar grid as delivered by the provider):
* azimuth time of line l : t(l) = first_line_time + l * line_time_interval
  (signed: negative when lines are stored in decreasing time, e.g. RS-2 ascending)
* slant range of pixel p : R(p) = near_range + p * range_pixel_spacing (signed)
  or, for ground-range products, R = polyval(p * |spacing| - srgr_origin, srgr_coeffs)
* doppler (optional)     : f_dc = polyval(2R/c - t0, coeffs)  (None = zero-Doppler)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .body import EARTH, Body
from .orbit import Orbit

SPEED_OF_LIGHT = 299792458.0


@dataclass
class SARGeometry:
    orbit: Orbit
    first_line_time: float
    line_time_interval: float
    near_range: float
    range_pixel_spacing: float
    n_lines: int
    n_pixels: int
    wavelength: float
    look_side: str = "right"
    is_slant_range: bool = True
    srgr_coeffs: Optional[np.ndarray] = None
    srgr_origin: float = 0.0
    doppler_t0: float = 0.0
    doppler_coeffs: Optional[np.ndarray] = None
    body: Body = EARTH
    extra: dict = field(default_factory=dict)

    @property
    def last_line_time(self):
        return self.first_line_time + (self.n_lines - 1) * self.line_time_interval

    def line_to_time(self, line):
        return self.first_line_time + np.asarray(line, float) * self.line_time_interval

    def time_to_line(self, t):
        return (np.asarray(t, float) - self.first_line_time) / self.line_time_interval

    def pixel_to_range(self, pixel):
        pixel = np.asarray(pixel, float)
        if self.is_slant_range:
            return self.near_range + pixel * self.range_pixel_spacing
        g = pixel * self.range_pixel_spacing - self.srgr_origin
        return np.polynomial.polynomial.polyval(g, self.srgr_coeffs)

    def range_to_pixel(self, r):
        r = np.asarray(r, float)
        if self.is_slant_range:
            return (r - self.near_range) / self.range_pixel_spacing
        c = np.asarray(self.srgr_coeffs, float)
        dc = np.polynomial.polynomial.polyder(c)
        g = np.full_like(r, 0.5 * self.n_pixels * abs(self.range_pixel_spacing))
        for _ in range(10):
            g = g - (np.polynomial.polynomial.polyval(g, c) - r) / np.polynomial.polynomial.polyval(g, dc)
        return (g + self.srgr_origin) / self.range_pixel_spacing

    # ------------------------------------------------------------------ metadata
    def to_meta(self) -> dict:
        """Return {"body", "orbit", "radar_grid"} sections for polsartools.json."""
        rg = {
            "first_line_time": self.first_line_time,
            "first_line_time_utc": str(self.orbit.ref_time + np.timedelta64(int(round(self.first_line_time * 1e9)), "ns")) + "Z",
            "line_time_interval": self.line_time_interval,
            "near_range": self.near_range,
            "range_pixel_spacing": self.range_pixel_spacing,
            "n_lines": self.n_lines, "n_pixels": self.n_pixels,
            "wavelength": self.wavelength, "look_side": self.look_side,
            "is_slant_range": self.is_slant_range,
            "srgr_coeffs": None if self.srgr_coeffs is None else list(map(float, self.srgr_coeffs)),
            "srgr_origin": self.srgr_origin,
            "doppler": None if self.doppler_coeffs is None else
            {"kind": "poly_range_time", "t0": self.doppler_t0, "coeffs": list(map(float, self.doppler_coeffs))},
        }
        rg.update(self.extra.get("radar_grid_extra", {}))
        return {"body": self.body.to_dict(), "orbit": self.orbit.to_dict(), "radar_grid": rg}

    @classmethod
    def from_meta(cls, meta: dict) -> "SARGeometry":
        if not meta.get("orbit") or not meta.get("radar_grid"):
            raise ValueError("metadata has no orbit/radar_grid (geometry_status != full)")
        rg = meta["radar_grid"]
        dop = rg.get("doppler")
        return cls(
            orbit=Orbit.from_dict(meta["orbit"]),
            first_line_time=float(rg["first_line_time"]),
            line_time_interval=float(rg["line_time_interval"]),
            near_range=float(rg["near_range"]),
            range_pixel_spacing=float(rg["range_pixel_spacing"]),
            n_lines=int(rg["n_lines"]), n_pixels=int(rg["n_pixels"]),
            wavelength=float(rg["wavelength"]),
            look_side=rg.get("look_side", "right"),
            is_slant_range=bool(rg.get("is_slant_range", True)),
            srgr_coeffs=None if rg.get("srgr_coeffs") is None else np.asarray(rg["srgr_coeffs"], float),
            srgr_origin=float(rg.get("srgr_origin", 0.0)),
            doppler_t0=float(dop["t0"]) if dop else 0.0,
            doppler_coeffs=np.asarray(dop["coeffs"], float) if dop else None,
            body=Body.from_dict(meta.get("body")),
        )
