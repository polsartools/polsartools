"""Sensor-agnostic SAR acquisition geometry, (de)serialised from product metadata.

Conventions (original, full-resolution radar grid as delivered by the provider):
* azimuth time of line l : t(l) = first_line_time + l * line_time_interval
  (signed: negative when lines are stored in decreasing time, e.g. RS-2 ascending)
* slant range of pixel p : R(p) = near_range + p * range_pixel_spacing (signed)
  or, for ground-range products, R = polyval(p * |spacing| - srgr_origin, srgr_coeffs) + srgr_range_offset
  where srgr_coeffs is one polynomial, or a table (k, n) given at line times srgr_times (seconds after
  first_line_time) that is interpolated linearly in time (Sentinel-1 GRD coordinateConversion).
  srgr_range_offset = near_range - near range at creation, so a slant-range correction applied to
  near_range (refinement) also shifts ground-range products.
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
    srgr_times: Optional[np.ndarray] = None
    srgr_range_offset: float = 0.0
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

    def _srgr_at(self, line, n):
        """Ground-to-slant coefficients per point: (n_coef,) for one polynomial, (n, n_coef) for a table."""
        c = np.asarray(self.srgr_coeffs, float)
        if c.ndim == 1:
            return c
        if line is None:
            line = np.full(n, 0.5 * (self.n_lines - 1))
        tr = np.broadcast_to(np.asarray(line, float) * self.line_time_interval, (n,)).ravel()
        st = np.asarray(self.srgr_times, float)
        if len(st) == 1:
            return np.broadcast_to(c[0], (n, c.shape[1]))
        o = np.argsort(st)
        st, c = st[o], c[o]
        i0 = np.clip(np.searchsorted(st, tr, side="right") - 1, 0, len(st) - 2)
        w = np.clip((tr - st[i0]) / (st[i0 + 1] - st[i0]), 0.0, 1.0)[:, None]
        return c[i0] * (1.0 - w) + c[i0 + 1] * w

    @staticmethod
    def _poly(g, c):
        if c.ndim == 1:
            return np.polynomial.polynomial.polyval(g, c)
        out = np.zeros(g.shape)
        for k in range(c.shape[1] - 1, -1, -1):
            out = out * g + c[:, k]
        return out

    def pixel_to_range(self, pixel, line=None):
        """Slant range of pixel (line is needed for ground-range products whose polynomial varies
        along azimuth; default the middle line)."""
        pixel = np.asarray(pixel, float)
        if self.is_slant_range:
            return self.near_range + pixel * self.range_pixel_spacing
        shp = pixel.shape
        g = (pixel * self.range_pixel_spacing - self.srgr_origin).ravel()
        c = self._srgr_at(None if line is None else np.broadcast_to(np.asarray(line, float), shp).ravel(), g.size)
        return (self._poly(g, c) + self.srgr_range_offset).reshape(shp)

    def range_to_pixel(self, r, line=None):
        r = np.asarray(r, float)
        if self.is_slant_range:
            return (r - self.near_range) / self.range_pixel_spacing
        shp = r.shape
        rr = r.ravel() - self.srgr_range_offset
        c = self._srgr_at(None if line is None else np.broadcast_to(np.asarray(line, float), shp).ravel(), rr.size)
        dc = (np.polynomial.polynomial.polyder(c) if c.ndim == 1 else
              c[:, 1:] * np.arange(1, c.shape[1])[None, :])
        g = np.full(rr.shape, 0.5 * self.n_pixels * abs(self.range_pixel_spacing))
        with np.errstate(invalid="ignore", over="ignore"):
            for _ in range(12):
                g = g - (self._poly(g, c) - rr) / self._poly(g, dc)
        return ((g + self.srgr_origin) / self.range_pixel_spacing).reshape(shp)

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
            "srgr_coeffs": None if self.srgr_coeffs is None else np.asarray(self.srgr_coeffs, float).tolist(),
            "srgr_origin": self.srgr_origin,
            "doppler": None if self.doppler_coeffs is None else
            {"kind": "poly_range_time", "t0": self.doppler_t0, "coeffs": list(map(float, self.doppler_coeffs))},
        }
        if self.srgr_times is not None:
            rg["srgr_times"] = list(map(float, self.srgr_times))
        if not self.is_slant_range and self.srgr_coeffs is not None:
            rg["srgr_near_range_ref"] = self.near_range - self.srgr_range_offset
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
            srgr_times=None if rg.get("srgr_times") is None else np.asarray(rg["srgr_times"], float),
            srgr_range_offset=(float(rg["near_range"]) - float(rg["srgr_near_range_ref"]))
            if rg.get("srgr_near_range_ref") is not None else 0.0,
            doppler_t0=float(dop["t0"]) if dop else 0.0,
            doppler_coeffs=np.asarray(dop["coeffs"], float) if dop else None,
            body=Body.from_dict(meta.get("body")),
        )
