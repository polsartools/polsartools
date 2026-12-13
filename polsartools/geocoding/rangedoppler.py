"""geo2rdr (Numba, per-pixel Newton seeded from neighbours) and rdr2geo (NumPy).

geo2rdr solves  f(t) = v(t).(P - S(t)) - (lambda/2) |P - S| f_dc(R) = 0  for the
azimuth time of each target P. Refs: Small & Schubert (2008); ISCE2 geo2rdr;
s1tbx RangeDopplerGeocodingOp.
"""
from __future__ import annotations

import math

import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover - numba is a hard requirement in practice
    def njit(*a, **k):
        def deco(f):
            return f
        return deco if not (a and callable(a[0])) else a[0]

from .geometry import SPEED_OF_LIGHT, SARGeometry


@njit(cache=True)
def _orbit_eval(t, tn, wj, tc, sc, cpos, cvel, cacc, out):
    j = np.searchsorted(tn, t)
    w = wj[j]
    x = (t - tc[w]) / sc[w]
    n = cpos.shape[1]
    for k in range(3):
        p = cpos[w, n - 1, k]
        v = cvel[w, n - 1, k]
        a = cacc[w, n - 1, k]
        for i in range(n - 2, -1, -1):
            p = p * x + cpos[w, i, k]
            v = v * x + cvel[w, i, k]
            a = a * x + cacc[w, i, k]
        out[k] = p
        out[3 + k] = v
        out[6 + k] = a


@njit(cache=True)
def geo2rdr_kernel(lat, lon, hgt, a, e2,
                   tn, wj, tc, sc, cpos, cvel, cacc,
                   t_lo, t_hi, t_init, half_lambda, dop_t0, dop_c,
                   out_t, out_r, out_le, out_ln, out_lu, out_look, out_gang, out_ok):
    """All inputs 2-D (rows, cols) float64; outputs preallocated float32/uint8.

    Each pixel's Newton iteration starts from its left neighbour's solution (or the
    pixel above for the first column), which typically converges in 2-3 steps.
    """
    rows, cols = lat.shape
    st = np.empty(9)
    prev_row_t = np.full(cols, t_init)
    ndop = dop_c.shape[0]
    deg = math.pi / 180.0
    for r in range(rows):
        seed = prev_row_t[0]
        for c in range(cols):
            h = hgt[r, c]
            la = lat[r, c] * deg
            lo = lon[r, c] * deg
            if not (np.isfinite(h) and np.isfinite(la) and np.isfinite(lo)):
                out_t[r, c] = np.nan
                out_r[r, c] = np.nan
                out_ok[r, c] = 0
                continue
            sl = math.sin(la)
            cl = math.cos(la)
            so = math.sin(lo)
            co = math.cos(lo)
            nrad = a / math.sqrt(1.0 - e2 * sl * sl)
            px = (nrad + h) * cl * co
            py = (nrad + h) * cl * so
            pz = (nrad * (1.0 - e2) + h) * sl
            t = seed
            step = 1.0
            for _ in range(30):
                _orbit_eval(t, tn, wj, tc, sc, cpos, cvel, cacc, st)
                dx = px - st[0]
                dy = py - st[1]
                dz = pz - st[2]
                f = st[3] * dx + st[4] * dy + st[5] * dz
                df = st[6] * dx + st[7] * dy + st[8] * dz - (st[3] * st[3] + st[4] * st[4] + st[5] * st[5])
                if ndop > 0:
                    R = math.sqrt(dx * dx + dy * dy + dz * dz)
                    tau = 2.0 * R / 299792458.0 - dop_t0
                    fd = dop_c[ndop - 1]
                    for i in range(ndop - 2, -1, -1):
                        fd = fd * tau + dop_c[i]
                    f -= half_lambda * R * fd
                step = f / df
                t -= step
                if t < t_lo - 1.0:
                    t = t_lo - 1.0
                elif t > t_hi + 1.0:
                    t = t_hi + 1.0
                if abs(step) < 1e-9:
                    break
            _orbit_eval(t, tn, wj, tc, sc, cpos, cvel, cacc, st)
            dx = px - st[0]
            dy = py - st[1]
            dz = pz - st[2]
            R = math.sqrt(dx * dx + dy * dy + dz * dz)
            ok = abs(step) < 1e-6 and t >= t_lo and t <= t_hi
            out_t[r, c] = t
            out_r[r, c] = R
            out_ok[r, c] = 1 if ok else 0
            # line of sight target -> sensor in local ENU
            lx = -dx / R
            ly = -dy / R
            lz = -dz / R
            out_le[r, c] = -so * lx + co * ly
            out_ln[r, c] = -sl * co * lx - sl * so * ly + cl * lz
            out_lu[r, c] = cl * co * lx + cl * so * ly + sl * lz
            smag = math.sqrt(st[0] * st[0] + st[1] * st[1] + st[2] * st[2])
            pmag = math.sqrt(px * px + py * py + pz * pz)
            cl_ = (lx * st[0] + ly * st[1] + lz * st[2]) / smag
            out_look[r, c] = math.acos(min(1.0, max(-1.0, cl_)))
            cg = (px * st[0] + py * st[1] + pz * st[2]) / (smag * pmag)
            out_gang[r, c] = math.acos(min(1.0, max(-1.0, cg)))
            seed = t
            if c == 0:
                prev_row_t[0] = t
            prev_row_t[c] = t


def geo2rdr(geom: SARGeometry, lat, lon, hgt):
    """Vectorised wrapper. Returns dict of arrays shaped like lat (original radar grid)."""
    lat = np.ascontiguousarray(np.atleast_2d(np.asarray(lat, np.float64)))
    lon = np.ascontiguousarray(np.atleast_2d(np.asarray(lon, np.float64)))
    hgt = np.ascontiguousarray(np.atleast_2d(np.asarray(hgt, np.float64)))
    shape = lat.shape
    tn, wj, tc, sc, cpos, cvel, cacc = geom.orbit.tables()
    t_lo, t_hi = geom.orbit.time_span
    t_lo = max(t_lo, min(geom.first_line_time, geom.last_line_time) - 2.0)
    t_hi = min(t_hi, max(geom.first_line_time, geom.last_line_time) + 2.0)
    out = {k: np.empty(shape, np.float64) for k in ("t", "R")}
    for k in ("le", "ln", "lu", "look", "gang"):
        out[k] = np.full(shape, np.nan, np.float32)
    ok = np.zeros(shape, np.uint8)
    dop = geom.doppler_coeffs if geom.doppler_coeffs is not None else np.zeros(0)
    geo2rdr_kernel(lat, lon, hgt, geom.body.a, geom.body.e2, tn, wj, tc, sc, cpos, cvel, cacc,
                   t_lo, t_hi, 0.5 * (geom.first_line_time + geom.last_line_time),
                   0.5 * geom.wavelength, geom.doppler_t0, np.asarray(dop, np.float64),
                   out["t"], out["R"], out["le"], out["ln"], out["lu"], out["look"], out["gang"], ok)
    line = geom.time_to_line(out["t"])
    pixel = geom.range_to_pixel(out["R"], line)
    valid = (ok == 1) & (line >= -0.5) & (line <= geom.n_lines - 0.5) \
        & (pixel >= -0.5) & (pixel <= geom.n_pixels - 0.5)
    out.update(line=line, pixel=pixel, valid=valid)
    return out


def rdr2geo(geom: SARGeometry, line, pixel, height=0.0, n_iter: int = 6):
    """Radar (line, pixel, height above body) -> (lat, lon, h). Zero-Doppler plane, or the
    Doppler cone when geom has a Doppler polynomial (solved by shifting the azimuth time until
    geo2rdr returns the requested line)."""
    if geom.doppler_coeffs is None:
        return _rdr2geo_zd(geom, line, pixel, height, n_iter)
    line, pixel, height = np.broadcast_arrays(np.asarray(line, float), np.asarray(pixel, float),
                                              np.asarray(height, float))
    shift = np.zeros(line.shape)
    for _ in range(4):
        lat, lon, h = _rdr2geo_zd(geom, line + shift, pixel, height, n_iter)
        o = geo2rdr(geom, lat, lon, h)
        d = np.asarray(o["line"], float).reshape(line.shape) - line
        d = np.where(np.isfinite(d), d, 0.0)
        shift -= d
        if np.max(np.abs(d)) < 1e-3:
            break
    return lat, lon, h


def _rdr2geo_zd(geom: SARGeometry, line, pixel, height=0.0, n_iter: int = 6):
    line, pixel, height = np.broadcast_arrays(np.asarray(line, float), np.asarray(pixel, float),
                                              np.asarray(height, float))
    shape = line.shape
    t = geom.line_to_time(line.ravel())
    R = geom.pixel_to_range(pixel.ravel(), line.ravel())
    h_t = height.ravel().copy()
    S, V, _ = geom.orbit.interpolate(t)
    vhat = V / np.linalg.norm(V, axis=1, keepdims=True)
    down = -S / np.linalg.norm(S, axis=1, keepdims=True)
    u1 = down - np.einsum("ij,ij->i", down, vhat)[:, None] * vhat
    u1 /= np.linalg.norm(u1, axis=1, keepdims=True)
    u2 = np.cross(u1, vhat)
    if geom.look_side == "left":
        u2 = -u2
    body = geom.body
    h_eff = h_t.copy()
    Smag = np.linalg.norm(S, axis=1)
    for _ in range(n_iter):
        a2 = (body.a + h_eff) ** 2
        b2 = (body.b + h_eff) ** 2
        re = 0.5 * (np.sqrt(a2) + np.sqrt(b2))
        th = np.arccos(np.clip((Smag ** 2 + R ** 2 - re ** 2) / (2 * Smag * R), -1, 1))
        for _ in range(8):
            c, s = np.cos(th), np.sin(th)
            P = S + R[:, None] * (c[:, None] * u1 + s[:, None] * u2)
            dP = R[:, None] * (-s[:, None] * u1 + c[:, None] * u2)
            F = (P[:, 0] ** 2 + P[:, 1] ** 2) / a2 + P[:, 2] ** 2 / b2 - 1.0
            dF = 2 * (P[:, 0] * dP[:, 0] + P[:, 1] * dP[:, 1]) / a2 + 2 * P[:, 2] * dP[:, 2] / b2
            th = th - F / dF
        c, s = np.cos(th), np.sin(th)
        P = S + R[:, None] * (c[:, None] * u1 + s[:, None] * u2)
        lat, lon, h = body.xyz_to_llh(P[:, 0], P[:, 1], P[:, 2])
        h_eff = h_eff + (h_t - h)
    return lat.reshape(shape), lon.reshape(shape), h.reshape(shape)
