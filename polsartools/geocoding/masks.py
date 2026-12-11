"""Local incidence angle and layover/shadow mask on the output grid."""
from __future__ import annotations

import numpy as np

LAYOVER, SHADOW, NO_DATA = 1, 2, 4


def surface_normal_enu(height, grid, body):
    dx, dy = grid.metric_spacing(body)
    dh_drow, dh_dcol = np.gradient(height.astype(np.float64))
    gx = dh_dcol / dx
    gy = -dh_drow / dy
    g = grid.grid_convergence_field(body)   # per pixel: varies strongly near the poles
    if np.any(g):
        cg, sg = np.cos(g), np.sin(g)
        gx, gy = gx * cg + gy * sg, -gx * sg + gy * cg
    n = np.stack([-gx, -gy, np.ones_like(gx)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def local_incidence(height, look_enu, valid, grid, body):
    n = surface_normal_enu(height, grid, body)
    ang = np.degrees(np.arccos(np.clip(np.sum(n * look_enu, -1), -1, 1)))
    return np.where(valid, ang, np.nan).astype(np.float32)


def ellipsoid_incidence(look_u, valid):
    return np.where(valid, np.degrees(np.arccos(np.clip(look_u, -1, 1))), np.nan).astype(np.float32)


def _group_cummax(v, g):
    v = v.astype(np.float64)
    lo = np.nanmin(v)
    span = np.nanmax(v) - lo + 1.0
    off = (g - g.min()).astype(np.float64) * span
    return np.maximum.accumulate(v - lo + off) - off + lo


def layover_shadow(line, ground_angle, look_angle, slant_range, valid, lia=None, azimuth_bin=None):
    """uint8 mask (1 layover, 2 shadow, 4 no data) by ray sweeps along radar lines."""
    mask = np.zeros(line.shape, np.uint8)
    ok = valid & np.isfinite(line) & np.isfinite(slant_range)
    mask[~ok] |= NO_DATA
    if not ok.any():
        return mask
    if azimuth_bin is None:
        d0 = np.nanmedian(np.abs(np.diff(line, axis=0)))
        d1 = np.nanmedian(np.abs(np.diff(line, axis=1)))
        azimuth_bin = max(1.0, float(np.nanmax([d0, d1])))
    idx = np.flatnonzero(ok)
    grp = np.floor(line.ravel()[idx] / azimuth_bin).astype(np.int64)
    gr = ground_angle.ravel()[idx].astype(np.float64)
    look = look_angle.ravel()[idx].astype(np.float64)
    rng = slant_range.ravel()[idx].astype(np.float64)
    o = np.lexsort((gr, grp))
    g = grp[o]
    first = np.concatenate([[True], g[1:] != g[:-1]])
    prev_look = np.concatenate([[-np.inf], _group_cummax(look[o], g)[:-1]])
    prev_rng = np.concatenate([[-np.inf], _group_cummax(rng[o], g)[:-1]])
    prev_look[first] = -np.inf
    prev_rng[first] = -np.inf
    shadow = np.zeros(idx.size, bool)
    layover = np.zeros(idx.size, bool)
    shadow[o] = look[o] < prev_look - 1e-9
    layover[o] = rng[o] < prev_rng
    o2 = np.lexsort((-gr, grp))
    g2 = grp[o2]
    first2 = np.concatenate([[True], g2[1:] != g2[:-1]])
    nxt = -np.concatenate([[-np.inf], _group_cummax(-rng[o2], g2)[:-1]])
    nxt[first2] = np.inf
    layover[o2] |= rng[o2] > nxt
    flat = mask.ravel()
    flat[idx[layover]] |= LAYOVER
    flat[idx[shadow]] |= SHADOW
    if lia is not None:
        flat[(lia.ravel() >= 90.0) & ok.ravel()] |= SHADOW
    return mask
