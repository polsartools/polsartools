"""Sentinel-1 IW SLC (SAFE) -> deburst, merged IW1-3, calibrated Sxy / C2 + polsartools.json.

Streams the measurement TIFFs block by block (memory-mapped at the annotation byte offsets, GDAL as
fallback), debursts (cut at mid burst overlap), merges the swaths on one zero-Doppler grid (cut at
mid swath overlap), calibrates to sigma0 / beta0 / gamma0 with ESA's LUTs, removes thermal noise
(C2), multilooks with a Numba kernel, and runs the blocks in parallel. The output folder carries
polsartools.json (orbit, merged radar grid, ESA geolocation grid) so it goes straight to
``pst.geocode``. Format notes and the real-product findings: sensors/s1_meta.py.
"""
import os

import numpy as np
from osgeo import gdal

from polsartools.utils.utils import time_it

gdal.UseExceptions()

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]

_LUT_KEY = {"sigma0": "sigma0", "beta0": "beta0", "gamma0": "gamma0"}


# ----------------------------------------------------------------------------- kernels
@njit(cache=True)
def _calibrate_rows(data, tl, s_lo, s_hi, col0, ccols0, ccols1, fvs, lvs,
                    cal_li0, cal_li1, cal_lw, cal_pi0, cal_pw, cal_tab,
                    nz_li0, nz_li1, nz_lw, nz_pi0, nz_pw, nz_tab, nz_az,
                    out_s, out_n, out_ok):
    """One swath, one polarisation, rows of a block.

    data: int16 (n_tiff_rows_read, n_samples, 2) TIFF rows starting at tiff line s_lo (absolute).
    tl[r]: TIFF line for block row r (-1 = none). Columns of the block j = ccols0..ccols1-1 map to swath
    sample (j + col0). Calibration / noise LUT: bilinear (line, pixel) with precomputed indices:
    line weights per block row (cal_li0, cal_li1, cal_lw), pixel index / weight per block column.
    Writes out_s (complex calibrated amplitude), out_n (noise power in the same units), out_ok."""
    nr = tl.shape[0]
    for r in range(nr):
        L = tl[r]
        if L < 0:
            continue
        a0 = fvs[L]
        a1 = lvs[L]
        if a0 < 0:
            continue
        li0 = cal_li0[r]
        li1 = cal_li1[r]
        lw = cal_lw[r]
        ni0 = nz_li0[r]
        ni1 = nz_li1[r]
        nw = nz_lw[r]
        az = nz_az[r]
        row = L - s_lo
        for j in range(ccols0, ccols1):
            smp = j + col0
            if smp < a0 or smp > a1:
                continue
            p0 = cal_pi0[j]
            pw = cal_pw[j]
            A = ((1 - lw) * ((1 - pw) * cal_tab[li0, p0] + pw * cal_tab[li0, p0 + 1])
                 + lw * ((1 - pw) * cal_tab[li1, p0] + pw * cal_tab[li1, p0 + 1]))
            q0 = nz_pi0[j]
            qw = nz_pw[j]
            N = ((1 - nw) * ((1 - qw) * nz_tab[ni0, q0] + qw * nz_tab[ni0, q0 + 1])
                 + nw * ((1 - qw) * nz_tab[ni1, q0] + qw * nz_tab[ni1, q0 + 1])) * az
            inv = 1.0 / A
            out_s[r, j] = complex(data[row, smp, 0] * inv, data[row, smp, 1] * inv)
            out_n[r, j] = N * inv * inv
            out_ok[r, j] = 1


@njit(cache=True)
def _ml_c2(s1, s2, n1, n2, ok, az, rg, min_frac, sub_noise, o11, o12r, o12i, o22):
    nr, nc = o11.shape
    for i in range(nr):
        for j in range(nc):
            p11 = 0.0
            p22 = 0.0
            cr = 0.0
            ci = 0.0
            cnt = 0
            for y in range(i * az, (i + 1) * az):
                for x in range(j * rg, (j + 1) * rg):
                    if ok[y, x] == 0:
                        continue
                    a = s1[y, x]
                    b = s2[y, x]
                    p = a.real * a.real + a.imag * a.imag
                    q = b.real * b.real + b.imag * b.imag
                    if sub_noise:
                        p -= n1[y, x]
                        q -= n2[y, x]
                    p11 += p
                    p22 += q
                    cr += a.real * b.real + a.imag * b.imag
                    ci += a.imag * b.real - a.real * b.imag
                    cnt += 1
            if cnt == 0 or cnt < min_frac * az * rg:
                o11[i, j] = np.nan
                o22[i, j] = np.nan
                o12r[i, j] = np.nan
                o12i[i, j] = np.nan
            else:
                inv = 1.0 / cnt
                v11 = p11 * inv
                v22 = p22 * inv
                o11[i, j] = v11 if v11 > 0 else 0.0
                o22[i, j] = v22 if v22 > 0 else 0.0
                o12r[i, j] = cr * inv
                o12i[i, j] = ci * inv


# ----------------------------------------------------------------------------- LUT index helpers
def _bracket(grid, x):
    """Indices i0, i1 and weight w for linear interpolation of x on an increasing grid (clamped)."""
    grid = np.asarray(grid, float)
    x = np.asarray(x, float)
    if len(grid) == 1:
        z = np.zeros(x.shape, np.int64)
        return z, z, np.zeros(x.shape)
    i0 = np.clip(np.searchsorted(grid, x, side="right") - 1, 0, len(grid) - 2)
    w = np.clip((x - grid[i0]) / (grid[i0 + 1] - grid[i0]), 0.0, 1.0)
    return i0.astype(np.int64), (i0 + 1).astype(np.int64), w


def _noise_line_index(nz_lines, lpb, tl):
    """Noise range vectors are given per burst: use the vectors inside the line's burst
    (interpolated if several), else the nearest one."""
    i0 = np.zeros(len(tl), np.int64)
    i1 = np.zeros(len(tl), np.int64)
    w = np.zeros(len(tl))
    for r, L in enumerate(tl):
        if L < 0:
            continue
        b = L // lpb
        inb = np.nonzero((nz_lines >= b * lpb) & (nz_lines < (b + 1) * lpb))[0]
        if len(inb) == 0:
            k = int(np.argmin(np.abs(nz_lines - L)))
            i0[r] = i1[r] = k
        elif len(inb) == 1:
            i0[r] = i1[r] = inb[0]
        else:
            g = nz_lines[inb]
            a, c, ww = _bracket(g, [L])
            i0[r], i1[r], w[r] = inb[a[0]], inb[c[0]], ww[0]
    return i0, i1, w


def _noise_azimuth(az_blocks, tl, n_samples):
    """Per-row azimuth noise factor (IW: one block over the whole swath). -> (n_rows,)"""
    f = np.ones(len(tl))
    for blk in az_blocks:
        m = (tl >= blk["first_line"]) & (tl <= blk["last_line"])
        if m.any():
            f[m] = np.interp(tl[m], blk["lines"], blk["lut"])
    return f


def _pixel_index(pixels, smp):
    p = np.asarray(pixels, float)
    i0, _, w = _bracket(p, smp)
    return i0, w


def _open_tiff_rows(sw, pol, s_lo, s_hi):
    """int16 (rows, n_samples, 2) for TIFF lines [s_lo, s_hi]."""
    p = sw["pols"][pol]
    if p["memmap"]:
        mm = np.memmap(p["tiff"], dtype="<i2", mode="r", offset=p["offset0"],
                       shape=(sw["n_lines"], sw["n_samples"], 2))
        return np.array(mm[s_lo:s_hi + 1])
    ds = gdal.Open(p["tiff"])
    a = ds.GetRasterBand(1).ReadAsArray(0, int(s_lo), sw["n_samples"], int(s_hi - s_lo + 1))
    ds = None
    out = np.empty(a.shape + (2,), np.int16)
    out[..., 0] = np.real(a)
    out[..., 1] = np.imag(a)
    return out


def _calib_swath(sw, pol, tl, c0, nc, j0, j1, S, N, OK):
    """Calibrated amplitude / noise power of one swath and polarisation into block columns [j0, j1)
    (block column 0 = merged column c0); tl: TIFF line of every block row (-1 = none)."""
    nr = len(tl)
    s_lo, s_hi = int(tl[tl >= 0].min()), int(tl[tl >= 0].max())
    col0 = c0 - sw["col_offset"]                   # swath sample of block column 0
    smp = np.arange(nc) + col0
    p = sw["pols"][pol]
    cal, nz = p["cal"], p["noise"]
    li0, li1, lw = _bracket(cal["lines"], np.where(tl >= 0, tl, 0))
    pi0, pw = _pixel_index(cal["pixels"], smp)
    if nz is not None:
        ni0, ni1, nw = _noise_line_index(nz["lines"], sw["lpb"], tl)
        qi0, qw = _pixel_index(nz["pixels"], smp)
        ntab = nz["lut"] * float(nz.get("scale", 1.0))
        naz = _noise_azimuth(nz["azimuth"], tl, sw["n_samples"])
    else:
        ni0 = ni1 = np.zeros(nr, np.int64)
        nw = np.zeros(nr)
        qi0, qw = np.zeros(nc, np.int64), np.zeros(nc)
        ntab = np.zeros((1, 2))
        naz = np.zeros(nr)
    data = _open_tiff_rows(sw, pol, s_lo, s_hi)
    _calibrate_rows(data, tl, s_lo, s_hi, col0, j0, j1, sw["fvs"], sw["lvs"],
                    li0, li1, lw, pi0, pw, cal["tab"],
                    ni0, ni1, nw, qi0, qw, np.ascontiguousarray(ntab, np.float64), naz.astype(np.float64),
                    S, N, OK)


def _block_task(job):
    """Merged rows [r0, r1) x window cols [c0, c1) -> calibrated Sxy rows or multilooked C2 (+ inc)."""
    (r0, r1, c0, c1, swaths, pols, mat, az, rg, sub_noise, min_frac, inc_grid, mask) = job
    nr, nc = r1 - r0, c1 - c0
    S = [np.zeros((nr, nc), np.complex64) for _ in pols]
    N = [np.zeros((nr, nc), np.float32) for _ in pols]
    OK = [np.zeros((nr, nc), np.uint8) for _ in pols]
    for sw in swaths:
        j0, j1 = max(sw["cols"][0], c0) - c0, min(sw["cols"][1], c1) - c0
        if j1 <= j0:
            continue
        tl = np.asarray(sw["src_line"][r0:r1], np.int64)
        if not (tl >= 0).any():
            continue
        for k, pol in enumerate(pols):
            _calib_swath(sw, pol, tl, c0, nc, j0, j1, S[k], N[k], OK[k])
    ok = OK[0] if len(pols) == 1 else (OK[0] & OK[1])
    if mask is not None:                      # clip_mode="mask": outside the polygon -> no data
        ok &= _polygon_mask(mask, r0, r1, c0, c1)
    out = {"key": r0}
    if mat == "Sxy":
        for k in range(len(pols)):
            S[k][ok == 0] = 0
        out["s"] = S
        return out
    rows, cols = nr // az, nc // rg
    o = [np.empty((rows, cols), np.float32) for _ in range(4)]
    _ml_c2(S[0], S[1], N[0], N[1], ok, az, rg, float(min_frac), bool(sub_noise), *o)
    out["c2"] = o
    if inc_grid is not None:
        out["inc"] = _interp_coarse(inc_grid, r0, rows, az, c0, cols, rg)
    return out


def _interp_coarse(g, r0, rows, az, c0, cols, rg):
    """Bilinear from a coarse grid {"r": rows (merged), "c": cols (merged), "v": values} at the
    centres of the multilooked cells of this block."""
    rr = r0 + (np.arange(rows) + 0.5) * az - 0.5
    cc = c0 + (np.arange(cols) + 0.5) * rg - 0.5
    a0, a1, aw = _bracket(g["r"], rr)
    b0, b1, bw = _bracket(g["c"], cc)
    v = g["v"]
    top = v[a0][:, b0] * (1 - bw) + v[a0][:, b1] * bw
    bot = v[a1][:, b0] * (1 - bw) + v[a1][:, b1] * bw
    return (top * (1 - aw)[:, None] + bot * aw[:, None]).astype(np.float32)


def _polygon_mask(mask, r0, r1, c0, c1):
    from polsartools.sensors.s1_meta import points_in_rings
    rr = np.arange(r0, r1)
    cc = np.arange(c0, c1)
    a0, a1, aw = _bracket(mask["r"], rr)
    b0, b1, bw = _bracket(mask["c"], cc)
    out = []
    for key in ("lon", "lat"):
        v = mask[key]
        top = v[a0][:, b0] * (1 - bw) + v[a0][:, b1] * bw
        bot = v[a1][:, b0] * (1 - bw) + v[a1][:, b1] * bw
        out.append(top * (1 - aw)[:, None] + bot * aw[:, None])
    return points_in_rings(out[0], out[1], mask["rings"]).astype(np.uint8)


# ----------------------------------------------------------------------------- noise balance
def fit_noise_balance(sw_jobs, pols, chunk=8, max_chunks=160, cell_cols=32, max_snr=3.0, min_cells=50,
                      verbose=True):
    """Per-swath noise scale k (C = P - k N) from the swath overlaps, middle swath as reference (k = 1).

    Neighbouring swaths image the same ground in their overlap (before the seam cut). On low-backscatter
    cells (reference SNR < max_snr, e.g. ocean in cross-pol) the noise-free power must agree:
    P_x - k_x N_x = P_ref - N_ref  ->  k_x = (P_x - P_ref + N_ref) / N_x, median over the cells
    (chunk lines x cell_cols samples each). -> {pol: {swath: {"k", "n_cells", "p25", "p75"}}}"""
    names = [sw["name"] for sw in sw_jobs]
    if len(sw_jobs) < 2:
        return {}
    ref = len(sw_jobs) // 2
    order = list(range(ref - 1, -1, -1)) + list(range(ref + 1, len(sw_jobs)))
    k_of = {names[ref]: {p: 1.0 for p in pols}}
    fits = {p: {names[ref]: {"k": 1.0, "reference": True}} for p in pols}

    def valid_range(sw):
        f = sw["fvs"][sw["fvs"] >= 0]
        l_ = sw["lvs"][sw["lvs"] >= 0]
        return int(np.median(f)), int(np.median(l_))

    for i in order:
        j = i + 1 if i < ref else i - 1                # neighbour towards the reference (already known)
        x, r = sw_jobs[i], sw_jobs[j]
        left, right = (x, r) if i < j else (r, x)
        fl, ll = valid_range(left)
        fr, lr = valid_range(right)
        lo = right["col_offset"] + fr + 4
        hi = left["col_offset"] + ll + 1 - 4
        cc = int(min(cell_cols, max(hi - lo, 0)))
        nc = (hi - lo) // cc * cc if cc >= 4 else 0
        if nc < 4:
            for p in pols:
                fits[p][x["name"]] = {"k": 1.0, "n_cells": 0, "note": "no swath overlap"}
            k_of[x["name"]] = {p: 1.0 for p in pols}
            continue
        both = np.nonzero((x["src_line"] >= 0) & (r["src_line"] >= 0))[0]
        starts = both[::chunk]
        starts = starts[np.linspace(0, len(starts) - 1, min(max_chunks, len(starts))).astype(int)] if len(starts) else starts
        est = {p: [] for p in pols}
        for r0 in starts:
            rows = np.arange(r0, r0 + chunk)
            if rows[-1] >= len(x["src_line"]):
                continue
            tx, tr = np.asarray(x["src_line"][rows], np.int64), np.asarray(r["src_line"][rows], np.int64)
            if (tx < 0).any() or (tr < 0).any():
                continue
            for p in pols:
                out = []
                for sw, tl, kk in ((x, tx, 1.0), (r, tr, k_of[r["name"]][p])):
                    S = np.zeros((chunk, nc), np.complex64)
                    N = np.zeros((chunk, nc), np.float32)
                    OK = np.zeros((chunk, nc), np.uint8)
                    if sw["pols"][p]["noise"] is None:
                        break
                    _calib_swath(sw, p, tl, lo, nc, 0, nc, S, N, OK)
                    P = (S.real.astype(np.float64) ** 2 + S.imag.astype(np.float64) ** 2)
                    shp = (chunk, nc // cc, cc)
                    okc = OK.reshape(shp).mean(axis=(0, 2))
                    out.append((P.reshape(shp).mean(axis=(0, 2)), N.reshape(shp).mean(axis=(0, 2)) * kk, okc))
                if len(out) < 2:
                    continue
                (Px, Nx, ox), (Pr, Nr, orr) = out
                m = (ox > 0.99) & (orr > 0.99) & (Nx > 0) & (Nr > 0) & ((Pr - Nr) / Nr < max_snr)
                est[p].append((Px[m] - Pr[m] + Nr[m]) / Nx[m])
        k_of[x["name"]] = {}
        for p in pols:
            e = np.concatenate(est[p]) if est[p] else np.zeros(0)
            if len(e) >= min_cells:
                k = float(np.median(e))
                fits[p][x["name"]] = {"k": k, "n_cells": int(len(e)), "p25": float(np.percentile(e, 25)),
                                      "p75": float(np.percentile(e, 75)), "reference_swath": r["name"]}
            else:
                k = 1.0
                fits[p][x["name"]] = {"k": 1.0, "n_cells": int(len(e)),
                                      "note": "too few low-backscatter cells in the overlap: not fitted"}
            k_of[x["name"]][p] = k
    return fits


def apply_noise_balance(sw_jobs, fits, pols, copol_min_change=0.10, verbose=True):
    """Scale each swath's noise LUT by its fitted k: always for the cross-pol channel, for the co-pol
    channel only if |k - 1| > copol_min_change. Records "applied" in fits."""
    cross = {"VH", "HV"}
    for sw in sw_jobs:
        for p in pols:
            f = fits.get(p, {}).get(sw["name"])
            if not f or f.get("reference"):
                continue
            k = f["k"]
            ok = "note" not in f and (p in cross or abs(k - 1) > copol_min_change)
            f["applied"] = bool(ok)
            if ok and sw["pols"][p]["noise"] is not None:
                sw["pols"][p]["noise"]["scale"] = k
            if ok and not (0.8 <= k <= 1.25):
                print(f"WARNING: noise balance {sw['name']} {p}: k = {k:.3f} is far from 1 (few low-backscatter "
                      "pixels in the overlap?); check the seams")
            if verbose:
                state = "applied" if ok else "not applied"
                print(f"Noise balance {sw['name']} {p}: k = {k:.3f} ({f.get('n_cells', 0)} cells, {state})")


# ----------------------------------------------------------------------------- writers
def _create(path, rows, cols, dtype, fmt, cog, comp):
    if fmt == 'bin':
        return gdal.GetDriverByName("ENVI").Create(path, cols, rows, 1, dtype)
    opts = ['BIGTIFF=IF_SAFER']
    if comp:
        opts += ['COMPRESS=LZW']
    if cog:
        opts += ['TILED=YES', 'BLOCKXSIZE=512', 'BLOCKYSIZE=512']
    return gdal.GetDriverByName("GTiff").Create(path, cols, rows, 1, dtype, opts)


def _memmap_params(ann, tiff):
    """Byte offset of line 0 if the bursts are stacked contiguously (checked against the file size)."""
    b = ann["bursts"]
    ns, lpb = ann["n_samples"], ann["lines_per_burst"]
    off0 = b[0]["byte_offset"]
    contiguous = all(bb["byte_offset"] == off0 + k * lpb * ns * 4 for k, bb in enumerate(b))
    if contiguous and os.path.getsize(tiff) >= off0 + ann["n_lines"] * ns * 4:
        return True, off0
    return False, 0


def _coarse_grid(geom, rows, cols, n_r=24, n_c=96, height=0.0):
    """lat, lon, ellipsoid incidence on a coarse grid of the (window) radar grid."""
    from polsartools.geocoding.rangedoppler import rdr2geo
    from polsartools.geocoding.body import EARTH
    r = np.linspace(0, rows - 1, min(n_r, rows))
    c = np.linspace(0, cols - 1, min(n_c, cols))
    L, P = np.meshgrid(r, c, indexing="ij")
    lat, lon, h = rdr2geo(geom, L, P, height)
    # ellipsoid incidence: angle between the ellipsoid normal and the look vector
    t = geom.line_to_time(L.ravel())
    S, _, _ = geom.orbit.interpolate(t)
    X = np.stack(EARTH.llh_to_xyz(lat.ravel(), lon.ravel(), h.ravel()), -1)
    la, lo = np.radians(lat.ravel()), np.radians(lon.ravel())
    nrm = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    look = S - X
    look /= np.linalg.norm(look, axis=1, keepdims=True)
    inc = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", look, nrm), -1, 1))).reshape(L.shape)
    return {"r": r, "c": c, "lat": lat, "lon": lon, "inc": inc}


# ----------------------------------------------------------------------------- reader
@time_it
def import_s1_slc(in_dir, mat='C2', bsc='sigma0', azlks=2, rglks=8, noise_removal=True, noise_balance=False,
                  swaths=None, bursts=None, pols=None, clip=None, clip_crs=None, clip_mode='crop',
                  orbit='auto', orbit_dir=None, orbit_sources=None, inc=True,
                  fmt='tif', cog=False, ovr=[2, 4, 8, 16], comp=False, out_dir=None,
                  block_lines=None, max_workers=None, executor=None, verbose=True, progress_callback=None):
    """
    Sentinel-1 IW SLC (.SAFE) -> debursted, swath-merged, calibrated C2 or Sxy, ready for pst.geocode.

    Debursts every swath (cut at the middle of the burst overlaps, invalid lines / samples from the
    annotation masked), merges IW1-IW3 on one zero-Doppler (time, slant range) grid (cut at the middle
    of the swath overlaps; swaths share the line interval and the range sampling, so no resampling),
    calibrates with ESA's LUTs and removes thermal noise. Data are memory-mapped block by block and
    processed in parallel, so memory stays bounded for the full product. Writes polsartools.json with a
    precise orbit (downloaded automatically) so the output can go straight to ``pst.geocode``.

    Examples
    --------
    >>> import_s1_slc("S1C_IW_SLC__1SDV_....SAFE")                       # all swaths/bursts, sigma0 C2
    >>> import_s1_slc(safe, swaths=["IW2"], bursts=[3, 4, 5])             # burst numbers per swath
    >>> import_s1_slc(safe, bursts=[275024, 275025])                     # ESA burst IDs, all swaths
    >>> import_s1_slc(safe, clip=(80.9, 15.6, 81.3, 16.0))               # lon/lat bbox (EPSG:4326)
    >>> import_s1_slc(safe, clip="aoi.gpkg", clip_mode="mask")
    >>> pst.geocode(os.path.join(safe, "C2"), dem="COP30", spacing=20)

    Parameters
    ----------
    in_dir : str
        The .SAFE folder (unzipped), or a folder holding one .SAFE.
    mat : 'C2' (default) or 'Sxy' (calibrated single-look s11 = co-pol VV/HH, s21 = cross-pol VH/HV).
    bsc : 'sigma0' (default), 'beta0' or 'gamma0' (ellipsoid gamma0 = sigma0 / cos(ellipsoid incidence),
        ESA's gamma LUT; terrain-flattened gamma0 is a separate RTC step).
    azlks, rglks : int (default 2 x 8, about 28 m x 37 m on the ground). Ignored for Sxy.
    noise_removal : subtract ESA's thermal noise (range x azimuth noise LUTs) from C11 / C22
        (default True; negative values after subtraction are set to 0). Not applicable to complex
        Sxy, which is written calibrated without noise removal.
    noise_balance : False (default: ESA's noise LUTs as given) or True: fit a noise scale k per swath
        (C = P - k N) so the noise-removed power agrees in the swath overlaps on low-backscatter pixels
        (middle swath = reference, k = 1). Removes the residual seam steps of ESA's noise LUT in
        cross-pol over water (Park et al. 2018, IEEE TGRS 56(3); Korosov et al. 2022, IEEE TGRS 60).
        Applied to the cross-pol channel, to the co-pol channel only if its k differs from 1 by more than
        0.1. Land (signal >> noise) is practically unchanged. The k values go to polsartools.json. C2 only.
        A dict passes options to fit_noise_balance (chunk, max_chunks, cell_cols, max_snr, min_cells).
    swaths : None (all) or a list, e.g. ['IW1', 'IW2'] or [1, 2].
    bursts : None (all), a list of burst numbers (1-based, applied to every selected swath), a list of
        ESA burst IDs (e.g. [275024, 275025]: the same IDs cover the same along-track strip in IW1-3),
        a (first, last) tuple, or a dict per swath {'IW1': [2, 3], 'IW2': [2, 3, 4]}.
    pols : default all two polarisations (co-pol first). Single-pol products need mat='Sxy'.
    clip : None, a bounding box (xmin, ymin, xmax, ymax) in clip_crs (default EPSG:4326 lon/lat), or a
        vector file (Shapefile, GeoPackage, GeoJSON, with a CRS). Only the bursts / samples needed are read.
    clip_crs : EPSG code of the bbox (default 4326).
    clip_mode : 'crop' (radar-grid rectangle around the AOI, default) or 'mask' (same rectangle, pixels
        outside the AOI set to no data).
    orbit : 'auto' (default: local orbit_dir, then download POEORB / RESORB from the InSARdev/S1orbits
        GitHub mirror, ASF's open S3 bucket, ESA's STEP server; if all fail a warning is printed and the
        annotation orbit is used), 'annotation', or a path to an .EOF file / a folder of .EOF files.
    orbit_dir : where orbit files are cached (default ~/.polsartools/orbits or $POLSARTOOLS_ORBIT_DIR).
    orbit_sources : order of the download sources (default ('s1orbits_github', 'asf_s3', 'esa_step')).
    inc : write the multilooked ellipsoid incidence angle <out>/C2/inc.tif (default True, C2 only).
    fmt : 'tif' or 'bin'.  cog, ovr, comp : GeoTIFF options.
    out_dir : default the .SAFE folder; outputs go to <out_dir>/<mat>/.
    block_lines : merged lines per block (default about 6 M samples per block, a multiple of azlks).
    max_workers : processes (default all cores but one); executor : any concurrent.futures executor
        (e.g. dask.distributed Client().get_executor()) to spread the blocks over a cluster.
    """
    from polsartools.geocoding.parallel import run_tasks
    from polsartools.meta.history import propagate
    from polsartools.sensors import s1_meta as M

    if mat not in ('C2', 'Sxy'):
        raise ValueError("Only Sxy, C2 matrices are supported for Sentinel-1 IW SLC. Example mat='C2' or 'Sxy'")
    if bsc not in _LUT_KEY:
        raise ValueError("bsc must be 'sigma0', 'beta0' or 'gamma0'")
    if clip_mode not in ('crop', 'mask'):
        raise ValueError("clip_mode must be 'crop' or 'mask'")
    files = M.find_s1_files(in_dir)
    use = [p.upper() for p in (pols or files["pols"])]
    for p in use:
        if p not in files["pols"]:
            raise ValueError(f"polarisation {p} not in the product ({files['pols']})")
    use = sorted(use, key=lambda q: ("HH", "VV", "HV", "VH").index(q))
    if mat == 'C2' and len(use) != 2:
        raise ValueError(f"C2 needs two polarisations, found {use}; use mat='Sxy' for single-pol")
    if len(use) > 2:
        raise ValueError(f"at most two polarisations, got {use}")
    sw_all = [s for s in files["swaths"] if all(p in files["swaths"][s] for p in use)]
    anns = {s: M.read_annotation(files["swaths"][s][use[0]]["ann"]) for s in sw_all}
    a0 = anns[sw_all[0]]
    if verbose:
        print(f"Detected {a0['mission']} IW SLC {use} {a0['pass']} {str(a0['start'])[:19]}; swaths {sw_all}")
    plan = M.merge_plan(anns, swaths, bursts)
    sws = plan["swaths"]
    for s in sws:
        for p in use:
            f = files["swaths"][s][p]
            if f["tiff"] is None:
                raise FileNotFoundError(f"{s} {p}: measurement TIFF missing")
            if f["cal"] is None:
                raise FileNotFoundError(f"{s} {p}: calibration XML missing")
    orbit_obj, orbit_info = M.make_orbit(a0, orbit, orbit_dir, orbit_sources or M.ORBIT_SOURCES,
                                         verbose=verbose)
    gg = anns[sws[len(sws) // 2]]["geogrid"]
    side = M.look_side_from_orbit(orbit_obj, M._sec(gg[len(gg) // 2][0], orbit_obj.ref_time),
                                  gg[len(gg) // 2][4], gg[len(gg) // 2][5])
    geom_full = M.plan_geometry(plan, orbit_obj, a0["wavelength"], side)
    hts = [h for s in sws for h in anns[s]["terrain_heights"]] or [0.0]
    h_mean = float(np.mean(hts))

    # --- window (clip)
    win = (0, plan["n_lines"], 0, plan["n_cols"])
    rings = None
    if clip is not None:
        rings = M.clip_to_lonlat_polygon(clip, clip_crs)
        w = M.clip_window(geom_full, rings, heights=(min(hts) - 300.0, max(hts) + 1500.0))
        if w is None:
            raise ValueError("clip area is outside the selected swaths / bursts")
        win = w
    if mat == 'Sxy':
        azlks = rglks = 1
    azlks, rglks = int(azlks), int(rglks)
    r0, r1, c0, c1 = win
    rows, cols = (r1 - r0) // azlks, (c1 - c0) // rglks
    r1, c1 = r0 + rows * azlks, c0 + cols * rglks                  # whole looks only
    win = (r0, r1, c0, c1)
    geom = M.plan_geometry(plan, orbit_obj, a0["wavelength"], side, r0, c0, r1 - r0, c1 - c0)

    # --- per-swath job data (picklable, small)
    sw_jobs = []
    for s in sws:
        a = anns[s]
        sp = plan["swath"][s]
        fvs = np.concatenate([b["first_valid_sample"] for b in a["bursts"]]).astype(np.int64)
        lvs = np.concatenate([b["last_valid_sample"] for b in a["bursts"]]).astype(np.int64)
        pp = {}
        for p in use:
            f = files["swaths"][s][p]
            ap = a if p == use[0] else M.read_annotation(f["ann"])
            if p != use[0] and [b["az_time"] for b in ap["bursts"]] != [b["az_time"] for b in a["bursts"]]:
                raise ValueError(f"{s}: burst times differ between {use[0]} and {p}")
            cal = M.read_calibration(f["cal"])
            tab = np.ascontiguousarray(cal[_LUT_KEY[bsc]], np.float64)
            if tab.shape[1] < 2:
                tab = np.repeat(tab, 2, axis=1)
            nz = None
            if noise_removal and mat == 'C2':
                if f["noise"] is None:
                    print(f"WARNING: {s} {p}: noise XML missing, thermal noise not removed for this swath")
                else:
                    n = M.read_noise(f["noise"])
                    nz = {"lines": n["range"]["lines"], "pixels": n["range"]["pixels"],
                          "lut": np.ascontiguousarray(n["range"]["lut"], np.float64), "azimuth": n["azimuth"]}
            mm, off0 = _memmap_params(ap, f["tiff"])
            pp[p] = {"tiff": f["tiff"], "memmap": mm, "offset0": off0,
                     "cal": {"lines": cal["lines"], "pixels": cal["pixels"], "tab": tab}, "noise": nz}
        sw_jobs.append({"name": s, "cols": [max(sp["cols"][0], c0), min(sp["cols"][1], c1)],
                        "col_offset": sp["col_offset"], "src_line": sp["src_line"], "fvs": fvs, "lvs": lvs,
                        "lpb": a["lines_per_burst"], "n_lines": a["n_lines"], "n_samples": a["n_samples"],
                        "pols": pp})
    nb_fits = None
    if noise_balance and mat == 'C2' and noise_removal:
        nb_opts = noise_balance if isinstance(noise_balance, dict) else {}
        nb_fits = fit_noise_balance(sw_jobs, use, verbose=verbose, **nb_opts)
        apply_noise_balance(sw_jobs, nb_fits, use, verbose=verbose)
    elif noise_balance:
        print("Note: noise_balance needs mat='C2' and noise_removal=True; ignored.")
    if verbose:
        mm = all(v["memmap"] for sj in sw_jobs for v in sj["pols"].values())
        print(f"Merged grid {plan['n_lines']} x {plan['n_cols']} ({', '.join(sws)}; bursts "
              f"{ {s: plan['swath'][s]['bursts'][0:1] + plan['swath'][s]['bursts'][-1:] for s in sws} }); "
              f"window {r1 - r0} x {c1 - c0}; reading {'memory-mapped' if mm else 'via GDAL'}")

    # --- coarse grids: incidence, clip mask (merged-grid row / col coordinates)
    inc_grid = mask = None
    if (inc and mat == 'C2') or (rings is not None and clip_mode == 'mask'):
        cg = _coarse_grid(geom, r1 - r0, c1 - c0, height=h_mean)
        cg_r, cg_c = cg["r"] + r0, cg["c"] + c0
        if inc and mat == 'C2':
            inc_grid = {"r": cg_r, "c": cg_c, "v": cg["inc"]}
        if rings is not None and clip_mode == 'mask':
            mask = {"r": cg_r, "c": cg_c, "lat": cg["lat"], "lon": cg["lon"], "rings": rings}

    # --- outputs
    out_dir = files["safe"] if out_dir is None else out_dir
    folder = os.path.join(out_dir, mat)
    os.makedirs(folder, exist_ok=True)
    ext = 'bin' if fmt == 'bin' else 'tif'
    sinks = {}
    if mat == 'Sxy':
        names = ['s11', 's21'][:len(use)]
        sinks["s"] = [_create(os.path.join(folder, f'{n}.{ext}'), rows, cols, gdal.GDT_CFloat32, fmt, cog, comp)
                      for n in names]
        bl = block_lines or max(16, int(3e6 // max(c1 - c0, 1)))
    else:
        names = ['C11', 'C12_real', 'C12_imag', 'C22']
        sinks["c2"] = [_create(os.path.join(folder, f'{n}.{ext}'), rows, cols, gdal.GDT_Float32, fmt, cog, comp)
                       for n in names]
        if inc_grid is not None:
            sinks["inc"] = [_create(os.path.join(folder, f'inc.{ext}'), rows, cols, gdal.GDT_Float32, fmt, cog,
                                    comp)]
        bl = block_lines or max(azlks, int(6e6 // max(c1 - c0, 1)))
    bl = max(azlks, (bl // azlks) * azlks)
    jobs = []
    for b0 in range(r0, r1, bl):
        b1 = min(r1, b0 + bl)
        jobs.append(((b0, b1, c0, c1, sw_jobs, use, mat, azlks, rglks, bool(noise_removal), 0.5, inc_grid,
                      mask),))
    if verbose:
        print(f"S1 {mat} {bsc}: {azlks}x{rglks} looks -> {rows} x {cols}, {len(jobs)} blocks; thermal noise "
              f"{'removed' if (noise_removal and mat == 'C2') else 'not removed'}; orbit {orbit_info.get('kind')}")
        if noise_removal and mat == 'Sxy':
            print("Note: thermal noise cannot be subtracted from complex Sxy; written calibrated only.")

    def write(res):
        k = res["key"] - r0
        if "s" in res:
            for ds, a in zip(sinks["s"], res["s"]):
                ds.GetRasterBand(1).WriteArray(a, 0, k)
        if "c2" in res:
            for ds, a in zip(sinks["c2"], [res["c2"][0], res["c2"][1], res["c2"][2], res["c2"][3]]):
                ds.GetRasterBand(1).WriteArray(a, 0, k // azlks)
        if "inc" in res and "inc" in sinks:
            sinks["inc"][0].GetRasterBand(1).WriteArray(res["inc"], 0, k // azlks)

    run_tasks(_block_task, jobs, write, max_workers=max_workers, executor=executor, desc="deburst+calibrate",
              verbose=verbose, progress_callback=progress_callback)
    for name in list(sinks):
        for i in range(len(sinks[name])):
            if mat == 'C2' and fmt != 'bin':
                sinks[name][i].GetRasterBand(1).SetNoDataValue(float("nan"))
            if cog and fmt != 'bin':
                sinks[name][i].BuildOverviews("NEAREST", list(ovr))
            sinks[name][i].FlushCache()
            sinks[name][i] = None
    sinks.clear()
    outs = []
    for k in (names + (['inc'] if inc_grid is not None else [])):
        f = os.path.join(folder, f'{k}.{ext}')
        if os.path.exists(f):
            outs.append(f)
            print(f"Saved file: {f}")
    if mat == 'C2':
        with open(os.path.join(folder, 'config.txt'), 'w') as f:
            f.write('Nrow\n%d\n---------\nNcol\n%d\n---------\nPolarCase\nmonostatic\n---------\nPolarType\npp1'
                    % (rows, cols))

    # --- metadata (never fails the import)
    try:
        notes = []
        if orbit_info.get("kind") == "annotation":
            notes.append("annotation orbit used (no POEORB / RESORB)")
        meta, aux = M.build_s1_meta(files, anns, plan, orbit_obj, orbit_info, win, extra_notes=notes)
        meta["calibration"] = {"applied": True, "bsc": bsc, "lut": f"ESA calibration {_LUT_KEY[bsc]} LUT",
                               "value": f"{bsc} = |DN|^2 / A_{bsc}^2" + (" - noise / A^2 (C11, C22)" if
                                                                          (noise_removal and mat == 'C2') else ""),
                               "thermal_noise_removed": bool(noise_removal and mat == 'C2'),
                               "negative_after_noise_removal": "set to 0",
                               "polarisations": {"s11": use[0], "s21": use[1] if len(use) > 1 else None},
                               "gamma0_note": "ellipsoid gamma0 (sigma0 / cos ellipsoid incidence)"
                               if bsc == "gamma0" else None,
                               "noise_balance": None if nb_fits is None else
                               {"method": "per-swath noise scale k (P - k N) fitted in the swath overlaps on "
                                          "low-backscatter cells; middle swath reference",
                                "fits": nb_fits}}
        meta["source"]["clip"] = None if clip is None else {"clip": str(clip), "clip_crs": clip_crs,
                                                              "mode": clip_mode}
        effect = None if mat == 'Sxy' else {"kind": "multilook", "azlks": azlks, "rglks": rglks}
        src = files["swaths"][sws[0]][use[0]]["ann"]
        propagate([src], outs, effect=effect, step="import_s1_slc", meta_override=meta, aux_override=aux,
                  extra={"params": {"mat": mat, "bsc": bsc, "azlks": azlks, "rglks": rglks,
                                    "noise_removal": bool(noise_removal),
                                    "noise_balance": bool(nb_fits is not None), "swaths": sws,
                                    "bursts": {s: plan['swath'][s]['bursts'] for s in sws},
                                    "orbit": orbit_info.get("kind"), "clip": None if clip is None else str(clip)}})
        for n in meta["source"]["notes"]:
            print("S1 geometry:", n)
    except Exception as e:
        print(f"Warning: Sentinel-1 geometry metadata not written ({e}); pst.geocode will not work on this folder")
    return folder
