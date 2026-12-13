"""RISAT-1 / RISAT-1A compact-pol (RH/RV) Level-1 SLC (NRSC CEOS layout) -> polsartools Sxy / C2.

Streams the two dat_01.001 files block by block (memory-mapped, never the whole image), applies
the BAND_META calibration with the incidence-angle scaling of the previous reader, multilooks with a
Numba kernel, and runs the blocks in parallel. Writes polsartools.json (orbit, zero-Doppler timing,
NRSC grid) so the outputs can go straight to ``pst.geocode``. Geometry notes: sensors/risat_meta.py.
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


# ----------------------------------------------------------------------------- kept from the previous reader
def get_bandmeta(filepath):
    metadata_dict = {}
    with open(filepath, 'r', encoding='latin-1') as f:
        for line in f:
            line = line.strip()
            if '=' in line:
                key, value = line.split('=', 1)
                metadata_dict[key.strip()] = value.strip()
    return metadata_dict


def get_inc(file_path):
    """Incidence angle grid (rows x samples) of a *_L1_SlantRange_grid.txt file."""
    from polsartools.sensors.risat_meta import read_slant_range_grid
    return read_slant_range_grid(file_path)["incidence"].astype(np.float32)


# ----------------------------------------------------------------------------- kernels
@njit(cache=True)
def _ml_c2(a1, a2, w, k1, k2, az, rg, o11, o12r, o12i, o22):
    """C2 block mean over az x rg of s11 = a1 * sqrt(k1 w), s21 = a2 * sqrt(k2 w).
    a1, a2: int16 (lines, pixels, 2) I/Q; w: float32 (lines, pixels) power scale."""
    nr, nc = o11.shape
    k12 = np.sqrt(k1 * k2)
    inv = 1.0 / (az * rg)
    for i in range(nr):
        for j in range(nc):
            p11 = 0.0
            p22 = 0.0
            cr = 0.0
            ci = 0.0
            for y in range(i * az, (i + 1) * az):
                for x in range(j * rg, (j + 1) * rg):
                    ww = w[y, x]
                    a = float(a1[y, x, 0])
                    b = float(a1[y, x, 1])
                    c = float(a2[y, x, 0])
                    d = float(a2[y, x, 1])
                    p11 += (a * a + b * b) * ww
                    p22 += (c * c + d * d) * ww
                    cr += (a * c + b * d) * ww
                    ci += (b * c - a * d) * ww
            o11[i, j] = p11 * k1 * inv
            o22[i, j] = p22 * k2 * inv
            o12r[i, j] = cr * k12 * inv
            o12i[i, j] = ci * k12 * inv


def _block_mean(a, az, rg):
    r, c = a.shape[0] // az, a.shape[1] // rg
    return a[:r * az, :c * rg].reshape(r, az, c, rg).mean(axis=(1, 3))


def _risat_task(job):
    """Lines [l0, l1) of both pols -> calibrated Sxy blocks or multilooked C2 blocks (+ incidence)."""
    from polsartools.sensors.risat_meta import grid_interp_block, open_dat
    (paths, descs, l0, l1, mat, az, rg, kpow, inc_grid, steps, inc_c, inc_scaling, want_inc) = job
    npx = min(d["n_pixels"] for d in descs)
    inc = None
    if inc_grid is not None:     # bilinear in the SlantRange grid (nodes every 32 lines / pixels)
        inc = grid_interp_block(inc_grid, steps[0], steps[1], np.arange(l0, l1), np.arange(npx)).astype(np.float32)
    if inc_scaling and inc is not None:
        w = (np.sin(np.radians(inc.astype(np.float64))) / np.sin(np.radians(inc_c))).astype(np.float32)
    else:
        w = np.ones((l1 - l0, npx), np.float32)
    raw = []
    for p, d in zip(paths, descs):
        mm = open_dat(p, d)
        raw.append(np.asarray(mm["data"][l0:l1, :npx]).astype(np.int16))
        del mm
    out = {"key": l0}
    if want_inc and inc is not None:
        out["inc_full"] = inc
    if mat == "Sxy":
        sw = np.sqrt(w)
        out["s"] = [((r[..., 0] + 1j * r[..., 1]) * (sw * np.float32(np.sqrt(k)))).astype(np.complex64)
                    for r, k in zip(raw, kpow)]
        return out
    nr, nc = (l1 - l0) // az, npx // rg
    o = [np.empty((nr, nc), np.float32) for _ in range(4)]
    _ml_c2(raw[0], raw[1], w, float(kpow[0]), float(kpow[1]), az, rg, *o)
    out["c2"] = o
    if inc is not None:
        out["inc_ml"] = _block_mean(inc, az, rg).astype(np.float32)
    return out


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


@time_it
def import_risat_l11(in_dir, mat='C2',
                     azlks=10, rglks=7,
                     fmt='tif', cog=False, ovr=[2, 4, 8, 16], comp=False,
                     out_dir=None, inc_scaling=True, write_inc=True,
                     block_lines=None, max_workers=None, executor=None, verbose=True):
    """
    Extracts Sxy or C2 matrix elements from RISAT-1 / RISAT-1A compact-pol (RH, RV) SLC data.

    Calibrated as sigma0 = |DN|^2 / 10^(K/10) * sin(inc) / sin(inc_centre) with the BAND_META
    calibration constant K of each polarisation (Calibration_Constant_RH / _RV), the incidence from
    the SlantRange grid and the scene-centre incidence (IncidenceAngle). Data are read block by block
    (memory-mapped) and processed in parallel, so memory stays bounded for any scene size. Writes
    polsartools.json so the output folder can be passed to ``pst.geocode``.

    Examples
    --------
    >>> import_risat_l11("path_to_folder", mat='C2', azlks=10, rglks=7)
    >>> pst.geocode("path_to_folder/C2", dem="COP30", spacing=20)

    Parameters
    ----------
    in_dir : str
        RISAT folder with BAND_META.txt, *_L1_SlantRange_grid.txt and scene_RH / scene_RV.
    mat : 'C2' (default) or 'Sxy' (calibrated single-look s11 = RH, s21 = RV).
    azlks, rglks : int (default 10 x 7). Ignored for Sxy.
    fmt : 'tif' or 'bin'.  cog, ovr, comp : GeoTIFF options (as before).
    out_dir : default in_dir. Outputs go to <out_dir>/<mat>/, the full-resolution incidence to
        <out_dir>/inc.tif (as before).
    inc_scaling : apply sin(inc)/sin(inc_centre) (default True, as the previous reader).
    write_inc : write the full-resolution incidence map <out_dir>/inc.tif (default True).
    block_lines : lines per block (default 1024 for C2, 512 for Sxy; rounded to a multiple of azlks).
    max_workers : processes (default all cores but one); executor : any concurrent.futures executor
        (e.g. dask.distributed Client().get_executor()) to spread the blocks over a cluster.
    """
    from polsartools.geocoding.parallel import run_tasks
    from polsartools.sensors.risat_meta import (find_risat_files, read_dat_descriptor, read_slant_range_grid,
                                                write_risat_meta)

    files = find_risat_files(in_dir)
    bm = files["band_meta"]
    pols = files["pols"]
    print(f"Detected {bm.get('ImagingMode')}: {pols} acquired on {bm.get('DateOfPass')}")
    if not ('RH' in pols and 'RV' in pols):
        raise ValueError(f"compact-pol RH + RV expected, found {pols}")
    if mat not in ('C2', 'Sxy'):
        raise ValueError("Only Sxy, C2 matrices are supported for RISAT compact-pol data. "
                         "Example mat='C2' or 'Sxy'")
    use = ['RH', 'RV']                      # s11 = RH, s21 = RV
    paths = [files["scene"][p]["dat"] for p in use]
    descs = [read_dat_descriptor(p) for p in paths]
    for p, d in zip(paths, descs):
        if not d["complete"]:
            raise ValueError(f"{p} is truncated ({d['n_available']} of {d['n_lines']} lines)")
    nl = min(d["n_lines"] for d in descs)
    npx = min(d["n_pixels"] for d in descs)
    kdb = [float(bm[f'Calibration_Constant_{p}']) for p in use]
    kpow = [10 ** (-k / 10) for k in kdb]
    inc_c = float(bm['IncidenceAngle'])
    gpath = files["grid"].get(use[0]) or next(iter(files["grid"].values()), None)
    if gpath is None:
        if inc_scaling or write_inc:
            raise FileNotFoundError("*_L1_SlantRange_grid.txt needed for the incidence angle")
        g = None
    else:
        g = read_slant_range_grid(gpath)
    inc_grid = None if g is None else g["incidence"]
    steps = (32, 32) if g is None else (g["line_step"], g["pixel_step"])

    if mat == 'Sxy':
        azlks = rglks = 1
    azlks, rglks = int(azlks), int(rglks)
    rows, cols = nl // azlks, npx // rglks
    out_dir = in_dir if out_dir is None else out_dir
    folder = os.path.join(out_dir, mat)
    os.makedirs(folder, exist_ok=True)
    ext = 'bin' if fmt == 'bin' else 'tif'

    sinks = {}
    if write_inc and inc_grid is not None:
        sinks["inc_full"] = [_create(os.path.join(out_dir, f'inc.{ext}'), nl, npx, gdal.GDT_Float32, fmt, cog, comp)]
    if mat == 'Sxy':
        sinks["s"] = [_create(os.path.join(folder, f'{n}.{ext}'), nl, npx, gdal.GDT_CFloat32, fmt, cog, comp)
                      for n in ('s11', 's21')]
        bl = block_lines or 512
    else:
        sinks["c2"] = [_create(os.path.join(folder, f'{n}.{ext}'), rows, cols, gdal.GDT_Float32, fmt, cog, comp)
                       for n in ('C11', 'C12_real', 'C12_imag', 'C22')]
        if inc_grid is not None:
            sinks["inc_ml"] = [_create(os.path.join(folder, f'inc.{ext}'), rows, cols, gdal.GDT_Float32, fmt, cog,
                                       comp)]
        bl = block_lines or 1024
    bl = max(azlks, (bl // azlks) * azlks)
    n_used = rows * azlks if mat == 'C2' else nl
    jobs = []
    for l0 in range(0, n_used, bl):
        l1 = min(n_used, l0 + bl)
        jobs.append(((paths, descs, l0, l1, mat, azlks, rglks, kpow, inc_grid, steps, inc_c, bool(inc_scaling),
                      "inc_full" in sinks),))
    if verbose:
        print(f"RISAT {mat}: {nl} x {npx} SLC, {azlks}x{rglks} looks -> {rows} x {cols}, {len(jobs)} blocks; "
              f"K RH {kdb[0]:.3f} dB, RV {kdb[1]:.3f} dB, incidence scaling {'on' if inc_scaling else 'off'}")

    def write(res):
        l0 = res["key"]
        if "inc_full" in res and "inc_full" in sinks:
            sinks["inc_full"][0].GetRasterBand(1).WriteArray(res["inc_full"], 0, l0)
        if "s" in res:
            for ds, a in zip(sinks["s"], res["s"]):
                ds.GetRasterBand(1).WriteArray(a, 0, l0)
        if "c2" in res:
            for ds, a in zip(sinks["c2"], res["c2"]):
                ds.GetRasterBand(1).WriteArray(a, 0, l0 // azlks)
        if "inc_ml" in res and "inc_ml" in sinks:
            sinks["inc_ml"][0].GetRasterBand(1).WriteArray(res["inc_ml"], 0, l0 // azlks)

    run_tasks(_risat_task, jobs, write, max_workers=max_workers, executor=executor, desc="read+calibrate",
              verbose=verbose)
    for name in list(sinks):
        for i in range(len(sinks[name])):
            if cog and fmt != 'bin':
                sinks[name][i].BuildOverviews("NEAREST", list(ovr))
            sinks[name][i].FlushCache()
            sinks[name][i] = None          # closes the file
    sinks.clear()

    if write_inc:
        f = os.path.join(out_dir, f'inc.{ext}')
        if os.path.exists(f):
            print(f"Saved file: {f}")
    for k in (["s11", "s21"] if mat == 'Sxy' else ["inc", "C11", "C22", "C12_real", "C12_imag"]):
        f = os.path.join(folder, f'{k}.{ext}')
        if os.path.exists(f):
            print(f"Saved file: {f}")
    if mat == 'C2':
        with open(os.path.join(folder, 'config.txt'), 'w') as f:
            f.write('Nrow\n%d\n---------\nNcol\n%d\n---------\nPolarCase\nmonostatic\n---------\nPolarType\npp1'
                    % (rows, cols))
    write_risat_meta(in_dir, folder, azlks, rglks, step="import_risat_l11", single_look=(mat == 'Sxy'),
                     extra_meta={"calibration": {"applied": True, "inc_scaling": bool(inc_scaling),
                                                 "polarisations": {"s11": "RH", "s21": "RV"},
                                                 "k_used_db": dict(zip(use, kdb))}},
                     params={"mat": mat, "azlks": azlks, "rglks": rglks, "inc_scaling": bool(inc_scaling)})
    return folder
