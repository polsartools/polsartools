"""ALOS-1 PALSAR Level 1.1 (CEOS) reader: FBS/FBD dual-pol and PLR quad-pol.

Reads the IMG files directly (block by block, memory-mapped through sensors.alos_ceos) instead of
the GDAL SAR_CEOS driver used before, and writes polsartools.json so that pst.geocode can terrain
correct the outputs.

PALSAR-1 notes (from real FBD/PLR products):
* 412-byte record prefix, times in milliseconds of day, slant range to first sample in metres;
* sigma0 = |DN|^2 * 10^((CF - 32)/10), CF = -83 dB (JAXA, Shimada et al. 2009) - same form as PALSAR-2;
* L1.1 is focused to the Doppler centroid (leader Doppler terms), not to zero Doppler; FBD records carry
  corner coordinates, PLR records do not (the leader's geolocation polynomial is used instead).
"""
import glob
import os
import shutil
import tempfile

import numpy as np
from osgeo import gdal
from tqdm import tqdm

from polsartools.preprocess.convert_S2 import convert_S
from polsartools.utils.utils import time_it

gdal.UseExceptions()


def _img(in_dir, pol):
    f = sorted(glob.glob(os.path.join(in_dir, f"IMG-{pol}-*")))
    return f[0] if f else None


def _write_slc(img, out_file, cal_lin, driver=None, cog=False, ovr=(2, 4, 8, 16), comp=False, block=2000):
    """One IMG file -> calibrated complex64 raster, streamed block by block (full resolution)."""
    from polsartools.sensors.alos_ceos import open_img, read_img_descriptor
    desc = read_img_descriptor(img)
    nl, npx = desc["n_available"], desc["n_pixels"]
    if driver == "ENVI":
        ds = gdal.GetDriverByName("ENVI").Create(out_file, npx, nl, 1, gdal.GDT_CFloat32)
    else:
        opts = ["BIGTIFF=IF_SAFER"]
        if comp:
            opts += ["COMPRESS=LZW"]
        if cog:
            opts += ["TILED=YES", "BLOCKXSIZE=512", "BLOCKYSIZE=512"]
        ds = gdal.GetDriverByName("GTiff").Create(out_file, npx, nl, 1, gdal.GDT_CFloat32, opts)
    band = ds.GetRasterBand(1)
    mm = open_img(img, desc)
    for y in tqdm(range(0, nl, block), desc=os.path.basename(img)[:6], leave=False):
        a = np.asarray(mm["data"][y:y + block]).astype(np.complex64) * np.float32(cal_lin)
        band.WriteArray(a, 0, y)
    del mm
    if cog:
        ds.BuildOverviews("NEAREST", list(ovr))
    ds.FlushCache()
    ds = None


@time_it
def import_alos1_l11(in_dir, mat=None, azlks=None, rglks=None,
                     fmt='tif', cog=False, ovr=[2, 4, 8, 16], comp=False,
                     out_dir=None, recip=False, cf_dB=-83):
    """
    ALOS-1 PALSAR Level 1.1 CEOS (PLR quad-pol, FBD dual-pol, FBS single-pol) -> polsartools matrices.

    Example
    -------
    >>> import_alos1_l11("ALPSRP202350750-P1.1__A")                 # PLR -> T3, 8x1 looks
    >>> import_alos1_l11("ALPSRP255950310-H1.1__A", mat="C2")       # FBD -> C2, 8x2 looks

    Parameters
    ----------
    in_dir : folder with VOL-/LED-/IMG-<pol>- files.
    mat : quad-pol: 'S2', 'T3', 'C3', 'T4', 'C4', 'C2HX', 'C2VX', 'C2HV', 'T2HV' (default 'T3');
          dual-pol: 'Sxy', 'C2', 'T2' (default 'C2'); single-pol: 'C11'.
    azlks, rglks : looks. Default 8 x 1 for PLR (~28 x 23 m on the ground at 24 deg incidence),
          8 x 2 otherwise (FBD ~26 x 30 m at 39 deg). Slant range spacing is 9.37 m, line spacing ~3.3-3.5 m.
    fmt : 'tif' or 'bin'.  cog, ovr, comp : GeoTIFF options.  out_dir : default in_dir.
    recip : quad-pol only, average HV and VH.
    cf_dB : calibration factor (default -83); sigma0 = |DN|^2 * 10^((cf_dB - 32)/10).

    s11 = HH, s12 = HV, s21 = VH, s22 = VV (JAXA file names). Writes polsartools.json (orbit and
    Doppler-centroid timing) so the output can be passed to pst.geocode.
    """
    pols = {p: _img(in_dir, p) for p in ("HH", "HV", "VH", "VV")}
    have = [p for p, f in pols.items() if f]
    if not have:
        raise FileNotFoundError(f"No IMG-<pol>-* files in {in_dir}")
    quad = all(pols[p] for p in ("HH", "HV", "VH", "VV"))
    dual = not quad and len(have) == 2
    azlks = 8 if azlks is None else azlks
    rglks = (1 if quad else 2) if rglks is None else rglks
    if quad:
        mat = mat or 'T3'
        valid = ['S2', 'C4', 'C3', 'T4', 'T3', 'C2HX', 'C2VX', 'C2HV', 'T2HV']
        names = {'HH': 's11', 'HV': 's12', 'VH': 's21', 'VV': 's22'}
        single = 'S2'
    elif dual:
        mat = mat or 'C2'
        valid = ['Sxy', 'C2', 'T2']
        names = dict(zip(have, ('s11', 's12')))
        single = 'Sxy'
    else:
        mat = mat or 'C11'
        valid = ['C11']
        names = {have[0]: 's11'}
        single = None
    if mat not in valid:
        raise ValueError(f"Invalid matrix type '{mat}' for {'+'.join(have)}. Supported: {valid}")
    print(f"ALOS-1 PALSAR L1.1 {'+'.join(have)} -> {mat}" + ("" if mat == single else f" ({azlks}x{rglks} looks)"))

    ext = 'bin' if fmt == 'bin' else 'tif'
    driver = 'ENVI' if fmt == 'bin' else None
    final_out_dir = os.path.join(out_dir if out_dir is not None else in_dir, mat)
    os.makedirs(final_out_dir, exist_ok=True)
    temp_dir = None
    if mat == single:
        base = final_out_dir
    else:
        temp_dir = tempfile.mkdtemp(prefix='temp_S2_')
        base = temp_dir
    cal_lin = 1.0 if not cf_dB else float(np.sqrt(10 ** ((cf_dB - 32) / 10)))
    for p, n in names.items():
        _write_slc(pols[p], os.path.join(base, f'{n}.{ext}'), cal_lin, driver=driver, cog=cog, ovr=ovr, comp=comp)
    if quad and recip:
        _average(os.path.join(base, f's12.{ext}'), os.path.join(base, f's21.{ext}'))
    if mat == 'C11':
        _multilook_power(os.path.join(base, f's11.{ext}'), os.path.join(final_out_dir, f'C11.{ext}'),
                         azlks, rglks, driver)
    elif mat != single:
        convert_S(base, mat=mat, azlks=azlks, rglks=rglks, cf=1,
                  fmt=fmt, out_dir=final_out_dir, cog=cog, ovr=ovr, comp=comp)
    if temp_dir:
        shutil.rmtree(temp_dir, ignore_errors=True)
    from polsartools.sensors.alos_ceos import write_alos_ceos_meta
    write_alos_ceos_meta(in_dir, final_out_dir, azlks, rglks, swath=None, step='import_alos1_l11',
                         single_look=mat == single)


def _average(f12, f21, block=2000):
    a, b = gdal.Open(f12, gdal.GA_Update), gdal.Open(f21, gdal.GA_Update)
    b1, b2 = a.GetRasterBand(1), b.GetRasterBand(1)
    for y in range(0, a.RasterYSize, block):
        h = min(block, a.RasterYSize - y)
        m = 0.5 * (b1.ReadAsArray(0, y, a.RasterXSize, h) + b2.ReadAsArray(0, y, a.RasterXSize, h))
        b1.WriteArray(m, 0, y)
        b2.WriteArray(m, 0, y)
    a = b = None


def _multilook_power(f11, out, az, rg, driver=None, block=2000):
    """Single-pol C11 = block mean of |s11|^2 (az x rg), same block convention as convert_S."""
    src = gdal.Open(f11)
    W, H = src.RasterXSize // rg, src.RasterYSize // az
    dst = gdal.GetDriverByName('ENVI' if driver == 'ENVI' else 'GTiff').Create(out, W, H, 1, gdal.GDT_Float32)
    step = max(az, (block // az) * az)
    for y in range(0, H * az, step):
        h = min(step, H * az - y)
        a = src.GetRasterBand(1).ReadAsArray(0, y, W * rg, h)
        p = (np.abs(a) ** 2).reshape(h // az, az, W, rg).mean(axis=(1, 3))
        dst.GetRasterBand(1).WriteArray(p.astype(np.float32), 0, y // az)
    dst = src = None
