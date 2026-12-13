"""ALOS CEOS L1.1 (ScanSAR) reader, streaming import and sub-swath mosaic geocoding."""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest
from osgeo import gdal

from polsartools.tests.alos_ceos_synthetic import (CF_DB, SCENE, hill, make_alos2_scansar, pattern,
                                                   write_dem)


def _read(p):
    ds = gdal.Open(p)
    a = ds.ReadAsArray()
    gt = ds.GetGeoTransform()
    wkt = ds.GetProjection()
    ds = None
    return a, gt, wkt


def _truth_on(path, fn=pattern):
    from pyproj import Transformer
    a, gt, wkt = _read(path)
    H, W = a.shape
    C, R = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    lon, lat = Transformer.from_crs(wkt, "EPSG:4326", always_xy=True).transform(gt[0] + C * gt[1], gt[3] + R * gt[5])
    return a, fn(np.asarray(lat), np.asarray(lon))


@pytest.fixture(scope="module")
def flat(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("alos_flat"))
    make_alos2_scansar(d, gains_db={2: 1.0}, zero_lines={2: range(300, 312)})
    return d


@pytest.fixture(scope="module")
def flat_c2(flat):
    from polsartools.sensors.alos_ceos import import_alos_scansar_l11
    return import_alos_scansar_l11(flat, mat="C2", azlks=4, rglks=2, max_workers=2, verbose=False)


def test_check_and_meta(flat):
    from polsartools.sensors.alos_ceos import check_alos_ceos, read_alos_ceos_meta
    rep = check_alos_ceos(flat, verbose=False)
    assert [v["ok"] for v in rep["verdicts"][:3]] == [True, True, True]
    assert [round(o["pixels"]) for o in rep["overlaps_m"]] == [31, 31]
    for s in rep["swaths"]:
        assert abs(s["dt_vs_prf_ppm"]) < 4e6 * s["timing"]["corners_rms_line"] / s["n_lines"]   # short file
        assert abs(s["corner_check"]["line_median"]) < 0.02 and abs(s["corner_check"]["pixel_median"]) < 0.02
        assert s["look_side"] == "right"
        assert abs(s["calibration"]["HV"]["sigma0_mean_db_offset0"] - s["calibration"]["HH"]["sigma0_mean_db_offset0"]
                   + 10.46) < 0.1                                        # HV = 0.3 x HH amplitude
    meta, aux = read_alos_ceos_meta(flat, swath=3)
    rg = meta["radar_grid"]
    assert rg["n_lines"] == 440 and rg["n_pixels"] == 300 and abs(rg["prf"] - 2406.568) < 1e-3
    assert meta["calibration"]["cf_db"] == CF_DB and meta["calibration"]["offset_db"] == 0.0
    assert aux["tie_points"].shape[1] == 5


def test_streaming_import_matches_reference(flat, flat_c2):
    from polsartools.sensors.alos_ceos import open_img, read_img_descriptor
    from polsartools.utils.utils import mlook_arr
    d = flat_c2["swath_dirs"][1]           # F2, with 12 zero lines at the start
    assert os.path.basename(d) == "C2_F2"
    p = {pol: os.path.join(flat, f"IMG-{pol}-{SCENE}-F2") for pol in ("HH", "HV")}
    s = {k: np.asarray(open_img(v)["data"]).astype(np.complex64) * np.float32(np.sqrt(10 ** (CF_DB / 10)))
         for k, v in p.items()}
    ref11 = mlook_arr(np.abs(s["HH"]) ** 2, 4, 2)
    ref12 = mlook_arr(s["HH"] * np.conj(s["HV"]), 4, 2)
    c11, _, _ = _read(os.path.join(d, "C11.tif"))
    c12r, _, _ = _read(os.path.join(d, "C12_real.tif"))
    assert c11.shape == (150, 150)
    assert np.isnan(c11[75:78]).all()                                # 12 zero lines -> 3 rows no data
    ok = np.ones(150, bool)
    ok[75:78] = False
    np.testing.assert_allclose(c11[ok], ref11[ok], rtol=2e-5)
    np.testing.assert_allclose(c12r[ok], ref12.real[ok], rtol=2e-4, atol=1e-9)
    assert os.path.isfile(os.path.join(d, "polsartools.json")) and os.path.isfile(os.path.join(d, "config.txt"))
    assert read_img_descriptor(p["HH"])["prefix"] == 544


def test_mosaic_cut_matches_truth_and_reports_seams(flat, flat_c2, tmp_path):
    from polsartools.geocoding.mosaic import geocode_mosaic
    r = geocode_mosaic(flat, dem=0.0, spacing=10, out_dir=str(tmp_path / "geo"), max_workers=2,
                       tile_size=128, verbose=False, extras=("lia", "inc", "mask"))
    a, truth = _truth_on(r["files"][0])
    ds = gdal.Open(os.path.join(r["lut_dir"], "mosaic_lut.tif"))
    sw = ds.GetRasterBand(1).ReadAsArray()
    ds = None
    for k, g in ((0, 0.0), (1, 1.0), (2, 0.0)):
        m = np.isfinite(a) & (sw == k)
        assert m.sum() > 20000
        assert abs(10 * np.log10(a[m].sum() / truth[m].sum()) - g) < 0.02     # multilook keeps the mean
    seams = r["report"]["seams"]
    assert abs(seams[0]["mean_db_difference"] + 1.0) < 0.05 and abs(seams[1]["mean_db_difference"] - 1.0) < 0.05
    # 12 zero lines in the middle of F2: holes only where no other sub-swath sees the ground
    ds = gdal.Open(os.path.join(r["lut_dir"], "mosaic_lut.tif"))
    rng = ds.GetRasterBand(4).ReadAsArray()
    ds = None
    hole = (sw == 1) & ~np.isfinite(a)
    assert hole.sum() > 100
    sws = r["report"]["swaths"]
    assert rng[hole].min() > sws[0]["far_range_m"] and rng[hole].max() < sws[2]["near_range_m"]
    seam_side = (sw == 1) & ((rng < sws[0]["far_range_m"]) | (rng > sws[2]["near_range_m"]))
    assert np.isfinite(a[seam_side]).all()
    names = sorted(os.path.basename(f) for f in r["files"])
    assert "layover_shadow_mask.tif" in names and "C12_imag.tif" in names


def test_mosaic_equals_single_swath_geocode(flat, flat_c2, tmp_path):
    """One geo2rdr for all sub-swaths gives exactly what pst.geocode gives for one sub-swath."""
    import polsartools as pst
    from polsartools.geocoding.mosaic import geocode_mosaic
    r = geocode_mosaic(flat, dem=0.0, spacing=10, out_dir=str(tmp_path / "m"), max_workers=1, verbose=False,
                       extras=())
    b = r["grid"].bounds()
    g = pst.geocode(flat_c2["swath_dirs"][2], dem=0.0, spacing=10, crs=r["grid"].wkt, bounds=b,
                    out_dir=str(tmp_path / "f3"), extras=(), refine=False, verbose=False, max_workers=1)
    a, _, _ = _read(os.path.join(r["out_dir"], "C11.tif"))
    c, _, _ = _read(os.path.join(g["out_dir"], "C11.tif"))
    ds = gdal.Open(os.path.join(r["lut_dir"], "mosaic_lut.tif"))
    sw = ds.GetRasterBand(1).ReadAsArray()
    ds = None
    m = (sw == 2) & np.isfinite(a) & np.isfinite(c)
    assert m.sum() > 20000
    np.testing.assert_allclose(a[m], c[m], rtol=1e-4)


def test_feather_and_external_executor(flat, flat_c2, tmp_path):
    from polsartools.geocoding.mosaic import geocode_mosaic
    with ProcessPoolExecutor(2) as ex:
        r1 = geocode_mosaic(flat, dem=0.0, spacing=20, blend="feather", out_dir=str(tmp_path / "f"), executor=ex,
                            verbose=False, extras=(), reuse_lut=False)
    r2 = geocode_mosaic(flat, dem=0.0, spacing=20, blend="feather", out_dir=str(tmp_path / "g"), max_workers=1,
                        verbose=False, extras=(), reuse_lut=False)
    a, _, _ = _read(r1["files"][0])
    b, _, _ = _read(r2["files"][0])
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    np.testing.assert_allclose(a[np.isfinite(a)], b[np.isfinite(b)], rtol=1e-6)


def test_terrain_dem_and_wbd_hook(tmp_path):
    """Hill DEM (ellipsoidal heights): the mosaic still matches the ground truth; harsha's
    single-swath reader gets geometry through the hook and geocodes with pst.geocode."""
    import polsartools as pst
    from polsartools.geocoding.mosaic import geocode_mosaic
    from polsartools.sensors.alos_ceos import import_alos_scansar_l11
    d = str(tmp_path / "hill")
    make_alos2_scansar(d, height=hill)
    dem = write_dem(str(tmp_path / "dem.tif"), hill)
    res = import_alos_scansar_l11(d, mat="T2", azlks=4, rglks=2, max_workers=2, verbose=False)
    r = geocode_mosaic(res["swath_dirs"], dem=dem, dem_vertical="ellipsoid", spacing=10, refine=False,
                       out_dir=str(tmp_path / "geo"), verbose=False, extras=("lia", "mask"))
    a, truth = _truth_on(os.path.join(r["out_dir"], "T11.tif"))
    # T11 = |HH+HV|^2 = |1 + 0.3 e^{0.7i}|^2 sigma
    k = abs(1 + 0.3 * np.exp(0.7j)) ** 2
    m = np.isfinite(a) & (truth > 0.03)
    assert abs(10 * np.log10(a[m].sum() / (k * truth[m].sum()))) < 0.03
    lia, _, _ = _read(os.path.join(r["out_dir"], "local_incidence_angle.tif"))
    assert np.nanmax(lia) - np.nanmin(lia) > 5            # the hill shows up
    # flat DEM on hilly data must be clearly worse (sanity of the test itself)
    r0 = geocode_mosaic(res["swath_dirs"], dem=40.0, spacing=10, refine=False, out_dir=str(tmp_path / "flat"),
                        verbose=False, extras=(), bounds=r["grid"].bounds())
    a0, _ = _truth_on(os.path.join(r0["out_dir"], "T11.tif"))
    _, hgt = _truth_on(os.path.join(r["out_dir"], "T11.tif"), hill)
    mh = m & (hgt > 150) & np.isfinite(a0)
    assert mh.sum() > 2000
    e_hill = np.median(np.abs(10 * np.log10(a[mh] / (k * truth[mh]))))
    e_flat = np.median(np.abs(10 * np.log10(a0[mh] / (k * truth[mh]))))
    assert e_flat > 3 * e_hill

    pst.import_alos2_wbd_l11(d, mat="C2", azlks=4, rglks=2, swath=2)
    meta = pst.read_meta(os.path.join(d, "C2"))[0]
    assert meta["geometry_status"] == "full" and meta["radar_grid"]["swath"] == 2
    g = pst.geocode(os.path.join(d, "C2"), dem=dem, dem_vertical="ellipsoid", spacing=10, refine=False,
                    extras=(), verbose=False, max_workers=1)
    c11, truth2 = _truth_on(os.path.join(g["out_dir"], "C11.tif"))
    m2 = np.isfinite(c11)
    assert abs(10 * np.log10(c11[m2].sum() / truth2[m2].sum())) < 0.03
    assert np.corrcoef(c11[m2], truth2[m2])[0, 1] > 0.9


def test_sxy_complex_mosaic(flat, tmp_path):
    from polsartools.geocoding.mosaic import geocode_mosaic
    from polsartools.sensors.alos_ceos import import_alos_scansar_l11
    res = import_alos_scansar_l11(flat, mat="Sxy", swaths=[1, 2], out_dir=str(tmp_path), max_workers=1,
                                  verbose=False)
    r = geocode_mosaic(res["swath_dirs"], dem=0.0, spacing=10, blend="feather", out_dir=str(tmp_path / "geo"),
                       verbose=False, extras=(), max_workers=1)
    ds = gdal.Open(r["files"][0])
    assert gdal.GetDataTypeName(ds.GetRasterBand(1).DataType) == "CFloat32"   # complex: cut, never blended
    ds = None


def test_line_timing_from_corners_not_record_tags(tmp_path):
    """Real WBD: record time tags run at the radar PRI (+54 ppm on F3 vs 1/PRF) while JAXA's corner
    coordinates (and the image) follow 1/PRF. The reader must take the corner timing."""
    from polsartools.sensors.alos_ceos import check_alos_ceos, read_alos_ceos_meta
    d = str(tmp_path / "ppm")
    make_alos2_scansar(d, tag_ppm={1: 2.7, 2: -25.0, 3: 54.2})
    rep = check_alos_ceos(d, verbose=False)
    assert all(v["ok"] for v in rep["verdicts"][:3])
    for s, ppm in zip(rep["swaths"], (2.7, -25.0, 54.2)):
        assert abs(s["timing"]["records_vs_prf_ppm"] - ppm) < 3
        assert abs(s["timing"]["corners_vs_prf_ppm"]) < 4e6 * s["timing"]["corners_rms_line"] / s["n_lines"]
        assert abs(s["corner_check"]["line_median"]) < 0.02
    m_rec, _ = read_alos_ceos_meta(d, swath=3, timing="records")
    m_auto, _ = read_alos_ceos_meta(d, swath=3)
    assert "corner" in m_auto["radar_grid"]["timing_source"]
    assert m_rec["source"]["corner_check"]["line_maxabs"] > 0.015      # 54 ppm x 440 lines


def test_dem_registration_bounded_memory(tmp_path):
    """Large grids are matched block-averaged and then in full-resolution windows (no 2H x 2W FFT);
    the result must equal the direct full-grid estimate."""
    from scipy.ndimage import fourier_shift, gaussian_filter
    from polsartools.geocoding.qa import check_dem_registration
    rng = np.random.default_rng(3)
    H, W, px = 1400, 1800, 25.0
    dem = gaussian_filter(rng.standard_normal((H, W)), 6) * 4000.0
    gy, gx = np.gradient(dem, px)
    lia = np.degrees(np.arccos(np.clip((np.cos(np.radians(35)) - gx * np.sin(np.radians(35)))
                                       / np.sqrt(1 + gx * gx + gy * gy), -1, 1)))
    sim = 10 * np.log10(np.clip(np.cos(np.radians(lia)), 0.02, None))
    sdx, sdy = 3.4, -2.2
    img_db = np.fft.ifft2(fourier_shift(np.fft.fft2(sim), (sdy, sdx))).real + rng.normal(0, 0.5, (H, W))
    for name, a in (("C11", 10 ** (img_db / 10)), ("local_incidence_angle", lia)):
        ds = gdal.GetDriverByName("GTiff").Create(str(tmp_path / f"{name}.tif"), W, H, 1, gdal.GDT_Float32)
        ds.SetGeoTransform((500000.0, px, 0, 2600000.0, 0, -px))
        ds.GetRasterBand(1).SetNoDataValue(float("nan"))
        ds.GetRasterBand(1).WriteArray(a.astype(np.float32))
        ds = None
    full = check_dem_registration(str(tmp_path), image="C11.tif", verbose=False, max_pixels=10 ** 8)
    tiled = check_dem_registration(str(tmp_path), image="C11.tif", verbose=False, max_pixels=200_000,
                                   window=256, n_windows=6)
    assert "windows" in tiled["method"] and full["method"] == "full grid"
    for rep in (full, tiled):
        assert abs(rep["dx_m"] - sdx * px) < 0.15 * px and abs(rep["dy_m"] + sdy * px) < 0.15 * px


@pytest.mark.parametrize("mode", ["FBD", "HBQ"])
def test_stripmap_fbd_hbq_import_and_geocode(tmp_path, mode):
    """ALOS-2 stripmap L1.1 (FBD dual-pol, HBQ quad-pol) through harsha's readers: default calibration
    offset -32 dB, geometry from the hook, pst.geocode over a hill DEM matches the truth."""
    import polsartools as pst
    from polsartools.sensors.alos_ceos import check_alos_ceos, find_alos_ceos_files
    d = str(tmp_path / mode)
    scene = f"ALOS2999999999-250327-{mode}R1.1__A"
    pols = ("HH", "HV") if mode == "FBD" else ("HH", "HV", "VH", "VV")
    make_alos2_scansar(d, swaths=[(0, 732300.0, 320, 2134.770, 0.0, 520)], height=hill, scene=scene,
                       pols=pols, stripmap=True, cal_offset_db=-32.0)
    f = find_alos_ceos_files(d)
    assert not f["scansar"] and list(f["img"]) == [0] and sorted(f["img"][0]) == sorted(pols)
    rep = check_alos_ceos(d, verbose=False)
    assert all(v["ok"] for v in rep["verdicts"][:3]) and rep["calibration_offset_db_default"] == -32.0
    dem = write_dem(str(tmp_path / "dem.tif"), hill)
    if mode == "FBD":
        pst.import_alos2_fbd_l11(d, mat="C2", azlks=4, rglks=2)
        out, band, k = os.path.join(d, "C2"), "C11.tif", 1.0
    else:
        pst.import_alos2_hbq_l11(d, mat="T3", azlks=4, rglks=2)
        out, band, k = os.path.join(d, "T3"), "T11.tif", abs(1 + 0.8 * np.exp(0.2j)) ** 2 / 2
    meta = pst.read_meta(out)[0]
    assert meta["geometry_status"] == "full" and meta["calibration"]["offset_db"] == -32.0
    g = pst.geocode(out, dem=dem, dem_vertical="ellipsoid", spacing=10, refine=False, extras=("lia",),
                    verbose=False, max_workers=1)
    a, truth = _truth_on(os.path.join(g["out_dir"], band))
    m = np.isfinite(a) & (truth > 0.03)
    assert m.sum() > 2000
    assert abs(10 * np.log10(a[m].sum() / (k * truth[m].sum()))) < 0.05      # -32 dB offset is right
    assert np.corrcoef(a[m], k * truth[m])[0, 1] > 0.9                       # and the terrain geometry


@pytest.mark.parametrize("mode", ["UWD", "HBQ"])
def test_alos4_uwd_hbq_import_and_geocode(tmp_path, mode):
    """ALOS-4 PALSAR-3 L1.1: 800-byte prefix, slant range to first sample in cm. harsha's readers
    (streamed, phase kept, CF - 32) + hook -> pst.geocode over a hill DEM matches the truth."""
    import polsartools as pst
    from polsartools.sensors.alos_ceos import read_alos_ceos_meta
    d = str(tmp_path / mode)
    scene = f"ALOS49999999920250307{'UWD-RD0109' if mode == 'UWD' else 'HBQPRD0606'}-1.1__-"
    pols = ("HH", "HV") if mode == "UWD" else ("HH", "HV", "VH", "VV")
    make_alos2_scansar(d, swaths=[(0, 732300.0, 320, 2578.535, 0.0, 520)], height=hill, scene=scene,
                       pols=pols, stripmap=True, cal_offset_db=-32.0, alos4=True)
    meta, _ = read_alos_ceos_meta(d)
    assert abs(meta["radar_grid"]["near_range"] - 732300.0) < 0.1 and not meta["source"]["notes"]
    dem = write_dem(str(tmp_path / "dem.tif"), hill)
    if mode == "UWD":
        pst.import_alos4_uwd_l11(d, mat="C2", azlks=4, rglks=2)
        out = os.path.join(d, "C2")
        bands = {"C11.tif": 1.0, "C22.tif": 0.09}
    else:
        pst.import_alos4_hbq_l11(d, mat="T3", azlks=4, rglks=2)
        out = os.path.join(d, "T3")
        bands = {"T11.tif": abs(1 + 0.8 * np.exp(0.2j)) ** 2 / 2, "T22.tif": abs(1 - 0.8 * np.exp(0.2j)) ** 2 / 2}
    meta = pst.read_meta(out)[0]
    assert meta["geometry_status"] == "full" and meta["calibration"]["offset_db"] == -32.0
    g = pst.geocode(out, dem=dem, dem_vertical="ellipsoid", spacing=10, refine=False, extras=(),
                    verbose=False, max_workers=1)
    for band, k in bands.items():     # C22 / T22 also test that the phase is kept (T22 = |HH - VV|^2 / 2)
        a, truth = _truth_on(os.path.join(g["out_dir"], band))
        m = np.isfinite(a) & (truth > 0.03)
        assert m.sum() > 2000
        assert abs(10 * np.log10(a[m].sum() / (k * truth[m].sum()))) < 0.05, band
        assert np.corrcoef(a[m], k * truth[m])[0, 1] > 0.9, band


@pytest.mark.parametrize("mode", ["PLR", "FBD"])
def test_alos1_doppler_centroid_import_and_geocode(tmp_path, mode):
    """ALOS-1 PALSAR L1.1: Doppler-centroid focused (leader Doppler, linear term per km of 2R),
    412-byte prefix with ms times and no corner coordinates (leader geolocation polynomial).
    The new streaming reader + pst.geocode over a hill DEM must match the truth; zero-Doppler would
    put the image ~1 km off along track."""
    import polsartools as pst
    from polsartools.sensors.alos_ceos import check_alos_ceos, read_alos_ceos_meta
    d = str(tmp_path / mode)
    scene = f"ALPSRP999999999-{'P' if mode == 'PLR' else 'H'}1.1__A"
    pols = ("HH", "HV", "VH", "VV") if mode == "PLR" else ("HH", "HV")
    make_alos2_scansar(d, swaths=[(0, 732300.0, 320, 1930.502, 0.0, 600)], height=hill, scene=scene, pols=pols,
                       stripmap=True, cal_offset_db=-32.0, alos1=True, doppler=(95.0, 0.012))
    meta, aux = read_alos_ceos_meta(d)
    rg = meta["radar_grid"]
    assert rg["doppler"] is not None and abs(rg["doppler"]["coeffs"][0] - 95.0) < 1e-6
    assert "polynomial" in meta["geolocation"]["tie_point_note"]
    assert rg["timing"]["corners_rms_line"] < 0.05 and rg["timing"]["doppler"]["zero_doppler_rms_line"] > 0.05
    rep = check_alos_ceos(d, verbose=False)
    assert all(v["ok"] for v in rep["verdicts"][:3])
    dem = write_dem(str(tmp_path / "dem.tif"), hill)
    pst.import_alos1_l11(d, azlks=4, rglks=2)
    out = os.path.join(d, "T3" if mode == "PLR" else "C2")
    meta = pst.read_meta(out)[0]
    assert meta["geometry_status"] == "full" and meta["radar_grid"]["doppler"] is not None
    g = pst.geocode(out, dem=dem, dem_vertical="ellipsoid", spacing=10, refine=False, extras=(),
                    verbose=False, max_workers=1)
    if mode == "PLR":
        bands = {"T11.tif": abs(1 + 0.8 * np.exp(0.2j)) ** 2 / 2, "T22.tif": abs(1 - 0.8 * np.exp(0.2j)) ** 2 / 2}
    else:
        bands = {"C11.tif": 1.0, "C22.tif": 0.09}
    for band, k in bands.items():
        a, truth = _truth_on(os.path.join(g["out_dir"], band))
        m = np.isfinite(a) & (truth > 0.03)
        assert m.sum() > 2000, band
        assert abs(10 * np.log10(a[m].sum() / (k * truth[m].sum()))) < 0.05, band
        assert np.corrcoef(a[m], k * truth[m])[0, 1] > 0.9, band
