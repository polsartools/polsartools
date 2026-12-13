"""Sentinel-1 GRD: ground-to-slant geometry, calibration, noise removal, looks, clip, orbit, geocoding."""
import os

import numpy as np
import pytest
from osgeo import gdal

from polsartools.tests.s1_grd_synthetic import (BORDER, CONV_LINES, DX, NL, NS, POL_P, grsr_coeffs,
                                                make_s1_grd_product, noise_true, sigma_A)
from polsartools.tests.s1_synthetic import hill, pattern, write_dem


def _read(p):
    ds = gdal.Open(p)
    a = ds.ReadAsArray()
    ds = None
    return a


@pytest.fixture(scope="module")
def prod(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("s1grd"))
    info = make_s1_grd_product(d)
    eof = os.path.join(d, "orbits", info["eof_name"])
    os.makedirs(os.path.dirname(eof))
    with open(eof, "wb") as f:
        f.write(info["eof_bytes"])
    info["eof"] = eof
    return info


def _imp(info, out, **kw):
    from polsartools.sensors.s1_grd import import_s1_grd
    kw.setdefault("orbit", info["eof"])
    kw.setdefault("max_workers", 1)
    kw.setdefault("verbose", False)
    return import_s1_grd(info["safe"], out_dir=str(out), **kw)


def test_ground_to_slant_interpolated_in_time(prod):
    """The reader's geometry gives the slant range of the coordinateConversion polynomial at its own
    time, and the linear-in-time blend in between; one polynomial for the scene would be tens of m off."""
    from polsartools.sensors.s1_grd import find_s1_grd_files, grd_geometry, read_grd_annotation
    files = find_s1_grd_files(prod["safe"])
    assert files["pols"] == ["VV", "VH"] and files["mode"] == "IW"
    ann = read_grd_annotation(files["files"]["VV"]["ann"])
    assert ann["n_lines"] == NL and ann["n_samples"] == NS and len(ann["srgr"]["times"]) == len(CONV_LINES)
    g = grd_geometry(ann, prod["orbit"])
    P = np.array([0.0, 100.0, NS - 1.0])
    for k, lc in enumerate(CONV_LINES[1:4], start=1):
        R = g.pixel_to_range(P, np.full(3, float(lc)))
        ref = np.polynomial.polynomial.polyval(P * DX, grsr_coeffs(prod["conv_G0"][k]))
        assert np.max(np.abs(R - ref)) < 1e-3
    lm = 0.5 * (CONV_LINES[1] + CONV_LINES[2])
    R = g.pixel_to_range(P, np.full(3, lm))
    ref = 0.5 * sum(np.polynomial.polynomial.polyval(P * DX, grsr_coeffs(prod["conv_G0"][k])) for k in (1, 2))
    assert np.max(np.abs(R - ref)) < 1e-3
    # inverse
    Lr = np.array([5.0, 77.0, 190.0])
    Pr = np.array([3.0, 111.0, 215.0])
    assert np.max(np.abs(g.range_to_pixel(g.pixel_to_range(Pr, Lr), Lr) - Pr)) < 1e-6
    # window: same slant range at the same full-grid pixel
    gw = grd_geometry(ann, prod["orbit"], r0=30, c0=40, n_lines=100, n_cols=100)
    assert abs(gw.pixel_to_range(np.array([10.0]), np.array([20.0]))[0]
               - g.pixel_to_range(np.array([50.0]), np.array([50.0]))[0]) < 1e-6
    # sidecar round trip, and a slant-range offset on near_range moves ground-range geometry too
    from polsartools.geocoding.geometry import SARGeometry
    m = g.to_meta()
    g2 = SARGeometry.from_meta(m)
    assert np.allclose(g2.pixel_to_range(Pr, Lr), g.pixel_to_range(Pr, Lr), atol=1e-6)
    m["radar_grid"]["near_range"] += 7.5
    g3 = SARGeometry.from_meta(m)
    assert np.allclose(g3.pixel_to_range(Pr, Lr) - g.pixel_to_range(Pr, Lr), 7.5, atol=1e-6)


def test_c2_sigma0_with_noise_removal_matches_truth(prod, tmp_path):
    f = _imp(prod, tmp_path)
    c11, c22 = _read(os.path.join(f, "C11.tif")), _read(os.path.join(f, "C22.tif"))
    assert c11.shape == (NL, NS) and not os.path.exists(os.path.join(f, "C12_real.tif"))
    m = np.isfinite(c11)
    assert np.array_equal(m, prod["valid"])                       # DN = 0 border -> no data
    t = prod["sigma0"]
    r11 = c11[m] / t[m]
    r22 = c22[m] / (POL_P["VH"] * t[m])
    assert np.median(np.abs(r11 - 1)) < 0.01 and abs(np.mean(r11) - 1) < 0.01
    assert np.median(np.abs(r22 - 1)) < 0.03 and abs(np.mean(r22) - 1) < 0.02
    # the noise LUT step at the sub-swath boundary and the azimuth blocks are handled: no seam
    for col in (118, 119, 120, 121):
        assert abs(np.nanmean(c22[50:150, col] / (POL_P["VH"] * t[50:150, col])) - 1) < 0.03
    from polsartools.meta.sidecar import read_meta
    meta, aux = read_meta(f)
    assert meta["calibration"]["thermal_noise_removed"] and meta["source"]["orbit"]["kind"] == "POEORB"
    assert meta["radar_grid"]["is_slant_range"] is False and len(meta["radar_grid"]["srgr_times"]) == len(CONV_LINES)
    inc = _read(os.path.join(f, "inc.tif"))
    assert 20 < np.nanmin(inc) < np.nanmax(inc) < 60 and np.all(np.diff(inc[100]) > 0)


def test_noise_off_beta0_gamma0_single_pol(prod, tmp_path):
    fs = _imp(prod, tmp_path / "s")
    fn = _imp(prod, tmp_path / "n", noise_removal=False)
    fb = _imp(prod, tmp_path / "b", bsc="beta0")
    fg = _imp(prod, tmp_path / "g", bsc="gamma0")
    s, n = _read(os.path.join(fs, "C11.tif")), _read(os.path.join(fn, "C11.tif"))
    b, g = _read(os.path.join(fb, "C11.tif")), _read(os.path.join(fg, "C11.tif"))
    m = np.isfinite(s)
    L, P = np.meshgrid(np.arange(NL), np.arange(NS), indexing="ij")
    extra = (noise_true(L, P) / sigma_A(L, P) ** 2)[m]
    assert np.median(np.abs((n[m] - s[m]) / extra - 1)) < 0.05
    assert abs(np.median(b[m] / s[m]) - np.median((sigma_A(L, P)[m] / 700.0) ** 2)) < 0.02
    assert abs(np.median(g[m] / s[m]) - 1 / 0.81) < 0.01
    f1 = _imp(prod, tmp_path / "vv", pols=["VV"], inc=False)
    assert os.path.isfile(os.path.join(f1, "C11.tif")) and not os.path.exists(os.path.join(f1, "C22.tif"))


def test_multilook_parallel_and_clip(prod, tmp_path):
    f1 = _imp(prod, tmp_path / "a", azlks=2, rglks=3, block_lines=16)
    f2 = _imp(prod, tmp_path / "b", azlks=2, rglks=3, max_workers=2, block_lines=30)
    a, b = _read(os.path.join(f1, "C11.tif")), _read(os.path.join(f2, "C11.tif"))
    assert a.shape == (NL // 2, NS // 3) and np.allclose(a, b, equal_nan=True)
    full = _read(os.path.join(_imp(prod, tmp_path / "f"), "C11.tif"))
    ref = np.nanmean(full[:NL // 2 * 2, :NS // 3 * 3].reshape(NL // 2, 2, NS // 3, 3), axis=(1, 3))
    m = np.isfinite(a)
    assert np.allclose(a[m], ref[m], rtol=1e-5)
    # clip: lon/lat box around the scene centre
    from polsartools.geocoding.rangedoppler import rdr2geo
    la, lo, _ = rdr2geo(prod["geom"], np.array([100.0]), np.array([110.0]), np.array([60.0]))
    box = (lo[0] - 0.004, la[0] - 0.003, lo[0] + 0.004, la[0] + 0.003)
    fc = _imp(prod, tmp_path / "c", clip=box)
    c = _read(os.path.join(fc, "C11.tif"))
    from polsartools.meta.sidecar import read_meta
    meta, _ = read_meta(fc)
    w = meta["radar_grid"]["grd_window"]
    assert c.shape == (w["rows"], w["cols"]) and c.shape[0] < NL and c.shape[1] < NS
    assert np.allclose(c, full[w["row0"]:w["row0"] + w["rows"], w["col0"]:w["col0"] + w["cols"]], equal_nan=True)
    fm = _imp(prod, tmp_path / "m", clip=box, clip_mode="mask")
    cm = _read(os.path.join(fm, "C11.tif"))
    assert cm.shape == c.shape and 0.2 < np.isfinite(cm).mean() < np.isfinite(c).mean()


def test_geolocation_check(prod, tmp_path):
    from polsartools.sensors.s1_grd import check_s1_grd_geolocation
    r = check_s1_grd_geolocation(prod["safe"], orbit=prod["eof"], out_json=str(tmp_path / "c.json"), verbose=False)
    assert r["orbit_grid_residual"]["azimuth_m"]["rms"] < 0.05
    assert r["orbit_grid_residual"]["ground_range_m"]["rms"] < 0.05
    assert r["grsr_vs_grid_slant_range_m"]["rms"] < 0.01
    assert r["single_polynomial_slant_range_error_m"]["rms"] > 5.0
    assert r["annotation_grid_residual"]["azimuth_m"]["rms"] > 1.0          # 5.4 m annotation orbit error
    assert os.path.isfile(str(tmp_path / "c.json"))


def test_geocode_over_terrain_matches_truth(prod, tmp_path):
    import polsartools as pst
    from pyproj import Transformer
    f = _imp(prod, tmp_path / "o")
    dem = write_dem(str(tmp_path / "dem.tif"), hill)

    def vs_truth(path):
        ds = gdal.Open(path)
        a, gt, wkt = ds.ReadAsArray(), ds.GetGeoTransform(), ds.GetProjection()
        ds = None
        H, W = a.shape
        Cc, R = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        lon, lat = Transformer.from_crs(wkt, "EPSG:4326", always_xy=True).transform(gt[0] + Cc * gt[1],
                                                                                  gt[3] + R * gt[5])
        t = pattern(np.asarray(lat), np.asarray(lon))
        m = np.isfinite(a) & (a > 0)
        return int(m.sum()), 10 * np.log10(a[m].mean() / t[m].mean()), np.corrcoef(a[m], t[m])[0, 1]

    g = pst.geocode(f, dem=dem, dem_vertical="ellipsoid", spacing=10, refine=False, verbose=False, max_workers=1)
    n, level, corr = vs_truth(os.path.join(g["out_dir"], "C11.tif"))
    g0 = pst.geocode(f, dem=0.0, dem_vertical="ellipsoid", spacing=10, refine=False, verbose=False,
                     max_workers=1, out_dir=str(tmp_path / "flat"))
    n0, level0, corr0 = vs_truth(os.path.join(g0["out_dir"], "C11.tif"))
    print(f"S1 GRD geocode: hill DEM n {n} level {level:+.4f} dB corr {corr:.4f}; flat DEM corr {corr0:.4f}")
    assert n > 20000 and abs(level) < 0.1 and corr > 0.95
    assert corr0 < corr - 0.05
