"""RISAT-1 / RISAT-1A compact-pol L1 SLC (NRSC CEOS): metadata, streaming import, geocoding."""
import os

import numpy as np
import pytest
from osgeo import gdal

from polsartools.tests.risat_synthetic import K_DB, POL_K, hill, make_risat_product, pattern, write_dem


def _read(p):
    ds = gdal.Open(p)
    a = ds.ReadAsArray()
    gt, wkt = ds.GetGeoTransform(), ds.GetProjection()
    ds = None
    return a, gt, wkt


@pytest.fixture(scope="module")
def prod(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("risat"))
    info = make_risat_product(d)
    return d, info


def test_meta_from_headers(prod):
    """Inertial orbit + GMHA -> Earth-fixed; zero-Doppler timing from NRSC's line coordinates; look side
    and time direction from the geometry, not from BAND_META (wrong on the real product too)."""
    from polsartools.sensors.risat_meta import leader_orbit, read_risat_leader, read_risat_meta
    d, info = prod
    g = info["geom"]
    o = leader_orbit(read_risat_leader(os.path.join(d, "scene_RH", "lea_01.001")))
    assert np.abs(o.pos - info["orbit_P"]).max() < 1e-3 and np.abs(o.vel - info["orbit_V"]).max() < 1e-6
    meta, aux = read_risat_meta(d)
    rg = meta["radar_grid"]
    assert meta["geometry_status"] == "full"
    assert abs(rg["first_line_time"] - g.first_line_time) * 3009.4375 < 0.05
    assert abs(rg["line_time_interval"] * 3009.4375 - 1) < 3e-5
    assert abs(rg["near_range"] - g.near_range) < 0.1 and abs(rg["range_pixel_spacing"] - g.range_pixel_spacing) < 1e-4
    assert rg["look_side"] == "right" and rg["doppler"] is None
    notes = " ".join(meta["source"]["notes"])
    assert "SensorOrientation=LEFT" in notes and "DECREASE ignored" in notes and "+0.882 s" in notes
    assert "CHECK" not in notes
    assert aux["tie_points"].shape[1] == 7 and meta["calibration"]["k_sigma0_db"]["RH"] == K_DB["RH"]


def test_inertial_orbit_without_gmha_is_refused(tmp_path):
    from polsartools.sensors.risat_meta import leader_orbit, read_risat_leader
    make_risat_product(str(tmp_path), nl=96, npx=64, height=0.0, with_gmha=False)
    with pytest.raises(ValueError, match="hour angle"):
        leader_orbit(read_risat_leader(str(tmp_path / "scene_RH" / "lea_01.001")))


def _reference(d, info, az, rg):
    """The previous reader's formula, whole arrays in memory (exact incidence positions)."""
    from polsartools.sensors.risat_meta import open_dat, read_dat_descriptor
    w = info["w"]
    s = []
    for pol in ("RH", "RV"):
        p = os.path.join(d, f"scene_{pol}", "dat_01.001")
        a = np.asarray(open_dat(p, read_dat_descriptor(p))["data"]).astype(np.float64)
        s.append((a[..., 0] + 1j * a[..., 1]) * np.sqrt(w / 10 ** (K_DB[pol] / 10)))
    nl, npx = s[0].shape
    r, c = nl // az, npx // rg

    def ml(x):
        return x[:r * az, :c * rg].reshape(r, az, c, rg).mean(axis=(1, 3))
    return s, {"C11": ml(abs(s[0]) ** 2), "C22": ml(abs(s[1]) ** 2), "C12_real": ml(s[0] * np.conj(s[1])).real,
               "C12_imag": ml(s[0] * np.conj(s[1])).imag}


def test_streaming_import_c2_and_sxy(prod, tmp_path):
    import polsartools as pst
    d, info = prod
    s, ref = _reference(d, info, 10, 7)
    out = pst.import_risat_l11(d, mat="C2", azlks=10, rglks=7, out_dir=str(tmp_path / "o"), block_lines=100,
                               max_workers=2, verbose=False)
    for k, v in ref.items():
        a = _read(os.path.join(out, k + ".tif"))[0]
        assert a.shape == v.shape
        assert np.max(np.abs(a - v)) <= 1e-5 * np.max(np.abs(v)), k
    # sigma0 level: C11 ~ pattern, C22 ~ |0.5|^2 pattern (DN rounding only)
    assert abs(np.mean(ref["C22"]) / np.mean(ref["C11"]) - abs(POL_K["RV"]) ** 2) < 0.01
    assert os.path.exists(os.path.join(out, "inc.tif")) and os.path.exists(str(tmp_path / "o" / "inc.tif"))
    meta = pst.read_meta(out)[0]
    assert meta["geometry_status"] == "full" and meta["calibration"]["applied"]
    assert meta["index_map"] is not None
    with open(os.path.join(out, "config.txt")) as f:
        assert "pp1" in f.read()
    sxy = pst.import_risat_l11(d, mat="Sxy", out_dir=str(tmp_path / "s"), block_lines=128, max_workers=1,
                               write_inc=False, verbose=False)
    for k, v in zip(("s11", "s21"), s):
        a = _read(os.path.join(sxy, k + ".tif"))[0]
        assert np.max(np.abs(a - v)) <= 1e-5 * np.max(np.abs(v))


def _vs_truth(path):
    from pyproj import Transformer
    a, gt, wkt = _read(path)
    H, W = a.shape
    C, R = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    lon, lat = Transformer.from_crs(wkt, "EPSG:4326", always_xy=True).transform(gt[0] + C * gt[1], gt[3] + R * gt[5])
    truth = pattern(np.asarray(lat), np.asarray(lon))
    m = np.isfinite(a) & (a > 0)
    return int(m.sum()), 10 * np.log10(a[m].mean() / truth[m].mean()), np.corrcoef(a[m], truth[m])[0, 1]


def test_geocode_over_terrain_matches_truth(prod, tmp_path):
    """Reader + hook -> pst.geocode over the hill DEM: right place and level; a flat DEM is clearly worse."""
    import polsartools as pst
    d, info = prod
    out = pst.import_risat_l11(d, mat="C2", azlks=2, rglks=2, out_dir=str(tmp_path / "o"), max_workers=1,
                               verbose=False)
    dem = write_dem(str(tmp_path / "dem.tif"), hill)
    g = pst.geocode(out, dem=dem, dem_vertical="ellipsoid", spacing=5, refine=False, verbose=False, max_workers=1)
    n, level, corr = _vs_truth(os.path.join(g["out_dir"], "C11.tif"))
    g0 = pst.geocode(out, dem=-30.0, dem_vertical="ellipsoid", spacing=5, refine=False, verbose=False,
                     max_workers=1, out_dir=str(tmp_path / "flat"))
    n0, level0, corr0 = _vs_truth(os.path.join(g0["out_dir"], "C11.tif"))
    print(f"RISAT geocode: hill DEM n {n} level {level:+.4f} dB corr {corr:.4f}; flat DEM corr {corr0:.4f}")
    assert n > 5000 and abs(level) < 0.1 and corr > 0.9
    assert corr0 < corr - 0.1


def test_geolocation_check(prod, tmp_path):
    from polsartools.sensors.risat_meta import check_risat_geolocation
    d, info = prod
    dem = write_dem(str(tmp_path / "dem.tif"), hill)
    r = check_risat_geolocation(d, dem=dem, geoid=0.0, step=1, out_json=str(tmp_path / "c.json"), verbose=False)
    assert abs(r["dem"]["pixel_residual"]["median"]) < 0.05 and abs(r["dem"]["line_residual"]["median"]) < 0.05
    assert abs(r["dem"]["implied_minus_dem_height_m"]["median"]) < 1.0
    assert all(v.startswith(("[OK]", "[note]")) for v in r["verdict"])
