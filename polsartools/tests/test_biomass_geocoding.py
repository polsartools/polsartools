"""BIOMASS L1a SCS: metadata, product-grid checks, LUT placement, reader hook and geocoding,
on a synthetic product with the real file layout and tag names."""
import os

import numpy as np
import pytest
from osgeo import gdal, osr

from polsartools.geocoding import SARGeometry
from polsartools.geocoding.rangedoppler import geo2rdr, rdr2geo
from polsartools.meta.sidecar import read_meta
from polsartools.sensors.biomass_meta import (biomass_lut_on_image, check_biomass_geolocation,
                                              find_biomass_files, read_biomass_meta)
from polsartools.tests.biomass_synthetic import POINT, _height, make_biomass_product


@pytest.fixture(scope="module")
def prod(tmp_path_factory):
    return make_biomass_product(str(tmp_path_factory.mktemp("bio")))


@pytest.fixture(scope="module")
def dem(prod, tmp_path_factory):
    """Ellipsoidal-height DEM GeoTIFF of the synthetic terrain."""
    _, aux = read_biomass_meta(prod["dir"])
    tp = aux["tie_points"]
    w, e, s, n = tp[:, 3].min() - 0.05, tp[:, 3].max() + 0.05, tp[:, 2].min() - 0.05, tp[:, 2].max() + 0.05
    d = 0.0005
    lon = np.arange(w, e, d) + d / 2
    lat = np.arange(n, s, -d) - d / 2
    LO, LA = np.meshgrid(lon, lat)
    path = os.path.join(str(tmp_path_factory.mktemp("dem")), "dem.tif")
    ds = gdal.GetDriverByName("GTiff").Create(path, len(lon), len(lat), 1, gdal.GDT_Float32)
    ds.SetGeoTransform((w, d, 0, n, 0, -d))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    ds.SetProjection(srs.ExportToWkt())
    ds.GetRasterBand(1).WriteArray(_height(LA, LO).astype(np.float32))
    ds = None
    return path


def test_files_and_meta(prod):
    f = find_biomass_files(prod["dir"])
    assert f["orbit"].endswith("_orb.xml") and f["abs"].endswith("_i_abs.tiff")
    meta, aux = read_biomass_meta(prod["dir"])
    g, t = SARGeometry.from_meta(meta), prod["geom"]
    rg = meta["radar_grid"]
    assert rg["look_side"] == "left" and rg["is_slant_range"] and rg["doppler"] is None
    assert abs(g.near_range - t.near_range) < 1e-6 and abs(g.range_pixel_spacing - t.range_pixel_spacing) < 1e-9
    assert abs(g.line_time_interval - t.line_time_interval) < 1e-12 and g.first_line_time == 0.0
    assert abs(g.wavelength - 0.6891776) < 1e-6
    assert meta["source"]["orbit_info"]["ref_frame"] == "EARTH_FIXED"
    assert meta["source"]["processing_flags"]["groupDelayCorrectionFlag"] is True
    tp = aux["tie_points"]
    assert tp.shape[1] == 5 and len(tp) > 100
    assert tp[:, 0].min() >= 0 and tp[:, 0].max() <= t.n_lines - 1


def test_lut_grid_reproduced_by_geometry(prod):
    """Tie points (= LUT geometry grid) -> geo2rdr must land on their own line/pixel."""
    meta, aux = read_biomass_meta(prod["dir"])
    tp = aux["tie_points"]
    o = geo2rdr(SARGeometry.from_meta(meta), tp[:, 2], tp[:, 3], tp[:, 4])
    assert np.abs(o["line"].ravel() - tp[:, 0]).max() < 0.01
    assert np.abs(o["pixel"].ravel() - tp[:, 1]).max() < 0.01


def test_check_report(prod, tmp_path):
    rep = check_biomass_geolocation(prod["dir"], out_json=str(tmp_path / "rep.json"), verbose=False)
    assert rep["n_check"] == 0, rep["lines"]
    assert rep["look_side"] == "left"
    assert rep["lut_grid_fit"]["given"]["dline"]["rms"] < 0.01
    assert abs(rep["gcps"]["dline"]["median"]) < 0.01
    assert abs(rep["ionosphere"]["range_shifts_m"]["median"] - 77.0) < 1e-3
    assert abs(rep["radiometry"]["sigmaNought_over_sin_local_inc"]["median"] - 1) < 1e-4
    assert os.path.isfile(tmp_path / "rep.json")


def test_gcp_offset_is_reported(tmp_path):
    p = make_biomass_product(str(tmp_path), n_lines=200, n_pixels=60, gcp_line_offset=0.47)
    rep = check_biomass_geolocation(p["dir"], verbose=False)
    assert abs(rep["gcps"]["dline"]["median"] + 0.47) < 0.02


def test_lut_placed_by_time(prod):
    """LUT on the image must equal the LUT value at the image point (the LUT grid starts before
    line 0 / pixel 0); stretching the LUT over the image, as before, does not."""
    from netCDF4 import Dataset
    from scipy.interpolate import RegularGridInterpolator
    g = prod["geom"]
    lut = biomass_lut_on_image(prod["dir"], "sigmaNought")
    assert lut.shape == (g.n_lines, g.n_pixels)
    t_rgc, tau_rgc = prod["lut_axes"]
    with Dataset(find_biomass_files(prod["dir"])["lut"]) as d:
        s0 = d["radiometry"]["sigmaNought"][:].astype(float)
    f = RegularGridInterpolator((t_rgc, tau_rgc), s0)
    L, P = np.meshgrid(np.arange(0, g.n_lines, 37), np.arange(0, g.n_pixels, 13), indexing="ij")
    ref = f(np.stack([g.line_to_time(L), 2 * g.pixel_to_range(P) / 299792458.0], -1))
    assert np.abs(lut[L, P] - ref).max() < 1e-5
    from polsartools.sensors.biomass import resample_lut
    old = resample_lut(find_biomass_files(prod["dir"])["lut"], g.n_lines, g.n_pixels)
    assert np.nanmax(np.abs(old[L, P] - ref)) > 10 * np.abs(lut[L, P] - ref).max()


@pytest.fixture(scope="module")
def imported(prod):
    from polsartools import import_biomass_l1a
    import_biomass_l1a(prod["dir"], mat="S2")
    import_biomass_l1a(prod["dir"], mat="T3", azlks=4, rglks=2)
    return {"S2": os.path.join(prod["dir"], "S2"), "T3": os.path.join(prod["dir"], "T3")}


def test_reader_writes_geometry_and_sigma0(prod, imported):
    meta, _ = read_meta(imported["S2"])
    assert meta["geometry_status"] == "full" and meta["radar_grid"]["look_side"] == "left"
    s11 = gdal.Open(os.path.join(imported["S2"], "s11.tif")).ReadAsArray()
    lut = biomass_lut_on_image(prod["dir"], "sigmaNought")
    m = np.ones(s11.shape, bool)
    m[POINT[0] - 2:POINT[0] + 3, POINT[1] - 2:POINT[1] + 3] = False
    # abs = 1 (beta0 = 1) -> |s11|^2 = sigma0 = sigmaNought LUT (power ratio)
    assert np.allclose(np.abs(s11[m]) ** 2, lut[m], rtol=1e-4)
    mt, _ = read_meta(imported["T3"])
    assert mt["geometry_status"] == "full"
    st = mt["index_map"]["steps"][0]
    assert (st["a1"], st["b1"]) == (4.0, 2.0) and mt["index_map"]["rows"] == prod["geom"].n_lines // 4


def test_geocode_point_target(prod, imported, dem, tmp_path):
    """The point target must land where the truth geometry puts it on the terrain."""
    from polsartools import geocode
    res = geocode(imported["S2"], dem=dem, spacing=20, crs="auto", extras=(), max_workers=2,
                  tile_size=256, lut_dir=str(tmp_path / "cache"), refine=False, verbose=False, dem_vertical="ellipsoid")
    ds = gdal.Open(os.path.join(res["out_dir"], "s11.tif"))
    a = np.abs(ds.ReadAsArray())
    a[~np.isfinite(a)] = 0
    rr, cc = np.nonzero(a > 10)                    # target plateau (amplitude 30, background ~0.75)
    w = a[rr, cc]
    r, c = (rr * w).sum() / w.sum(), (cc * w).sum() / w.sum()
    gt = ds.GetGeoTransform()
    x, y = gt[0] + (c + 0.5) * gt[1], gt[3] + (r + 0.5) * gt[5]
    g = prod["geom"]
    lat, lon, h = rdr2geo(g, np.array([POINT[0]]), np.array([POINT[1]]), np.array([300.0]))
    for _ in range(4):
        lat, lon, h = rdr2geo(g, np.array([POINT[0]]), np.array([POINT[1]]), _height(lat, lon))
    from pyproj import Transformer
    tx = Transformer.from_crs("EPSG:4326", ds.GetProjection(), always_xy=True)
    X, Y = tx.transform(float(lon[0]), float(lat[0]))
    assert np.hypot(X - x, Y - y) < 15.0          # centroid of the 3 x 3 px target, 20 m map pixels
    # geocode of the multilooked T3 runs on the same scene
    res3 = geocode(imported["T3"], dem=dem, spacing=40, extras=("lia",), max_workers=2, tile_size=256,
                   lut_dir=str(tmp_path / "cache"), refine=False, verbose=False, dem_vertical="ellipsoid")
    t11 = gdal.Open(os.path.join(res3["out_dir"], "T11.tif")).ReadAsArray()
    assert np.isfinite(t11).mean() > 0.3


def test_dem_height_check(prod, dem):
    """DEM heights as geocode uses them vs the LUT heights; a geoid error is flagged."""
    ok = check_biomass_geolocation(prod["dir"], dem=dem, dem_vertical="ellipsoid", verbose=False)
    assert ok["n_check"] == 0 and abs(ok["dem_vs_lut_height"]["dem_minus_lut_m"]["median"]) < 1.0
    bad = check_biomass_geolocation(prod["dir"], dem=dem, dem_vertical="geoid:egm96", geoid=-58.0, verbose=False)
    assert bad["n_check"] == 1 and abs(bad["dem_vs_lut_height"]["dem_minus_lut_m"]["median"] + 58.0) < 1.0


def test_downloaded_dem_geoid_applied_once(tmp_path, monkeypatch):
    """'COP30' etc.: prepare_dem must not convert heights, geocode adds the geoid once."""
    import importlib
    pd = importlib.import_module("polsartools.preprocess.prepare_dem")
    from polsartools.geocoding.body import EARTH
    from polsartools.geocoding.dem import resolve_dem
    seen = {}

    def fake(bbox, out_path="dem.tif", dem_type="SRTM1", hgt_dir="t", apply_correction=True, **k):
        seen["apply_correction"] = apply_correction
        open(out_path, "w").close()
    monkeypatch.setattr(pd, "prepare_dem", fake)
    for name, vert in (("COP30", "geoid:egm2008"), ("SRTM1", "geoid:egm96")):
        src = resolve_dem(name, (77.0, 22.0, 77.1, 22.1), str(tmp_path / name), EARTH)
        assert seen.pop("apply_correction") is False and src.vertical == vert
        assert src.path.endswith("_native.tif")
