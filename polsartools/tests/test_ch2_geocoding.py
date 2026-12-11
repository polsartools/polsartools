"""Chandrayaan-2 DFSAR SLI: metadata, product-grid checks, lunar DEM handling, polar
geocoding and image-vs-DEM registration, on a synthetic product with the real layout."""
import copy
import os
import shutil

import numpy as np
import pytest
from osgeo import gdal
from pyproj import CRS

from polsartools.geocoding import EARTH, MOON, SARGeometry, estimate_shift
from polsartools.geocoding.dem import sample_dem
from polsartools.geocoding.grid import OutputGrid
from polsartools.meta.sidecar import read_meta, write_meta
from polsartools.sensors.ch2_meta import (check_ch2_geolocation, orbit_frame_check, read_ch2_meta,
                                          read_ch2_oat, find_ch2_files)
from polsartools.tests.ch2_synthetic import make_ch2_product


@pytest.fixture(scope="module")
def prod(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("ch2"))
    return make_ch2_product(d)


@pytest.fixture(scope="module")
def imported(prod):
    from polsartools import import_chyaan2_fp
    import_chyaan2_fp(prod["dir"], mat="T3", azlks=20, rglks=1)
    return os.path.join(prod["dir"], "T3")


def test_meta_follows_grid_timing(prod):
    g, p = prod["geom"], prod["params"]
    meta, aux = read_ch2_meta(prod["dir"])
    rg = meta["radar_grid"]
    assert rg["timing_mode"] == "grid"
    assert abs(rg["first_line_time"] - g.first_line_time) < 2e-5          # true (corrected) timing
    assert abs(rg["label_first_line_time"] + p["geo_dt"] - g.first_line_time) < 1e-6
    assert not any("WARNING" in n for n in meta["source"]["notes"])
    assert meta["radar_grid"]["look_side"] == "left"
    assert meta["body"]["name"] == "Moon"
    assert abs(rg["range_pixel_spacing"] - g.range_pixel_spacing) < 1e-6
    assert aux["tie_points"].shape[1] == 5
    lab, _ = read_ch2_meta(prod["dir"], timing="label")
    assert abs(lab["radar_grid"]["first_line_time"] - (g.first_line_time - p["geo_dt"])) < 1e-6


def test_orbit_consistency(prod):
    orbit, _ = read_ch2_oat(find_ch2_files(prod["dir"])["oat_csv"])
    assert orbit_frame_check(orbit)["body_fixed"]
    mixed = copy.deepcopy(orbit)          # body-fixed positions with inertial velocities
    mixed.vel = mixed.vel + np.cross([0.0, 0.0, 2 * np.pi / (27.321661 * 86400.0)], mixed.pos)
    assert not orbit_frame_check(mixed)["body_fixed"]


def test_check_without_and_with_dem(prod):
    rep = check_ch2_geolocation(prod["dir"], verbose=False)
    assert rep["checks"]["grid_timing_residual_lines"]["max_abs"] < 0.05
    assert rep["checks"]["grid_range_residual_m"]["max_abs"] < 0.1
    h = rep["checks"]["grid_implied_height_m"]
    assert -3000 < h["median"] < -1000
    rep = check_ch2_geolocation(prod["dir"], dem=prod["dem"], n_max=600, verbose=False)
    assert abs(rep["checks"]["implied_minus_dem_m"]["median"]) < 2.0
    best = rep["checks"]["forward_on_dem"][0]
    assert best["timing"] in ("grid", "corrected") and best["range_offset_m"] == 0.0
    assert best["dist_m"]["median"] < 5.0
    worst_range = [c for c in rep["checks"]["forward_on_dem"] if c["range_offset_m"] != 0]
    assert min(c["dist_m"]["median"] for c in worst_range) > 500


def test_lunar_dem_scale_offset_radius(prod, tmp_path):
    meta, aux = read_ch2_meta(prod["dir"])
    tp = aux["tie_points"][::7]
    h1 = sample_dem(prod["dem"], tp[:, 2], tp[:, 3], MOON, work_dir=str(tmp_path))
    h2 = sample_dem(prod["dem_int16_radius"], tp[:, 2], tp[:, 3], MOON, work_dir=str(tmp_path))
    assert np.nanmedian(h1) < -1000
    assert np.nanmax(np.abs(h1 - h2)) < 1.0        # int16 x 0.5 + 1737400 radius -> same heights


def test_import_writes_geometry_and_geocodes_polar(imported, prod):
    import polsartools as pst
    meta, _ = read_meta(imported)
    assert meta["geometry_status"] == "full"
    assert meta["index_map"]["steps"][0]["a1"] == 20.0
    r = pst.geocode(imported, dem=prod["dem"], spacing=100, max_workers=2, verbose=False)
    assert "South Polar" in r["grid"].crs.name
    ds = gdal.Open(os.path.join(r["out_dir"], "T11.tif"))
    a = ds.GetRasterBand(1).ReadAsArray()
    assert np.isfinite(a).mean() > 0.4
    rep = pst.check_dem_registration(r["out_dir"], verbose=False)
    assert rep["reliable"] and rep["shift_m"] < 40.0


def test_fit_geometry_offsets_recovers_error(imported, prod, tmp_path):
    import polsartools as pst
    d = str(tmp_path / "T3err")
    shutil.copytree(imported, d)
    m, a = read_meta(d)
    m["radar_grid"]["first_line_time"] += 0.2
    m["radar_grid"]["near_range"] += 150.0
    write_meta(d, m, a)
    r = pst.fit_geometry_offsets(d, dem=prod["dem"], spacing=100, max_workers=2, verbose=False)
    assert abs(r["time_offset_s"] + 0.2) < 0.02
    assert abs(r["range_offset_m"] + 150.0) < 20.0
    assert r["shift_after_m"] < 30.0 < r["shift_before_m"]
    meta = pst.apply_geometry_offsets(d, r["time_offset_s"], r["range_offset_m"])
    assert abs(meta["radar_grid"]["first_line_time"] - prod["geom"].first_line_time) < 0.02
    assert meta["history"][-1]["step"] == "apply_geometry_offsets"


def test_estimate_shift_subpixel():
    rng = np.random.default_rng(1)
    from scipy.ndimage import gaussian_filter, shift
    ref = gaussian_filter(rng.normal(size=(200, 220)), 2)
    img = shift(ref, (-3.3, 2.6), order=3, mode="nearest")
    dx, dy, ratio = estimate_shift(img, ref, max_shift_px=20)
    assert abs(dx - 2.6) < 0.1 and abs(dy + 3.3) < 0.1 and ratio > 2


def test_grid_convergence_field_near_pole():
    g = OutputGrid.from_bounds((-12000, -110000, 12000, -60000), 250, "IAU_2015:30135")
    f = np.degrees(np.unwrap(g.grid_convergence_field(MOON).ravel()))
    assert np.ptp(f) > 10                          # one value per grid would be wrong here
    u = OutputGrid.from_bounds((500000, 4000000, 560000, 4060000), 200, "EPSG:32643")
    fu = np.degrees(u.grid_convergence_field(EARTH))
    assert abs(np.mean(fu) - np.degrees(u.grid_convergence(EARTH))) < 0.05


def test_geocode_refines_by_default(imported, prod, tmp_path):
    """geocode(refine="auto") finds and removes a timing/range error; refine=False keeps it."""
    import json
    import polsartools as pst
    d = str(tmp_path / "T3bad")
    shutil.copytree(imported, d)
    m, a = read_meta(d)
    m["radar_grid"]["first_line_time"] += 0.2
    m["radar_grid"]["near_range"] += 150.0
    write_meta(d, m, a)
    raw = pst.geocode(d, dem=prod["dem"], spacing=100, max_workers=2, verbose=False, refine=False,
                      out_dir=str(tmp_path / "raw"))
    assert "refinement" not in raw
    assert pst.check_dem_registration(raw["out_dir"], verbose=False)["shift_m"] > 200
    res = pst.geocode(d, dem=prod["dem"], spacing=100, max_workers=2, verbose=False, extras=())
    rep = res["refinement"]
    assert rep["status"].startswith("applied"), rep["status"]
    assert abs(rep["geometry_offsets"]["time_s"] + 0.2) < 0.02
    assert abs(rep["geometry_offsets"]["slant_range_m"] + 150.0) < 20.0
    assert rep["after"]["shift_m"] < 30.0
    meta, _ = read_meta(res["out_dir"])
    assert meta["map_grid"]["geometry_offsets"]["time_s"] == pytest.approx(rep["geometry_offsets"]["time_s"])
    assert json.load(open(os.path.join(res["out_dir"], "geolocation_refinement.json")))["status"] == rep["status"]
    # the input folder's own metadata is not changed
    m2, _ = read_meta(d)
    assert m2["radar_grid"]["first_line_time"] == m["radar_grid"]["first_line_time"]


def test_prepare_ch2_dem_from_global_lola_like(prod, tmp_path):
    """A global-LOLA-like DEM (geographic, int16 in 0.5 m units) is unscaled, warped to the
    scene's polar stereographic grid and clipped; heights match the source DEM."""
    import polsartools as pst
    src = gdal.Warp("", prod["dem"], format="MEM", dstSRS="IAU_2015:30100", xRes=0.01, yRes=0.002,
                    resampleAlg="bilinear", outputType=gdal.GDT_Float32, dstNodata=-32768)
    arr = src.GetRasterBand(1).ReadAsArray()
    g = str(tmp_path / "global_like.tif")
    d = gdal.GetDriverByName("GTiff").Create(g, arr.shape[1], arr.shape[0], 1, gdal.GDT_Int16)
    d.SetGeoTransform(src.GetGeoTransform())
    d.SetProjection(src.GetProjection())
    b = d.GetRasterBand(1)
    b.WriteArray(np.where(arr > -32768, np.round(arr / 0.5), -32768).astype(np.int16))
    b.SetNoDataValue(-32768)
    b.SetScale(0.5)
    d = None
    out = pst.prepare_ch2_dem(prod["dir"], g, out_path=str(tmp_path / "dem_ch2.tif"), margin_m=2000, verbose=False)
    ds = gdal.Open(out)
    assert "South Polar" in CRS.from_wkt(ds.GetProjection()).name
    assert abs(ds.GetGeoTransform()[1] - 30.0) < 1e-9
    tp = read_ch2_meta(prod["dir"])[1]["tie_points"][::11]
    h_new = sample_dem(out, tp[:, 2], tp[:, 3], MOON, work_dir=str(tmp_path))
    h_ref = sample_dem(prod["dem"], tp[:, 2], tp[:, 3], MOON, work_dir=str(tmp_path))
    assert np.nanmedian(h_new) < -1000                       # scale 0.5 applied (not doubled)
    assert np.nanmedian(np.abs(h_new - h_ref)) < 15.0        # geographic 0.002 deg source vs 25 m DEM


def test_orbit_velocity_rotation_term_auto(prod, tmp_path):
    """CP 2023 case: g_oat velocities = d(position)/dt + 2 x Moon rate x (z x r). The
    rotation fit must name it, and orbit_velocity='auto' must pick the velocity set that
    fits the product grid (here: d(position)/dt, the one the synthetic grid was made with)."""
    d = str(tmp_path / "rot")
    shutil.copytree(prod["dir"], d, ignore=shutil.ignore_patterns("*.tif", "T3", "T3_geo*", "dem"))
    oat = find_ch2_files(d)["oat_csv"]
    lines = open(oat).read().splitlines()
    w = 2 * 2 * np.pi / (27.321661 * 86400.0)
    out = [lines[0]]
    for ln in lines[1:]:
        f = ln.split(",")
        if len(f) < 8:
            out.append(ln)
            continue
        x, y = float(f[2]), float(f[3])
        f[5] = f"{float(f[5]) - w * y:.6f}"
        f[6] = f"{float(f[6]) + w * x:.6f}"
        out.append(",".join(f))
    open(oat, "w").write("\n".join(out) + "\n")
    orbit, _ = read_ch2_oat(oat)
    ofc = orbit_frame_check(orbit)
    assert not ofc["body_fixed"] and abs(ofc["rotation_fit_x_moon_rate"] - 2.0) < 0.01
    meta, _ = read_ch2_meta(d)
    assert meta["source"]["orbit_velocity"].startswith("derived")
    assert abs(meta["radar_grid"]["first_line_time"] - prod["geom"].first_line_time) < 2e-5
    given, _ = read_ch2_meta(d, orbit_velocity="given")
    assert given["source"]["orbit_velocity"] == "given"
    rep = check_ch2_geolocation(d, verbose=False, out_json=str(tmp_path / "c.json"))
    assert not any(v.startswith("CHECK") for v in rep["verdict"])
    assert rep["checks"]["grid_timing_residual_m"]["rms"] < 0.1


def test_moon_equirectangular_crs_is_named():
    from polsartools.geocoding.grid import auto_crs
    c = auto_crs(MOON, -17.0, -69.5)
    assert "Equirectangular" in c.name and "unknown" not in c.name.lower()
    assert abs(c.ellipsoid.semi_major_metre - 1737400.0) < 1
    x, y = __import__("pyproj").Transformer.from_crs(c.geodetic_crs, c, always_xy=True).transform(-16.0, -69.5)
    assert abs(x - np.radians(1.0) * 1737400.0 * np.cos(np.radians(69.5))) < 1.0
