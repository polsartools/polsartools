"""Tests for metadata/history, index maps and Range-Doppler geocoding.

Run:  pytest polsartools/tests/test_geocoding.py -q
"""
import os
import shutil

import numpy as np
import pytest
from osgeo import gdal

from polsartools.geocoding import MOON, Orbit, SARGeometry, geo2rdr, rdr2geo
from polsartools.meta import IndexMap, propagate, read_meta
from polsartools.sensors.rs2_meta import read_rs2_meta

HERE = os.path.dirname(os.path.abspath(__file__))
XML = os.path.join(HERE, "data", "rs2_fq9_product.xml")
T3_NAMES = ["T11", "T12_real", "T12_imag", "T13_real", "T13_imag", "T22", "T23_real", "T23_imag", "T33"]


def _write(path, arr, gt=None, wkt=None, dtype=gdal.GDT_Float32):
    ds = gdal.GetDriverByName("GTiff").Create(path, arr.shape[1], arr.shape[0], 1, dtype)
    if gt:
        ds.SetGeoTransform(gt)
    if wkt:
        ds.SetProjection(wkt)
    ds.GetRasterBand(1).WriteArray(arr)
    ds = None


def make_dem(path, lon0=-122.46, lat0=37.83, peak=1500.0, sigma_km=1.5, base=50.0, res=3 / 3600, n=1000):
    lon = lon0 - n / 2 * res + (np.arange(n) + 0.5) * res
    lat = lat0 + n / 2 * res - (np.arange(n) + 0.5) * res
    LO, LA = np.meshgrid(lon, lat)
    dx = (LO - lon0) * 111320 * np.cos(np.radians(lat0))
    dy = (LA - lat0) * 110574
    h = base + peak * np.exp(-(dx ** 2 + dy ** 2) / (2 * (sigma_km * 1e3) ** 2))
    _write(path, h.astype(np.float32), (lon0 - n / 2 * res, res, 0, lat0 + n / 2 * res, 0, -res),
           'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],'
           'UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4326"]]')
    return path


@pytest.fixture(scope="module")
def rs2():
    return read_rs2_meta(XML, "sigma0")


# ----------------------------------------------------------------------------- geometry
def test_rs2_tie_points(rs2):
    meta, aux = rs2
    g = SARGeometry.from_meta(meta)
    tp = aux["tie_points"]
    assert tp.shape == (392, 5)
    o = geo2rdr(g, tp[:, 2], tp[:, 3], tp[:, 4])
    assert o["valid"].all()
    assert np.abs(o["line"] - tp[:, 0]).max() < 0.01
    assert np.abs(o["pixel"] - tp[:, 1]).max() < 0.01


def test_roundtrip_and_meta_serialisation(rs2):
    meta, _ = rs2
    g = SARGeometry.from_meta(meta)
    g2 = SARGeometry.from_meta(SARGeometry.from_meta(meta).to_meta() | {"radar_grid": meta["radar_grid"]})
    rng = np.random.default_rng(1)
    L, P, H = rng.uniform(0, g.n_lines - 1, 300), rng.uniform(0, g.n_pixels - 1, 300), rng.uniform(-50, 3000, 300)
    lat, lon, h = rdr2geo(g, L, P, H)
    o = geo2rdr(g2, lat, lon, h)
    assert np.abs(o["line"] - L).max() < 1e-3 and np.abs(o["pixel"] - P).max() < 1e-3


def test_moon_body_roundtrip():
    """Polar lunar orbit at 100 km: rdr2geo -> geo2rdr on the Moon sphere."""
    R = MOON.a + 100e3
    mu = 4.9048695e12
    w = np.sqrt(mu / R ** 3)
    t = np.arange(0, 60, 2.0)
    pos = np.c_[R * np.cos(w * t), np.zeros_like(t), R * np.sin(w * t)]
    vel = np.c_[-R * w * np.sin(w * t), np.zeros_like(t), R * w * np.cos(w * t)]
    orb = Orbit(np.datetime64("2019-10-27T20:04:52", "ns"), t, pos, vel)
    g = SARGeometry(orb, 10.0, 1e-3, 120e3, 5.0, 30000, 2000, 0.24, body=MOON)
    L, P = np.array([10, 15000, 29000.0]), np.array([5, 1000, 1990.0])
    lat, lon, h = rdr2geo(g, L, P, 500.0)
    o = geo2rdr(g, lat, lon, h)
    assert np.abs(o["line"] - L).max() < 1e-3 and np.abs(o["pixel"] - P).max() < 1e-3
    from polsartools.geocoding import auto_crs
    assert "stere" in auto_crs(MOON, 0.0, 85.0).to_proj4()


# ----------------------------------------------------------------------------- index map
def test_index_map_chain():
    m = IndexMap.identity(1000, 800).multilook(4, 2).crop(10, 20, 100, 150).multilook(2, 2)
    assert (m.rows, m.cols) == (50, 75) and len(m.steps) == 1
    r, c = m.to_original(np.array([0.0, 7.0]), np.array([0.0, 3.0]))
    # row 0 -> ml2 centre 0.5 in crop grid -> +10 -> ml4: 4*10.5+1.5
    assert np.allclose(r, 4 * (10 + 0.5 + 2 * np.array([0, 7])) + 1.5)
    rr, cc = m.from_original(r, c)
    assert np.allclose(rr, [0, 7]) and np.allclose(cc, [0, 3])
    # grid step (non-uniform) round trip
    sr, sc = np.linspace(0, 49, 6), np.linspace(0, 74, 6)
    SR, SC = np.meshgrid(sr, sc, indexing="ij")
    m2 = m.copy().add_grid(SR * 1.1 + 0.02 * SC, SC * 0.9, sr, sc, 50, 75)
    r2, c2 = m2.to_original(np.array([12.3]), np.array([40.7]))
    b2 = m2.from_original(r2, c2)
    assert np.allclose(b2[0], 12.3, atol=1e-6) and np.allclose(b2[1], 40.7, atol=1e-6)
    m3 = IndexMap.from_dict(m2.to_dict(), m2.aux_arrays())
    assert np.allclose(m3.to_original(np.array([12.3]), np.array([40.7]))[0], r2)


# ----------------------------------------------------------------------------- pipeline
@pytest.fixture(scope="module")
def work(tmp_path_factory, rs2):
    """Synthetic T3 on the RS-2 geometry at 16x8 looks, as the reader would write it."""
    meta, aux = rs2
    root = tmp_path_factory.mktemp("pst")
    meta = dict(meta, source=dict(meta["source"], product_dir=str(root)))  # keep the LUT cache in tmp
    t3 = os.path.join(root, "T3")
    os.makedirs(t3)
    rows, cols = meta["radar_grid"]["n_lines"] // 16, meta["radar_grid"]["n_pixels"] // 8
    R, C = np.meshgrid(np.arange(rows, dtype=np.float32), np.arange(cols, dtype=np.float32), indexing="ij")
    files = []
    for n in T3_NAMES:
        a = {"T11": R + 1.0, "T22": C + 1.0, "T33": np.ones_like(R)}.get(n, 0.01 * np.ones_like(R))
        p = os.path.join(t3, n + ".tif")
        _write(p, a)
        files.append(p)
    propagate([XML], files, effect={"kind": "multilook", "azlks": 16, "rglks": 8}, step="import_rs2_fp",
              meta_override=meta, aux_override=aux)
    dem = make_dem(os.path.join(root, "dem.tif"))
    return {"root": str(root), "t3": t3, "dem": dem}


def test_history_and_index_map(work):
    from polsartools import filter_refined_lee, mlook, rvi_fp
    mlook(work["t3"], azlks=2, rglks=2, max_workers=1)
    ml = os.path.join(work["root"], "ml_2x2", "T3")
    meta, _ = read_meta(ml)
    assert meta["geometry_status"] == "full"
    assert (meta["index_map"]["rows"], meta["index_map"]["cols"]) == (450, 176)
    im = IndexMap.from_dict(meta["index_map"])
    assert np.allclose(im.affine(), (7.5 + 16 * 0.5, 32, 3.5 + 8 * 0.5, 16))
    filter_refined_lee(ml, win=3, max_workers=1, sub_dir=False)
    rl = os.path.join(work["root"], "ml_2x2_rlee_3x3", "T3")
    rvi_fp(rl, max_workers=1)
    meta2, _ = read_meta(rl)
    steps = [h["step"] for h in meta2["history"]]
    assert steps[:3] == ["import_rs2_fp", "mlook", "filter_refined_lee"] and "rvi_fp" in steps
    assert meta2["index_map"] == meta["index_map"]
    assert "rvi_fp.tif" in meta2["outputs"] or any(k.startswith("rvi") for k in meta2["outputs"])
    tag = gdal.Open(os.path.join(rl, "T11.tif")).GetMetadata("POLSARTOOLS")
    assert "meta" in tag and "orbit" in tag["meta"]


def test_clip_updates_index_map(work):
    from polsartools import clip
    ml = os.path.join(work["root"], "ml_2x2", "T3")
    out = os.path.join(work["root"], "clip_T3")
    clip(ml, out, start_x=10, start_y=20, dx=50, dy=60)
    meta, _ = read_meta(out)
    im = IndexMap.from_dict(meta["index_map"])
    assert (im.rows, im.cols) == (60, 50)
    a0, a1, b0, b1 = im.affine()
    assert np.isclose(a0, 7.5 + 16 * 0.5 + 32 * 20) and np.isclose(b0, 3.5 + 8 * 0.5 + 16 * 10)
    assert meta["history"][-1]["step"] == "clip"


def test_geocode_end_to_end(work):
    from polsartools import geocode
    ml = os.path.join(work["root"], "ml_2x2", "T3")
    res = geocode(ml, dem=work["dem"], spacing=100, geoid=-32.0, extras=("lia", "inc", "mask"),
                  max_workers=2, batch_tiles=2, tile_size=128, verbose=False)
    out = res["out_dir"]
    ds = gdal.Open(os.path.join(out, "T11.tif"))
    assert ds.GetSpatialRef().GetAuthorityCode(None) == "32610"
    t11 = ds.ReadAsArray()
    from polsartools.geocoding.lut import read_lut
    lut = read_lut(res["lut_dir"])
    # T11 holds the 16x8-grid row coordinate + 1; after 2x2 mlook it is the 2x2-cell centre
    expect = (lut["line"] - 7.5) / 16 + 1.0
    rows = (lut["line"] - 15.5) / 32
    cols = (lut["pixel"] - 7.5) / 16
    inner = np.isfinite(t11) & (rows > 0.5) & (rows < 448.5) & (cols > 0.5) & (cols < 174.5)
    assert inner.sum() > 1000
    assert np.abs(t11[inner] - expect[inner]).max() < 0.05
    m = gdal.Open(os.path.join(out, "layover_shadow_mask.tif")).ReadAsArray()
    assert ((m & 1) > 0).sum() > 0              # steep synthetic hill lays over
    lia = gdal.Open(os.path.join(out, "local_incidence_angle.tif")).ReadAsArray()
    assert np.nanmax(lia) < 90
    gm, _ = read_meta(out)
    assert gm["geocoded"] and gm["history"][-1]["step"] == "geocode"

    # second product of the same acquisition reuses the cached lookup table
    rl = os.path.join(work["root"], "ml_2x2_rlee_3x3", "T3")
    if os.path.isdir(rl):
        mt = os.path.getmtime(os.path.join(res["lut_dir"], "lut.tif"))
        res2 = geocode(rl, dem=work["dem"], spacing=100, geoid=-32.0, extras=(), max_workers=1, verbose=False)
        assert res2["lut_dir"] == res["lut_dir"]
        assert os.path.getmtime(os.path.join(res["lut_dir"], "lut.tif")) == mt

    from polsartools import export_cog
    cog = export_cog(out)
    d = gdal.Open(cog)
    assert d.RasterCount == len(T3_NAMES) + 3 and d.GetRasterBand(1).GetDescription()
    from polsartools.meta import read_tag
    assert read_tag(cog)["geocoded"] and d.GetMetadataItem("BAND_NAMES")


def test_geoloc_fallback(tmp_path):
    from polsartools import geocode
    folder = tmp_path / "prod"
    folder.mkdir()
    p = str(folder / "C11.tif")
    arr = np.arange(200 * 100, dtype=np.float32).reshape(200, 100)
    ds = gdal.GetDriverByName("GTiff").Create(p, 100, 200, 1, gdal.GDT_Float32)
    ds.GetRasterBand(1).WriteArray(arr)
    gcps = [gdal.GCP(-122.5 + 0.1 * x / 100, 37.9 - 0.2 * y / 200, 0, x, y)
            for x in (0, 50, 100) for y in (0, 100, 200)]
    from osgeo import osr
    ds.SetGCPs(gcps, osr.SRS_WKT_WGS84_LAT_LONG)
    ds = None
    res = geocode(str(folder), verbose=False)
    o = gdal.Open(res["files"][0])
    assert o.GetGeoTransform()[1] > 1 and o.GetSpatialRef() is not None
