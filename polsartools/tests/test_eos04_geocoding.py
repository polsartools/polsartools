"""EOS-04 ScanSAR: metadata adapter, reader-output and geolocation checks, geocoding.

Runs on a synthetic product (tests/eos04_synthetic.py); no real EOS-04 data is shipped.
Run:  pytest polsartools/tests/test_eos04_geocoding.py -q
"""
import os

import numpy as np
import pytest
from osgeo import gdal

from polsartools.geocoding import SARGeometry, geo2rdr
from polsartools.meta import read_meta
from polsartools.sensors.eos04_meta import eos04_field_map, read_eos04_meta
from polsartools.tests.eos04_synthetic import make_eos04_product


@pytest.fixture(scope="module")
def prod(tmp_path_factory):
    root = tmp_path_factory.mktemp("eos04")
    d = os.path.join(root, "product")
    info = make_eos04_product(d)
    from polsartools import import_eos04_l1
    import_eos04_l1(d, out_dir=os.path.join(root, "mosaic"), verbose=False)
    return {"root": str(root), "dir": d, "mosaic": os.path.join(root, "mosaic"), "info": info}


def test_field_map_complete(prod):
    rows = eos04_field_map(prod["dir"], verbose=False)
    assert not [r for r in rows if r["status"] == "MISSING"]
    assert any(r["need"] == "orbit state vectors" and r["status"] == "found" for r in rows)


def test_reader_writes_full_geometry(prod):
    meta, aux = read_meta(prod["mosaic"])
    assert meta["geometry_status"] == "full" and meta["source"]["sensor"] == "EOS-04"
    rg = meta["radar_grid"]
    info = prod["info"]
    assert abs(rg["t_ref_unix"] - (info["T0"] + info["t_ref"])) < 1e-6
    assert rg["line_time_interval"] == pytest.approx(1 / info["prf"])
    assert rg["near_range"] == pytest.approx(info["r0"]) and rg["range_pixel_spacing"] == info["dr"]
    assert (rg["n_lines"], rg["n_pixels"]) == (meta["index_map"]["rows"], meta["index_map"]["cols"])
    assert set(meta["outputs"]) == {"s11.tif", "s12.tif"}
    assert aux["burst_placement"].shape == (12, 9)
    assert 20 < rg["incidence_near_deg"] < rg["incidence_far_deg"] < 60
    assert meta["history"][0]["step"] == "import_eos04_l1"


def test_tie_points_zero_doppler(prod):
    meta, aux = read_meta(prod["mosaic"])
    g = SARGeometry.from_meta(meta)
    tp = aux["tie_points"]
    o = geo2rdr(g, tp[:, 2], tp[:, 3], tp[:, 4])
    assert np.abs(np.ravel(o["line"]) - tp[:, 0]).max() < 1e-3
    assert np.abs(np.ravel(o["pixel"]) - tp[:, 1]).max() < 1e-3


def test_geolocation_check_report(prod):
    from polsartools import check_eos04_geolocation
    rep = check_eos04_geolocation(prod["dir"], prod["mosaic"], verbose=False)
    bad = [v for v in rep["verdict"] if v.startswith("CHECK")]
    assert not bad, bad
    assert rep["check3"]["tie_points"]["dline"]["max_abs"] < 1e-3
    assert os.path.isfile(os.path.join(prod["mosaic"], "eos04_geolocation_check.json"))


@pytest.mark.parametrize("kw,expect", [({"time_mode": "sod"}, "seconds of day"),
                                       ({"look_tag": False, "band_look": False}, "tie points")])
def test_epoch_and_look_side_detection(tmp_path, kw, expect):
    d = str(tmp_path / "p")
    info = make_eos04_product(d, pols=("HH",), **kw)
    meta, aux = read_eos04_meta(d)
    rg = meta["radar_grid"]
    assert abs(rg["t_ref_unix"] - (info["T0"] + info["t_ref"])) < 1e-6
    assert meta["source"]["look_side"] == "right"
    if expect == "seconds of day":
        assert rg["time_epoch"].startswith("seconds of day")
    else:
        assert meta["source"]["look_side_source"] == "tie points"
    g = SARGeometry.from_meta(meta)
    tp = aux["tie_points"]
    o = geo2rdr(g, tp[:, 2], tp[:, 3], tp[:, 4])
    assert np.abs(np.ravel(o["line"]) - tp[:, 0]).max() < 1e-3


def test_geocode_mosaic(prod):
    """Pixel values encode their exact mosaic row/col: after geocoding they must match the
    lookup table within the reader's burst rounding (<= 0.5 line) and exactly in range."""
    from scipy.ndimage import binary_erosion

    from polsartools import geocode
    from polsartools.geocoding.lut import read_lut
    res = geocode(prod["mosaic"], dem=300.0, spacing=50, extras=("lia",), max_workers=2,
                  tile_size=128, lut_dir=os.path.join(prod["root"], "cache"), verbose=False)
    a = gdal.Open(os.path.join(res["out_dir"], "s11.tif")).ReadAsArray()
    lut = read_lut(res["lut_dir"])
    mos = gdal.Open(os.path.join(prod["mosaic"], "s11.tif")).ReadAsArray()
    valid = binary_erosion(mos != 0, np.ones((3, 3)))
    L, P = np.round(lut["line"]), np.round(lut["pixel"])
    ins = np.isfinite(L) & np.isfinite(P) & (L >= 0) & (L < mos.shape[0]) & (P >= 0) & (P < mos.shape[1])
    inner = np.zeros(a.shape, bool)
    inner[ins] = valid[L[ins].astype(int), P[ins].astype(int)]
    inner &= np.isfinite(a)
    assert inner.sum() > 100000
    row, col = (a.real - 100) / 10, (a.imag - 100) / 10
    assert np.abs(row[inner] - lut["line"][inner]).max() < 0.52
    assert np.abs(col[inner] - lut["pixel"][inner]).max() < 0.01
    gm, _ = read_meta(res["out_dir"])
    assert gm["geocoded"] and [h["step"] for h in gm["history"]] == ["import_eos04_l1", "geocode"]
