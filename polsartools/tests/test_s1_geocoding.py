"""Sentinel-1 IW SLC: deburst + swath merge, calibration, noise removal, selection, clip, orbit, geocoding."""
import io
import os
import zipfile

import numpy as np
import pytest
from osgeo import gdal

from polsartools.tests.s1_synthetic import (BURST_ID0, LPB, NB, NS, POL_K, hill, make_s1_product, noise_az,
                                            noise_range, pattern, sigma_A, write_dem)


def _read(p):
    ds = gdal.Open(p)
    a = ds.ReadAsArray()
    ds = None
    return a


@pytest.fixture(scope="module")
def prod(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("s1"))
    info = make_s1_product(d)
    eof = os.path.join(d, "orbits", info["eof_name"])
    os.makedirs(os.path.dirname(eof))
    with open(eof, "wb") as f:
        f.write(info["eof_bytes"])
    info["eof"] = eof
    return info


def _imp(info, out, **kw):
    from polsartools.sensors.s1_slc import import_s1_slc
    kw.setdefault("orbit", info["eof"])
    kw.setdefault("max_workers", 1)
    kw.setdefault("verbose", False)
    return import_s1_slc(info["safe"], out_dir=str(out), **kw)


def _truth_on_grid(folder, azlks=1, rglks=1, h=hill):
    """sigma0 truth at the centre of every output pixel, from the sidecar geometry (independent of
    the merge plan) over the hill."""
    from polsartools.geocoding.geometry import SARGeometry
    from polsartools.geocoding.rangedoppler import rdr2geo
    from polsartools.meta.sidecar import read_meta
    meta, aux = read_meta(folder)
    g = SARGeometry.from_meta(meta)
    rows, cols = meta["index_map"]["rows"], meta["index_map"]["cols"]
    L, P = np.meshgrid((np.arange(rows) + 0.5) * azlks - 0.5, (np.arange(cols) + 0.5) * rglks - 0.5, indexing="ij")
    hh = np.zeros(L.shape)
    for _ in range(5):
        la, lo, _ = rdr2geo(g, L, P, hh)
        hh = h(la, lo)
    la, lo, _ = rdr2geo(g, L, P, hh)
    return pattern(la, lo), meta


def test_annotation_and_merge_plan(prod):
    from polsartools.sensors import s1_meta as M
    files = M.find_s1_files(prod["safe"])
    assert files["mission"] == "S1C" and files["pols"] == ["VV", "VH"] and list(files["swaths"]) == ["IW1", "IW2", "IW3"]
    anns = {s: M.read_annotation(v["VV"]["ann"]) for s, v in files["swaths"].items()}
    a = anns["IW1"]
    assert len(a["bursts"]) == NB and a["bursts"][1]["burst_id"] == BURST_ID0 + 1
    assert a["bursts"][0]["first_valid_line"] == 4 and a["bursts"][0]["last_valid_line"] == LPB - 5
    plan = M.merge_plan(anns)
    # swaths at whole samples (170 apart), cut in the middle of the 30-sample overlaps (valid 3..196)
    sp = plan["swath"]
    assert sp["IW2"]["col_offset"] - sp["IW1"]["col_offset"] == 170
    assert sp["IW1"]["cols"][0] == 0 and sp["IW1"]["cols"][1] == sp["IW2"]["cols"][0]
    assert sp["IW2"]["cols"][1] == sp["IW3"]["cols"][0] and sp["IW3"]["cols"][1] == plan["n_cols"]
    # IW2 bursts start 0.3 line off the merged raster
    assert abs(plan["max_burst_line_shift"] - 0.3) < 1e-3
    # every merged line inside the valid time span is filled by every swath (no burst gaps)
    for s in ("IW1", "IW2", "IW3"):
        m = sp[s]["src_line"]
        k = np.nonzero(m >= 0)[0]
        assert np.all(m[k[0]:k[-1] + 1] >= 0)
        assert np.all(np.diff(m[k]) >= 1)                 # monotonic, skips the overlap at the cut
    # selection: burst numbers, ESA IDs, dict, swaths
    p2 = M.merge_plan(anns, swaths=["IW2"], bursts=[2])
    assert p2["swaths"] == ["IW2"] and p2["swath"]["IW2"]["bursts"] == [2]
    p3 = M.merge_plan(anns, bursts=[BURST_ID0 + 1, BURST_ID0 + 2])
    assert all(p3["swath"][s]["bursts"] == [2, 3] for s in p3["swaths"])
    p4 = M.merge_plan(anns, swaths=[1, 3], bursts={"IW1": [1], "IW3": [3]})
    assert p4["swaths"] == ["IW1", "IW3"] and "gap" in " ".join(p4["notes"])
    with pytest.raises(ValueError):
        M.merge_plan(anns, bursts=[9])


def test_c2_sigma0_with_noise_removal_matches_truth(prod, tmp_path):
    f = _imp(prod, tmp_path, azlks=1, rglks=1)
    c11, c22 = _read(os.path.join(f, "C11.tif")), _read(os.path.join(f, "C22.tif"))
    c12 = _read(os.path.join(f, "C12_real.tif")) + 1j * _read(os.path.join(f, "C12_imag.tif"))
    truth, meta = _truth_on_grid(f)
    m = np.isfinite(c11)
    # no holes between bursts or swaths (swaths start 7 / 14 lines apart: staggered corners, as real IW)
    inner = m[22:-22, 6:-6]
    assert inner.mean() > 0.999
    assert not m[:5, -20:].any() and not m[-5:, :20].any()
    assert abs(10 * np.log10(np.nanmean(c11) / truth[m].mean())) < 0.03
    assert np.corrcoef(c11[m], truth[m])[0, 1] > 0.995
    r = c11[m] / truth[m]
    assert np.median(np.abs(r - 1)) < 0.02                # int16 quantisation only
    assert abs(10 * np.log10(np.nanmean(c22) / (0.25 * truth[m].mean()))) < 0.1
    assert abs(np.angle(np.nanmean(c12[m])) - np.angle(np.conj(POL_K["VH"]))) < 0.02
    assert meta["calibration"]["thermal_noise_removed"] and meta["calibration"]["bsc"] == "sigma0"
    assert meta["source"]["orbit"]["kind"] == "POEORB"
    assert os.path.isfile(os.path.join(f, "inc.tif")) and os.path.isfile(os.path.join(f, "config.txt"))
    inc = _read(os.path.join(f, "inc.tif"))
    assert 20 < np.nanmin(inc) < np.nanmax(inc) < 50 and np.all(np.diff(inc[50]) > 0)


def test_noise_off_beta0_gamma0(prod, tmp_path):
    f0 = _imp(prod, tmp_path / "s", azlks=1, rglks=1)
    fn = _imp(prod, tmp_path / "n", azlks=1, rglks=1, noise_removal=False)
    fb = _imp(prod, tmp_path / "b", azlks=1, rglks=1, bsc="beta0")
    fg = _imp(prod, tmp_path / "g", azlks=1, rglks=1, bsc="gamma0")
    s, n = _read(os.path.join(f0, "C11.tif")), _read(os.path.join(fn, "C11.tif"))
    b, g = _read(os.path.join(fb, "C11.tif")), _read(os.path.join(fg, "C11.tif"))
    m = np.isfinite(s) & np.isfinite(n)
    extra = np.nanmedian(n[m] - s[m])
    # noise power / A^2: about 1500..2400 * (1 +- 0.1) / ~620^2 = 0.004..0.006
    assert 0.003 < extra < 0.008
    # beta0 LUT 500 (flat) vs sigma0 LUT 600 + 0.2 p: beta0 > sigma0; gamma LUT = 0.9 sigma LUT
    assert np.all(b[m] > s[m]) and 1.4 < np.nanmedian(b[m] / s[m]) < 1.8      # (620..640 / 500)^2
    assert abs(np.nanmedian(g[m] / s[m]) - 1 / 0.81) < 0.01


def test_sxy_and_multilook_parallel(prod, tmp_path):
    fs = _imp(prod, tmp_path / "x", mat="Sxy")
    s11, s21 = _read(os.path.join(fs, "s11.tif")), _read(os.path.join(fs, "s21.tif"))
    assert s11.dtype == np.complex64 and s11.shape == s21.shape
    v = np.abs(s11) > 0
    ph = np.angle(np.mean(s21[v] * np.conj(s11[v])))
    assert abs(ph - np.angle(POL_K["VH"])) < 0.02
    f1 = _imp(prod, tmp_path / "a", azlks=2, rglks=4, block_lines=20)
    f2 = _imp(prod, tmp_path / "b", azlks=2, rglks=4, block_lines=10, max_workers=2)
    a, b = _read(os.path.join(f1, "C11.tif")), _read(os.path.join(f2, "C11.tif"))
    assert a.shape == b.shape and np.allclose(a, b, equal_nan=True)
    from polsartools.meta.sidecar import read_meta
    meta, _ = read_meta(f1)
    assert meta["index_map"]["rows"] == a.shape[0] and meta["index_map"]["cols"] == a.shape[1]


def test_gdal_fallback_same_as_memmap(prod, tmp_path):
    from polsartools.sensors.s1_slc import _memmap_params
    from polsartools.sensors import s1_meta as M
    info2 = make_s1_product(str(tmp_path / "p"), broken_offsets=True)
    info2["eof"] = prod["eof"]
    files = M.find_s1_files(info2["safe"])
    a = M.read_annotation(files["swaths"]["IW1"]["VV"]["ann"])
    assert _memmap_params(a, files["swaths"]["IW1"]["VV"]["tiff"])[0] is False
    f1 = _imp(prod, tmp_path / "m", azlks=2, rglks=2)
    f2 = _imp(info2, tmp_path / "g", azlks=2, rglks=2)
    assert np.allclose(_read(os.path.join(f1, "C11.tif")), _read(os.path.join(f2, "C11.tif")), equal_nan=True)


def test_swath_burst_selection_and_clip(prod, tmp_path):
    from polsartools.meta.sidecar import read_meta
    f = _imp(prod, tmp_path / "s", azlks=1, rglks=1, swaths=["IW2"], bursts=[2])
    c = _read(os.path.join(f, "C11.tif"))
    meta, _ = read_meta(f)
    assert meta["source"]["swaths"] == ["IW2"] and meta["source"]["bursts"] == {"IW2": [2]}
    assert c.shape[1] < NS and c.shape[0] <= LPB
    truth, _ = _truth_on_grid(f)
    m = np.isfinite(c)
    assert np.corrcoef(c[m], truth[m])[0, 1] > 0.99
    # clip: bbox around the scene centre, crop and mask
    from polsartools.tests.s1_synthetic import LAT_C, LON_C
    bb = (LON_C - 0.003, LAT_C - 0.002, LON_C + 0.003, LAT_C + 0.002)
    fc = _imp(prod, tmp_path / "c", azlks=1, rglks=1, clip=bb)
    fm = _imp(prod, tmp_path / "m", azlks=1, rglks=1, clip=bb, clip_mode="mask")
    full = _imp(prod, tmp_path / "f", azlks=1, rglks=1)
    a, b, F = _read(os.path.join(fc, "C11.tif")), _read(os.path.join(fm, "C11.tif")), _read(os.path.join(full, "C11.tif"))
    assert a.shape == b.shape and a.shape[0] < F.shape[0] and a.shape[1] < F.shape[1]
    w = read_meta(fc)[0]["radar_grid"]["merged_window"]
    assert np.allclose(a, F[w["row0"]:w["row0"] + w["rows"], w["col0"]:w["col0"] + w["cols"]], equal_nan=True)
    assert np.isnan(b).sum() > np.isnan(a).sum() + 100 and np.isfinite(b).sum() > 100
    truth, _ = _truth_on_grid(fc)
    m = np.isfinite(a)
    assert np.corrcoef(a[m], truth[m])[0, 1] > 0.99
    with pytest.raises(ValueError, match="outside"):
        _imp(prod, tmp_path / "x", clip=(10.0, 10.0, 10.1, 10.1))


def test_orbit_download_chain(prod, tmp_path, monkeypatch):
    from polsartools.sensors import s1_meta as M
    files = M.find_s1_files(prod["safe"])
    ann = M.read_annotation(files["swaths"]["IW2"]["VV"]["ann"])
    name = prod["eof_name"]
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as z:
        z.writestr(name, prod["eof_bytes"])
    calls = []

    def fake(url, timeout):
        calls.append(url)
        if "githubusercontent" in url:
            if url.endswith("index.csv"):
                return (name + ".zip\n").encode()
            return zbuf.getvalue()
        raise OSError("blocked")

    monkeypatch.setattr(M, "_http_get", fake)
    o, info = M.make_orbit(ann, "auto", str(tmp_path / "c1"), verbose=False)
    assert info["kind"] == "POEORB" and info["source"] == "s1orbits_github"
    assert info["eof_minus_annotation_m"]["max"] > 3                      # annotation orbit is 5.4 m off
    assert os.path.isfile(os.path.join(str(tmp_path / "c1"), name))
    # cached: no download the second time
    calls.clear()
    o, info = M.make_orbit(ann, "auto", str(tmp_path / "c1"), verbose=False)
    assert info["source"] == "local" and not calls

    # GitHub down -> ASF open bucket
    def fake2(url, timeout):
        if "s3.us-west-2" in url and "list-type" in url:
            return (f"<ListBucketResult><Key>AUX_POEORB/{name}</Key></ListBucketResult>").encode() \
                if "POEORB" in url else b"<ListBucketResult></ListBucketResult>"
        if "s3.us-west-2" in url:
            return prod["eof_bytes"]
        raise OSError("blocked")

    monkeypatch.setattr(M, "_http_get", fake2)
    o, info = M.make_orbit(ann, "auto", str(tmp_path / "c2"), verbose=False)
    assert info["source"] == "asf_s3" and info["kind"] == "POEORB"

    # everything down -> annotation orbit with a warning, the import still works
    monkeypatch.setattr(M, "_http_get", lambda url, timeout: (_ for _ in ()).throw(OSError("offline")))
    with pytest.warns(UserWarning, match="annotation orbit"):
        o, info = M.make_orbit(ann, "auto", str(tmp_path / "c3"), verbose=False)
    assert info["kind"] == "annotation" and info["errors"]
    with pytest.warns(UserWarning):
        f = _imp(prod, tmp_path / "o", orbit="auto", orbit_dir=str(tmp_path / "c4"), azlks=2, rglks=2)
    from polsartools.meta.sidecar import read_meta
    assert read_meta(f)[0]["source"]["orbit"]["kind"] == "annotation"


def test_noise_balance_fixes_mis_scaled_noise_luts(tmp_path):
    """IW1 / IW3 noise XMLs 0.8x / 1.25x the true noise: noise_balance fits k = 1.25 / 0.8 on the
    cross-pol channel (low SNR) and C22 is back on the truth; default (off) leaves the steps."""
    from polsartools.meta.sidecar import read_meta
    info = make_s1_product(str(tmp_path / "p"), noise_xml_scale={"IW1": 0.8, "IW3": 1.25})
    info["eof"] = None
    kw = dict(orbit="annotation", azlks=1, rglks=1)
    f0 = _imp(info, tmp_path / "off", **kw)
    f1 = _imp(info, tmp_path / "on", noise_balance={"chunk": 2, "max_snr": 5.0}, **kw)   # small synthetic overlap
    fits = read_meta(f1)[0]["calibration"]["noise_balance"]["fits"]
    assert abs(fits["VH"]["IW1"]["k"] - 1.25) < 0.05 and abs(fits["VH"]["IW3"]["k"] - 0.8) < 0.04
    assert fits["VH"]["IW1"]["applied"] and fits["VH"]["IW2"]["reference"]
    assert not fits["VV"]["IW1"].get("applied")           # co-pol: high SNR, not fitted / not applied
    assert read_meta(f0)[0]["calibration"]["noise_balance"] is None
    truth, meta = _truth_on_grid(f1)
    cols = meta["source"]["swath_columns"]
    for f, tol_ok in ((f0, False), (f1, True)):
        c22 = _read(os.path.join(f, "C22.tif"))
        err = []
        for s_ in ("IW1", "IW3"):
            a, b = cols[s_]
            sl = (slice(22, -22), slice(a + 5, b - 5))
            m = np.isfinite(c22[sl])
            err.append(abs(10 * np.log10(c22[sl][m].mean() / (0.25 * truth[sl][m].mean()))))
        assert (max(err) < 0.15) == tol_ok, (tol_ok, err)


def test_geolocation_check(prod, tmp_path):
    from polsartools.sensors.s1_meta import check_s1_geolocation
    r = check_s1_geolocation(prod["safe"], orbit=prod["eof"], out_json=str(tmp_path / "c.json"), verbose=False)
    assert r["orbit_grid_residual"]["azimuth_m"]["rms"] < 0.1 and r["orbit_grid_residual"]["slant_range_m"]["rms"] < 0.1
    assert r["annotation_grid_residual"]["azimuth_m"]["rms"] > 1.0          # 5.4 m annotation orbit error
    assert os.path.isfile(str(tmp_path / "c.json"))


def test_geocode_over_terrain_matches_truth(prod, tmp_path):
    import polsartools as pst
    from pyproj import Transformer
    f = _imp(prod, tmp_path / "o", azlks=1, rglks=2)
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
    print(f"S1 geocode: hill DEM n {n} level {level:+.4f} dB corr {corr:.4f}; flat DEM corr {corr0:.4f}")
    assert n > 5000 and abs(level) < 0.1 and corr > 0.9
    assert corr0 < corr - 0.05
