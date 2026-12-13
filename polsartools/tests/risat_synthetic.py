"""Synthetic RISAT-1 FRS-1 compact-pol L1 SLC (NRSC CEOS layout) for the tests.

Same files, record types, byte positions and prefix words as the real product 163791211
(San Francisco, 2016-08-09): BAND_META.txt, <id>_<pol>_L1_SlantRange_grid.txt, scene_<pol>/
lea_01.001 (dataset summary + INERTIAL platform position with GMHA), dat_01.001 (16252-byte header
record, records = 12-byte header + 180-byte prefix + big-endian CI*4). Like the real product,
BAND_META says LineTimeDirectionIndicator=DECREASE and SensorOrientation=LEFT while the image is
right-looking with time increasing down the lines, SceneStartTime / prefix times are 0.882 s
after the zero-Doppler time, and the grid / prefix lat/lon are on the terrain.
"""
from __future__ import annotations

import os
import struct

import numpy as np

C = 299792458.0
WE = 7.2921158553e-5
WAVELENGTH = 0.056036
FS = 83.3e6
DR = 1.79896            # prefix spacing of the real product (not c / 2 fs)
PRF = 3009.4375
LAT_C, LON_C = 37.70, -122.45
K_DB = {"RH": 72.781, "RV": 69.911}
INC_C = 38.19869
GMHA0 = 348.930696
DATE = (2016, 8, 9)
DOY = 222
T_C = 7425.0              # zero-Doppler scene centre, seconds of day
RAW_OFFSET = 0.882
POL_K = {"RH": 1.0, "RV": 0.5 * np.exp(0.3j)}
HILL_C = (LAT_C + 0.0005, LON_C + 0.004)


def _rec(seq, s1, t, s2, s3, body_len):
    return bytearray(struct.pack(">IBBBBI", seq, s1, t, s2, s3, body_len) + b" " * (body_len - 12))


def _put(buf, a, b, text):
    w = b - a + 1
    t = str(text).rjust(w)
    if len(t) > w:
        raise ValueError(f"{text!r} does not fit {a}-{b}")
    buf[a - 1:b] = t.encode("ascii")


def orbit_ecef(t):
    """Circular 540 km orbit, ascending (heading ~347 deg), nadir ~4.3 deg west of the scene."""
    from polsartools.geocoding.body import EARTH
    rs = EARTH.a + 540e3
    w = np.sqrt(3.986004418e14 / rs ** 3)
    lat0, lon0 = np.radians(LAT_C - 0.6), np.radians(LON_C - 4.25)
    p0 = np.array([np.cos(lat0) * np.cos(lon0), np.cos(lat0) * np.sin(lon0), np.sin(lat0)])
    east = np.array([-np.sin(lon0), np.cos(lon0), 0.0])
    north = np.cross(p0, east)
    hd = np.radians(347.5)
    u = np.cos(hd) * north + np.sin(hd) * east
    P, V = [], []
    for ti in np.atleast_1d(t):
        a = w * (ti - T_C)
        r = rs * (p0 * np.cos(a) + u * np.sin(a))
        v = rs * w * (-p0 * np.sin(a) + u * np.cos(a))
        th = WE * (ti - T_C)
        Rz = np.array([[np.cos(th), np.sin(th), 0], [-np.sin(th), np.cos(th), 0], [0, 0, 1]])
        re = Rz @ r
        P.append(re)
        V.append(Rz @ v - np.cross([0, 0, WE], re))
    return np.array(P), np.array(V)


def to_inertial(t, P, V, t_ref, gmha_deg):
    th = np.radians(gmha_deg) + WE * (np.asarray(t) - t_ref)
    c, s = np.cos(th), np.sin(th)
    Vr = V + np.cross([0, 0, WE], P)                     # inertial velocity in Earth-fixed axes
    Pi = np.stack([c * P[:, 0] - s * P[:, 1], s * P[:, 0] + c * P[:, 1], P[:, 2]], 1)
    Vi = np.stack([c * Vr[:, 0] - s * Vr[:, 1], s * Vr[:, 0] + c * Vr[:, 1], Vr[:, 2]], 1)
    return Pi, Vi


def pattern(lat, lon):
    e = (lon - LON_C) * np.cos(np.radians(LAT_C)) * 111320.0
    n = (lat - LAT_C) * 110540.0
    return 0.05 * (1.0 + 0.8 * np.sin(2 * np.pi * e / 120.0) * np.cos(2 * np.pi * n / 180.0))


def hill(lat, lon, h0=-30.0, amp=150.0, sigma_m=300.0):
    e = (lon - HILL_C[1]) * np.cos(np.radians(LAT_C)) * 111320.0
    n = (lat - HILL_C[0]) * 110540.0
    return h0 + amp * np.exp(-(e * e + n * n) / (2 * sigma_m ** 2))


def write_dem(path, fn, step=0.00005):
    from osgeo import gdal, osr
    w, s_, e, n = LON_C - 0.03, LAT_C - 0.03, LON_C + 0.04, LAT_C + 0.03
    lon = np.arange(w, e, step) + step / 2
    lat = np.arange(n, s_, -step) - step / 2
    LO, LA = np.meshgrid(lon, lat)
    ds = gdal.GetDriverByName("GTiff").Create(path, lon.size, lat.size, 1, gdal.GDT_Float32)
    ds.SetGeoTransform((w, step, 0, n, 0, -step))
    sr = osr.SpatialReference()
    sr.ImportFromEPSG(4326)
    ds.SetProjection(sr.ExportToWkt())
    ds.GetRasterBand(1).WriteArray(fn(LA, LO).astype(np.float32))
    ds = None
    return path


def _truth_geometry(nl, npx, near):
    from polsartools.geocoding.geometry import SARGeometry
    from polsartools.geocoding.orbit import Orbit
    from polsartools.geocoding.rangedoppler import geo2rdr
    # zero-Doppler time / range of the scene centre on a long orbit, then 15 vectors (0.36 s) around it
    tl = T_C + 10.0 * (np.arange(41) - 20)
    Pl, Vl = orbit_ecef(tl)
    gl = SARGeometry(Orbit(np.datetime64("2016-08-09", "ns"), tl, Pl, Vl), float(tl[0]), 1.0, 0.0, 1.0,
                     500, 10 ** 8, WAVELENGTH, "right")
    o = geo2rdr(gl, np.array([[LAT_C]]), np.array([[LON_C]]), np.array([[0.0]]))
    tc = float(o["t"][0, 0])
    ts = tc - 1.1 + 0.36 * np.arange(15)
    P, V = orbit_ecef(ts)
    orb = Orbit(np.datetime64("2016-08-09", "ns"), ts, P, V)
    near = near or float(o["R"][0, 0]) - 0.5 * npx * DR
    t0 = tc - 0.5 * (nl - 1) / PRF
    return SARGeometry(orb, t0, 1.0 / PRF, near, DR, nl, npx, WAVELENGTH, "right"), ts, P, V


def _ellipsoid_incidence(geom, lat, lon, h):
    S, _, _ = geom.orbit.interpolate(geom.line_to_time(np.full(lat.size, 0.5 * (geom.n_lines - 1))))
    X = np.stack(geom.body.llh_to_xyz(lat.ravel(), lon.ravel(), h.ravel()), -1)
    la, lo = np.radians(lat.ravel()), np.radians(lon.ravel())
    n = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    los = S - X
    los /= np.linalg.norm(los, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.sum(los * n, 1))).reshape(lat.shape)


def make_risat_product(out_dir, nl=640, npx=480, height=hill, product_id="999999999", near=None,
                       with_gmha=True):
    """Write the product; returns dict(geom, truth fn, ...)."""
    from polsartools.geocoding.rangedoppler import rdr2geo
    from polsartools.sensors.risat_meta import grid_interp
    os.makedirs(out_dir, exist_ok=True)
    geom, ts, P, V = _truth_geometry(nl, npx, near)
    Pi, Vi = to_inertial(ts, P, V, ts[0], GMHA0)

    def terrain(L, Pp):
        if callable(height):
            h = np.zeros(np.shape(L))
            for _ in range(5):
                la, lo, _ = rdr2geo(geom, L, Pp, h)
                h = height(la, lo)
        else:
            h = np.full(np.shape(L), float(height))
        la, lo, _ = rdr2geo(geom, L, Pp, h)
        return la, lo, h

    # --- grid every 32 lines / pixels (extends past the image, as the real one)
    step = 32
    gr, gc = nl // step + 2, npx // step + 2
    GL, GP = np.meshgrid(np.arange(gr) * step, np.arange(gc) * step, indexing="ij")
    glat, glon, gh = terrain(GL.astype(float), GP.astype(float))
    ginc = _ellipsoid_incidence(geom, glat, glon, gh)
    gR = geom.pixel_to_range(GP)
    for pol in ("RH", "RV"):
        with open(os.path.join(out_dir, f"{product_id}_{pol}_L1_SlantRange_grid.txt"), "w") as f:
            f.write(f"#Number of Records in Grid: {gr}\n#Number of Samples in Grid: {gc}\n"
                    f"#Grid Interval in Scan Direction: {step}\n#Grid Interval in Pix Direction: {step}\n"
                    "#  Latitude  Longitude Slant_Range Incidence_Angle\n")
            for a, b, c, d in zip(glat.ravel(), glon.ravel(), gR.ravel(), ginc.ravel()):
                f.write(f" {a:.6f} {b:.6f} {c:.6f} {d:.6f} \n")

    # --- image truth
    L, Pp = np.meshgrid(np.arange(nl, dtype=float), np.arange(npx, dtype=float), indexing="ij")
    lat, lon, h = terrain(L, Pp)
    inc = grid_interp(ginc, step, step, L, Pp)
    w = np.sin(np.radians(inc)) / np.sin(np.radians(INC_C))
    sig = pattern(lat, lon)
    rng = np.random.default_rng(3)
    ph = rng.uniform(-np.pi, np.pi, sig.shape)

    # --- BAND_META
    def hms(t):
        hh, r = divmod(t, 3600)
        mm, ss = divmod(r, 60)
        return f"09-AUG-2016 {int(hh):02d}:{int(mm):02d}:{ss:06.3f}"
    t_mid = geom.line_to_time(0.5 * (nl - 1))
    corners = {"UL": (lat[0, 0], lon[0, 0]), "UR": (lat[0, -1], lon[0, -1]), "LR": (lat[-1, -1], lon[-1, -1]),
               "LL": (lat[-1, 0], lon[-1, 0])}
    bm = {"ProductID": product_id, "SatID": "RISAT-1", "Sensor": "SAR", "DateOfPass": "09-AUG-2016",
          "BytesPerPixel": 4, "ProductType": "L1-SLANT-RANGE", "ImageFormat": "CEOS", "ProcessingLevel": "SLC",
          "NoScans": nl, "NoPixels": npx,
          "SceneStartTime": hms(geom.first_line_time + RAW_OFFSET), "SceneCenterTime": hms(t_mid),
          "SceneEndTime": hms(geom.last_line_time), "IncidenceAngle": INC_C, "ImagingMode": "FRS1",
          "NoOfPolarizations": 2, "TxRxPol1": "RV", "TxRxPol2": "RH", "Node": "ASCENDING",
          "SensorOrientation": "LEFT", "PRFBeamNumber1": PRF, "LineTimeDirectionIndicator": "DECREASE",
          "PixelTimeDirectionIndicator": "INCREASE", "Calibration_Constant_RV": K_DB["RV"],
          "Calibration_Constant_RH": K_DB["RH"], "SceneCenterLat": f"{LAT_C:.6f}", "SceneCenterLon": f"{LON_C:.6f}"}
    for k, (a, b) in corners.items():
        bm[f"Prod{k}Lat"], bm[f"Prod{k}Lon"] = f"{a:.6f}", f"{b:.6f}"
    with open(os.path.join(out_dir, "BAND_META.txt"), "w") as f:
        for k, v in bm.items():
            f.write(f"{k}={v}\n")

    # --- leader
    led = bytearray()
    led += _rec(1, 63, 192, 18, 18, 720)
    ds = _rec(2, 18, 10, 18, 20, 4096)
    _put(ds, 21, 52, "RISAT1L1FRS1ST  " + product_id)
    _put(ds, 397, 412, "RISAT-1")
    _put(ds, 413, 444, "RISAT-1-C -FRS1-RH")
    _put(ds, 501, 516, f"{WAVELENGTH:.9f}")
    _put(ds, 711, 726, f"{FS:.7f}")
    led += ds
    for seq, t, ln in ((3, 60, 1620), (4, 70, 2000), (5, 70, 2000), (6, 120, 2000)):   # as the real leader
        led += _rec(seq, 18, t, 18, 20, ln)
    pp = _rec(7, 18, 30, 18, 20, 386 + 132 * 15 + 200)
    _put(pp, 141, 144, 15)
    _put(pp, 145, 148, 16)
    _put(pp, 149, 152, DATE[1])
    _put(pp, 153, 156, DATE[2])
    _put(pp, 157, 160, DOY)
    _put(pp, 161, 182, f"{ts[0]:.15f}")
    _put(pp, 183, 204, "0.360000000000000")
    pp[204:268] = "INERTIAL".ljust(64).encode()
    _put(pp, 269, 290, f"{GMHA0:.15f}" if with_gmha else "")
    for i in range(15):
        for k, v in enumerate(np.r_[Pi[i], Vi[i]]):
            a = 387 + 132 * i + 22 * k
            _put(pp, a, a + 21, f"{v:.13f}"[:22])
    led += pp
    for seq, t, ln in ((8, 40, 2461), (9, 50, 9860), (10, 51, 9000)):
        led += _rec(seq, 18, t, 18, 20, ln)

    # --- per-pol files
    hdr_len, prefix = 16252, 180
    rec_len = 12 + prefix + 4 * npx
    raw_t0 = geom.first_line_time + RAW_OFFSET
    L3, P3 = np.meshgrid(np.arange(nl, dtype=float), np.array([0.0, (npx - 1) / 2, npx - 1.0]), indexing="ij")
    clat, clon, _ = terrain(L3, P3)
    for pol in ("RH", "RV"):
        sd = os.path.join(out_dir, f"scene_{pol}")
        os.makedirs(sd, exist_ok=True)
        with open(os.path.join(sd, "lea_01.001"), "wb") as f:
            f.write(bytes(led))
        for name in ("vdf_dat.001", "nul_vdf.001"):
            with open(os.path.join(sd, name), "wb") as f:
                f.write(bytes(_rec(1, 192, 192, 18, 18, 360)))
        amp = np.abs(POL_K[pol]) * np.sqrt(sig * 10 ** (K_DB[pol] / 10) / w)
        z = amp * np.exp(1j * (ph + np.angle(POL_K[pol])))
        iq = np.empty((nl, npx, 2), ">i2")
        iq[..., 0] = np.clip(np.round(z.real), -32767, 32767)
        iq[..., 1] = np.clip(np.round(z.imag), -32767, 32767)
        fd = _rec(1, 63, 192, 18, 18, hdr_len)
        _put(fd, 181, 186, nl)
        _put(fd, 187, 192, rec_len)
        _put(fd, 217, 220, 16)
        _put(fd, 221, 224, 2)
        _put(fd, 225, 228, 4)
        _put(fd, 237, 244, nl)
        _put(fd, 249, 256, npx)
        _put(fd, 277, 280, prefix)
        _put(fd, 281, 288, 4 * npx)
        fd[400:428] = "COMPLEX INTEGER*4".ljust(28).encode()
        fd[428:432] = b"CI*4"
        with open(os.path.join(sd, "dat_01.001"), "wb") as f:
            f.write(bytes(fd))
            for k in range(nl):
                I = [0] * 48
                F = {}
                I[0], I[2], I[3] = k + 2, rec_len, k + 1
                I[9], I[10] = DATE[0], DOY
                F[11] = 1e3 * k / PRF
                F[14] = PRF
                I[15] = int(round(raw_t0 * 1e3))
                F[16], F[17], F[18] = (geom.pixel_to_range(0), geom.pixel_to_range((npx - 1) / 2),
                                       geom.pixel_to_range(npx - 1))
                F[22], F[23], F[24] = 2845.67, 2786.59, 2727.51
                for j in range(3):
                    I[33 + j] = int(round(clat[k, j] * 1e6))
                    I[36 + j] = int(round(clon[k, j] * 1e6))
                words = bytearray(struct.pack(">48i", *I))
                for i, v in F.items():
                    words[4 * i:4 * i + 4] = struct.pack(">f", v)
                words[4:8] = struct.pack(">BBBB", 50, 11, 18, 20)
                rec = bytes(words) + b"\0" * (12 + prefix - len(words))
                f.write(rec + iq[k].tobytes())
    return {"geom": geom, "pattern": pattern, "sigma0": sig, "w": w, "inc": inc, "pol_k": POL_K,
            "orbit_t": ts, "orbit_P": P, "orbit_V": V}
