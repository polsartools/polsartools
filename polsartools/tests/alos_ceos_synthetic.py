"""Synthetic JAXA CEOS L1.1 ScanSAR product (ALOS-2 WBD layout) for the tests.

Same file names, record types, byte positions and binary prefix fields as the real product
ALOS2585533150-250327-WBDR1.1__D (LED: dataset summary / platform position / radiometric /
data quality; IMG: 720-byte descriptor + records with a 544-byte prefix and big-endian C*8 samples),
but small (3 sub-swaths of a few hundred lines and pixels) and with a known ground pattern, so the
geocoded mosaic can be compared with the truth at every map pixel.
"""
from __future__ import annotations

import os
import struct

import numpy as np

C = 299792458.0
WE = 7.2921158553e-5
WAVELENGTH = 0.2424525
FS = 17.465266e6
DR = C / (2 * FS)
CF_DB = -83.0
SCENE = "ALOS2999999999-250327-WBDR1.1__D"
DATE = (2025, 3, 27)
DOY = 86
LAT_C, LON_C = 23.5, 89.6


def _rec(seq, s1, t, s2, s3, body_len):
    return bytearray(struct.pack(">IBBBBI", seq, s1, t, s2, s3, body_len) + b" " * (body_len - 12))


def _put(buf, a, b, text, right=True):
    w = b - a + 1
    t = str(text)
    t = t.rjust(w) if right else t.ljust(w)
    if len(t) > w:
        raise ValueError(f"{text!r} does not fit {a}-{b}")
    buf[a - 1:b] = t.encode("ascii")


def orbit_vectors(t_c=21650.0, n=28, dt=60.0):
    """Circular orbit (628 km) over the scene centre, descending, as Earth-fixed state vectors."""
    from polsartools.geocoding.body import EARTH
    rs = EARTH.a + 628e3
    mu = 3.986004418e14
    w = np.sqrt(mu / rs ** 3)
    # nadir 3.2 deg east of the scene centre (right-looking, descending -> looks west)
    lat0, lon0 = np.radians(LAT_C - 0.875), np.radians(LON_C + 3.38)
    p0 = np.array([np.cos(lat0) * np.cos(lon0), np.cos(lat0) * np.sin(lon0), np.sin(lat0)])
    east = np.array([-np.sin(lon0), np.cos(lon0), 0.0])
    north = np.cross(p0, east)
    hd = np.radians(192.0)                              # heading (south-south-west)
    u = np.cos(hd) * north + np.sin(hd) * east
    t = t_c + dt * (np.arange(n) - n // 2)
    out = []
    for ti in t:
        a = w * (ti - t_c)
        r = rs * (p0 * np.cos(a) + u * np.sin(a))
        v = rs * w * (-p0 * np.sin(a) + u * np.cos(a))
        th = WE * (ti - t_c)
        Rz = np.array([[np.cos(th), np.sin(th), 0], [-np.sin(th), np.cos(th), 0], [0, 0, 1]])
        re = Rz @ r
        ve = Rz @ v - np.cross([0, 0, WE], re)
        out.append(np.r_[re, ve])
    return t, np.array(out)


def pattern(lat, lon):
    """Ground truth sigma0 (linear) on the ground: smooth, ~300-450 m wavelengths."""
    e = (lon - LON_C) * np.cos(np.radians(LAT_C)) * 111320.0
    n = (lat - LAT_C) * 110540.0
    return 0.05 * (1.0 + 0.8 * np.sin(2 * np.pi * e / 300.0) * np.cos(2 * np.pi * n / 450.0))


SWATHS = [  # (id, near range, n_pixels, prf, start offset s, n_lines)
    (1, 730000.0, 300, 2661.847, 0.0000, 480),
    (2, 732300.0, 300, 3314.512, -0.0060, 600),
    (3, 734600.0, 300, 2406.568, -0.0120, 440),
]


def write_leader(path, t_sv, sv, doppler=None, geo_poly=None):
    """doppler: (c0 Hz, c1 Hz/km of 2R) in the dataset summary; geo_poly: PALSAR-1 facility record 11."""
    recs = []
    fd = _rec(1, 11, 192, 18, 18, 720)
    _put(fd, 17, 28, "CEOS-SAR", right=False)
    recs.append(fd)
    ds = _rec(2, 18, 10, 18, 20, 4096)
    _put(ds, 21, 52, SCENE[:21], right=False)
    _put(ds, 69, 100, "20250327060050000", right=False)
    _put(ds, 165, 180, "GRS80", right=False)
    _put(ds, 181, 196, "6378.1370000")
    _put(ds, 197, 212, "6356.7523141")
    _put(ds, 397, 412, "ALOS2", right=False)
    _put(ds, 413, 444, "ALOS2 -L -0815-", right=False)
    _put(ds, 501, 516, f"{WAVELENGTH:.9f}")
    _put(ds, 711, 726, f"{FS / 1e6:.7f}")
    _put(ds, 935, 950, f"{2406567.97:.7f}")
    _put(ds, 1095, 1110, "1.1", right=False)
    _put(ds, 1535, 1550, "DESCEND")
    _put(ds, 1687, 1702, "3.0140454")
    _put(ds, 1703, 1718, f"{DR:.7f}")
    if doppler is not None:
        _put(ds, 1735, 1750, f"{doppler[0]:.7f}")
        _put(ds, 1751, 1766, f"{doppler[1]:.7f}")
    recs.append(ds)
    pp = _rec(3, 18, 30, 18, 20, 387 - 1 + 132 * len(t_sv) + 100)
    _put(pp, 141, 144, len(t_sv))
    _put(pp, 145, 148, DATE[0])
    _put(pp, 149, 152, DATE[1])
    _put(pp, 153, 156, DATE[2])
    _put(pp, 157, 160, DOY)
    _put(pp, 161, 182, f"{t_sv[0]:22.15E}")
    _put(pp, 183, 204, f"{t_sv[1] - t_sv[0]:22.15E}")
    _put(pp, 205, 268, "ECR", right=False)
    for i, row in enumerate(sv):
        for k in range(6):
            a = 387 + 132 * i + 22 * k
            _put(pp, a, a + 21, f"{row[k]:22.15E}")
    recs.append(pp)
    at = _rec(4, 18, 40, 18, 20, 200)
    recs.append(at)
    rad = _rec(5, 18, 50, 18, 20, 200)
    _put(rad, 13, 16, 1)
    _put(rad, 17, 20, 1)
    _put(rad, 21, 36, f"{CF_DB:.7f}")
    recs.append(rad)
    dq = _rec(6, 18, 60, 18, 20, 400)
    _put(dq, 95, 110, "-29.2000000")
    recs.append(dq)
    if geo_poly is not None:            # PALSAR-1: length field 1024, actual 5000 bytes to the end of file
        fr = _rec(7, 18, 200, 18, 70, 1024)
        body = " " * 400 + "".join(f"{v:20.10E}" for v in
                                   list(geo_poly["lat"]) + list(geo_poly["lon"]) + [geo_poly["pixel0"], geo_poly["line0"]])
        fr = bytearray(bytes(fr[:12]) + body.encode("ascii").ljust(5000 - 12))
        recs.append(fr)
    with open(path, "wb") as f:
        for r in recs:
            f.write(bytes(r))


def write_img(path, nl, npx, prf, t0, near, lat, lon, data, swath, pol, tag_ppm=0.0, prefix=544, range_cm=False,
              alos1=False):
    """prefix 544 (PALSAR-2) or 800 (PALSAR-3); range_cm: integer slant range in cm (PALSAR-3)."""
    reclen = prefix + 8 * npx
    fd = _rec(1, 50, 192, 18, 18, 720)
    _put(fd, 17, 28, "CEOS-SAR", right=False)
    _put(fd, 181, 186, nl)
    _put(fd, 187, 192, reclen)
    _put(fd, 217, 220, 32)       # bits per sample
    _put(fd, 221, 224, 2)        # samples per data group
    _put(fd, 225, 228, 8)        # bytes per data group
    _put(fd, 233, 236, 1)        # SAR channels in this file
    _put(fd, 237, 244, nl)
    _put(fd, 245, 248, 0)
    _put(fd, 249, 256, npx)
    _put(fd, 257, 260, 0)
    _put(fd, 277, 280, prefix)
    _put(fd, 281, 288, 8 * npx)
    _put(fd, 289, 292, 0)
    _put(fd, 401, 428, "COMPLEX*8", right=False)
    _put(fd, 429, 432, "C*8", right=False)
    tx, rx = {"H": 0, "V": 1}[pol[0]], {"H": 0, "V": 1}[pol[1]]
    with open(path, "wb") as f:
        f.write(bytes(fd))
        for k in range(nl):
            t = t0 + k / prf * (1 + 1e-6 * tag_ppm)   # record tag (the image lines are at 1/PRF)
            us = int(round(t * 1e6))
            p = bytearray(prefix)
            struct.pack_into(">IBBBBI", p, 0, k + 2, 50, 10, 18, 20, reclen)
            struct.pack_into(">i", p, 12, k + 1)
            struct.pack_into(">i", p, 24, npx)
            struct.pack_into(">iii", p, 36, DATE[0], DOY, us // 1000)
            struct.pack_into(">hh", p, 48, 2, 0)
            struct.pack_into(">hh", p, 52, tx, rx)
            struct.pack_into(">ii", p, 56, int(round(prf * 1000)), swath)
            if alos1:            # PALSAR-1: milliseconds only, integer metres, no window position
                struct.pack_into(">iii", p, 36, DATE[0], DOY, int(np.floor(t * 1e3)))
                struct.pack_into(">i", p, 116, int(near))
            else:
                struct.pack_into(">q", p, 84, us)
                struct.pack_into(">ii", p, 116, int(round(near * 100)) if range_cm else int(near),
                                 int(round(near / (C / 2) * 1e9)))
            mid = (npx - 1) // 2
            for j, c in enumerate(() if lat is None else (0, mid, npx - 1)):
                struct.pack_into(">i", p, 192 + 4 * j, int(round(lat[k, c] * 1e6)))
                struct.pack_into(">i", p, 204 + 4 * j, int(round(lon[k, c] * 1e6)))
            row = np.empty(2 * npx, ">f4")
            row[0::2] = data[k].real
            row[1::2] = data[k].imag
            f.write(bytes(p))
            f.write(row.tobytes())


def _fit_geo_poly(lat, lon):
    """25-term (pixel, line) polynomial of the PALSAR-1 leader, fitted to the h = 0 grid."""
    nl, npx = lat.shape
    P0, L0 = (npx - 1) / 2.0, (nl - 1) / 2.0
    L, P = np.meshgrid(np.arange(0, nl, 4), np.arange(0, npx, 4), indexing="ij")
    p, q = (P.ravel() - P0) / npx, (L.ravel() - L0) / nl
    M = np.stack([p ** (4 - i) * q ** (4 - j) for i in range(5) for j in range(5)], 1)
    scale = np.array([npx ** (4 - i) * nl ** (4 - j) for i in range(5) for j in range(5)], float)
    out = {"pixel0": P0, "line0": L0}
    for k, a in (("lat", lat), ("lon", lon)):
        c, *_ = np.linalg.lstsq(M, a[L.ravel(), P.ravel()], rcond=None)
        out[k] = c / scale
    return out


HILL_C = (23.585, 89.615)   # inside the default sub-swaths


def hill(lat, lon, h0=40.0, amp=300.0, sigma_m=900.0):
    """Ellipsoidal height of a Gaussian hill in the scene (for terrain tests)."""
    e = (lon - HILL_C[1]) * np.cos(np.radians(LAT_C)) * 111320.0
    n = (lat - HILL_C[0]) * 110540.0
    return h0 + amp * np.exp(-(e * e + n * n) / (2 * sigma_m ** 2))


def write_dem(path, fn, bounds=(LON_C - 0.15, LAT_C - 0.02, LON_C + 0.15, LAT_C + 0.18), step=0.0002):
    from osgeo import gdal, osr
    w, s_, e, n = bounds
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


def make_alos2_scansar(out_dir, swaths=SWATHS, gains_db=None, zero_lines=None, height=0.0, tag_ppm=None,
                       scene=SCENE, pols=("HH", "HV"), stripmap=False, cal_offset_db=0.0, alos4=False,
                       alos1=False, doppler=None):
    """Write the product; returns dict with the truth function and the per-swath geometry.

    height: constant ellipsoidal height, or a callable (lat, lon) -> height (terrain).
    tag_ppm: {swath: ppm} record time tags advancing at (1 + ppm 1e-6) / PRF, as on the real WBD scene
    (radar PRI vs the PRF field) while the image lines and corner coordinates follow 1/PRF.
    stripmap: one IMG per polarisation without the -F<n> suffix (FBD/HBQ layout); the swath ids
    are written as 0. cal_offset_db: DN scaled with CF + offset (-32 for the stripmap formula).
    pols: any of HH, HV, VH, VV; HV = VH = 0.3 e^{0.7i} HH, VV = 0.8 e^{0.2i} HH.
    alos1: PALSAR-1 layout (412-byte prefix, ms times, no corner coordinates in the records, the
    leader's geolocation polynomial instead). doppler: (c0 Hz, c1 Hz per km of 2R): the image is
    focused to that Doppler centroid (PALSAR-1 L1.1) and the leader carries the terms."""
    from polsartools.geocoding.body import EARTH
    from polsartools.geocoding.geometry import SARGeometry
    from polsartools.geocoding.orbit import Orbit
    from polsartools.geocoding.rangedoppler import rdr2geo
    os.makedirs(out_dir, exist_ok=True)
    t_sv, sv = orbit_vectors()
    led_path = os.path.join(out_dir, f"LED-{scene}")
    write_leader(led_path, t_sv, sv, doppler=doppler)
    for name in ("VOL", "TRL"):
        with open(os.path.join(out_dir, f"{name}-{scene}"), "wb") as f:
            f.write(bytes(_rec(1, 192, 192, 18, 18, 360)))
    orbit = Orbit(np.datetime64("2025-03-27", "ns"), t_sv, sv[:, :3], sv[:, 3:])
    gains_db = gains_db or {}
    zero_lines = zero_lines or {}
    rng = np.random.default_rng(1)
    info = {"swaths": {}}
    t_c = 21650.0
    for sid, near, npx, prf, toff, nl in swaths:
        t0 = t_c - 0.5 * nl / prf + toff
        dop = {} if doppler is None else {"doppler_t0": 2 * near / C,
                                          "doppler_coeffs": np.array([doppler[0], doppler[1] * 1e-3 * C])}
        geom = SARGeometry(orbit, t0, 1.0 / prf, near, DR, nl, npx, WAVELENGTH, "right", **dop)
        L, P = np.meshgrid(np.arange(nl), np.arange(npx), indexing="ij")
        if callable(height):
            h = np.zeros(L.shape)
            for _ in range(5):
                lat, lon, _ = rdr2geo(geom, L, P, h)
                h = height(lat, lon)
        else:
            lat, lon, _ = rdr2geo(geom, L, P, height)
        lat_e, lon_e = (lat, lon) if not callable(height) and height == 0 else rdr2geo(geom, L, P, 0.0)[:2]
        sig = pattern(lat, lon) * 10 ** (gains_db.get(sid, 0.0) / 10)
        amp = np.sqrt(sig / 10 ** ((CF_DB + cal_offset_db) / 10))
        ph = rng.uniform(-np.pi, np.pi, amp.shape)
        k_pol = {"HH": 1.0, "HV": 0.3 * np.exp(0.7j), "VH": 0.3 * np.exp(0.7j), "VV": 0.8 * np.exp(0.2j)}
        for pol in pols:
            d = (k_pol[pol] * amp * np.exp(1j * ph)).astype(np.complex64)
            for z in zero_lines.get(sid, ()):
                d[z] = 0
            name = f"IMG-{pol}-{scene}" + ("" if stripmap else f"-F{sid}")
            write_img(os.path.join(out_dir, name), nl, npx, prf, t0, near, None if alos1 else lat_e,
                      None if alos1 else lon_e, d, 0 if stripmap else sid, pol, (tag_ppm or {}).get(sid, 0.0),
                      prefix=800 if alos4 else (412 if alos1 else 544), range_cm=alos4, alos1=alos1)
        if alos1:
            write_leader(led_path, t_sv, sv, doppler=doppler, geo_poly=_fit_geo_poly(lat_e, lon_e))
        info["swaths"][sid] = {"t0": t0, "prf": prf, "near": near, "npx": npx, "nl": nl}
    info["pattern"] = pattern
    return info
