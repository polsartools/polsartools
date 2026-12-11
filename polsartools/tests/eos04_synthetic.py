"""Synthetic EOS-04 ScanSAR L1 product for tests (no real EOS-04 data is shipped).

Layout follows what ``sensors/eos04.py`` reads: product.xml (swathTiming/burstList,
orbit state vectors, GeolocationGrid tie points), BAND_META.txt and
scene_<POL>/imagery_<POL>_b<k>.tif (int16 I/Q, gapped bursts, GeoTIFF GCPs).

Pixel values encode their own exact mosaic position, so a test can check where every
sample ends up:  I = 10 * row_exact + 100,  Q = 10 * col_exact + 100.
The orbit is an inclined circular orbit (529 km) rotated into an Earth-fixed frame.
"""
from __future__ import annotations

import datetime as dt
import os

import numpy as np

T0 = dt.datetime(2024, 3, 15, 5, 10, 0, tzinfo=dt.timezone.utc).timestamp()
OMEGA_E = 7.2921150e-5
GM = 3.986004418e14


def orbit_ecef(t, lat0=20.0, lon0=78.0, t_mid=100.0, alt=529e3, inc_deg=97.5):
    """Earth-fixed position/velocity at seconds t since T0 (ascending, over lat0/lon0 at t_mid)."""
    r = 6378137.0 + alt
    n = np.sqrt(GM / r ** 3)
    inc = np.radians(inc_deg)
    u_mid = np.arcsin(np.sin(np.radians(lat0)) / np.sin(inc))   # argument of latitude at t_mid
    u = u_mid + n * (np.asarray(t, float) - t_mid)
    # node longitude chosen so that the inertial and Earth-fixed frames coincide at t_mid
    dlon = np.arctan2(np.cos(inc) * np.sin(u_mid), np.cos(u_mid))
    raan = np.radians(lon0) - dlon
    x = r * (np.cos(raan) * np.cos(u) - np.sin(raan) * np.sin(u) * np.cos(inc))
    y = r * (np.sin(raan) * np.cos(u) + np.cos(raan) * np.sin(u) * np.cos(inc))
    z = r * np.sin(u) * np.sin(inc)
    vx = r * n * (-np.cos(raan) * np.sin(u) - np.sin(raan) * np.cos(u) * np.cos(inc))
    vy = r * n * (-np.sin(raan) * np.sin(u) + np.cos(raan) * np.cos(u) * np.cos(inc))
    vz = r * n * np.cos(u) * np.sin(inc)
    th = OMEGA_E * (np.asarray(t, float) - t_mid)
    c, s = np.cos(th), np.sin(th)
    X, Y = c * x + s * y, -s * x + c * y
    VX, VY = c * vx + s * vy + OMEGA_E * Y, -s * vx + c * vy - OMEGA_E * X
    return np.c_[X, Y, z], np.c_[VX, VY, vz]


def _truth_geometry():
    """Geometry where line = seconds since T0 and pixel = slant range in metres."""
    from polsartools.geocoding.geometry import SARGeometry
    from polsartools.geocoding.orbit import Orbit
    ts = np.arange(0.0, 201.0, 10.0)
    p, v = orbit_ecef(ts)
    orb = Orbit(np.datetime64(int(T0 * 1e9), "ns"), ts, p, v)
    return SARGeometry(orb, 0.0, 1.0, 0.0, 1.0, 1000, 10 ** 7, 0.05607, "right")


def make_eos04_product(out_dir, pols=("HH", "HV"), n_beams=3, n_bursts=4, lines_per_burst=60,
                       fvl=4, nvl=50, samples=150, fvs=5, nvs=140, prf=100.0, dr=60.0,
                       r0=600000.0, beam_step=120, overlap=9.3, beam_dt=0.137, t_start=95.0,
                       time_mode="unix", look_tag=True, band_look=True, tie_height=True):
    """Write a synthetic product into out_dir and return a dict with its parameters.

    time_mode: 'unix' (firstValidLineTime in unix seconds) or 'sod' (seconds of day).
    """
    import tifffile
    from polsartools.geocoding.rangedoppler import rdr2geo

    os.makedirs(out_dir, exist_ok=True)
    g = _truth_geometry()
    day0 = np.floor(T0 / 86400.0) * 86400.0
    enc = (lambda t: t + T0) if time_mode == "unix" else (lambda t: t + T0 - day0)
    shift = nvl - overlap                                   # lines between burst starts
    beams = []
    for b in range(n_beams):
        bt = [t_start + b * beam_dt + k * shift / prf for k in range(n_bursts)]
        beams.append({"index": b, "t": bt, "r": r0 + b * beam_step * dr})
    t_ref = min(bb["t"][0] for bb in beams)

    # ---- product.xml
    sv_t = np.arange(0.0, 201.0, 10.0)
    sp, sv = orbit_ecef(sv_t)
    x = ['<?xml version="1.0" encoding="UTF-8"?>', "<product>", "<productId>SYN_EOS04_MRS</productId>",
         "<sourceAttributes>", "<radarParameters>",
         "<radarCenterFrequency>5.35E9</radarCenterFrequency>",
         f"<pulseRepetitionFrequency>{prf}</pulseRepetitionFrequency>"]
    if look_tag:
        x.append("<antennaPointing>Right</antennaPointing>")
    x += ["</radarParameters>", "<orbitAndAttitude><orbitInformation>",
          "<passDirection>Ascending</passDirection><orbitDataSource>Definitive</orbitDataSource>"]
    for t, p, v in zip(sv_t, sp, sv):
        ts = dt.datetime.fromtimestamp(T0 + t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"
        x.append(f"<stateVector><timeStamp>{ts}</timeStamp>"
                 + "".join(f"<{c}Position>{p[i]:.6f}</{c}Position>" for i, c in enumerate("xyz"))
                 + "".join(f"<{c}Velocity>{v[i]:.9f}</{c}Velocity>" for i, c in enumerate("xyz"))
                 + "</stateVector>")
    x += ["</orbitInformation></orbitAndAttitude>", "</sourceAttributes>", "<imageAttributes>"]
    for pol in pols:
        for bb in beams:
            x += ["<swathTiming>", f'<swath pol="{pol}">{bb["index"]}</swath>',
                  f"<linesPerBurst>{lines_per_burst}</linesPerBurst>",
                  f"<samplesPerBurst>{samples}</samplesPerBurst>", f"<swathPRF>{prf}</swathPRF>",
                  f"<swathRangeSampling>{dr}</swathRangeSampling>", f'<burstList count="{n_bursts}">']
            for k, t in enumerate(bb["t"]):
                x.append(f"<burst><burstId>{k}</burstId><firstValidLine>{fvl}</firstValidLine>"
                         f"<numValidLines>{nvl}</numValidLines><firstValidSample>{fvs}</firstValidSample>"
                         f"<numvalidSamples>{nvs}</numvalidSamples>"
                         f"<firstValidLineTime>{enc(t):.9f}</firstValidLineTime>"
                         f"<firstSampleRange>{bb['r']:.4f}</firstSampleRange></burst>")
            x += ["</burstList>", "</swathTiming>"]
    # tie points: 5 x 5 per swath with heights
    rng = np.random.default_rng(7)
    x.append("<GeolocationGrid>")
    ties = []
    for bb in beams:
        x.append(f'<swath swathId="{bb["index"]}">')
        tt = np.linspace(bb["t"][0], bb["t"][-1] + nvl / prf, 5)
        rr = np.linspace(bb["r"] + fvs * dr, bb["r"] + (fvs + nvs) * dr, 5)
        T, Rr = np.meshgrid(tt, rr, indexing="ij")
        H = rng.uniform(0, 800, T.shape) if tie_height else np.zeros(T.shape)
        la, lo, _ = rdr2geo(g, T.ravel(), Rr.ravel(), H.ravel())
        for t, r, h, a, o in zip(T.ravel(), Rr.ravel(), H.ravel(), la, lo):
            ties.append((bb["index"], t, r, a, o, h))
            x.append(f"<imageTiePoint><imageCoordinate><azimuthTime>{enc(t):.9f}</azimuthTime>"
                     f"<slantRange>{r:.4f}</slantRange></imageCoordinate><geodeticCoordinate>"
                     f"<latitude>{a:.9f}</latitude><longitude>{o:.9f}</longitude>"
                     + (f"<height>{h:.3f}</height>" if tie_height else "")
                     + "</geodeticCoordinate></imageTiePoint>")
        x.append("</swath>")
    x += ["</GeolocationGrid>", "</imageAttributes>", "</product>"]
    with open(os.path.join(out_dir, "product.xml"), "w") as f:
        f.write("\n".join(x))

    # ---- BAND_META.txt (corners of the mosaic, scene centre)
    rows = int(np.ceil((max(bb["t"][-1] + nvl / prf for bb in beams) - t_ref) * prf)) + 1
    r_end = max(bb["r"] + samples * dr for bb in beams)
    tc = t_ref + rows / 2 / prf
    rc = 0.5 * (r0 + r_end)
    la, lo, _ = rdr2geo(g, np.array([t_ref, t_ref, t_ref + rows / prf, t_ref + rows / prf, tc]),
                        np.array([r0, r_end, r_end, r0, rc]), 0.0)
    bm = {"ProductID": "SYN_EOS04_MRS", "DateOfPass": "15-MAR-2024", "NumberOfBeams": str(n_beams),
          "SceneCenterLat": f"{la[4]:.6f}", "SceneCenterLon": f"{lo[4]:.6f}",
          "SceneCenterTime": dt.datetime.fromtimestamp(T0 + tc, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f"),
          "Node": "Ascending"}
    if band_look:
        bm["SensorOrientation"] = "RIGHT"
    for i, c in enumerate(("UL", "UR", "LR", "LL")):
        bm[f"Prod{c}Lat"], bm[f"Prod{c}Lon"] = f"{la[i]:.6f}", f"{lo[i]:.6f}"
    for pol in pols:
        bm[f"Calibration_Constant_{pol}"] = "0.0"
    with open(os.path.join(out_dir, "BAND_META.txt"), "w") as f:
        f.writelines(f"{k}={v}\n" for k, v in bm.items())

    # ---- beam tiffs
    geokeys = (34735, "H", 16, (1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326), True)
    for pol in pols:
        d = os.path.join(out_dir, f"scene_{pol}")
        os.makedirs(d, exist_ok=True)
        for bb in beams:
            iq = np.zeros((lines_per_burst * n_bursts, samples, 2), np.int16)
            col_exact = (bb["r"] - r0) / dr + np.arange(samples)
            for k, t in enumerate(bb["t"]):
                row_exact = (t - t_ref) * prf + np.arange(nvl)
                blk = slice(k * lines_per_burst + fvl, k * lines_per_burst + fvl + nvl)
                iq[blk, fvs:fvs + nvs, 0] = np.round(10 * row_exact + 100)[:, None]
                iq[blk, fvs:fvs + nvs, 1] = np.round(10 * col_exact[fvs:fvs + nvs] + 100)[None, :]
            # GCPs on the gapped tiff (col, row) at h = 0
            gc = []
            for k, t in enumerate(bb["t"]):
                for i in (0, nvl - 1):
                    for j in (fvs, fvs + nvs - 1):
                        a, o, _ = rdr2geo(g, np.array([t + i / prf]), np.array([bb["r"] + j * dr]), 0.0)
                        gc += [float(j), float(k * lines_per_burst + fvl + i), 0.0, float(o[0]), float(a[0]), 0.0]
            tifffile.imwrite(os.path.join(d, f"imagery_{pol}_b{bb['index']}.tif"), iq, photometric="minisblack",
                             planarconfig="contig",
                             extratags=[geokeys, (33922, "d", len(gc), tuple(gc), True)])
    return {"t_ref": t_ref, "prf": prf, "dr": dr, "r0": r0, "rows": rows, "ties": np.array(ties),
            "T0": T0, "beams": beams}
