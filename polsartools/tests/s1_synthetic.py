"""Synthetic Sentinel-1 IW SLC (.SAFE) for the tests.

Same layout and XML fields as the real S1C product of 2026-11-05 (IPF 004.03): annotation/,
annotation/calibration/ (calibration + noise with range and azimuth vectors), measurement/ CInt16
TIFFs with the bursts stacked line after line and the annotation byteOffset of each burst, invalid
lines / samples flagged by firstValidSample / lastValidSample (and holding non-zero junk, like the
real data), ESA burst IDs shared by the three swaths, geolocation grids at the burst boundaries.
Scaled down: 3 swaths x 3 bursts of 60 lines x 200 samples, a 2 km scene over a Gaussian hill.

Every valid pixel has |DN|^2 = A_sigma^2 * sigma0_true + noise exactly (random phase), so the
reader must return sigma0_true after calibration and thermal noise removal.
"""
from __future__ import annotations

import os

import numpy as np

C = 299792458.0
WE = 7.2921158553e-5
F0 = 5.405000454334350e9
WAVELENGTH = C / F0
FS = 6.434523812571428e7
DT = 2.055556299999998e-03
LAT_C, LON_C = 16.00, 81.00
DAY = np.datetime64("2026-11-05", "ns")
T_C = 12 * 3600 + 42 * 60 + 50.0         # scene centre, seconds of day
HILL_C = (LAT_C + 0.002, LON_C + 0.003)
POL_K = {"VV": 1.0, "VH": 0.5 * np.exp(0.3j)}        # s_VH = POL_K * s_VV (power 0.25)
LPB, NS, NB = 60, 200, 3
BURST_STEP = 50                           # lines between burst starts (10-line overlap)
SWATH_OFF = {"IW1": 0, "IW2": 170, "IW3": 340}          # samples (30-sample overlaps)
SWATH_T = {"IW1": 0.0, "IW2": 7.3, "IW3": 14.0}          # burst start shift in lines (fractional for IW2)
BURST_ID0 = 275021
ORBIT_ERR = np.array([4.0, -3.0, 2.0])    # m: annotation orbit error vs the "precise" EOF orbit


def orbit_ecef(t):
    """Circular 693 km orbit, ascending (heading ~348 deg), satellite west of the scene (right-looking)."""
    from polsartools.geocoding.body import EARTH
    rs = EARTH.a + 693e3
    w = np.sqrt(3.986004418e14 / rs ** 3)
    lat0, lon0 = np.radians(LAT_C - 0.75), np.radians(LON_C - 5.6)
    p0 = np.array([np.cos(lat0) * np.cos(lon0), np.cos(lat0) * np.sin(lon0), np.sin(lat0)])
    east = np.array([-np.sin(lon0), np.cos(lon0), 0.0])
    north = np.cross(p0, east)
    hd = np.radians(348.0)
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


def pattern(lat, lon):
    e = (lon - LON_C) * np.cos(np.radians(LAT_C)) * 111320.0
    n = (lat - LAT_C) * 110540.0
    return 0.05 * (1.0 + 0.8 * np.sin(2 * np.pi * e / 500.0) * np.cos(2 * np.pi * n / 700.0))


def hill(lat, lon, h0=20.0, amp=200.0, sigma_m=400.0):
    e = (lon - HILL_C[1]) * np.cos(np.radians(LAT_C)) * 111320.0
    n = (lat - HILL_C[0]) * 110540.0
    return h0 + amp * np.exp(-(e * e + n * n) / (2 * sigma_m ** 2))


def write_dem(path, fn, step=0.0001):
    from osgeo import gdal, osr
    w, s_, e, n = LON_C - 0.04, LAT_C - 0.04, LON_C + 0.05, LAT_C + 0.04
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


def _iso(t_sec):
    return str(DAY + np.timedelta64(int(round(t_sec * 1e9)), "ns"))[:26]


def _fmt(a, f="%.6e"):
    return " ".join(f % x for x in a)


def sigma_A(line, pixel):
    return 600.0 + 0.2 * np.asarray(pixel, float) + 0.01 * np.asarray(line, float)


def noise_range(pixel, burst):
    return 1500.0 * (1.0 + 0.6 * np.asarray(pixel, float) / NS) * (1.0 + 0.05 * burst)


def noise_az(line):
    return 1.0 + 0.1 * np.cos(np.asarray(line, float) / 40.0)


def _geometry(t0, R0, nl, npx, orbit):
    from polsartools.geocoding.geometry import SARGeometry
    return SARGeometry(orbit, t0, DT, R0, 0.5 * C / FS, nl, npx, WAVELENGTH, "right")


def make_s1_product(out_dir, height=hill, broken_offsets=False, name=None, noise_xml_scale=None):
    """Write <out_dir>/<name>.SAFE; returns dict(safe, orbit_truth, eof, ...).
    noise_xml_scale: {swath: f} writes f x the true noise into that swath's noise XML (mis-scaled LUT)."""
    noise_xml_scale = noise_xml_scale or {}
    from osgeo import gdal
    from polsartools.geocoding.orbit import Orbit
    from polsartools.geocoding.rangedoppler import geo2rdr, rdr2geo
    name = name or "S1C_IW_SLC__1SDV_20261105T124241_20261105T124311_010202_0145EB_TEST.SAFE"
    safe = os.path.join(out_dir, name)
    for sub in ("annotation/calibration", "measurement"):
        os.makedirs(os.path.join(safe, sub), exist_ok=True)
    # long truth orbit (10 s vectors) and the scene-centre zero-Doppler time / range
    tl = T_C + 10.0 * (np.arange(41) - 20)
    Pl, Vl = orbit_ecef(tl)
    orbit = Orbit(DAY, tl, Pl, Vl)
    g0 = _geometry(float(tl[0]), 0.0, 10 ** 6, 10 ** 8, orbit)
    o = geo2rdr(g0, np.array([[LAT_C]]), np.array([[LON_C]]), np.array([[0.0]]))
    tc, Rc = float(o["t"][0, 0]), float(o["R"][0, 0])
    dr = 0.5 * C / FS
    t_first = tc - 0.5 * (BURST_STEP * (NB - 1) + LPB + SWATH_T["IW3"]) * DT
    srt1 = 2 * (Rc - 0.5 * (SWATH_OFF["IW3"] + NS) * dr) / C
    rng = np.random.default_rng(7)
    truth = {}

    def terrain(geom, L, P):
        h = np.zeros(np.shape(L))
        if callable(height):
            for _ in range(5):
                la, lo, _ = rdr2geo(geom, L, P, h)
                h = height(la, lo)
        else:
            h = np.full(np.shape(L), float(height))
        la, lo, _ = rdr2geo(geom, L, P, h)
        return la, lo, h

    ann_orbit = (tl[10:31], Pl[10:31] + ORBIT_ERR, Vl[10:31])
    for k, sw in enumerate(("IW1", "IW2", "IW3")):
        srt = srt1 + SWATH_OFF[sw] / FS
        R0 = 0.5 * C * srt
        tb = [t_first + (SWATH_T[sw] + b * BURST_STEP) * DT for b in range(NB)]
        nl = NB * LPB
        # validity: 4 invalid lines at each burst edge; samples 3 .. NS-4 (some lines 6 .. NS-4)
        fvs, lvs = [], []
        for b in range(NB):
            f = np.full(LPB, 3, int)
            f[:4] = -1
            f[-4:] = -1
            f[10:14] = np.where(f[10:14] >= 0, 6, -1)
            lv = np.where(f >= 0, NS - 4, -1)
            fvs.append(f)
            lvs.append(lv)
        # truth per TIFF line
        sig = np.zeros((nl, NS))
        lat_t = np.zeros((nl, NS))
        lon_t = np.zeros((nl, NS))
        for b in range(NB):
            gb = _geometry(tb[b], R0, LPB, NS, orbit)
            L, P = np.meshgrid(np.arange(LPB, dtype=float), np.arange(NS, dtype=float), indexing="ij")
            la, lo, _ = terrain(gb, L, P)
            sig[b * LPB:(b + 1) * LPB] = pattern(la, lo)
            lat_t[b * LPB:(b + 1) * LPB] = la
            lon_t[b * LPB:(b + 1) * LPB] = lo
        truth[sw] = {"sigma0": sig, "lat": lat_t, "lon": lon_t, "tb": tb, "R0": R0}
        Lfull = np.arange(nl)[:, None] * np.ones((1, NS))
        Pfull = np.ones((nl, 1)) * np.arange(NS)[None, :]
        A = sigma_A(Lfull, Pfull)
        Nr = np.concatenate([np.repeat(noise_range(np.arange(NS), b)[None], LPB, 0) for b in range(NB)])
        N = Nr * noise_az(np.arange(nl))[:, None]
        phase = np.exp(1j * rng.uniform(-np.pi, np.pi, (nl, NS)))
        valid = np.zeros((nl, NS), bool)
        for b in range(NB):
            for i in range(LPB):
                if fvs[b][i] >= 0:
                    valid[b * LPB + i, fvs[b][i]:lvs[b][i] + 1] = True
        files = {}
        for pol, kp in POL_K.items():
            pw = A ** 2 * sig * abs(kp) ** 2 + N
            dn = np.sqrt(pw) * phase * np.exp(1j * np.angle(kp))
            junk = 3.0 * (rng.normal(size=dn.shape) + 1j * rng.normal(size=dn.shape))
            dn = np.where(valid, dn, junk)
            iq = np.stack([np.rint(dn.real), np.rint(dn.imag)], -1).astype(np.int16)
            stem = f"s1c-{sw.lower()}-slc-{pol.lower()}-20261105t124241-20261105t124311-010202-0145eb-00{k + 1}"
            tif = os.path.join(safe, "measurement", stem + ".tiff")
            ds = gdal.GetDriverByName("GTiff").Create(tif, NS, nl, 1, gdal.GDT_CInt16, ["BLOCKYSIZE=1"])
            ds.GetRasterBand(1).WriteArray(iq[..., 0] + 1j * iq[..., 1].astype(np.float32))
            ds = None
            ds = gdal.Open(tif)
            off0 = int(ds.GetRasterBand(1).GetMetadataItem("BLOCK_OFFSET_0_0", "TIFF"))
            ds = None
            offs = [off0 + b * LPB * NS * 4 for b in range(NB)]
            if broken_offsets:
                offs = [x + 1 for x in offs]
            files[pol] = (stem, offs, iq)
            # --- annotation
            bl = "".join(
                f"<burst><azimuthTime>{_iso(tb[b])}</azimuthTime><azimuthAnxTime>0</azimuthAnxTime>"
                f"<sensingTime>{_iso(tb[b] + 1.1)}</sensingTime><byteOffset>{offs[b]}</byteOffset>"
                f"<firstValidSample count=\"{LPB}\">{' '.join(map(str, fvs[b]))}</firstValidSample>"
                f"<lastValidSample count=\"{LPB}\">{' '.join(map(str, lvs[b]))}</lastValidSample>"
                f"<burstId absolute=\"0\">{BURST_ID0 + b}</burstId></burst>" for b in range(NB))
            orb = "".join(
                f"<orbit><time>{_iso(t)}</time><frame>Earth Fixed</frame><position><x>{p[0]:.6f}</x>"
                f"<y>{p[1]:.6f}</y><z>{p[2]:.6f}</z></position><velocity><x>{v[0]:.9f}</x><y>{v[1]:.9f}</y>"
                f"<z>{v[2]:.9f}</z></velocity></orbit>" for t, p, v in zip(*ann_orbit))
            # geolocation grid at burst boundaries (lines 0, LPB, ..), every 20 samples, from the truth
            gpts = []
            for b in range(NB + 1):
                tline = tb[min(b, NB - 1)] + (LPB - 1 if b == NB else 0) * DT
                gl_ = _geometry(tline, R0, 1, NS, orbit)
                P = np.r_[np.arange(0, NS, 20), NS - 1].astype(float)
                la, lo, hh = terrain(gl_, np.zeros_like(P), P)
                for p_, a_, o_, h_ in zip(P, la, lo, hh):
                    gpts.append(f"<geolocationGridPoint><azimuthTime>{_iso(tline)}</azimuthTime>"
                                f"<slantRangeTime>{srt + p_ / FS:.15e}</slantRangeTime>"
                                f"<line>{min(b * LPB, nl - 1)}</line><pixel>{int(p_)}</pixel>"
                                f"<latitude>{a_:.12f}</latitude><longitude>{o_:.12f}</longitude>"
                                f"<height>{h_:.6f}</height><incidenceAngle>35.0</incidenceAngle>"
                                f"<elevationAngle>31.0</elevationAngle></geolocationGridPoint>")
            xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<product><adsHeader><missionId>S1C</missionId><productType>SLC</productType><polarisation>{pol}</polarisation>
<mode>IW</mode><swath>{sw}</swath><startTime>{_iso(tb[0])}</startTime><stopTime>{_iso(tb[-1] + (LPB - 1) * DT)}</stopTime>
<absoluteOrbitNumber>10202</absoluteOrbitNumber><missionDataTakeId>83435</missionDataTakeId><imageNumber>00{k + 1}</imageNumber></adsHeader>
<generalAnnotation><productInformation><pass>Ascending</pass><timelinessCategory>Fast-24h</timelinessCategory>
<platformHeading>-1.2e+01</platformHeading><projection>Slant Range</projection>
<rangeSamplingRate>{FS:.15e}</rangeSamplingRate><radarFrequency>{F0:.15e}</radarFrequency></productInformation>
<orbitList count="{len(ann_orbit[0])}">{orb}</orbitList>
<terrainHeightList count="1"><terrainHeight><azimuthTime>{_iso(tc)}</azimuthTime><value>60.0</value></terrainHeight></terrainHeightList>
</generalAnnotation>
<imageAnnotation><imageInformation><productFirstLineUtcTime>{_iso(tb[0])}</productFirstLineUtcTime>
<productLastLineUtcTime>{_iso(tb[-1] + (LPB - 1) * DT)}</productLastLineUtcTime>
<slantRangeTime>{srt:.15e}</slantRangeTime><pixelValue>Complex</pixelValue><outputPixels>16 bit Signed Integer</outputPixels>
<rangePixelSpacing>{dr:.6e}</rangePixelSpacing><azimuthPixelSpacing>1.401416e+01</azimuthPixelSpacing>
<azimuthTimeInterval>{DT:.15e}</azimuthTimeInterval><numberOfSamples>{NS}</numberOfSamples><numberOfLines>{nl}</numberOfLines>
<incidenceAngleMidSwath>3.5e+01</incidenceAngleMidSwath></imageInformation>
<processingInformation><thermalNoiseCorrectionPerformed>false</thermalNoiseCorrectionPerformed>
<bistaticDelayCorrectionApplied>true</bistaticDelayCorrectionApplied><orbitSource>Auxiliary</orbitSource></processingInformation>
</imageAnnotation>
<swathTiming><linesPerBurst>{LPB}</linesPerBurst><samplesPerBurst>{NS}</samplesPerBurst><burstList count="{NB}">{bl}</burstList></swathTiming>
<geolocationGrid><geolocationGridPointList count="{len(gpts)}">{''.join(gpts)}</geolocationGridPointList></geolocationGrid>
</product>"""
            with open(os.path.join(safe, "annotation", stem + ".xml"), "w") as f:
                f.write(xml)
            # --- calibration: vectors every 25 lines (one before line 0), pixels every 40 (+ last)
            cl = np.arange(-25, nl + 25, 25)
            cp = np.r_[np.arange(0, NS, 40), NS - 1]
            cv = "".join(
                f"<calibrationVector><azimuthTime>{_iso(tb[0] + l_ * DT)}</azimuthTime><line>{l_}</line>"
                f"<pixel count=\"{len(cp)}\">{' '.join(map(str, cp))}</pixel>"
                f"<sigmaNought count=\"{len(cp)}\">{_fmt(sigma_A(l_, cp))}</sigmaNought>"
                f"<betaNought count=\"{len(cp)}\">{_fmt(np.full(len(cp), 500.0))}</betaNought>"
                f"<gamma count=\"{len(cp)}\">{_fmt(sigma_A(l_, cp) * 0.9)}</gamma>"
                f"<dn count=\"{len(cp)}\">{_fmt(np.full(len(cp), 237.0))}</dn></calibrationVector>" for l_ in cl)
            with open(os.path.join(safe, "annotation", "calibration", "calibration-" + stem + ".xml"), "w") as f:
                f.write(f"<?xml version=\"1.0\"?><calibration><adsHeader><swath>{sw}</swath></adsHeader>"
                        f"<calibrationInformation><absoluteCalibrationConstant>1.0</absoluteCalibrationConstant>"
                        f"</calibrationInformation><calibrationVectorList count=\"{len(cl)}\">{cv}"
                        f"</calibrationVectorList></calibration>")
            # --- noise: one range vector per burst start, one azimuth vector (every 5 lines)
            npix = np.r_[np.arange(0, NS, 40), NS - 1]
            nv = "".join(
                f"<noiseRangeVector><azimuthTime>{_iso(tb[b])}</azimuthTime><line>{b * LPB}</line>"
                f"<pixel count=\"{len(npix)}\">{' '.join(map(str, npix))}</pixel>"
                f"<noiseRangeLut count=\"{len(npix)}\">{_fmt(noise_range(npix, b) * noise_xml_scale.get(sw, 1.0))}</noiseRangeLut>"
                f"</noiseRangeVector>" for b in range(NB))
            al = np.r_[np.arange(0, nl, 5), nl - 1]
            with open(os.path.join(safe, "annotation", "calibration", "noise-" + stem + ".xml"), "w") as f:
                f.write(f"<?xml version=\"1.0\"?><noise><adsHeader><swath>{sw}</swath></adsHeader>"
                        f"<noiseRangeVectorList count=\"{NB}\">{nv}</noiseRangeVectorList>"
                        f"<noiseAzimuthVectorList count=\"1\"><noiseAzimuthVector><swath>{sw}</swath>"
                        f"<firstAzimuthLine>0</firstAzimuthLine><firstRangeSample>0</firstRangeSample>"
                        f"<lastAzimuthLine>{nl - 1}</lastAzimuthLine><lastRangeSample>{NS - 1}</lastRangeSample>"
                        f"<line count=\"{len(al)}\">{' '.join(map(str, al))}</line>"
                        f"<noiseAzimuthLut count=\"{len(al)}\">{_fmt(noise_az(al))}</noiseAzimuthLut>"
                        f"</noiseAzimuthVector></noiseAzimuthVectorList></noise>")
        truth[sw]["files"] = files
        truth[sw]["fvs"], truth[sw]["lvs"] = fvs, lvs
    with open(os.path.join(safe, "manifest.safe"), "w") as f:
        f.write('<xfdu><software name="Sentinel-1 IPF" version="004.03"/><s1:pass>ASCENDING</s1:pass>'
                '<safe:relativeOrbitNumber type="start">129</safe:relativeOrbitNumber><safe:number>C</safe:number>'
                '</xfdu>')
    # precise orbit file (truth): EOF layout, 10 s vectors
    eof_name = "S1C_OPER_AUX_POEORB_OPOD_20261125T070926_V20261104T225942_20261106T005942.EOF"
    osv = "".join(
        f"<OSV><TAI>TAI={_iso(t + 37)}</TAI><UTC>UTC={_iso(t)}</UTC><UT1>UT1={_iso(t)}</UT1>"
        f"<Absolute_Orbit>+10202</Absolute_Orbit><X unit=\"m\">{p[0]:.6f}</X><Y unit=\"m\">{p[1]:.6f}</Y>"
        f"<Z unit=\"m\">{p[2]:.6f}</Z><VX unit=\"m/s\">{v[0]:.9f}</VX><VY unit=\"m/s\">{v[1]:.9f}</VY>"
        f"<VZ unit=\"m/s\">{v[2]:.9f}</VZ><Quality>NOMINAL</Quality></OSV>" for t, p, v in zip(tl, Pl, Vl))
    eof = (f"<?xml version=\"1.0\"?><Earth_Explorer_File><Data_Block type=\"xml\"><List_of_OSVs count=\"{len(tl)}\">"
           f"{osv}</List_of_OSVs></Data_Block></Earth_Explorer_File>").encode()
    # validity must cover the scene: the name's validity is a full day around it
    return {"safe": safe, "orbit": orbit, "truth": truth, "eof_name": eof_name, "eof_bytes": eof,
            "t_first": t_first, "srt1": srt1, "tc": tc}
