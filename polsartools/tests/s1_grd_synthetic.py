"""Synthetic Sentinel-1 IW GRD (.SAFE) for the tests.

Same layout and XML fields as the real S1A IW GRDH 1SDV product of 2025-11-07 (IPF 004.00):
annotation/ (with coordinateConversion ground-to-slant records about once a second, an empty
burstList, a geolocation grid whose line numbers are rounded), annotation/calibration/ (calibration
vectors every 40 lines, the last ones past the image end; noise range vectors with a step at the
sub-swath boundary, azimuth vectors per sub-swath sample range), measurement/ uint16 amplitude TIFFs
with zero border pixels. Scaled down: 200 lines x 220 samples of 10 m over a Gaussian hill.

Every valid pixel has DN^2 = A_sigma^2 * sigma0_true + noise (rounded to uint16), so the reader must
return sigma0_true after calibration and thermal noise removal.
"""
from __future__ import annotations

import os

import numpy as np

from polsartools.tests.s1_synthetic import (DAY, LAT_C, LON_C, T_C, WAVELENGTH, F0, _fmt, _iso, hill,  # noqa: F401
                                            orbit_ecef, pattern, write_dem)

C = 299792458.0
NL, NS = 200, 220
DX = 10.0
DTG = 1.492639328714403e-03
SWATH_SPLIT = 120                         # first sample of the 2nd sub-swath (noise LUT step)
BORDER = {"rows": 2, "left": 3, "right": 4}
POL_P = {"VV": 1.0, "VH": 0.25}           # power ratio to VV
CONV_LINES = np.arange(-40, NL + 61, 60)  # coordinateConversion records (lines; one before the image)
G0_VAR = 30.0                             # m: variation of the ground-range origin between records
DEG = 6                                   # polynomial degree (coefficients = DEG + 1)
ORBIT_ERR = np.array([4.0, -3.0, 2.0])


def sigma_A(line, pixel):
    return 900.0 + 0.3 * np.asarray(pixel, float) + 0.02 * np.asarray(line, float)


def noise_true(line, pixel):
    """Noise power: piecewise linear in pixel (step at SWATH_SPLIT) x linear in line x azimuth factor."""
    p = np.asarray(pixel, float)
    l_ = np.asarray(line, float)
    rng = np.where(p < SWATH_SPLIT, 2000.0 - 3.0 * p, 1200.0 + 2.0 * (p - SWATH_SPLIT))
    return rng * (1.0 + 4e-4 * l_) * az_factor(l_, p)


def az_factor(line, pixel):
    l_ = np.asarray(line, float)
    p = np.asarray(pixel, float)
    a1 = 1.0 + 0.10 * (l_ / NL)                          # sub-swath 1: linear ramp
    a2 = np.where(l_ < 100, 1.05, 0.95 + 0.0 * l_)        # sub-swath 2: two blocks in azimuth
    return np.where(p < SWATH_SPLIT, a1, a2)


def grsr_coeffs(G0):
    """Ground range g (0 .. NS * DX) -> slant range: flat-earth R = sqrt(Hs^2 + (G0 + g)^2), fitted."""
    g = np.linspace(0, (NS + 40) * DX, 200)
    R = np.sqrt(HS ** 2 + (G0 + g) ** 2)
    return np.polynomial.polynomial.polyfit(g, R, DEG)


def srgr_coeffs(c, sr0):
    g = np.linspace(0, (NS + 40) * DX, 200)
    R = np.polynomial.polynomial.polyval(g, c)
    return np.polynomial.polynomial.polyfit(R - sr0, g, DEG)


HS = 7.0e5


def truth_geometry(orbit, t_first, conv_G0):
    from polsartools.geocoding.geometry import SARGeometry
    coeffs = np.array([grsr_coeffs(g) for g in conv_G0])
    g = SARGeometry(orbit, t_first, DTG, 0.0, DX, NL, NS, WAVELENGTH, "right", False, srgr_coeffs=coeffs,
                    srgr_origin=0.0, srgr_times=CONV_LINES * DTG)
    g.near_range = float(g.pixel_to_range(np.array([0.0]), np.array([0.0]))[0])
    return g


def make_s1_grd_product(out_dir, height=hill, name=None, pols=("VV", "VH")):
    """Write <out_dir>/<name>.SAFE; returns dict(safe, orbit, geom, eof_name, eof_bytes, ...)."""
    from osgeo import gdal
    from polsartools.geocoding.orbit import Orbit
    from polsartools.geocoding.rangedoppler import geo2rdr, rdr2geo
    tag = "1SDV" if len(pols) == 2 else "1SSV"
    name = name or f"S1A_IW_GRDH_{tag}_20261105T124241_20261105T124311_061764_07B83B_TEST.SAFE"
    safe = os.path.join(out_dir, name)
    for sub in ("annotation/calibration", "measurement"):
        os.makedirs(os.path.join(safe, sub), exist_ok=True)
    tl = T_C + 10.0 * (np.arange(41) - 20)
    Pl, Vl = orbit_ecef(tl)
    orbit = Orbit(DAY, tl, Pl, Vl)
    # scene centre zero-Doppler time / range (slant geometry only used to place the scene)
    from polsartools.geocoding.geometry import SARGeometry
    g0 = SARGeometry(orbit, float(tl[0]), DTG, 0.0, 1.0, 10 ** 6, 10 ** 8, WAVELENGTH, "right")
    o = geo2rdr(g0, np.array([[LAT_C]]), np.array([[LON_C]]), np.array([[0.0]]))
    tc, Rc = float(o["t"][0, 0]), float(o["R"][0, 0])
    t_first = tc - 0.5 * NL * DTG
    Gc = np.sqrt(Rc ** 2 - HS ** 2)
    G0 = Gc - 0.5 * NS * DX
    conv_G0 = G0 + G0_VAR * np.sin(1.3 * np.arange(len(CONV_LINES)))
    geom = truth_geometry(orbit, t_first, conv_G0)

    L, P = np.meshgrid(np.arange(NL, dtype=float), np.arange(NS, dtype=float), indexing="ij")
    h = np.zeros(L.shape)
    for _ in range(5):
        la, lo, _ = rdr2geo(geom, L, P, h)
        h = height(la, lo) if callable(height) else np.full(L.shape, float(height))
    la, lo, _ = rdr2geo(geom, L, P, h)
    sig = pattern(la, lo)
    valid = np.ones((NL, NS), bool)
    valid[:BORDER["rows"]] = False
    valid[:, :BORDER["left"]] = False
    valid[:, NS - BORDER["right"]:] = False
    A = sigma_A(L, P)
    N = noise_true(L, P)
    ann_orbit = (tl[10:31], Pl[10:31] + ORBIT_ERR, Vl[10:31])
    stop = t_first + (NL - 1) * DTG
    for k, pol in enumerate(pols):
        pw = A ** 2 * sig * POL_P[pol] + N
        dn = np.where(valid, np.rint(np.sqrt(pw)), 0).astype(np.uint16)
        stem = f"s1a-iw-grd-{pol.lower()}-20261105t124241-20261105t124311-061764-07b83b-00{k + 1}"
        tif = os.path.join(safe, "measurement", stem + ".tiff")
        ds = gdal.GetDriverByName("GTiff").Create(tif, NS, NL, 1, gdal.GDT_UInt16)
        ds.GetRasterBand(1).WriteArray(dn)
        ds = None
        orb = "".join(
            f"<orbit><time>{_iso(t)}</time><frame>Earth Fixed</frame><position><x>{p[0]:.6f}</x>"
            f"<y>{p[1]:.6f}</y><z>{p[2]:.6f}</z></position><velocity><x>{v[0]:.9f}</x><y>{v[1]:.9f}</y>"
            f"<z>{v[2]:.9f}</z></velocity></orbit>" for t, p, v in zip(*ann_orbit))
        # geolocation grid every 50 lines (+ last) and 20 samples (+ last); line numbers rounded like ESA's
        gpts = []
        for lg in np.r_[np.arange(0, NL, 50) + 0.37, NL - 1]:
            Pg = np.r_[np.arange(0, NS, 20), NS - 1].astype(float)
            Lg = np.full(Pg.shape, lg)
            hh = np.zeros(Pg.shape)
            for _ in range(5):
                a_, o_, _ = rdr2geo(geom, Lg, Pg, hh)
                hh = height(a_, o_) if callable(height) else np.full(Pg.shape, float(height))
            a_, o_, _ = rdr2geo(geom, Lg, Pg, hh)
            Rg = geom.pixel_to_range(Pg, Lg)
            for p_, la_, lo_, h_, r_ in zip(Pg, a_, o_, hh, Rg):
                gpts.append(f"<geolocationGridPoint><azimuthTime>{_iso(t_first + lg * DTG)}</azimuthTime>"
                            f"<slantRangeTime>{2 * r_ / C:.15e}</slantRangeTime><line>{int(round(lg))}</line>"
                            f"<pixel>{int(p_)}</pixel><latitude>{la_:.12f}</latitude><longitude>{lo_:.12f}</longitude>"
                            f"<height>{h_:.6f}</height><incidenceAngle>{30 + 10 * p_ / NS:.6f}</incidenceAngle>"
                            f"<elevationAngle>31.0</elevationAngle></geolocationGridPoint>")
        conv = []
        for lc, Gk in zip(CONV_LINES, conv_G0):
            c = grsr_coeffs(Gk)
            sr0 = float(c[0])
            conv.append(f"<coordinateConversion><azimuthTime>{_iso(t_first + lc * DTG)}</azimuthTime>"
                        f"<slantRangeTime>{2 * sr0 / C:.15e}</slantRangeTime><sr0>{sr0:.15e}</sr0>"
                        f"<srgrCoefficients count=\"{DEG + 1}\">{_fmt(srgr_coeffs(c, sr0), '%.15e')}</srgrCoefficients>"
                        f"<gr0>0.0</gr0><grsrCoefficients count=\"{DEG + 1}\">{_fmt(c, '%.15e')}</grsrCoefficients>"
                        f"</coordinateConversion>")
        xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<product><adsHeader><missionId>S1A</missionId><productType>GRD</productType><polarisation>{pol}</polarisation>
<mode>IW</mode><swath>IW</swath><startTime>{_iso(t_first)}</startTime><stopTime>{_iso(stop)}</stopTime>
<absoluteOrbitNumber>61764</absoluteOrbitNumber><missionDataTakeId>506939</missionDataTakeId><imageNumber>00{k + 1}</imageNumber></adsHeader>
<generalAnnotation><productInformation><pass>Ascending</pass><timelinessCategory>Fast-24h</timelinessCategory>
<platformHeading>-1.2e+01</platformHeading><projection>Ground Range</projection>
<rangeSamplingRate>6.434523812571428e+07</rangeSamplingRate><radarFrequency>{F0:.15e}</radarFrequency></productInformation>
<orbitList count="{len(ann_orbit[0])}">{orb}</orbitList>
<terrainHeightList count="1"><terrainHeight><azimuthTime>{_iso(tc)}</azimuthTime><value>60.0</value></terrainHeight></terrainHeightList>
</generalAnnotation>
<imageAnnotation><imageInformation><productFirstLineUtcTime>{_iso(t_first)}</productFirstLineUtcTime>
<productLastLineUtcTime>{_iso(stop)}</productLastLineUtcTime>
<slantRangeTime>{2 * geom.near_range / C:.15e}</slantRangeTime><pixelValue>Detected</pixelValue><outputPixels>16 bit Unsigned Integer</outputPixels>
<rangePixelSpacing>{DX:.6e}</rangePixelSpacing><azimuthPixelSpacing>1.000000e+01</azimuthPixelSpacing>
<azimuthTimeInterval>{DTG:.15e}</azimuthTimeInterval><numberOfSamples>{NS}</numberOfSamples><numberOfLines>{NL}</numberOfLines>
<incidenceAngleMidSwath>3.5e+01</incidenceAngleMidSwath></imageInformation>
<processingInformation><thermalNoiseCorrectionPerformed>false</thermalNoiseCorrectionPerformed>
<bistaticDelayCorrectionApplied>true</bistaticDelayCorrectionApplied><orbitSource>Auxiliary</orbitSource></processingInformation>
</imageAnnotation>
<swathTiming><linesPerBurst>0</linesPerBurst><samplesPerBurst>0</samplesPerBurst><burstList count="0"/></swathTiming>
<geolocationGrid><geolocationGridPointList count="{len(gpts)}">{''.join(gpts)}</geolocationGridPointList></geolocationGrid>
<coordinateConversion><coordinateConversionList count="{len(conv)}">{''.join(conv)}</coordinateConversionList></coordinateConversion>
</product>"""
        with open(os.path.join(safe, "annotation", stem + ".xml"), "w") as f:
            f.write(xml)
        # calibration: every 40 lines (two past the end), pixels every 40 (+ last)
        cl = np.arange(0, NL + 80, 40)
        cp = np.r_[np.arange(0, NS, 40), NS - 1]
        cv = "".join(
            f"<calibrationVector><azimuthTime>{_iso(t_first + l_ * DTG)}</azimuthTime><line>{l_}</line>"
            f"<pixel count=\"{len(cp)}\">{' '.join(map(str, cp))}</pixel>"
            f"<sigmaNought count=\"{len(cp)}\">{_fmt(sigma_A(l_, cp))}</sigmaNought>"
            f"<betaNought count=\"{len(cp)}\">{_fmt(np.full(len(cp), 700.0))}</betaNought>"
            f"<gamma count=\"{len(cp)}\">{_fmt(sigma_A(l_, cp) * 0.9)}</gamma>"
            f"<dn count=\"{len(cp)}\">{_fmt(np.full(len(cp), 237.0))}</dn></calibrationVector>" for l_ in cl)
        with open(os.path.join(safe, "annotation", "calibration", "calibration-" + stem + ".xml"), "w") as f:
            f.write(f"<?xml version=\"1.0\"?><calibration><adsHeader><swath>IW</swath></adsHeader>"
                    f"<calibrationInformation><absoluteCalibrationConstant>1.0</absoluteCalibrationConstant>"
                    f"</calibrationInformation><calibrationVectorList count=\"{len(cl)}\">{cv}"
                    f"</calibrationVectorList></calibration>")
        # noise: range vectors every 50 lines (+ last) with the sub-swath step at SWATH_SPLIT-1 | SWATH_SPLIT
        nl_ = np.r_[np.arange(0, NL, 50), NL - 1]
        npx = np.unique(np.r_[np.arange(0, NS, 40), SWATH_SPLIT - 1, SWATH_SPLIT, NS - 1])
        nv = "".join(
            f"<noiseRangeVector><azimuthTime>{_iso(t_first + l_ * DTG)}</azimuthTime><line>{l_}</line>"
            f"<pixel count=\"{len(npx)}\">{' '.join(map(str, npx))}</pixel>"
            f"<noiseRangeLut count=\"{len(npx)}\">{_fmt(noise_true(l_, npx) / az_factor(l_, npx), '%.9e')}</noiseRangeLut>"
            f"</noiseRangeVector>" for l_ in nl_)
        blocks = [("IW1", 0, NL - 1, 0, SWATH_SPLIT - 1), ("IW2", 0, 99, SWATH_SPLIT, NS - 1),
                  ("IW2", 100, NL - 1, SWATH_SPLIT, NS - 1)]
        av = []
        for sw, fl, ll, fs, ls in blocks:
            al = np.r_[np.arange(fl, ll, 10), ll]
            av.append(f"<noiseAzimuthVector><swath>{sw}</swath><firstAzimuthLine>{fl}</firstAzimuthLine>"
                      f"<firstRangeSample>{fs}</firstRangeSample><lastAzimuthLine>{ll}</lastAzimuthLine>"
                      f"<lastRangeSample>{ls}</lastRangeSample><line count=\"{len(al)}\">{' '.join(map(str, al))}</line>"
                      f"<noiseAzimuthLut count=\"{len(al)}\">{_fmt(az_factor(al, np.full(len(al), fs)), '%.9e')}</noiseAzimuthLut>"
                      f"</noiseAzimuthVector>")
        with open(os.path.join(safe, "annotation", "calibration", "noise-" + stem + ".xml"), "w") as f:
            f.write(f"<?xml version=\"1.0\"?><noise><adsHeader><swath>IW</swath></adsHeader>"
                    f"<noiseRangeVectorList count=\"{len(nl_)}\">{nv}</noiseRangeVectorList>"
                    f"<noiseAzimuthVectorList count=\"{len(av)}\">{''.join(av)}</noiseAzimuthVectorList></noise>")
    with open(os.path.join(safe, "manifest.safe"), "w") as f:
        f.write('<xfdu><software name="Sentinel-1 IPF" version="004.00"/><s1:pass>ASCENDING</s1:pass>'
                '<safe:relativeOrbitNumber type="start">63</safe:relativeOrbitNumber><safe:number>A</safe:number>'
                '</xfdu>')
    eof_name = "S1A_OPER_AUX_POEORB_OPOD_20261125T070926_V20261104T225942_20261106T005942.EOF"
    osv = "".join(
        f"<OSV><TAI>TAI={_iso(t + 37)}</TAI><UTC>UTC={_iso(t)}</UTC><UT1>UT1={_iso(t)}</UT1>"
        f"<Absolute_Orbit>+61764</Absolute_Orbit><X unit=\"m\">{p[0]:.6f}</X><Y unit=\"m\">{p[1]:.6f}</Y>"
        f"<Z unit=\"m\">{p[2]:.6f}</Z><VX unit=\"m/s\">{v[0]:.9f}</VX><VY unit=\"m/s\">{v[1]:.9f}</VY>"
        f"<VZ unit=\"m/s\">{v[2]:.9f}</VZ><Quality>NOMINAL</Quality></OSV>" for t, p, v in zip(tl, Pl, Vl))
    eof = (f"<?xml version=\"1.0\"?><Earth_Explorer_File><Data_Block type=\"xml\"><List_of_OSVs count=\"{len(tl)}\">"
           f"{osv}</List_of_OSVs></Data_Block></Earth_Explorer_File>").encode()
    return {"safe": safe, "orbit": orbit, "geom": geom, "sigma0": sig, "valid": valid, "conv_G0": conv_G0,
            "eof_name": eof_name, "eof_bytes": eof, "t_first": t_first}
