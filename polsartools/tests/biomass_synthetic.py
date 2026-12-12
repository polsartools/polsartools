"""Synthetic BIOMASS L1a SCS product for tests (no real BIOMASS data is shipped).

Same folder layout and tag names as the real product
BIO_S3_SCS__1S_20260110T132107_..._T038_F135 (annotation XML, LUT netCDF, EO-CFI orbit file,
abs/phase GeoTIFFs with GCPs), but small: the LUT geometry grid is computed from the truth
geometry, wider than the image (as in the real file), with terrain heights; sigmaNought =
sin(incidence) and gammaNought = tan(incidence) as power ratios. A bright point target sits at
POINT = (line, pixel) in all four channels.
"""
from __future__ import annotations

import os

import numpy as np

from polsartools.tests.eos04_synthetic import orbit_ecef

C = 299792458.0
T0 = np.datetime64("2026-01-10T13:21:07.409028", "ns")
POINT = (301, 77)


def _iso(t):
    """seconds since T0 -> 'YYYY-MM-DDTHH:MM:SS.ffffff'"""
    return str(T0 + np.timedelta64(int(round(float(t) * 1e9)), "ns"))[:26]


def _height(lat, lon):
    return 300.0 + 80.0 * np.sin(np.radians(lat) * 900.0) * np.cos(np.radians(lon) * 700.0)


def truth_geometry(n_lines=640, n_pixels=160, dta=0.00785, dtau=2.64367815788082e-07, tau0=0.005121248197800549):
    from polsartools.geocoding.geometry import SARGeometry
    from polsartools.geocoding.orbit import Orbit
    ts = np.arange(-60.0, 61.0, 1.0)
    p, v = orbit_ecef(ts + 100.0, lat0=22.9, lon0=77.6, t_mid=100.0, alt=666e3, inc_deg=98.0)
    orb = Orbit(T0, ts, p, v)
    return SARGeometry(orb, 0.0, dta, C / 2 * tau0, C / 2 * dtau, n_lines, n_pixels, C / 435e6, "left")


def _ground(g, line, pixel):
    """lat, lon, h on the terrain model for radar positions (iterate height)."""
    from polsartools.geocoding.rangedoppler import rdr2geo
    h = np.full(np.shape(line), 300.0)
    for _ in range(4):
        lat, lon, _h = rdr2geo(g, line, pixel, h)
        h = _height(lat, lon)
    lat, lon, _h = rdr2geo(g, line, pixel, h)
    return lat, lon, h


def _incidence(g, line, pixel, lat, lon, h):
    from polsartools.geocoding.body import EARTH
    X = np.stack(EARTH.llh_to_xyz(lat, lon, h), -1)
    S, _, _ = g.orbit.interpolate(g.line_to_time(np.ravel(line)))
    S = S.reshape(X.shape)
    la, lo = np.radians(lat), np.radians(lon)
    n = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    u = (S - X) / np.linalg.norm(S - X, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.sum(u * n, -1)))


def make_biomass_product(out_dir, n_lines=640, n_pixels=160, gcp_line_offset=0.0, write_image=True):
    from netCDF4 import Dataset
    from osgeo import gdal, osr

    g = truth_geometry(n_lines, n_pixels)
    dta = g.line_time_interval
    tau0, dtau = 2 * g.near_range / C, 2 * g.range_pixel_spacing / C
    name = "bio_s3_scs__1s_20260110t132107_20260110t132128_t_g01_m01_c03_t038_f135"
    prod = os.path.join(out_dir, name.upper() + "_01_DL1LZS")
    ann, nav, mea = (os.path.join(prod, d) for d in ("annotation", "annotation/navigation", "measurement"))
    for d in (ann, nav, mea):
        os.makedirs(d, exist_ok=True)

    # ---- orbit file (EO-CFI, EARTH_FIXED, UTC, 1 s)
    o = g.orbit
    osv = "".join(
        f"<OSV><TAI>TAI={_iso(t + 37)}</TAI><UTC>UTC={_iso(t)}</UTC><UT1>UT1={_iso(t)}</UT1>"
        f"<Absolute_Orbit>0</Absolute_Orbit><X unit=\"m\">{p[0]:.3f}</X><Y unit=\"m\">{p[1]:.3f}</Y>"
        f"<Z unit=\"m\">{p[2]:.3f}</Z><VX unit=\"m/s\">{v[0]:.6f}</VX><VY unit=\"m/s\">{v[1]:.6f}</VY>"
        f"<VZ unit=\"m/s\">{v[2]:.6f}</VZ><Quality>0000000000000</Quality></OSV>"
        for t, p, v in zip(o.t, o.pos, o.vel))
    with open(os.path.join(nav, name + "_orb.xml"), "w") as f:
        f.write(f"""<?xml version="1.0" encoding="utf-8"?>
<Earth_Observation_File schemaVersion="3.0"><Earth_Observation_Header><Fixed_Header>
<File_Name>{name}_orb</File_Name><Mission>BIOMASS</Mission><File_Type>AUX_ORB___</File_Type></Fixed_Header>
<Variable_Header><Ref_Frame>EARTH_FIXED</Ref_Frame><Time_Reference>UTC</Time_Reference></Variable_Header>
</Earth_Observation_Header><Data_Block type="xml"><List_of_OSVs count="{len(o.t)}">{osv}</List_of_OSVs>
</Data_Block></Earth_Observation_File>""")

    # ---- LUT grid: wider than the image (as in the real file), 6 lines x 2 pixels
    t_rgc = (np.arange(-40, n_lines + 41, 6) + 0.448) * dta
    tau_rgc = tau0 + np.arange(-3, n_pixels + 4, 2) * dtau
    L, P = np.meshgrid(t_rgc / dta, (tau_rgc - tau0) / dtau, indexing="ij")
    lat, lon, h = _ground(g, L, P)
    inc = _incidence(g, L, P, lat, lon, h)
    t_slc = np.arange(0, n_lines, 40) * dta
    tau_slc = tau0 + np.arange(0, n_pixels, 20) * dtau
    with Dataset(os.path.join(ann, name + "_lut.nc"), "w") as d:
        d.setncattr("mission", "BIOMASS")
        d.setncattr("referenceAzimuthTime", _iso(0.0))
        for gname, ta, tr in (("RGC", t_rgc, tau_rgc), ("SLC", t_slc, tau_slc)):
            d.createDimension(f"relativeAzimuthTime{gname}", len(ta))
            d.createDimension(f"slantRangeTime{gname}", len(tr))
            d.createVariable(f"relativeAzimuthTime{gname}", "f8", (f"relativeAzimuthTime{gname}",))[:] = ta
            d.createVariable(f"slantRangeTime{gname}", "f8", (f"slantRangeTime{gname}",))[:] = tr
        dims = ("relativeAzimuthTimeRGC", "slantRangeTimeRGC")
        geo, rad, ion = d.createGroup("geometry"), d.createGroup("radiometry"), d.createGroup("ionosphereCorrection")
        for k, v in (("latitude", lat), ("longitude", lon), ("height", h), ("incidenceAngle", inc),
                     ("elevationAngle", inc - 2.0), ("terrainSlope", np.zeros_like(inc))):
            geo.createVariable(k, "f8", dims, fill_value=-9999.0)[:] = v
        rad.createVariable("sigmaNought", "f4", dims, fill_value=-9999.0)[:] = np.sin(np.radians(inc))
        rad.createVariable("gammaNought", "f4", dims, fill_value=-9999.0)[:] = np.tan(np.radians(inc))
        sd = ("relativeAzimuthTimeSLC", "slantRangeTimeSLC")
        shp = (len(t_slc), len(tau_slc))
        ion.createVariable("rangeShifts", "f4", sd, fill_value=-9999.0)[:] = np.full(shp, 77.0)
        ion.createVariable("azimuthShifts", "f4", sd, fill_value=-9999.0)[:] = np.full(shp, 2.0)

    # ---- main annotation (only the elements the reader uses, real tag names)
    with open(os.path.join(ann, name + "_annot.xml"), "w") as f:
        f.write(f"""<?xml version="1.0" encoding="utf-8"?>
<mainAnnotation><acquisitionInformation><mission>BIOMASS</mission><swath>S3</swath><productType>SCS</productType>
<polarisationList count="4"><polarisation>HH</polarisation><polarisation>HV</polarisation><polarisation>VH</polarisation><polarisation>VV</polarisation></polarisationList>
<startTime>{_iso(0)}</startTime><stopTime>{_iso((n_lines - 1) * dta)}</stopTime><missionPhaseID>TOM</missionPhaseID>
<absoluteOrbitNumber>3758</absoluteOrbitNumber><relativeOrbitNumber>38</relativeOrbitNumber><orbitPass>Ascending</orbitPass>
<platformHeading units="deg">-14.6</platformHeading><frame>135</frame></acquisitionInformation>
<sarImage><firstSampleSlantRangeTime units="s">{tau0!r}</firstSampleSlantRangeTime>
<lastSampleSlantRangeTime units="s">{tau0 + (n_pixels - 1) * dtau!r}</lastSampleSlantRangeTime>
<firstLineAzimuthTime>{_iso(0)}</firstLineAzimuthTime><lastLineAzimuthTime>{_iso((n_lines - 1) * dta)}</lastLineAzimuthTime>
<rangeTimeInterval units="s">{dtau!r}</rangeTimeInterval><azimuthTimeInterval units="s">{dta!r}</azimuthTimeInterval>
<rangePixelSpacing units="m">{C / 2 * dtau}</rangePixelSpacing><azimuthPixelSpacing units="m">53.6</azimuthPixelSpacing>
<numberOfSamples>{n_pixels}</numberOfSamples><numberOfLines>{n_lines}</numberOfLines><projection>Slant Range</projection>
<rangeCoordinateConversion count="0"/><datum><coordinateReferenceSystem>WGS84</coordinateReferenceSystem><geodeticReferenceFrame>WGS84</geodeticReferenceFrame></datum>
<pixelRepresentation>Abs Phase</pixelRepresentation><pixelQuantity>Beta-Nought</pixelQuantity><noDataValue>-9999.0</noDataValue></sarImage>
<instrumentParameters><prfList count="1"><prf><azimuthTime>{_iso(0)}</azimuthTime><value units="Hz">1485.94</value></prf></prfList>
<radarCarrierFrequency units="Hz">435000000.0</radarCarrierFrequency></instrumentParameters>
<processingParameters><processorVersion>4.2.2</processorVersion><orbitSource>Auxiliary</orbitSource><dcMethod>Geometry</dcMethod>
<faradayRotationCorrectionFlag>true</faradayRotationCorrectionFlag><ionosphericPhaseScreenCorrectionFlag>true</ionosphericPhaseScreenCorrectionFlag>
<groupDelayCorrectionFlag>true</groupDelayCorrectionFlag><autofocusFlag>false</autofocusFlag><groundProjectionFlag>false</groundProjectionFlag></processingParameters>
<dopplerParameters><dcEstimateList count="1"><dcEstimate><azimuthTime>{_iso(0)}</azimuthTime><t0 units="s">{tau0!r}</t0>
<geometryDCPolynomial count="2">-0.88 -69.1</geometryDCPolynomial></dcEstimate></dcEstimateList></dopplerParameters>
<ionosphereCorrection><ionosphereHeightUsed units="m">350000.0</ionosphereHeightUsed><faradayRotationCorrectionApplied>true</faradayRotationCorrectionApplied>
<autofocusShiftsApplied>false</autofocusShiftsApplied></ionosphereCorrection>
<geometry><heightModel version="COP-DEM_GLO-90-DGED-2021_1 EGM2008-2.5">Copernicus DEM</heightModel><heightModelUsedFlag>true</heightModelUsedFlag></geometry>
</mainAnnotation>""")

    # ---- measurement: abs = 1 everywhere, point target 30x brighter; phase 0; GCPs from truth
    if write_image:
        amp = np.ones((n_lines, n_pixels), np.float32)
        amp[POINT[0] - 1:POINT[0] + 2, POINT[1] - 1:POINT[1] + 2] = 30.0
        gl, gp = np.meshgrid(np.linspace(0, n_lines - 1, 5), np.linspace(0, n_pixels - 1, 4), indexing="ij")
        glat, glon, gh = _ground(g, gl - gcp_line_offset, gp)
        srs = osr.SpatialReference()
        srs.ImportFromEPSG(4979)
        gcps = [gdal.GCP(float(x), float(y), float(z), float(p), float(l))
                for x, y, z, p, l in zip(glon.ravel(), glat.ravel(), gh.ravel(), gp.ravel(), gl.ravel())]
        for kind, val in (("abs", amp), ("phase", np.zeros_like(amp))):
            ds = gdal.GetDriverByName("GTiff").Create(os.path.join(mea, f"{name}_i_{kind}.tiff"),
                                                      n_pixels, n_lines, 4, gdal.GDT_Float32)
            for b in range(4):
                ds.GetRasterBand(b + 1).WriteArray(val)
            ds.SetGCPs(gcps, srs.ExportToWkt())
            ds = None
    return {"dir": prod, "geom": g, "name": name, "lut_axes": (t_rgc, tau_rgc), "inc": inc}
