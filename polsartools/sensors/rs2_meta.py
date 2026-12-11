"""RADARSAT-2 product.xml -> polsartools metadata (geometry, calibration, tie points)."""
from __future__ import annotations

import os
import xml.etree.ElementTree as ET

import numpy as np

_NS = {"rs2": "http://www.rsi.ca/rs2/prod/xml/schemas"}
C = 299792458.0


def _t(s):
    return np.datetime64(s.strip().rstrip("Z"), "ns")


def read_rs2_meta(in_dir: str, bsc: str = None):
    """Parse ``product.xml`` in ``in_dir``.

    Returns (meta, aux): ``meta`` holds the source/body/orbit/radar_grid/calibration/
    geolocation sections of polsartools.json for the FULL-resolution SLC grid;
    ``aux`` holds arrays for polsartools_aux.npz (tie points).
    """
    from polsartools.geocoding.body import EARTH
    from polsartools.geocoding.geometry import SARGeometry
    from polsartools.geocoding.orbit import Orbit
    from polsartools.meta.sidecar import new_meta

    path = in_dir if in_dir.endswith(".xml") else os.path.join(in_dir, "product.xml")
    root = ET.parse(path).getroot()

    def find(p):
        el = root.find(p, _NS)
        if el is None:
            raise KeyError(p)
        return el

    def txt(p):
        return find(p).text.strip()

    def num(p):
        return float(txt(p))

    sa, igp, ia = "rs2:sourceAttributes", "rs2:imageGenerationParameters", "rs2:imageAttributes"
    oi = f"{sa}/rs2:orbitAndAttitude/rs2:orbitInformation"
    svs = root.findall(f"{oi}/rs2:stateVector", _NS)
    times = np.array([_t(sv.find("rs2:timeStamp", _NS).text) for sv in svs])
    ref = times[0]
    tsec = (times - ref) / np.timedelta64(1, "s")
    pos = np.array([[float(sv.find(f"rs2:{c}Position", _NS).text) for c in "xyz"] for sv in svs])
    vel = np.array([[float(sv.find(f"rs2:{c}Velocity", _NS).text) for c in "xyz"] for sv in svs])
    orbit = Orbit(ref, tsec, pos, vel, order=8, frame="ECEF (WGS84)")

    f0 = num(f"{sa}/rs2:radarParameters/rs2:radarCenterFrequency")
    look_side = txt(f"{sa}/rs2:radarParameters/rs2:antennaPointing").lower()
    product_type = txt(f"{igp}/rs2:generalProcessingInformation/rs2:productType")
    sp = f"{igp}/rs2:sarProcessingInformation"
    t_first = float(orbit.to_seconds(_t(txt(f"{sp}/rs2:zeroDopplerTimeFirstLine"))))
    t_last = float(orbit.to_seconds(_t(txt(f"{sp}/rs2:zeroDopplerTimeLastLine"))))
    ra = f"{ia}/rs2:rasterAttributes"
    n_lines = int(txt(f"{ra}/rs2:numberOfLines"))
    n_pix = int(txt(f"{ra}/rs2:numberOfSamplesPerLine"))
    pix_spacing = num(f"{ra}/rs2:sampledPixelSpacing")
    line_spacing = num(f"{ra}/rs2:sampledLineSpacing")
    line_order = txt(f"{ra}/rs2:lineTimeOrdering")
    pix_order = txt(f"{ra}/rs2:pixelTimeOrdering")
    dt_line = (t_last - t_first) / (n_lines - 1)  # zeroDopplerTimeFirst/LastLine = stored order
    if (line_order == "Decreasing") != (dt_line < 0):
        raise ValueError("lineTimeOrdering inconsistent with first/last line times")
    near_edge = num(f"{sp}/rs2:slantRangeNearEdge")
    is_slant = product_type in ("SLC", "SSC")
    sign = -1.0 if pix_order == "Decreasing" else 1.0
    srgr, srgr_origin = None, 0.0
    if is_slant:
        near_range = near_edge if sign > 0 else near_edge + (n_pix - 1) * pix_spacing
    else:
        sr = root.findall(f"{igp}/rs2:slantRangeToGroundRange", _NS)
        el = sr[len(sr) // 2]
        srgr = np.array(el.find("rs2:groundToSlantRangeCoefficients", _NS).text.split(), float)
        g0 = float(el.find("rs2:groundRangeOrigin", _NS).text)
        srgr_origin = g0 if sign > 0 else g0 - (n_pix - 1) * pix_spacing
        near_range = float(np.polynomial.polynomial.polyval(-srgr_origin, srgr))

    geom = SARGeometry(orbit, t_first, dt_line, float(near_range), sign * pix_spacing, n_lines, n_pix,
                       C / f0, look_side, is_slant, srgr, srgr_origin, body=EARTH)

    tps = root.findall(f"{ia}/rs2:geographicInformation/rs2:geolocationGrid/rs2:imageTiePoint", _NS)
    tie = np.array([[float(tp.find(f"rs2:imageCoordinate/rs2:{k}", _NS).text) for k in ("line", "pixel")]
                    + [float(tp.find(f"rs2:geodeticCoordinate/rs2:{k}", _NS).text)
                       for k in ("latitude", "longitude", "height")] for tp in tps])

    meta = new_meta(n_lines, n_pix, sensor="RADARSAT-2", geometry_status="full")
    meta.update(geom.to_meta())
    meta["radar_grid"].update({"azimuth_spacing": line_spacing, "range_spacing_nominal": pix_spacing,
                               "line_time_ordering": line_order, "pixel_time_ordering": pix_order,
                               "prf": num(f"{sa}/rs2:radarParameters/rs2:pulseRepetitionFrequency"),
                               "incidence_near_deg": num(f"{sp}/rs2:incidenceAngleNearRange"),
                               "incidence_far_deg": num(f"{sp}/rs2:incidenceAngleFarRange")})
    meta["source"] = {
        "sensor": "RADARSAT-2",
        "product_id": txt("rs2:productId"),
        "product_type": product_type,
        "beam_mode": txt(f"{sa}/rs2:beamModeMnemonic"),
        "polarizations": txt(f"{sa}/rs2:radarParameters/rs2:polarizations").split(),
        "pass_direction": txt(f"{oi}/rs2:passDirection"),
        "orbit_source": txt(f"{oi}/rs2:orbitDataSource"),
        "look_side": look_side,
        "acquisition_start_utc": txt(f"{sa}/rs2:rawDataStartTime"),
        "product_dir": os.path.abspath(os.path.dirname(path)),
        "data_files": {el.get("pole"): el.text.strip()
                       for el in root.findall(f"{ia}/rs2:fullResolutionImageData", _NS)},
    }
    meta["calibration"] = {"applied": bsc, "lut_file": {"sigma0": "lutSigma.xml", "beta0": "lutBeta.xml",
                                                        "gamma0": "lutGamma.xml"}.get(bsc),
                           "form": "amplitude = DN / gain(pixel)" if bsc else None}
    meta["geolocation"] = {
        "tie_points": "aux:tie_points" if len(tie) else None,
        "tie_point_columns": ["line", "pixel", "lat", "lon", "height"],
        "scene_center": [float(np.mean(tie[:, 2])), float(np.mean(tie[:, 3]))] if len(tie) else None,
        "terrain_height": num(f"{ia}/rs2:geographicInformation/rs2:referenceEllipsoidParameters/rs2:geodeticTerrainHeight"),
    }
    aux = {"tie_points": tie} if len(tie) else {}
    return meta, aux
