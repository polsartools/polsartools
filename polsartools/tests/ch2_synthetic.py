"""Synthetic Chandrayaan-2 DFSAR SLI product (south polar, left looking, zero-Doppler)
with the real product's file layout and label tags, a body-fixed lunar orbit, a
cratered synthetic DEM, a DEM-simulated image and an ISRO-style lat/lon grid whose
timing is label time + geo_error_time_seconds (as found on the real product
ch2_sar_ncxl_20191027t200452317)."""
from __future__ import annotations

import os

import numpy as np
from osgeo import gdal, osr

from polsartools.geocoding.body import MOON
from polsartools.geocoding.geometry import SARGeometry
from polsartools.geocoding.orbit import Orbit
from polsartools.geocoding.rangedoppler import rdr2geo

C = 299792458.0
GM_MOON = 4.9028e12
W_MOON = 2 * np.pi / (27.321661 * 86400.0)
BASE = "ch2_sar_ncxl_20191027t200452317"
UNIX0 = 1572206681.838
STERE_S = "+proj=stere +lat_0=-90 +lon_0=0 +k=1 +x_0=0 +y_0=0 +R=1737400 +units=m +no_defs"


def make_orbit(n=121, dt=0.5, alt=101900.0, plane_lon=-150.0, u0_deg=-89.3):
    """Circular polar orbit, ascending, converted to the rotating body-fixed frame."""
    r = MOON.a + alt
    nn = np.sqrt(GM_MOON / r ** 3)
    t = np.arange(n) * dt
    u = np.radians(u0_deg) + nn * t
    Om = np.radians(plane_lon)
    Pi = r * np.stack([np.cos(u) * np.cos(Om), np.cos(u) * np.sin(Om), np.sin(u)], -1)
    Vi = r * nn * np.stack([-np.sin(u) * np.cos(Om), -np.sin(u) * np.sin(Om), np.cos(u)], -1)
    th = W_MOON * t      # body rotation since t=0
    c, s = np.cos(th), np.sin(th)
    P = np.stack([c * Pi[:, 0] + s * Pi[:, 1], -s * Pi[:, 0] + c * Pi[:, 1], Pi[:, 2]], -1)
    Vr = np.stack([c * Vi[:, 0] + s * Vi[:, 1], -s * Vi[:, 0] + c * Vi[:, 1], Vi[:, 2]], -1)
    V = Vr - np.cross([0.0, 0.0, W_MOON], P)
    return t, P, V


class SynthDEM:
    """Cratered terrain in south polar stereographic metres (analytic + raster)."""

    def __init__(self, bounds, res=25.0, seed=3, base=-2000.0):
        rng = np.random.default_rng(seed)
        self.x0, self.y0, self.x1, self.y1 = bounds
        self.res = res
        n = 160
        self.cx = rng.uniform(self.x0, self.x1, n)
        self.cy = rng.uniform(self.y0, self.y1, n)
        self.cr = rng.uniform(300, 2500, n)
        self.cd = rng.uniform(0.08, 0.2, n) * self.cr
        self.base = base
        xs = np.arange(self.x0, self.x1, res) + res / 2
        ys = np.arange(self.y1, self.y0, -res) - res / 2
        X, Y = np.meshgrid(xs, ys)
        self.gt = (self.x0, res, 0.0, self.y1, 0.0, -res)
        H = self.base + 300 * np.sin(X / 7000.0) * np.cos(Y / 9000.0)
        for cx, cy, cr, cd in zip(self.cx, self.cy, self.cr, self.cd):   # craters, local windows
            c0, c1 = np.searchsorted(xs, [cx - 2 * cr, cx + 2 * cr])
            r0, r1 = np.searchsorted(-ys, [-(cy + 2 * cr), -(cy - 2 * cr)])
            if c1 <= c0 or r1 <= r0:
                continue
            d = np.hypot(X[r0:r1, c0:c1] - cx, Y[r0:r1, c0:c1] - cy) / cr
            H[r0:r1, c0:c1] += -cd * np.exp(-(d / 0.7) ** 4) + 0.25 * cd * np.exp(-((d - 1.0) / 0.25) ** 2)
        self.H = H.astype(np.float32)

    def sample(self, x, y):
        c = (x - self.gt[0]) / self.res - 0.5
        r = (self.gt[3] - y) / self.res - 0.5
        H = self.H
        c0 = np.clip(np.floor(c).astype(int), 0, H.shape[1] - 2)
        r0 = np.clip(np.floor(r).astype(int), 0, H.shape[0] - 2)
        fc, fr = c - c0, r - r0
        return (H[r0, c0] * (1 - fc) * (1 - fr) + H[r0, c0 + 1] * fc * (1 - fr)
                + H[r0 + 1, c0] * (1 - fc) * fr + H[r0 + 1, c0 + 1] * fc * fr)

    def write(self, path, int16_radius=False):
        arr = self.H if not int16_radius else np.round(self.H / 0.5).astype(np.int16)
        d = gdal.GetDriverByName("GTiff").Create(path, arr.shape[1], arr.shape[0], 1,
                                                 gdal.GDT_Int16 if int16_radius else gdal.GDT_Float32)
        d.SetGeoTransform(self.gt)
        s = osr.SpatialReference()
        s.ImportFromProj4(STERE_S)
        d.SetProjection(s.ExportToWkt())
        b = d.GetRasterBand(1)
        b.WriteArray(arr)
        if int16_radius:
            b.SetScale(0.5)
            b.SetOffset(MOON.a)
        d = None
        return path


def _ll_to_xy(lat, lon):
    rho = 2 * MOON.a * np.tan(np.radians(90 + lat) / 2)   # south polar stereographic, k0=1
    lo = np.radians(lon)
    return rho * np.sin(lo), rho * np.cos(lo)


def rdr2geo_dem(geom, line, pix, dem, n_iter=5):
    h = np.full(np.shape(line), dem.base)
    for _ in range(n_iter):
        lat, lon, _ = rdr2geo(geom, line, pix, h)
        x, y = _ll_to_xy(lat, lon)
        h = dem.sample(x, y)
    lat, lon, hh = rdr2geo(geom, line, pix, h)
    return lat, lon, hh, x, y


def _xy_to_xyz(x, y, h):
    rho = np.hypot(x, y)
    lat = -90.0 + 2 * np.degrees(np.arctan(rho / (2 * MOON.a)))
    lon = np.degrees(np.arctan2(x, y))
    return np.stack(MOON.llh_to_xyz(lat, lon, h), -1)


def _local_cos_inc(geom, line, pix, dem):
    """cos(local incidence) from the DEM surface normal and the look vector."""
    lat, lon, h, x, y = rdr2geo_dem(geom, line, pix, dem)
    e = 10.0
    dPx = _xy_to_xyz(x + e, y, dem.sample(x + e, y)) - _xy_to_xyz(x - e, y, dem.sample(x - e, y))
    dPy = _xy_to_xyz(x, y + e, dem.sample(x, y + e)) - _xy_to_xyz(x, y - e, dem.sample(x, y - e))
    n = np.cross(dPx, dPy)
    P = np.stack(MOON.llh_to_xyz(lat, lon, h), -1)
    n *= np.sign(np.sum(n * P, -1))[:, None]          # outward
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    S, _, _ = geom.orbit.interpolate(geom.line_to_time(line))
    los = S - P
    los /= np.linalg.norm(los, axis=-1, keepdims=True)
    return np.sum(n * los, -1)


def _label(path, p):
    pol_info = "".join(
        f"""
                <isda:polarization_info>
                    <isda:polarization>{pol}</isda:polarization>
                    <isda:gain_imbalance>1.0</isda:gain_imbalance>
                </isda:polarization_info>""" for pol in ("HH", "HV", "VH", "VV"))
    txt = f"""<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<Product_Observational xmlns="http://pds.nasa.gov/pds4/pds/v1" xmlns:isda="https://isda.issdc.gov.in/pds4/isda/v1">
    <Observation_Area>
        <Mission_Area>
            <isda:Product_Parameters>
                <isda:product_id>9999999</isda:product_id>
                <isda:product_type>L1A-SLANT-RANGE</isda:product_type>
                <isda:output_line_spacing unit="m">{p['line_spacing']:.6f}</isda:output_line_spacing>
                <isda:output_pixel_spacing unit="m">{p['dr']:.6f}</isda:output_pixel_spacing>
                <isda:no_scans>{p['n_lines']}</isda:no_scans>
                <isda:no_pixels>{p['n_pix']}</isda:no_pixels>
                <isda:pulse_bandwidth>7.500000e+06</isda:pulse_bandwidth>
                <isda:sampling_frequency unit="Hz">{p['fs']:.6e}</isda:sampling_frequency>
                <isda:slant_range_near_edge>{p['near']:.6f}</isda:slant_range_near_edge>{pol_info}
                <isda:scene_start_time>2019-10-27T20:04:52Z</isda:scene_start_time>
                <isda:scene_end_time>2019-10-27T20:05:18Z</isda:scene_end_time>
                <isda:incidence_angle unit="deg">{p['inc']:.6f}</isda:incidence_angle>
                <isda:spacecraft_altitude>101900.000000</isda:spacecraft_altitude>
                <isda:semi_major_radius unit="m">1737400.000000</isda:semi_major_radius>
                <isda:semi_minor_radius unit="m">1737400.000000</isda:semi_minor_radius>
                <isda:node>ASCENDING</isda:node>
                <isda:look_direction>LEFT</isda:look_direction>
                <isda:pulse_repetition_frequency>{p['prf']:.6f}</isda:pulse_repetition_frequency>
                <isda:frequency_band>L</isda:frequency_band>
                <isda:radar_center_frequency unit="Hz">1.250000e+09</isda:radar_center_frequency>
                <isda:zero_doppler_time_first_line>{p['zd_first']:.6f}</isda:zero_doppler_time_first_line>
                <isda:zero_doppler_time_last_line>{p['zd_last']:.6f}</isda:zero_doppler_time_last_line>
                <isda:doppler_centroid>31.248835</isda:doppler_centroid>
                <isda:calibration_constant>80.000000</isda:calibration_constant>
                <isda:remarks>synthetic</isda:remarks>
                <isda:geo_error_quality_flag>1</isda:geo_error_quality_flag>
                <isda:geo_error_time_seconds>{p['geo_dt']:.6f}</isda:geo_error_time_seconds>
                <isda:geo_error_range_meters>{p['geo_dr']:.6f}</isda:geo_error_range_meters>
            </isda:Product_Parameters>
            <isda:Geometry_Parameters>
                <isda:centre_latitude unit="deg">{p['clat']:.6f}</isda:centre_latitude>
                <isda:centre_longitude unit="deg">{p['clon']:.6f}</isda:centre_longitude>
            </isda:Geometry_Parameters>
        </Mission_Area>
    </Observation_Area>
</Product_Observational>
"""
    with open(path, "w") as f:
        f.write(txt)


def make_ch2_product(out_dir, n_lines=4000, n_pix=256, prf=300.0, fs=3.125e6, near=112500.0,
                     t_first=12.0, geo_dt=-1.797249, geo_dr=577.02, seed=3):
    """Write the product; returns dict with the true geometry, DEM paths and parameters."""
    day = os.path.join(out_dir, "data", "calibrated", "20191027")
    geo = os.path.join(out_dir, "geometry", "calibrated", "20191027")
    os.makedirs(day, exist_ok=True)
    os.makedirs(geo, exist_ok=True)
    t, P, V = make_orbit()
    orbit = Orbit(np.datetime64(int(round(UNIX0 * 1e6)), "us").astype("datetime64[ns]"), t, P, V, order=8)
    dr = C / (2 * fs)
    geom = SARGeometry(orbit, t_first, 1.0 / prf, near, dr, n_lines, n_pix, C / 1.25e9, "left", True, body=MOON)

    # DEM around the footprint
    L = np.array([0, 0, n_lines - 1, n_lines - 1, n_lines // 2])
    Pp = np.array([0, n_pix - 1, 0, n_pix - 1, n_pix // 2])
    lat, lon, _ = rdr2geo(geom, L, Pp, -2000.0)
    x, y = _ll_to_xy(lat, lon)
    pad = 8000.0
    dem = SynthDEM((x.min() - pad, y.min() - pad, x.max() + pad, y.max() + pad), seed=seed)
    dem_path = dem.write(os.path.join(out_dir, "synthetic_lola.tif"))
    dem_r = dem.write(os.path.join(out_dir, "synthetic_lola_int16_radius.tif"), int16_radius=True)

    # image: DEM-simulated backscatter in radar geometry
    # (computed every 4th line and interpolated: lines are ~5 m apart, the DEM 25 m)
    lc = np.r_[np.arange(0, n_lines, 4), n_lines - 1].astype(float)
    ll, pp = np.meshgrid(lc, np.arange(n_pix, dtype=float), indexing="ij")
    cc = _local_cos_inc(geom, ll.ravel(), pp.ravel(), dem).reshape(len(lc), n_pix)
    ci = np.empty((n_lines, n_pix))
    for j in range(n_pix):
        ci[:, j] = np.interp(np.arange(n_lines), lc, cc[:, j])
    amp = np.sqrt(np.clip(ci, 0.02, None))
    rng = np.random.default_rng(seed)
    cal = 1.0 / np.sqrt(10 ** (80.0 / 10))
    for pol, k in (("hh", 1.0), ("hv", 0.3), ("vh", 0.3), ("vv", 0.9)):
        ph = rng.uniform(0, 2 * np.pi, amp.shape)
        z = k * amp * np.exp(1j * ph) / cal
        d = gdal.GetDriverByName("GTiff").Create(os.path.join(day, f"{BASE}_d_sli_xx_fp_{pol}_g26.tif"),
                                                 n_pix, n_lines, 2, gdal.GDT_Float32)
        d.GetRasterBand(1).WriteArray(z.real.astype(np.float32))
        d.GetRasterBand(2).WriteArray(z.imag.astype(np.float32))
        d = None

    # orbit csv (unix time, ISO time, x y z, vx vy vz, librations, rates, roll pitch yaw)
    with open(os.path.join(geo, f"{BASE}_g_oat_xx_fp_xx_g26.csv"), "w", newline="") as f:
        f.write("Abstime(sec),yyyy-mm-ddTHH:MM:SS.sss,x(m),y(m),z(m),xdot(m/s),ydot(m/s),zdot(m/s),"
                "phi(deg.),psi(deg.),theta(deg.),phidot(deg./sec),psidot(deg./sec),thetadot(deg./sec),"
                "roll(deg.),pitch(deg.),yaw(deg.)\r\n")
        for i in range(len(t)):
            iso = str(np.datetime64(int(round((UNIX0 + t[i]) * 1e3)), "ms"))
            f.write(f"{UNIX0 + t[i]:.6f},{iso},{P[i, 0]:.6f},{P[i, 1]:.6f},{P[i, 2]:.6f},"
                    f"{V[i, 0]:.6f},{V[i, 1]:.6f},{V[i, 2]:.6f},29.766803,23.754479,356.342627,"
                    f"0.000152673,-0.000000117,-0.000000195,26.0,-0.02,0.01\r\n")

    # ISRO-style grid: every 32 lines/pixels, on the terrain, true (= corrected) timing
    gl, gp = np.meshgrid(np.arange(0, n_lines + 32, 32, dtype=float), np.arange(0, n_pix + 32, 32, dtype=float),
                         indexing="ij")
    glat, glon, gh, _, _ = rdr2geo_dem(geom, gl.ravel(), gp.ravel(), dem)
    S, _, _ = orbit.interpolate(geom.line_to_time(gl.ravel()))
    R = geom.pixel_to_range(gp.ravel())
    Pg = np.stack(MOON.llh_to_xyz(glat, glon, gh), -1)
    los = (S - Pg) / np.linalg.norm(S - Pg, axis=1, keepdims=True)
    inc = np.degrees(np.arccos(np.sum(los * Pg / np.linalg.norm(Pg, axis=1, keepdims=True), 1)))
    with open(os.path.join(geo, f"{BASE}_g_sli_xx_fp_xx_g26.csv"), "w", newline="") as f:
        f.write("Latitude(deg.),Longitude(deg.),Slant_Range(m),Incidence_Angle(deg.)\r\n")
        for a, b, c, d in zip(glat, glon, R, inc):
            f.write(f"{a:.6f},{b:.6f},{c:.6f},{d:.6f}\r\n")
    with open(os.path.join(geo, f"{BASE}_g_xxx_xx_fp_xx_g26.xml"), "w") as f:
        f.write('<?xml version="1.0"?>\n<Product_Observational xmlns="http://pds.nasa.gov/pds4/pds/v1" '
                'xmlns:isda="https://isda.issdc.gov.in/pds4/isda/v1"><Observation_Area><Mission_Area>\n'
                f"<isda:sli_grid_no_samples>{gl.shape[1]}</isda:sli_grid_no_samples>\n"
                f"<isda:sli_grid_no_records>{gl.shape[0]}</isda:sli_grid_no_records>\n"
                "</Mission_Area></Observation_Area></Product_Observational>\n")

    tm = 0.5 * (geom.first_line_time + geom.last_line_time)
    Sm, Vm, _ = orbit.interpolate(np.array([tm]))
    vg = float(np.linalg.norm(Vm) * MOON.a / np.linalg.norm(Sm))
    p = {"line_spacing": vg / prf, "dr": dr, "n_lines": n_lines, "n_pix": n_pix, "fs": fs, "near": near,
         "inc": float(np.median(inc)), "prf": prf,
         "zd_first": UNIX0 + t_first - geo_dt, "zd_last": UNIX0 + geom.last_line_time - geo_dt,
         "geo_dt": geo_dt, "geo_dr": geo_dr, "clat": float(lat[-1]), "clon": float(lon[-1])}
    _label(os.path.join(day, f"{BASE}_d_sli_xx_fp_xx_g26.xml"), p)
    return {"dir": out_dir, "geom": geom, "dem": dem_path, "dem_int16_radius": dem_r, "params": p,
            "grid_heights": gh, "dem_obj": dem}
