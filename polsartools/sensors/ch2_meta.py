"""Chandrayaan-2 DFSAR (L1 calibrated, PDS4) -> polsartools geometry metadata.

Files used (one product folder as delivered by ISSDC/PRADAN)::

    data/calibrated/<date>/*_d_sli_xx_<mode>_xx_*.xml        SLI label (isda:* timing, radar)
    geometry/calibrated/<date>/*_g_oat_xx_*.csv              orbit + attitude (Lunar Fixed Frame)
    geometry/calibrated/<date>/*_g_sli_xx_*.csv              lat/lon/slant range/incidence grid
    geometry/calibrated/<date>/*_g_xxx_xx_*.xml              grid sizes (optional)

Findings on the real product ch2_sar_ncxl_20191027t200452317 (south pole, 2026-12-11):

* The orbit is body-fixed: the given velocities equal d(position)/dt to 1.5 mm/s,
  while a rotating-frame mix-up would show ~0.15 m/s at -88 deg (more elsewhere).
* Zero-Doppler geometry: the g_sli grid points fit one linear time-vs-line law to
  0.01 line rms (a 31 Hz Doppler-centroid geometry would spread ~20 lines across range).
* Left looking (label ``look_direction``; the grid agrees). Range is linear:
  R = slant_range_near_edge + pixel * c / (2 * sampling_frequency), grid residual < 0.5 m.
* The grid's timing is the label's ``zero_doppler_time_first_line`` plus
  ``geo_error_time_seconds`` (-1.797249 s, i.e. -2.77 km along track) to 1 microsecond:
  the label times are uncorrected, the grid is corrected. ``timing="auto"`` follows
  the grid. ``geo_error_range_meters`` (577 m) is NOT in the grid's slant ranges;
  whether the grid lat/lon contain it is tested by :func:`check_ch2_geolocation`
  with a lunar DEM.
* Grid heights are not given; the heights each grid point implies (zero-Doppler +
  slant range on the 1737.4 km sphere) are -2.9..-1.1 km here, plausible for the
  DEM ISRO used (LOLA). With a DEM, the check compares them.
* ME vs PA lunar frame is not stated in the product. A frame error would show up as a
  constant shift against LOLA in :func:`polsartools.check_dem_registration`.
"""
from __future__ import annotations

import glob
import json
import os
import xml.etree.ElementTree as ET

import numpy as np

C = 299792458.0
_GRID_STEP = 32


# ----------------------------------------------------------------------------- files
def _one(pattern, required=True):
    hits = sorted(glob.glob(pattern))
    if not hits:
        if required:
            raise FileNotFoundError(pattern)
        return None
    return hits[0]


def find_ch2_files(in_dir, product="sli"):
    """Paths of the label, orbit, grid and image files of one CH2 DFSAR product folder."""
    p = product.lower()
    d = os.path.join(in_dir, "data", "calibrated", "*")
    g = os.path.join(in_dir, "geometry", "calibrated", "*")
    files = {
        "label": _one(os.path.join(d, f"*_d_{p}_xx_*.xml")),
        "oat_csv": _one(os.path.join(g, "*_g_oat_*.csv")),
        "grid_csv": _one(os.path.join(g, f"*_g_{p}_*.csv"), required=False),
        "grid_xml": _one(os.path.join(g, "*_g_xxx_*.xml"), required=False),
        "images": {},
    }
    for f in sorted(glob.glob(os.path.join(d, f"*_d_{p}_xx_*.tif"))):
        pol = os.path.basename(f).split("_")[-2].upper()
        files["images"][pol] = f
    return files


# ----------------------------------------------------------------------------- label
def _local(tag):
    return tag.rsplit("}", 1)[-1]


def read_ch2_label(path):
    """isda:* parameters of a DFSAR PDS4 label as a flat dict (numbers converted)."""
    root = ET.parse(path).getroot()
    out, pols = {}, []
    for el in root.iter():
        name = _local(el.tag)
        if name == "polarization_info":
            pi = {_local(c.tag): _num(c.text) for c in el}
            pols.append(pi)
            continue
        if len(el) == 0 and el.text and el.text.strip():
            out.setdefault(name, _num(el.text))
    out["polarization_info"] = pols
    out["polarizations"] = [p.get("polarization") for p in pols]
    return out


def _num(s):
    s = (s or "").strip()
    try:
        return float(s)
    except ValueError:
        return s


# ----------------------------------------------------------------------------- orbit
def read_ch2_oat(path):
    """g_oat csv -> (Orbit, table dict). Columns: Abstime(sec) [unix UTC], ISO time,
    x y z [m], xdot ydot zdot [m/s] in the Lunar Fixed Frame, libration angles and
    rates, roll pitch yaw [deg]."""
    from polsartools.geocoding.orbit import Orbit
    with open(path) as f:
        header = f.readline().strip().split(",")
    a = np.genfromtxt(path, delimiter=",", skip_header=1, usecols=[0] + list(range(2, len(header))))
    a = a[np.isfinite(a[:, 0])]
    t_unix = a[:, 0]
    ref = np.datetime64(int(round(t_unix[0] * 1e6)), "us").astype("datetime64[ns]")
    orbit = Orbit(ref, t_unix - t_unix[0], a[:, 1:4], a[:, 4:7], order=8,
                  frame="Moon body-fixed ('Lunar Fixed Frame' of g_oat; ME vs PA not stated)")
    tab = {"t_unix": t_unix, "libration": a[:, 7:10], "libration_rate": a[:, 10:13],
           "attitude_rpy": a[:, 13:16], "unix_ref": float(t_unix[0])}
    return orbit, tab


MOON_RATE = 2 * np.pi / (27.321661 * 86400.0)   # rad/s


def orbit_frame_check(orbit):
    """Velocity vs d(position)/dt [m/s] and the size of the frame-rotation term at
    this orbit: a body-fixed orbit has the first << the second.

    Also fits ``v - dP/dt = w' (z x r)``: w' = 0 for a clean body-fixed orbit; w' = +-1 x
    the Moon rate means the velocities kept (or got the wrong sign of) the frame rotation
    term. ``rotation_fit_residual`` says how well that one-parameter model explains the
    difference."""
    t, P, V = orbit.t, orbit.pos, orbit.vel
    fd = (P[2:] - P[:-2]) / (t[2:] - t[:-2])[:, None]
    d = V[1:-1] - fd
    dv = np.linalg.norm(d, axis=1)
    zr = np.cross([0.0, 0.0, 1.0], P[1:-1])
    wfit = float(np.sum(d * zr) / np.sum(zr * zr))
    rfit = float(np.max(np.linalg.norm(d - wfit * zr, axis=1)))
    wxr = np.linalg.norm(np.cross([0.0, 0.0, MOON_RATE], P), axis=1)
    return {"vel_minus_dpos_dt_max": float(dv.max()), "rotation_term_mean": float(wxr.mean()),
            "body_fixed": bool(dv.max() < 0.2 * max(wxr.mean(), 0.05)),
            "rotation_fit_rad_s": wfit, "rotation_fit_x_moon_rate": wfit / MOON_RATE,
            "rotation_fit_residual": rfit}


def derived_velocity(orbit):
    """d(position)/dt from the orbit positions (2nd-order finite differences)."""
    return np.gradient(orbit.pos, orbit.t, axis=0, edge_order=2)


# ----------------------------------------------------------------------------- grid
def read_ch2_grid(path, n_samples=None, step=_GRID_STEP):
    """g_sli csv -> dict of (rows, cols) arrays: line, pixel, lat, lon, R, inc.

    Points are every ``step`` lines/pixels starting at (0, 0), stored row by row.
    ``n_samples`` comes from the g_xxx label; otherwise it is found where the slant
    range drops back to the near edge."""
    a = np.genfromtxt(path, delimiter=",", skip_header=1)
    a = a[np.all(np.isfinite(a[:, :3]), axis=1)]
    if not n_samples:
        drops = np.where(np.diff(a[:, 2]) < 0)[0]
        n_samples = int(drops[0] + 1) if len(drops) else len(a)
    n_samples = int(n_samples)
    rows = len(a) // n_samples
    a = a[:rows * n_samples].reshape(rows, n_samples, -1)
    line, pix = np.meshgrid(np.arange(rows) * float(step), np.arange(n_samples) * float(step), indexing="ij")
    return {"line": line, "pixel": pix, "lat": a[..., 0], "lon": a[..., 1], "R": a[..., 2],
            "inc": a[..., 3] if a.shape[-1] > 3 else None, "step": step}


def grid_samples_from_xml(path, product="sli"):
    if not path:
        return None
    try:
        lab = read_ch2_label(path)
        return int(lab.get(f"{product}_grid_no_samples"))
    except Exception:
        return None


def solve_grid_points(orbit, body, lat, lon, R, t_guess, n_iter=8):
    """Zero-Doppler time and height of points given lat/lon and slant range.

    Height is unknown in the CH2 grids; for each point find h on the body so that the
    point is in the zero-Doppler plane at slant range R. Returns (t, h)."""
    lat, lon, R = (np.asarray(x, float) for x in (lat, lon, R))
    la, lo = np.radians(lat), np.radians(lon)
    u = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    h = np.zeros(lat.shape)
    t = np.broadcast_to(np.asarray(t_guess, float), lat.shape).copy()
    for _ in range(n_iter):
        P = (body.a + h)[..., None] * u
        for _ in range(6):
            S, V, A = orbit.interpolate(t)
            D = P - S
            t = t - np.sum(D * V, -1) / (-np.sum(V * V, -1) + np.sum(D * A, -1))
        S, _, _ = orbit.interpolate(t)
        D = P - S
        rng = np.linalg.norm(D, axis=-1)
        h = h - (rng - R) / np.sum(D / rng[..., None] * u, -1)
    return t, h


def fit_line_timing(line, t):
    """t = t0 + line * dt by least squares -> (t0, dt, residual in lines)."""
    A = np.vstack([np.ones(line.size), line.ravel()]).T
    (t0, dt), *_ = np.linalg.lstsq(A, t.ravel(), rcond=None)
    return float(t0), float(dt), (t - (t0 + dt * line)) / dt


# ----------------------------------------------------------------------------- main
def read_ch2_meta(in_dir, product="sli", timing="auto", range_offset=0.0, look_side=None,
                  n_lines=None, n_pixels=None, orbit_velocity="auto", verbose=False):
    """Chandrayaan-2 DFSAR product folder -> (meta, aux) for polsartools.json.

    timing
        "auto"   follow the product's lat/lon grid (= label time + geo_error_time_seconds
                 on the products checked so far); falls back to "corrected" without a grid.
        "grid"   time of line 0 fitted to the grid (error if there is no grid).
        "corrected"  label ``zero_doppler_time_first_line`` + ``geo_error_time_seconds``.
        "label"  label time as is (no geolocation correction).
        float    label time + this many seconds.
    range_offset
        metres added to ``slant_range_near_edge`` (e.g. the label's ``geo_error_range_meters``
        if :func:`check_ch2_geolocation` with a DEM says the grid includes it).
    orbit_velocity
        "given"   the g_oat velocities as they are.
        "derived" d(position)/dt (positions are always used as given).
        "auto"    "given" when the velocities match d(position)/dt; when they do not (seen on
                  the 2023 CP product: an extra 2x Moon-rate rotation term), the set whose
                  zero-Doppler times fit the lat/lon grid better, i.e. the one ISRO's
                  processor used. Without a grid: "given".
    """
    from polsartools.geocoding.body import MOON
    from polsartools.geocoding.geometry import SARGeometry
    from polsartools.meta.sidecar import new_meta
    from polsartools.geocoding.orbit import Orbit

    files = find_ch2_files(in_dir, product)
    lab = read_ch2_label(files["label"])
    orbit, oat = read_ch2_oat(files["oat_csv"])
    notes = []
    ofc = orbit_frame_check(orbit)
    if orbit_velocity not in ("auto", "given", "derived"):
        raise ValueError(f"orbit_velocity={orbit_velocity!r}")
    orbit_given = orbit
    orbit_derived = Orbit(orbit.ref_time, orbit.t, orbit.pos, derived_velocity(orbit), orbit.order,
                          orbit.frame + "; velocities = d(position)/dt")
    if not ofc["body_fixed"]:
        notes.append(f"g_oat velocities differ from d(position)/dt by up to {ofc['vel_minus_dpos_dt_max']:.2f} m/s; "
                     f"difference = {ofc['rotation_fit_x_moon_rate']:+.3f} x Moon rate x (z x r) "
                     f"(residual {ofc['rotation_fit_residual'] * 1e3:.2f} mm/s)")
    if orbit_velocity == "derived":
        orbit = orbit_derived

    prf = float(lab["pulse_repetition_frequency"])
    dt_line = 1.0 / prf
    t_label = float(lab["zero_doppler_time_first_line"]) - oat["unix_ref"]
    t_last_label = float(lab["zero_doppler_time_last_line"]) - oat["unix_ref"]
    nl = int(n_lines or lab.get("no_scans"))
    npx = int(n_pixels or lab.get("no_pixels"))
    if abs((t_last_label - t_label) - (nl - 1) * dt_line) > 2 * dt_line:
        dt_line = (t_last_label - t_label) / (nl - 1)
        notes.append(f"line interval from first/last line times ({dt_line:.9e} s), not 1/PRF")
    geo_dt = lab.get("geo_error_time_seconds")
    geo_dt = geo_dt if isinstance(geo_dt, float) else 0.0
    geo_dr = lab.get("geo_error_range_meters")
    geo_dr = geo_dr if isinstance(geo_dr, float) else 0.0
    flag = lab.get("geo_error_quality_flag")

    fs = float(lab["sampling_frequency"])
    dr = C / (2.0 * fs)
    near = float(lab["slant_range_near_edge"]) + float(range_offset)
    side = (look_side or str(lab.get("look_direction", "LEFT"))).strip().lower()
    side = "left" if side.startswith("l") else "right"
    wl = C / float(lab["radar_center_frequency"])

    # body: the label states a sphere (semi_major = semi_minor = 1737400)
    a = float(lab.get("semi_major_radius") or MOON.a)
    b = float(lab.get("semi_minor_radius") or MOON.b)
    if abs(a - MOON.a) > 1 or abs(b - MOON.b) > 1:
        notes.append(f"label body radii {a}/{b} differ from the IAU Moon sphere; using the label's")
    from polsartools.geocoding.body import Body
    body = MOON if abs(a - MOON.a) <= 1 and abs(b - MOON.b) <= 1 else \
        Body("Moon", a, b, f"+proj=longlat +a={a} +b={b} +no_defs +type=crs", MOON.frame)

    # grid timing
    grid, grid_t0, grid_res, tp = None, None, None, None
    if files["grid_csv"]:
        grid = read_ch2_grid(files["grid_csv"], grid_samples_from_xml(files["grid_xml"], product))
        t_guess = t_label + geo_dt + grid["line"] * dt_line
        tg, hg = solve_grid_points(orbit, body, grid["lat"], grid["lon"], grid["R"], t_guess)
        grid_t0, grid_dt, grid_res = fit_line_timing(grid["line"], tg)
        if orbit_velocity == "auto" and not ofc["body_fixed"]:
            tg2, hg2 = solve_grid_points(orbit_derived, body, grid["lat"], grid["lon"], grid["R"], t_guess)
            fit2 = fit_line_timing(grid["line"], tg2)
            rms1, rms2 = (float(np.sqrt(np.mean(r ** 2))) for r in (grid_res, fit2[2]))
            notes.append(f"grid timing rms with given velocities {rms1:.3f} line, with d(position)/dt "
                         f"{rms2:.3f} line -> using {'given' if rms1 <= rms2 else 'd(position)/dt'} velocities "
                         f"(the set ISRO's processor used)")
            if rms2 < rms1:
                orbit, tg, hg = orbit_derived, tg2, hg2
                grid_t0, grid_dt, grid_res = fit2
        tp = np.stack([grid["line"].ravel(), grid["pixel"].ravel(), grid["lat"].ravel(),
                       grid["lon"].ravel(), hg.ravel()], -1)
        if abs(grid_dt - dt_line) / dt_line > 1e-4:
            notes.append(f"grid line interval {grid_dt:.9e} s differs from label {dt_line:.9e} s")

    mode = timing
    if isinstance(timing, (int, float)) and not isinstance(timing, bool):
        t_first, mode = t_label + float(timing), f"label{float(timing):+.6f}s"
    elif timing == "label":
        t_first = t_label
    elif timing == "corrected":
        t_first = t_label + geo_dt
    elif timing in ("grid", "auto"):
        if grid_t0 is None:
            if timing == "grid":
                raise FileNotFoundError("timing='grid' needs the g_%s csv" % product)
            t_first, mode = t_label + geo_dt, "corrected"
            notes.append("no lat/lon grid: line time = label + geo_error_time_seconds")
        else:
            t_first, mode = grid_t0, "grid"
    else:
        raise ValueError(f"timing={timing!r}")
    if grid_t0 is not None:
        off = grid_t0 - t_label
        txt = (f"grid line-0 time = label {off:+.6f} s; geo_error_time_seconds = {geo_dt:+.6f} s "
               f"(difference {1e3 * (off - geo_dt):+.3f} ms)")
        notes.append(txt)
        if abs(off - geo_dt) > 5e-3:
            fdc = lab.get("doppler_centroid")
            extra = ""
            if isinstance(fdc, float) and fdc != 0.0:
                S, Vs, _ = orbit.interpolate(np.array([grid_t0]))
                v = float(np.linalg.norm(Vs))
                rmid = near + 0.5 * npx * dr
                extra = (f"; a Doppler-centroid ({fdc:.1f} Hz) vs zero-Doppler time shift would be about "
                         f"{abs(fdc) * wl * rmid / (2 * v * v):.3f} s, so the label times are probably "
                         f"Doppler-centroid times")
            notes.append("NOTE: grid timing differs from label + geo_error_time_seconds by "
                         f"{off - geo_dt:+.3f} s{extra}. The grid timing (timing='auto') is the one that "
                         "matches ISRO's lat/lon grid; the refinement in geocode() checks it against the DEM")
    if verbose:
        for n in notes:
            print("CH2:", n)

    geom = SARGeometry(orbit, float(t_first), float(dt_line), near, dr, nl, npx, wl, side, True, body=body)
    meta = new_meta(nl, npx, sensor="Chandrayaan-2 DFSAR", geometry_status="full")
    meta.update(geom.to_meta())
    inc_near = inc_far = float(lab.get("incidence_angle", 26.0))
    if grid is not None and grid["inc"] is not None:
        inc_near, inc_far = float(np.median(grid["inc"][:, 0])), float(np.median(grid["inc"][:, -1]))
    meta["radar_grid"].update({
        "prf": prf, "azimuth_spacing": float(lab.get("output_line_spacing", 0.0)),
        "range_spacing_nominal": float(lab.get("output_pixel_spacing", dr)),
        "incidence_near_deg": inc_near, "incidence_far_deg": inc_far,
        "timing_mode": mode, "label_first_line_time": t_label,
        "range_offset_applied_m": float(range_offset),
        "doppler_centroid_hz_label": lab.get("doppler_centroid"),
        "geometry_note": "zero-Doppler (checked against the g_%s grid)" % product,
    })
    meta["source"] = {
        "sensor": "Chandrayaan-2 DFSAR", "product": product.upper(),
        "product_id": lab.get("product_id"), "product_type": lab.get("product_type"),
        "band": lab.get("frequency_band"), "node": lab.get("node"), "look_side": side,
        "polarizations": lab.get("polarizations"),
        "scene_start_utc": lab.get("scene_start_time"), "scene_end_utc": lab.get("scene_end_time"),
        "calibration_constant_db": lab.get("calibration_constant"),
        "spacecraft_altitude_m": lab.get("spacecraft_altitude"),
        "geo_error": {"quality_flag": flag, "time_seconds": geo_dt, "time_meters": lab.get("geo_error_time_meters"),
                      "range_meters": geo_dr},
        "remarks": lab.get("remarks"),
        "centre_lat_lon": [lab.get("centre_latitude"), lab.get("centre_longitude")],
        "product_dir": os.path.abspath(in_dir),
        "files": {k: (os.path.relpath(v, in_dir) if isinstance(v, str) else
                      {p: os.path.relpath(f, in_dir) for p, f in v.items()}) for k, v in files.items() if v},
        "orbit_frame_check": ofc,
        "orbit_velocity": ("given" if orbit is orbit_given else "derived (d(position)/dt)"),
        "notes": notes,
    }
    meta["calibration"] = {"applied": "1/sqrt(10^(calibration_constant/10))",
                           "calibration_constant_db": lab.get("calibration_constant")}
    meta["geolocation"] = {
        "tie_points": "aux:tie_points" if tp is not None else None,
        "tie_point_columns": ["line", "pixel", "lat", "lon", "height_implied"],
        "tie_point_note": "g_%s grid; heights are not in the product, they are implied by zero-Doppler "
                          "+ slant range on the body sphere" % product,
        "scene_center": [lab.get("centre_latitude"), lab.get("centre_longitude")],
    }
    aux = {"tie_points": tp} if tp is not None else {}
    return meta, aux


# ----------------------------------------------------------------------------- checks
def _stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not x.size:
        return {"n": 0}
    return {"n": int(x.size), "median": float(np.median(x)), "mean": float(np.mean(x)),
            "p95_abs": float(np.percentile(np.abs(x), 95)), "max_abs": float(np.max(np.abs(x))),
            "std": float(np.std(x))}


def _surface_dist(body, lat1, lon1, lat2, lon2):
    la1, la2 = np.radians(lat1), np.radians(lat2)
    dla, dlo = la2 - la1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dla / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dlo / 2) ** 2
    return 2 * body.a * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def check_ch2_geolocation(in_dir, dem=None, product="sli", out_json=None, n_max=4000, verbose=True,
                          orbit_velocity="auto"):
    """Check the CH2 geometry against the product's own lat/lon grid.

    Without a DEM: orbit frame (body-fixed), zero-Doppler/timing fit of the grid,
    range linearity, label vs grid timing (geo_error_time_seconds), heights implied by
    the grid. With ``dem`` (a LOLA GeoTIFF or anything ``geocode`` accepts): the
    implied heights against the DEM, and a forward check (radar -> ground on the DEM ->
    distance to the grid lat/lon) for the label / corrected timing and range offsets
    0 and +-geo_error_range_meters. The best combination is what ISRO's grid used.

    Returns a dict (also written to ``out_json`` or ``<in_dir>/ch2_geolocation_check.json``).
    """
    from polsartools.geocoding.geometry import SARGeometry
    from polsartools.geocoding.rangedoppler import rdr2geo

    log = print if verbose else (lambda *a, **k: None)
    meta, aux = read_ch2_meta(in_dir, product=product, timing="auto", orbit_velocity=orbit_velocity)
    geom = SARGeometry.from_meta(meta)
    src, rg = meta["source"], meta["radar_grid"]
    rep = {"product": src.get("product_id"), "notes": list(src["notes"]), "checks": {}, "verdict": []}

    def flag(ok, text):
        rep["verdict"].append({True: "OK    ", False: "CHECK ", None: "INFO  "}[ok] + text)

    ofc = src["orbit_frame_check"]
    rep["checks"]["orbit_frame"] = ofc
    rep["checks"]["orbit_velocity_used"] = src.get("orbit_velocity")
    if ofc["body_fixed"]:
        flag(True, f"orbit velocities match d(position)/dt (no fixed/inertial mix): max "
                   f"{ofc['vel_minus_dpos_dt_max'] * 1e3:.1f} mm/s, a mix would show "
                   f"{ofc['rotation_term_mean']:.2f} m/s here. The frame itself is checked by the grid fit below")
    else:
        # positions are body-fixed (the grid fit below proves it); only the velocity vectors carry
        # an extra rotation term. They enter only the zero-Doppler condition (~ line timing).
        flag(None, f"orbit velocities differ from d(position)/dt by up to {ofc['vel_minus_dpos_dt_max']:.2f} m/s = "
                   f"{ofc['rotation_fit_x_moon_rate']:+.3f} x Moon rate x (z x r) (residual "
                   f"{ofc['rotation_fit_residual'] * 1e3:.2f} mm/s). Positions are body-fixed; using "
                   f"{src.get('orbit_velocity')} velocities (best fit to ISRO's grid)")
    t0, t1 = geom.first_line_time, geom.last_line_time
    span = geom.orbit.time_span
    flag(span[0] <= min(t0, t1) and span[1] >= max(t0, t1),
         f"orbit covers the scene ({span[0]:.1f}..{span[1]:.1f} s vs lines {t0:.1f}..{t1:.1f} s)")
    S, _, _ = geom.orbit.interpolate(np.array([0.5 * (t0 + t1)]))
    alt = float(np.linalg.norm(S) - geom.body.a)
    alt_lab = src.get("spacecraft_altitude_m")
    flag(None, f"altitude at scene centre {alt / 1e3:.2f} km above the sphere"
               + (f" (label spacecraft_altitude {alt_lab / 1e3:.2f} km)" if isinstance(alt_lab, float) else ""))

    tp = aux.get("tie_points")
    if tp is None:
        flag(False, "no g_%s grid found: geolocation not checked" % product)
    else:
        files = find_ch2_files(in_dir, product)
        grid = read_ch2_grid(files["grid_csv"], grid_samples_from_xml(files["grid_xml"], product))
        tg, hg = solve_grid_points(geom.orbit, geom.body, grid["lat"], grid["lon"], grid["R"],
                                   geom.line_to_time(grid["line"]))
        _, dtg, res = fit_line_timing(grid["line"], tg)
        rres = grid["R"] - geom.pixel_to_range(grid["pixel"]) + rg.get("range_offset_applied_m", 0.0)
        rep["checks"]["grid_timing_residual_lines"] = _stats(res)
        rep["checks"]["grid_range_residual_m"] = _stats(rres)
        rep["checks"]["grid_implied_height_m"] = _stats(hg)
        rep["checks"]["timing_mode"] = rg["timing_mode"]
        # judge in metres on the ground, not lines: an SLI line is < 1 m on CP products
        Sm, Vm, _ = geom.orbit.interpolate(np.array([0.5 * (t0 + t1)]))
        vg = float(np.linalg.norm(Vm) * geom.body.a / np.linalg.norm(Sm))
        line_m = vg * abs(geom.line_time_interval)
        rms_l, max_l = float(np.sqrt(np.mean(res ** 2))), float(np.max(np.abs(res)))
        rep["checks"]["grid_timing_residual_m"] = {"rms": rms_l * line_m, "max": max_l * line_m,
                                                   "line_spacing_m": line_m}
        tol_m = max(1.0, 0.1 * line_m)
        ok_t = True if rms_l * line_m < tol_m else (None if rms_l * line_m < 5.0 else False)
        flag(ok_t, f"grid is zero-Doppler with one time law: residual rms {rms_l:.3f} line = {rms_l * line_m:.2f} m, "
                   f"max {max_l:.3f} line = {max_l * line_m:.2f} m (line {line_m:.3f} m on ground); "
                   f"line interval {dtg:.9e} s (1/PRF {1 / rg['prf']:.9e})")
        # range: offset + scale of the grid against the label's near edge + pixel spacing
        A = np.stack([np.ones(grid["pixel"].size), grid["pixel"].ravel()], -1)
        cr = np.linalg.lstsq(A, grid["R"].ravel(), rcond=None)[0]
        rlin = grid["R"].ravel() - A @ cr
        rep["checks"]["grid_range_vs_label"] = {"near_edge_diff_m": float(cr[0] - geom.pixel_to_range(0.0)
                                                                          - rg.get("range_offset_applied_m", 0.0)),
                                                "grid_pixel_spacing_m": float(cr[1]),
                                                "label_pixel_spacing_m": float(geom.range_pixel_spacing),
                                                "grid_nonlinearity_max_m": float(np.max(np.abs(rlin)))}
        mr = float(np.max(np.abs(rres)))
        ok_r = True if mr < 2.0 else (None if mr < max(20.0, 5 * geom.range_pixel_spacing) else False)
        flag(ok_r, f"grid slant range = near edge + pixel * {geom.range_pixel_spacing:.4f} m: max residual {mr:.2f} m"
                   + ("" if ok_r else f" (grid itself: near edge {rep['checks']['grid_range_vs_label']['near_edge_diff_m']:+.2f} m,"
                      f" spacing {cr[1]:.4f} m; small, the DEM refinement in geocode() absorbs this)"))
        ge = src["geo_error"]
        off = geom.first_line_time - rg["label_first_line_time"]
        flag(None, f"grid timing = label {off:+.6f} s; label geo_error_time_seconds {ge['time_seconds']:+.6f} s "
                   f"(flag {ge['quality_flag']}); geo_error_range_meters {ge['range_meters']:+.1f} m")
        flag(None, f"heights implied by the grid on the {geom.body.a / 1e3:.1f} km sphere: "
                   f"{np.min(hg):.0f}..{np.max(hg):.0f} m (should look like the DEM heights)")

        if dem is not None:
            _dem_checks(rep, flag, meta, geom, grid, hg, dem, in_dir, n_max, log)

    out_json = out_json or os.path.join(in_dir, "ch2_geolocation_check.json")
    try:
        with open(out_json, "w") as f:
            json.dump(rep, f, indent=1, default=float)
        rep["json"] = out_json
    except OSError:
        pass
    for v in rep["verdict"]:
        log(v)
    return rep


def _dem_checks(rep, flag, meta, geom, grid, hg, dem, in_dir, n_max, log):
    import copy
    from polsartools.geocoding.dem import sample_dem
    from polsartools.geocoding.rangedoppler import rdr2geo

    lat, lon = grid["lat"].ravel(), grid["lon"].ravel()
    line, pix = grid["line"].ravel(), grid["pixel"].ravel()
    sel = np.arange(lat.size)
    if sel.size > n_max:
        sel = np.linspace(0, lat.size - 1, n_max).astype(int)
    work = os.path.join(in_dir, "geocode_cache")
    hdem = sample_dem(dem, lat[sel], lon[sel], geom.body, work_dir=work)
    d = hg.ravel()[sel] - hdem
    rep["checks"]["implied_minus_dem_m"] = _stats(d)
    ok = np.isfinite(d)
    flag(bool(np.nanmedian(np.abs(d)) < 50) if ok.any() else False,
         f"grid-implied height - DEM: median {np.nanmedian(d):+.1f} m, p95 |.| "
         f"{np.nanpercentile(np.abs(d), 95):.1f} m ({ok.sum()} points)")

    rg = meta["radar_grid"]
    ge = meta["source"]["geo_error"]
    t_lab, t_cor = rg["label_first_line_time"], rg["label_first_line_time"] + ge["time_seconds"]
    cands = []
    for tname, tf in (("grid", geom.first_line_time), ("label", t_lab), ("corrected", t_cor)):
        for dr in sorted({0.0, ge["range_meters"], -ge["range_meters"]}):
            g2 = copy.copy(geom)
            g2.first_line_time, g2.near_range = tf, geom.near_range + dr
            h = hdem.copy()
            for _ in range(3):  # height at the solved ground point, not at the grid's lat/lon
                la, lo, _ = rdr2geo(g2, line[sel], pix[sel], np.nan_to_num(h, nan=float(np.nanmedian(hdem))))
                hn = sample_dem(dem, la, lo, geom.body, work_dir=work)
                h = np.where(np.isfinite(hn), hn, h)
            dist = _surface_dist(geom.body, la, lo, lat[sel], lon[sel])
            cands.append({"timing": tname, "range_offset_m": dr, "dist_m": _stats(dist)})
    cands.sort(key=lambda c: c["dist_m"].get("median", 1e99))
    rep["checks"]["forward_on_dem"] = cands
    best = cands[0]
    # How far apart the two should be anyway: ISRO's grid point sits at its own slant range and at
    # its own height (not exactly this DEM's). Along ground range that moves a point by
    # -(R_ours - R_grid)/sin(inc) + (h_grid - h_dem)/tan(inc).
    inc = grid["inc"].ravel()[sel] if grid.get("inc") is not None else \
        np.full(sel.size, 0.5 * (rg["incidence_near_deg"] + rg["incidence_far_deg"]))
    inc = np.radians(np.clip(inc, 5.0, 85.0))
    rdiff = geom.pixel_to_range(pix[sel]) - grid["R"].ravel()[sel]
    expect = np.abs(-rdiff / np.sin(inc) + d / np.tan(inc))
    exp_med = float(np.nanmedian(expect))
    rep["checks"]["forward_expected_from_grid_differences_m"] = _stats(expect[np.isfinite(expect)])
    med, tol = best["dist_m"]["median"], 3 * abs(geom.range_pixel_spacing) / np.sin(np.nanmedian(inc))
    ok_f = True if med < tol else (None if abs(med - exp_med) < max(10.0, 0.5 * med) else False)
    flag(ok_f, f"forward on DEM best: timing={best['timing']}, range offset {best['range_offset_m']:+.0f} m -> "
               f"median {med:.1f} m, p95 {best['dist_m']['p95_abs']:.1f} m from the grid lat/lon; "
               f"the grid's own range ({np.nanmedian(np.abs(rdiff)):.1f} m) and height ({np.nanmedian(np.abs(d)):.1f} m) "
               f"differences explain {exp_med:.1f} m of it")
    for c in cands[1:4]:
        flag(None, f"  timing={c['timing']}, range {c['range_offset_m']:+.0f} m -> median {c['dist_m']['median']:.0f} m")


# ----------------------------------------------------------------------------- DEM
def prepare_ch2_dem(in_dir, dem, out_path=None, spacing=None, margin_m=10000.0, crs="auto",
                    product="sli", verbose=True):
    """Cut a lunar DEM (LOLA, SLDEM, ...) to a Chandrayaan-2 scene, ready for ``geocode``.

    in_dir     CH2 product folder (data/, geometry/)
    dem        DEM file (any GDAL raster in any lunar CRS, e.g. the global
               ``Lunar_LRO_LOLA_Global_LDEM_118m_Mar2014.tif``, a polar LDEM, or a
               ``/vsicurl/https://...`` URL - only the scene area is read)
    out_path   default ``<in_dir>/dem/<dem name>_<crs>_<spacing>m.tif``
    spacing    output pixel size in metres (default: the DEM's own spacing, at most 30 m)
    margin_m   added around the scene footprint (g_sli grid, or the label corners)
    crs        "auto": the CRS ``geocode`` will use (south/north polar stereographic beyond
               70 deg, else equirectangular), so the DEM is not resampled twice

    Steps: band scale/offset applied (LOLA int16 = 0.5 m units), warp + clip to the
    scene in ``crs`` (bilinear, float32, NaN no-data), radius -> height if the DEM stores
    the radius, then a report: height range, coverage, and the difference to the heights
    ISRO's lat/lon grid implies (should be small if this is the DEM ISRO used).
    Returns the output path.
    """
    import tempfile
    from osgeo import gdal
    from pyproj import CRS, Transformer
    from polsartools.geocoding.body import MOON
    from polsartools.geocoding.grid import auto_crs
    gdal.UseExceptions()
    log = print if verbose else (lambda *a, **k: None)

    # scene footprint
    meta, aux = read_ch2_meta(in_dir, product=product)
    tp = aux.get("tie_points")
    if tp is not None:
        lat, lon = tp[:, 2], tp[:, 3]
    else:
        lab = read_ch2_label(find_ch2_files(in_dir, product)["label"])
        lat = np.array([lab[f"{c}_latitude"] for c in ("upper_left", "upper_right", "lower_left", "lower_right")])
        lon = np.array([lab[f"{c}_longitude"] for c in ("upper_left", "upper_right", "lower_left", "lower_right")])
    lon_c = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(lon))))))
    if isinstance(crs, str) and crs.lower() == "auto":
        crs = auto_crs(MOON, lon_c, float(np.mean(lat)), (float(np.min(lat)), float(np.max(lat))))
    crs = CRS.from_user_input(crs)
    x, y = Transformer.from_crs(CRS.from_user_input(MOON.geographic_crs), crs, always_xy=True).transform(lon, lat)

    src = gdal.Open(dem)
    b = src.GetRasterBand(1)
    scale = b.GetScale() or 1.0
    offset = b.GetOffset() or 0.0
    gt = src.GetGeoTransform()
    s_crs = CRS.from_wkt(src.GetProjection()) if src.GetProjection() else None
    if s_crs is None:
        raise ValueError(f"{dem} has no CRS")
    if spacing is None:
        native = abs(gt[5]) * (np.radians(1.0) * MOON.a if s_crs.is_geographic else 1.0)
        spacing = float(min(30.0, max(1.0, round(native, 1))))
    m = float(margin_m)
    xmin = np.floor((np.min(x) - m) / spacing) * spacing
    ymin = np.floor((np.min(y) - m) / spacing) * spacing
    xmax = np.ceil((np.max(x) + m) / spacing) * spacing
    ymax = np.ceil((np.max(y) + m) / spacing) * spacing

    if out_path is None:
        tag = crs.to_authority() or ("eqc" if "Equirectangular" in crs.name or "Equidistant Cylindrical" in crs.to_wkt() else "crs",
                                     "custom")
        name = os.path.splitext(os.path.basename(dem))[0]
        os.makedirs(os.path.join(in_dir, "dem"), exist_ok=True)
        out_path = os.path.join(in_dir, "dem", f"{name}_{tag[0]}{tag[1]}_{spacing:g}m.tif")
    tmp = tempfile.mkdtemp(prefix="ch2dem_")
    source = dem
    if scale != 1.0 or offset != 0.0:
        source = os.path.join(tmp, "unscaled.vrt")
        gdal.Translate(source, src, format="VRT", unscale=True, outputType=gdal.GDT_Float32)
        log(f"DEM values scaled: height = value * {scale:g} + {offset:g}")
    src = None
    log(f"Warping {os.path.basename(dem)} -> {crs.name}, {spacing:g} m, "
        f"{(xmax - xmin) / 1e3:.1f} x {(ymax - ymin) / 1e3:.1f} km")
    ds = gdal.Warp(out_path, source, format="GTiff", dstSRS=crs.to_wkt(),
                   outputBounds=(xmin, ymin, xmax, ymax), xRes=spacing, yRes=spacing,
                   resampleAlg="bilinear", outputType=gdal.GDT_Float32, dstNodata=np.nan,
                   multithread=True, creationOptions=["COMPRESS=DEFLATE", "TILED=YES", "PREDICTOR=3"])
    a = ds.GetRasterBand(1).ReadAsArray()
    a = np.where(a < -1e5, np.nan, a)
    note = ""
    if np.nanmedian(a) > 0.5 * MOON.a:                 # radius, not height
        a = a - MOON.a
        note = " (radius converted to height)"
    elif np.nanmax(np.abs(a)) < 25 and np.nanmax(a) - np.nanmin(a) > 0:
        log("WARNING: heights are all within +-25: the DEM may be in km (SLDEM2015 is); "
            "multiply by 1000 before using it")
    ds.GetRasterBand(1).WriteArray(a.astype(np.float32))
    ds.GetRasterBand(1).SetDescription("height above 1737.4 km sphere [m]")
    ds.FlushCache()
    ds = None
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)

    cov = float(np.isfinite(a).mean())
    log(f"DEM ready: {out_path}{note}")
    log(f"  heights {np.nanmin(a):.0f} .. {np.nanmax(a):.0f} m, coverage {100 * cov:.1f} %")
    if cov < 0.99:
        log("  WARNING: the DEM does not cover the whole scene + margin")
    if tp is not None:
        from polsartools.geocoding.dem import sample_dem
        h = sample_dem(out_path, tp[::7, 2], tp[::7, 3], MOON, work_dir=tempfile.mkdtemp(prefix="ch2dem_"))
        d = tp[::7, 4] - h
        log(f"  ISRO grid heights - this DEM: median {np.nanmedian(d):+.1f} m, "
            f"p95 |.| {np.nanpercentile(np.abs(d), 95):.1f} m (small = same DEM as ISRO used)")
    return out_path
