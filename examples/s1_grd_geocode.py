"""Sentinel-1 GRD (.SAFE): geometry check, calibrate + noise removal to C2 (C11, C22), seam report, geocode.

    python examples/s1_grd_geocode.py <.SAFE folder> [spacing_m] [dem] [azlks rglks] [bsc] [--no-noise]

1. check_s1_grd_geolocation: ESA's geolocation grid against our geometry (orbit + time-interpolated
   ground-to-slant polynomials), precise orbit (downloaded automatically) and annotation orbit
   -> s1_grd_geolocation_check.json in the SAFE.
2. import_s1_grd -> <SAFE>/C2 (sigma0, thermal noise removed, default 1 x 1 looks = 10 m).
3. Seam report: C11 / C22 level (dB) on both sides of each sub-swath boundary, per 1000 lines
   -> s1_grd_seams.json in the SAFE.
4. pst.geocode -> <SAFE>/C2_geo (default 20 m, COP30, image-to-DEM refinement on).
"""
import json
import os
import sys

import numpy as np
from osgeo import gdal

import polsartools as pst
from polsartools.meta.sidecar import read_meta

noise = "--no-noise" not in sys.argv
sys.argv = [a for a in sys.argv if a != "--no-noise"]
safe = sys.argv[1].rstrip("/")
spacing = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
dem = sys.argv[3] if len(sys.argv) > 3 else "COP30"
az, rg = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (1, 1)
bsc = sys.argv[6] if len(sys.argv) > 6 else "sigma0"

pst.check_s1_grd_geolocation(safe, out_json=os.path.join(safe, "s1_grd_geolocation_check.json"))
out = pst.import_s1_grd(safe, bsc=bsc, azlks=az, rglks=rg, noise_removal=noise)

meta, _ = read_meta(out)
c0 = meta["radar_grid"]["grd_window"]["col0"]
bounds = meta["source"].get("subswath_bounds") or []
cuts = sorted({b["samples"][1] + 1 for b in bounds if b["samples"][1] + 1 < meta["radar_grid"]["grd_window"]["full_cols"]})
seams = {}
for name in ("C11", "C22"):
    p = os.path.join(out, name + ".tif")
    if not os.path.exists(p):
        continue
    a = gdal.Open(p).ReadAsArray()
    for cut in cuts:
        c = (cut - c0) // rg
        if not 50 <= c <= a.shape[1] - 50:
            continue
        left, right = a[:, c - 40 // rg - 2:c - 2], a[:, c + 2:c + 2 + 40 // rg]
        d = []
        for r0 in range(0, a.shape[0], max(1, 1000 // az)):
            lo, hi = np.nanmean(left[r0:r0 + 1000 // az]), np.nanmean(right[r0:r0 + 1000 // az])
            if lo > 0 and hi > 0:
                d.append(10 * np.log10(hi / lo))
        seams[f"{name} sample {cut}"] = {"median_db": float(np.median(d)) if d else None,
                                         "p10_p90_db": [float(np.percentile(d, 10)), float(np.percentile(d, 90))]
                                         if d else None}
print("sub-swath seams (right - left, dB):", json.dumps(seams, indent=1))
with open(os.path.join(safe, "s1_grd_seams.json" if noise else "s1_grd_seams_no_noise.json"), "w") as f:
    json.dump(seams, f, indent=2)

r = pst.geocode(out, dem=dem, spacing=spacing)
print("geocoded:", r["out_dir"])
if r.get("refine"):
    print("refinement:", json.dumps(r["refine"], default=str)[:600])
