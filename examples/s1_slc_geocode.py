"""Sentinel-1 IW SLC (.SAFE): geometry check, deburst + merge + calibrate to C2, geocode.

    python examples/s1_slc_geocode.py <.SAFE folder> [spacing_m] [dem] [azlks rglks] [bsc] [--noise-balance] [--seams-only]

--seams-only skips the geometry check and the geocoding (import + seam report only).

1. check_s1_geolocation: ESA's geolocation grids against our merged geometry, with the precise orbit
   (downloaded automatically) and with the annotation orbit -> s1_geolocation_check.json in the SAFE.
2. import_s1_slc -> <SAFE>/C2 (all swaths and bursts, sigma0, thermal noise removed, 2 x 8 looks).
3. Seam report: C11 level (dB) on both sides of each swath seam, per 500 lines.
4. pst.geocode -> <SAFE>/C2_geo (default 20 m, COP30, image-to-DEM refinement on).
"""
import json
import os
import sys

import numpy as np
from osgeo import gdal

import polsartools as pst
from polsartools.meta.sidecar import read_meta

nb = "--noise-balance" in sys.argv
seams_only = "--seams-only" in sys.argv
sys.argv = [a for a in sys.argv if a not in ("--noise-balance", "--seams-only")]
safe = sys.argv[1].rstrip("/")
spacing = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
dem = sys.argv[3] if len(sys.argv) > 3 else "COP30"
az, rg = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (2, 8)
bsc = sys.argv[6] if len(sys.argv) > 6 else "sigma0"

if not seams_only:
    pst.check_s1_geolocation(safe, out_json=os.path.join(safe, "s1_geolocation_check.json"))
out = pst.import_s1_slc(safe, mat="C2", bsc=bsc, azlks=az, rglks=rg, noise_balance=nb)

# seam levels (both polarisations), 40 multilooked columns each side, per 500 merged lines
meta, _ = read_meta(out)
cols = meta["source"]["swath_columns"]
sws = meta["source"]["swaths"]
seams = {}
for name in ("C11", "C22"):
    a = gdal.Open(os.path.join(out, name + ".tif")).ReadAsArray()
    for s0, s1 in zip(sws[:-1], sws[1:]):
        c = (cols[s0][1] - meta["radar_grid"]["merged_window"]["col0"]) // rg
        left, right = a[:, max(c - 40, 0):c], a[:, c:c + 40]
        d = []
        for r0 in range(0, a.shape[0], max(1, 500 // az)):
            lo, hi = np.nanmean(left[r0:r0 + 500 // az]), np.nanmean(right[r0:r0 + 500 // az])
            if lo > 0 and hi > 0:
                d.append(10 * np.log10(hi / lo))
        seams[f"{name} {s0}|{s1}"] = {"median_db": float(np.median(d)) if d else None,
                                      "p10_p90_db": [float(np.percentile(d, 10)), float(np.percentile(d, 90))]
                                      if d else None}
print("seams (right - left, dB):", json.dumps(seams, indent=1))
with open(os.path.join(safe, "s1_seams_balanced.json" if nb else "s1_seams.json"), "w") as f:
    json.dump(seams, f, indent=2)

if seams_only:
    sys.exit(0)
r = pst.geocode(out, dem=dem, spacing=spacing)
print("geocoded ->", r["out_dir"], "| refinement:", (r.get("refinement") or {}).get("status"))
