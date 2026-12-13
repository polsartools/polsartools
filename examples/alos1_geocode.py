"""ALOS-1 PALSAR L1.1 (PLR quad-pol / FBD dual-pol): check, import, geocode.

    python examples/alos1_geocode.py <folder with IMG-/LED- files> [spacing_m] [dem]

PLR -> T3 (8x1 looks), FBD -> C2 (8x2 looks), terrain-corrected (default 25 m, COP30 with image-to-DEM refinement),
plus alos_ceos_check.json in the folder. dem: "COP30" (default), "SRTM1", or a DEM file
(e.g. the SRTM tif shipped with the San Francisco sample).
"""
import os
import sys

import polsartools as pst
from polsartools.sensors.alos_ceos import check_alos_ceos

scene = sys.argv[1].rstrip("/")
spacing = float(sys.argv[2]) if len(sys.argv) > 2 else 25.0
dem = sys.argv[3] if len(sys.argv) > 3 else "COP30"
check_alos_ceos(scene, out_json=os.path.join(scene, "alos_ceos_check.json"))
pst.import_alos1_l11(scene)          # PLR -> T3 (8x1 looks), FBD -> C2 (8x2 looks)
out = next(os.path.join(scene, m) for m in ("T3", "C2", "C11") if os.path.isdir(os.path.join(scene, m)))
r = pst.geocode(out, dem=dem, spacing=spacing)
print("geocoded ->", r["out_dir"], "| refinement:", (r.get("refinement") or {}).get("status"))
