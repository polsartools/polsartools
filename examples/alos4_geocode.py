"""ALOS-4 PALSAR-3 L1.1 (UWD dual-pol / HBQ quad-pol): check, import, geocode.

    python examples/alos4_geocode.py <folder with IMG-/LED- files> [spacing_m]

Writes <folder>/C2 (UWD, 8x6 looks ~14 m) or <folder>/T3 (HBQ, 6x3 looks ~16 m), then <...>_geo
terrain-corrected on COP30 with image-to-DEM refinement, and alos_ceos_check.json in the folder.
"""
import os
import sys

import polsartools as pst
from polsartools.sensors.alos_ceos import check_alos_ceos, find_alos_ceos_files

scene = sys.argv[1].rstrip("/")
spacing = float(sys.argv[2]) if len(sys.argv) > 2 else None
check_alos_ceos(scene, out_json=os.path.join(scene, "alos_ceos_check.json"))
name = find_alos_ceos_files(scene)["scene"]            # product name from the IMG files
if "HBQ" in name:
    pst.import_alos4_hbq_l11(scene, mat="T3", azlks=6, rglks=3)
    out, spacing = os.path.join(scene, "T3"), spacing or 20.0
elif "UWD" in name:
    pst.import_alos4_uwd_l11(scene, mat="C2", azlks=8, rglks=6)
    out, spacing = os.path.join(scene, "C2"), spacing or 15.0
else:
    raise SystemExit(f"{name}: expects a UWD or HBQ product")
r = pst.geocode(out, dem="COP30", spacing=spacing)
print("geocoded ->", r["out_dir"], "| refinement:", (r.get("refinement") or {}).get("status"))
