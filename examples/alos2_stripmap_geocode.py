"""ALOS-2 stripmap L1.1 (FBD dual-pol / HBQ quad-pol): check, import, geocode.

    python examples/alos2_stripmap_geocode.py <product folder> [spacing_m]

Writes <product>/C2 (FBD) or <product>/T3 (HBQ), then <...>_geo with sigma0 C2/T3 terrain-corrected
on COP30 (downloaded once into <product>/geocode_cache) with image-to-DEM refinement, and
alos_ceos_check.json in the product folder.
"""
import os
import sys

import polsartools as pst
from polsartools.sensors.alos_ceos import check_alos_ceos, find_alos_ceos_files

scene = sys.argv[1].rstrip("/")
spacing = float(sys.argv[2]) if len(sys.argv) > 2 else None   # default: 15 m FBD (4x2 looks), 25 m HBQ (8x4)
check_alos_ceos(scene, out_json=os.path.join(scene, "alos_ceos_check.json"))
name = find_alos_ceos_files(scene)["scene"]       # product name from the IMG files, not the folder name
if "HBQ" in name:
    pst.import_alos2_hbq_l11(scene, mat="T3", azlks=8, rglks=4)
    out = os.path.join(scene, "T3")
    spacing = spacing or 25.0
elif "FBD" in name:
    pst.import_alos2_fbd_l11(scene, mat="C2", azlks=4, rglks=2)
    out = os.path.join(scene, "C2")
    spacing = spacing or 15.0
else:
    raise SystemExit("expects an FBD or HBQ product folder")
r = pst.geocode(out, dem="COP30", spacing=spacing)
print("geocoded ->", r["out_dir"], "| refinement:", (r.get("refinement") or {}).get("status"))
