"""RISAT-1 / RISAT-1A compact-pol (RH/RV) L1 SLC: geometry check, import, geocode.

    python examples/risat_geocode.py <RISAT folder> [spacing_m] [dem] [azlks rglks]

1. check_risat_geolocation: our geometry (leader orbit + line timing) against NRSC's own
   SlantRange grid, with COP30 heights -> risat_geolocation_check.json in the folder.
2. import_risat_l11 -> <folder>/C2 (default 10 x 7 looks), streamed, with polsartools.json.
3. pst.geocode -> <folder>/C2_geo (default 20 m, COP30, image-to-DEM refinement on).
"""
import os
import sys

import polsartools as pst

scene = sys.argv[1].rstrip("/")
spacing = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
dem = sys.argv[3] if len(sys.argv) > 3 else "COP30"
az, rg = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (10, 7)

pst.check_risat_geolocation(scene, dem=dem)
out = pst.import_risat_l11(scene, mat="C2", azlks=az, rglks=rg)
r = pst.geocode(out, dem=dem, spacing=spacing)
print("geocoded ->", r["out_dir"], "| refinement:", (r.get("refinement") or {}).get("status"))
