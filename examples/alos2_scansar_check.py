"""Checks of the ALOS-2 ScanSAR geometry and calibration on the FULL data (run on your machine).

Writes <scene>/alos_ceos_check.json and <scene>/check_quick/ (a coarse mosaic) and prints a summary.
Please send back alos_ceos_check.json, check_quick/C2_geo/mosaic_report.json and
check_quick/C2_geo/geolocation_refinement.json (inside _refine_F3) plus the printed log.
Takes a few minutes (one pass over the 60 GB at 50 x 10 looks).
"""
import json
import os
import sys
import time

import polsartools as pst

scene = sys.argv[1] if len(sys.argv) > 1 else "/home/nb/Desktop/temp/pst_test/ALOS2585533150-250327-WBDR1.1__D"

# 1. headers only: line timing fitted over the whole files, zero-Doppler check of JAXA's corner
#    coordinates, sub-swath overlaps, calibration level of 2048 lines in the middle of every file
rep = pst.check_alos_ceos(scene, out_json=os.path.join(scene, "alos_ceos_check.json"))

# 2. a quick coarse run of the whole chain (50 x 10 looks, 100 m), timed
out = os.path.join(scene, "check_quick")
t = time.time()
r = pst.import_alos_scansar_l11(scene, mat="C2", azlks=50, rglks=10, out_dir=out)
t_import = time.time() - t
t = time.time()
m = pst.geocode_mosaic(os.path.join(out, "C2"), dem="COP30", spacing=100, refine=True,
                       extras=("lia", "inc", "mask"))
t_mosaic = time.time() - t
summary = {"import_s": round(t_import, 1), "mosaic_s": round(t_mosaic, 1), "cpu_count": os.cpu_count(),
           "seams": m["report"]["seams"], "refinement": m["report"]["refinement"],
           "verdicts": rep["verdicts"]}
with open(os.path.join(out, "summary.json"), "w") as f:
    json.dump(summary, f, indent=1, default=str)
print(json.dumps(summary, indent=1, default=str))
