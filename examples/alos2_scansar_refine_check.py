"""Is the -97 m slant-range offset found on F3 real? Measure it on F1, F3 and F5 separately.

F5 (west, Chota Nagpur edge) has real relief, F1 (Sundarbans) is flat: if all three give about the
same slant-range offset, it is a property of the product (range timing), not of the DEM matching.
Uses the COP30 DEM already downloaded by alos2_scansar_check.py. About 2-4 minutes.
Send back check_refine/refine_offsets.json and the printed table.
"""
import glob
import json
import os
import sys

import polsartools as pst

scene = sys.argv[1] if len(sys.argv) > 1 else "/home/nb/Desktop/temp/pst_test/ALOS2585533150-250327-WBDR1.1__D"
out = os.path.join(scene, "check_refine")
dems = sorted(glob.glob(os.path.join(scene, "geocode_cache", "dem_COP30_*_native.tif")))
dem = dems[-1] if dems else "COP30"
kw = {"dem_vertical": "geoid:egm2008"} if dems else {}

# finer than the quick check: 20 x 4 looks (~60 m), intensity only, three sub-swaths
pst.import_alos_scansar_l11(scene, mat="C11", azlks=20, rglks=4, swaths=[1, 3, 5], out_dir=out)
rows = []
for f in (1, 3, 5):
    r = pst.geocode(os.path.join(out, f"C11_F{f}", "C11.tif"), dem=dem, spacing=50, extras=(), refine=True,
                    out_dir=os.path.join(out, f"geo_F{f}"), **kw)
    ref = r.get("refinement") or {}
    go = ref.get("geometry_offsets") or (ref.get("fit") or {})
    rows.append({"swath": f, "status": ref.get("status"), "before": ref.get("before"),
                 "time_s": go.get("time_s", go.get("time_offset_s")),
                 "slant_range_m": go.get("slant_range_m", go.get("range_offset_m")),
                 "after_m": (ref.get("after") or {}).get("shift_m")})
with open(os.path.join(out, "refine_offsets.json"), "w") as fp:
    json.dump(rows, fp, indent=1, default=str)
print("\nswath  before[m] (along/across)       time[s]   slant range[m]  after[m]  status")
for x in rows:
    b = x["before"] or {}
    print(f"F{x['swath']}    {b.get('shift_m', float('nan')):7.1f} ({b.get('along_track_m', float('nan')):+.0f}/"
          f"{b.get('across_track_m', float('nan')):+.0f})   {x['time_s'] if x['time_s'] is not None else float('nan'):+.4f}"
          f"   {x['slant_range_m'] if x['slant_range_m'] is not None else float('nan'):+8.1f}"
          f"   {x['after_m'] if x['after_m'] is not None else float('nan'):6.1f}  {x['status']}")
