"""ALOS-2 ScanSAR (WBD L1.1, 5 sub-swaths, HH+HV): streaming import + geocoded mosaic.

Run the check first (examples/alos2_scansar_check.py), then this.
"""
import polsartools as pst

scene = "/home/nb/Desktop/temp/pst_test/ALOS2585533150-250327-WBDR1.1__D"

# 1. Stream all 5 sub-swaths (never more than ~100 MB per worker), C2 with 25 x 5 looks
#    -> scene/C2_F1 ... scene/C2_F5, each with polsartools.json (orbit + timing of that sub-swath)
pst.import_alos_scansar_l11(scene, mat="C2", azlks=25, rglks=5, max_workers=None)   # None: all cores - 1

# (optional) any polsartools processing per sub-swath in radar geometry, e.g. a speckle filter:
# for f in range(1, 6):
#     pst.filter_refined_lee(f"{scene}/C2_F{f}", win=5)        # -> C2_F<n>_rlee_5x5 ... then mosaic those

# 2. Geocode + mosaic on one map grid (UTM 45N here), seams at mid-overlap
res = pst.geocode_mosaic(f"{scene}/C2", dem="COP30", spacing=50)   # -> scene/C2_geo
print(res["report"]["seams"])

# On a cluster: any concurrent.futures executor, e.g. dask
# from dask.distributed import Client
# ex = Client("tcp://scheduler:8786").get_executor()
# pst.import_alos_scansar_l11(scene, mat="C2", executor=ex, max_workers=64)
# pst.geocode_mosaic(f"{scene}/C2", dem="COP30", spacing=25, executor=ex, max_workers=64)
