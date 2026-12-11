"""Chandrayaan-2 DFSAR full-pol SLI -> T3 -> geocoded (lunar polar stereographic),
with image-to-DEM geolocation refinement (on by default).

usage: python examples/ch2_geocode.py <product_folder> <any_lunar_dem.tif> [spacing_m]

<product_folder> is the folder with data/, geometry/ and browse/ (e.g.
ch2_sar_ncxl_20191027t200452317_d_fp_g26). The DEM is a LOLA (or SLDEM) GeoTIFF in
any lunar projection, heights in metres (int16 scaled and radius-valued DEMs are
handled when the file carries the scale/offset).
"""
import os
import sys

import polsartools as pst

prod = sys.argv[1]
dem = sys.argv[2]
spacing = float(sys.argv[3]) if len(sys.argv) > 3 else "auto"

# 0. cut the DEM (e.g. the global LOLA 118 m GeoTIFF) to the scene: unscale, warp, clip
dem = pst.prepare_ch2_dem(prod, dem)

# 1. geometry against the product's own lat/lon grid and the DEM -> ch2_geolocation_check.json
pst.check_ch2_geolocation(prod, dem=dem)

# 2. import (writes polsartools.json with orbit + timing next to T3)
pst.import_chyaan2_fp(prod, mat="T3")

# 3. geocode: DEM + orbit, then image-to-DEM refinement (refine="auto"; refine=False to switch off)
res = pst.geocode(os.path.join(prod, "T3"), dem=dem, spacing=spacing)
print(res["refinement"]["status"])          # also in T3_geo/geolocation_refinement.json
