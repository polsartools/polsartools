"""EOS-04 ScanSAR L1 -> mosaic -> verified geocoding, in the order:
  1. metadata field map   2. reader output sanity   3. geolocation vs product coordinates
  then the full geocode.

Usage:
    python eos04_geocode.py <EOS04_product_folder> [DEM file | SRTM1 | COP30 | height] [spacing_m]
"""
import os
import sys

import polsartools as pst

prod = sys.argv[1]
dem = sys.argv[2] if len(sys.argv) > 2 else "COP30"
try:
    dem = float(dem)                     # constant height for a quick test
except ValueError:
    pass
spacing = float(sys.argv[3]) if len(sys.argv) > 3 else "auto"
mosaic = os.path.join(prod, "mosaic")

# 1. where each geocoding field lives in this product (look for MISSING / fallback)
pst.eos04_field_map(prod)

# deburst + mosaic (writes s11.tif/s12.tif ... and polsartools.json with the geometry)
if not os.path.isfile(os.path.join(mosaic, "polsartools.json")):
    pst.import_eos04_l1(prod, out_dir=mosaic, overlap="top")

# 2 + 3. reader output sanity and geolocation checks (also saved to
#        <mosaic>/eos04_geolocation_check.json). Every line should say OK or INFO.
rep = pst.check_eos04_geolocation(prod, mosaic)
if any(v.startswith("CHECK") for v in rep["verdict"]):
    print("\nSome checks need a look (see above) - geocoding anyway, compare the result with care.")

# full geocode: Range-Doppler with the orbit and the DEM; adds local incidence and layover/shadow
res = pst.geocode(mosaic, dem=dem, spacing=spacing, extras=("lia", "mask"))
pst.show_history(res["out_dir"])
