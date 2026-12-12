"""BIOMASS L1a SCS -> T3 -> terrain-corrected T3 (DEM + orbit), step by step."""
import polsartools as pst

prod = "/path/BIO_S3_SCS__1S_20260110T132107_20260110T132128_T_G01_M01_C03_T038_F135_01_DL1LZS"

# 1. check the metadata against the product's own LUT lat/lon/height grid and GCPs (no image read)
rep = pst.check_biomass_geolocation(prod, out_json=prod + "/biomass_geolocation_check.json")

# 2. import (writes T3/polsartools.json with orbit + radar timing); sigma0 via sqrt(LUT) placed by time
pst.import_biomass_l1a(prod, mat="T3", azlks=8, rglks=2)

# 3. geocode. COP30 heights are EGM2008: the PROJ geoid grid must be installed
#    (projsync --file us_nga_egm08_25.tif), or give an ellipsoidal DEM with dem_vertical="ellipsoid".
res = pst.geocode(prod + "/T3", dem="COP30", spacing=25)                 # refine="auto" by default
print(res["out_dir"])
# The refinement report (T3_geo/geolocation_refinement.json) tells whether the image still has an
# along-track ionospheric shift (the LUT says ~125 m on the first product checked).
