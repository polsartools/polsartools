"""DEM + orbit driven (backward, Range-Doppler) geocoding for polsartools.

Modules: body (Earth/Moon), orbit, geometry (SARGeometry), rangedoppler (Numba
geo2rdr, rdr2geo), dem (providers, geoid), grid (output grid, auto CRS), lut
(batched parallel lookup table + cache), resample (value-type aware), masks
(local incidence, layover/shadow), geoloc (GCP/geolocation fallback), api.
"""
from .api import EXTRAS, footprint, geocode  # noqa: F401
from .body import EARTH, MOON, Body, get_body  # noqa: F401
from .geometry import SARGeometry  # noqa: F401
from .grid import OutputGrid, auto_crs  # noqa: F401
from .orbit import Orbit  # noqa: F401
from .qa import apply_geometry_offsets, check_dem_registration, estimate_shift, fit_geometry_offsets  # noqa: F401
from .rangedoppler import geo2rdr, rdr2geo  # noqa: F401
