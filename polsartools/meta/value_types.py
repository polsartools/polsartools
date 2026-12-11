"""Value type of an output raster -> how the geocoder resamples it."""
from __future__ import annotations

import os

CONTINUOUS, COMPLEX, PHASE, CLASS = "continuous", "complex", "phase", "class"

# substrings (lower-case file stem) that identify categorical / cyclic outputs
_CLASS_KEYS = ("cluster", "class", "zone", "label", "mask", "segment")
_PHASE_KEYS = ("phase", "phi_", "_phi", "orient", "rho_ang")


def infer_value_type(path_or_name: str, gdal_dtype_name: str = "") -> str:
    stem = os.path.splitext(os.path.basename(path_or_name))[0].lower()
    if gdal_dtype_name.upper().startswith("C"):  # CFloat32, CInt16 ...
        return COMPLEX
    if any(k in stem for k in _CLASS_KEYS):
        return CLASS
    if any(k in stem for k in _PHASE_KEYS):
        return PHASE
    return CONTINUOUS
