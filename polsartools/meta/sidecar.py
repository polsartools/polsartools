"""Sidecar persistence: ``polsartools.json`` (+ ``polsartools_aux.npz``) per folder,
and a compact copy in each GeoTIFF's ``POLSARTOOLS`` metadata domain.

The metadata object is a plain dict (JSON-serialisable), see ``new_meta``.
"""
from __future__ import annotations

import copy
import datetime as _dt
import json
import os
from typing import Dict, Optional

import numpy as np

SIDECAR = "polsartools.json"
AUX = "polsartools_aux.npz"
TAG_DOMAIN = "POLSARTOOLS"
SCHEMA = "polsartools-meta/1"


def _version():
    try:
        from polsartools.__version__ import __version__
        return __version__
    except Exception:
        return "unknown"


def utcnow() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def new_meta(rows: int, cols: int, sensor: str = "unknown", geometry_status: str = "none") -> dict:
    """Minimal metadata record for a raster grid of (rows, cols)."""
    return {
        "schema": SCHEMA,
        "polsartools_version": _version(),
        "geometry_status": geometry_status,  # "full" | "partial" | "none"
        "geocoded": False,
        "source": {"sensor": sensor},
        "body": None,
        "orbit": None,
        "radar_grid": None,
        "calibration": None,
        "geolocation": None,
        "index_map": {"rows": int(rows), "cols": int(cols), "steps": []},
        "map_grid": None,
        "history": [],
        "outputs": {},
    }


class _Enc(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)


def dumps(meta: dict, compact: bool = False) -> str:
    return json.dumps(meta, cls=_Enc, separators=(",", ":") if compact else None,
                      indent=None if compact else 1)


# ----------------------------------------------------------------------------- folder IO
def sidecar_path(folder: str) -> str:
    return os.path.join(folder, SIDECAR)


def read_meta(path: str, with_aux: bool = True):
    """Read metadata for a folder or a raster file.

    Returns ``(meta, aux)`` or ``(None, {})`` when nothing is found. For a file, the
    folder sidecar wins; otherwise the file's own POLSARTOOLS tag is used.
    """
    folder = path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path))
    sc = sidecar_path(folder)
    if os.path.isfile(sc):
        with open(sc) as f:
            meta = json.load(f)
        aux = {}
        ap = os.path.join(folder, AUX)
        if with_aux and os.path.isfile(ap):
            with np.load(ap, allow_pickle=False) as z:
                aux = {k: z[k] for k in z.files}
        return meta, aux
    if os.path.isfile(path):
        meta = read_tag(path)
        if meta is not None:
            return meta, {}
    return None, {}


def write_meta(folder: str, meta: dict, aux: Optional[Dict[str, np.ndarray]] = None,
               tag_files: bool = True):
    """Write the sidecar (and aux arrays) into ``folder``; tag the listed GeoTIFFs."""
    os.makedirs(folder, exist_ok=True)
    meta = copy.deepcopy(meta)
    meta["polsartools_version"] = _version()
    tmp = sidecar_path(folder) + ".tmp"
    with open(tmp, "w") as f:
        f.write(dumps(meta))
    os.replace(tmp, sidecar_path(folder))
    if aux:
        np.savez_compressed(os.path.join(folder, AUX), **{k: np.asarray(v) for k, v in aux.items()})
    if tag_files:
        for name in meta.get("outputs", {}):
            p = os.path.join(folder, name)
            if p.lower().endswith((".tif", ".tiff")) and os.path.isfile(p):
                write_tag(p, meta)
    return sidecar_path(folder)


# ----------------------------------------------------------------------------- GeoTIFF tag
def _tag_payload(meta: dict) -> str:
    m = {k: v for k, v in meta.items() if k != "outputs"}
    return dumps(m, compact=True)


def write_tag(path: str, meta: dict):
    from osgeo import gdal
    try:
        ds = gdal.Open(path, gdal.GA_Update)
    except Exception:
        return False
    if ds is None:
        return False
    ds.SetMetadata({"meta": _tag_payload(meta)}, TAG_DOMAIN)
    ds = None
    return True


def read_tag(path: str) -> Optional[dict]:
    from osgeo import gdal
    try:
        ds = gdal.Open(path)
    except Exception:
        return None
    if ds is None:
        return None
    md = ds.GetMetadata(TAG_DOMAIN) or {}
    txt = md.get("meta") or ds.GetMetadataItem("POLSARTOOLS_META")  # COG exports use the default domain
    ds = None
    if not txt:
        return None
    try:
        return json.loads(txt)
    except ValueError:
        return None
