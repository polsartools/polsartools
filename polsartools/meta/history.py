"""Processing history.

``track_call`` (used by ``polsartools.utils.time_it``) records which public function
is running and its arguments. ``propagate`` (called by ``process_chunks_parallel``
and by functions that write rasters themselves) carries the metadata of the input
folder to the output folder, applies the step's geometry effect to the index map,
appends a history entry and registers the outputs.

Everything here is best-effort: a metadata problem never breaks processing.
"""
from __future__ import annotations

import contextlib
import contextvars
import copy
import inspect
import os
import warnings
from typing import Iterable, List, Optional

import numpy as np

from .index_map import IndexMap
from .sidecar import new_meta, read_meta, utcnow, write_meta
from .value_types import infer_value_type

_STACK: contextvars.ContextVar = contextvars.ContextVar("polsartools_call_stack", default=())

_SKIP_PARAMS = {"progress_callback", "max_workers"}


def _jsonable(v, depth=0):
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, (list, tuple)) and depth < 2 and len(v) <= 64:
        return [_jsonable(x, depth + 1) for x in v]
    if isinstance(v, dict) and depth < 2 and len(v) <= 64:
        return {str(k): _jsonable(x, depth + 1) for k, x in v.items()}
    if isinstance(v, np.ndarray):
        return f"<ndarray {v.shape} {v.dtype}>"
    if callable(v):
        return f"<callable {getattr(v, '__name__', type(v).__name__)}>"
    return repr(v)[:200]


@contextlib.contextmanager
def track_call(func, args, kwargs):
    """Push the call (function name + bound, JSON-safe parameters) on a context stack."""
    entry = None
    try:
        sig = inspect.signature(func)
        bound = sig.bind_partial(*args, **kwargs)
        bound.apply_defaults()
        params = {k: _jsonable(v) for k, v in bound.arguments.items() if k not in _SKIP_PARAMS}
        entry = {"function": func.__name__, "module": func.__module__,
                 "time_utc": utcnow(), "params": params}
    except Exception:
        entry = {"function": getattr(func, "__name__", "?"), "time_utc": utcnow(), "params": {}}
    token = _STACK.set(_STACK.get() + (entry,))
    try:
        yield entry
    finally:
        _STACK.reset(token)


def current_call() -> Optional[dict]:
    st = _STACK.get()
    return st[-1] if st else None


def _raster_shape(path):
    from osgeo import gdal
    try:
        ds = gdal.Open(path)
        shp = (ds.RasterYSize, ds.RasterXSize, gdal.GetDataTypeName(ds.GetRasterBand(1).DataType))
        ds = None
        return shp
    except Exception:
        return None


def apply_effect(imap: IndexMap, effect: Optional[dict], out_shape=None) -> Optional[IndexMap]:
    """Apply a geometry effect dict to an index map (returns a new map or None if lost)."""
    imap = imap.copy()
    if effect:
        kind = effect.get("kind")
        if kind == "multilook":
            imap.multilook(effect.get("azlks", 1), effect.get("rglks", 1))
        elif kind == "crop":
            imap.crop(effect["row0"], effect["col0"], effect["rows"], effect["cols"])
        elif kind == "grid":
            imap.add_grid(effect["prev_row"], effect["prev_col"], effect["sample_rows"],
                          effect["sample_cols"], effect["rows"], effect["cols"], effect.get("label", "grid"))
        elif kind in ("unknown", "geocoded"):
            return None
    if out_shape is not None and (imap.rows, imap.cols) != tuple(out_shape):
        # the step changed the grid in a way we cannot describe
        return None
    return imap


def propagate(input_filepaths: Iterable[str], output_filepaths: Iterable[str],
              effect: Optional[dict] = None, step: Optional[str] = None,
              extra: Optional[dict] = None, value_types: Optional[dict] = None,
              meta_override: Optional[dict] = None, aux_override: Optional[dict] = None):
    """Carry metadata from the inputs' folder to the outputs' folder(s).

    effect: None (same grid) | {"kind": "multilook", "azlks", "rglks"} |
            {"kind": "crop", "row0", "col0", "rows", "cols"} | {"kind": "grid", ...} |
            {"kind": "unknown"} | {"kind": "geocoded"}
    """
    try:
        return _propagate(list(input_filepaths or []), list(output_filepaths or []), effect, step,
                          extra, value_types, meta_override, aux_override)
    except Exception as e:  # never break processing because of metadata
        warnings.warn(f"polsartools metadata not updated: {e}")
        return None


def _propagate(inputs: List[str], outputs: List[str], effect, step, extra, value_types,
               meta_override, aux_override):
    outputs = [o for o in outputs if o and os.path.isfile(o)]
    if not outputs:
        return None
    call = current_call() or {}
    if meta_override is not None:
        parent, parent_aux = meta_override, (aux_override or {})
        in_dir = None
    elif inputs:
        in_dir = os.path.dirname(os.path.abspath(inputs[0]))
        parent, parent_aux = read_meta(inputs[0])
    else:
        in_dir, parent, parent_aux = None, None, {}

    by_dir = {}
    for o in outputs:
        by_dir.setdefault(os.path.dirname(os.path.abspath(o)), []).append(o)

    written = []
    for out_dir, files in by_dir.items():
        shp = _raster_shape(files[0])
        same_dir = in_dir is not None and os.path.samefile(out_dir, in_dir)
        existing, existing_aux = read_meta(out_dir) if os.path.isfile(os.path.join(out_dir, "polsartools.json")) else (None, {})

        if parent is not None:
            meta = copy.deepcopy(parent if not same_dir or existing is None else existing)
            aux = dict(parent_aux if not same_dir or existing is None else existing_aux)
        elif existing is not None:
            meta, aux = existing, existing_aux
        else:
            meta = new_meta(shp[0] if shp else 0, shp[1] if shp else 0)
            aux = {}

        if not same_dir:
            meta["outputs"] = {}
        # index map
        geocoding_step = bool(effect and effect.get("kind") == "geocoded")
        imd = meta.get("index_map")
        if imd is not None and not meta.get("geocoded") and not geocoding_step:
            imap = IndexMap.from_dict(imd, aux)
            new = apply_effect(imap, None if same_dir else effect,
                               out_shape=(shp[0], shp[1]) if shp else None)
            if new is None:
                meta["index_map"] = None
                if meta.get("geometry_status") == "full":
                    meta["geometry_status"] = "partial"
            else:
                meta["index_map"] = new.to_dict()
                aux.update(new.aux_arrays())
        if effect and effect.get("kind") == "geocoded":
            meta["geocoded"] = True
            meta["index_map"] = None

        entry = {
            "step": step or call.get("function", "unknown"),
            "function": call.get("function"),
            "time_utc": utcnow(),
            "params": call.get("params", {}),
            "inputs": sorted({os.path.relpath(i, out_dir) for i in inputs})[:64],
            "outputs": [os.path.basename(f) for f in files],
            "geometry_effect": (None if same_dir else
                                {k: v for k, v in (effect or {}).items() if not isinstance(v, np.ndarray)} or None),
        }
        if extra:
            entry.update(extra)
        hist = meta.setdefault("history", [])
        # avoid duplicate entries when several writers fire within one call
        if hist and hist[-1].get("step") == entry["step"] and hist[-1].get("params") == entry["params"] \
                and hist[-1].get("function") == entry["function"] and same_dir:
            hist[-1]["outputs"] = sorted(set(hist[-1]["outputs"]) | set(entry["outputs"]))
        else:
            hist.append(entry)
        outs = meta.setdefault("outputs", {})
        for f in files:
            s = _raster_shape(f)
            vt = (value_types or {}).get(os.path.basename(f)) or infer_value_type(f, s[2] if s else "")
            outs[os.path.basename(f)] = {"value_type": vt, "step": entry["step"]}
        write_meta(out_dir, meta, aux)
        written.append(out_dir)
    return written
