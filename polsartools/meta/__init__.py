"""Product metadata, pixel index map and processing history for polsartools.

Every folder written by polsartools carries ``polsartools.json`` (plus
``polsartools_aux.npz`` for arrays). Readers fill the sensor geometry once; every
processing step appends to ``history`` and updates ``index_map`` so that any end
product can be geocoded later with :func:`polsartools.geocode`.
"""
from .history import apply_effect, current_call, propagate, track_call  # noqa: F401
from .index_map import IndexMap  # noqa: F401
from .sidecar import (AUX, SIDECAR, TAG_DOMAIN, new_meta, read_meta, read_tag,  # noqa: F401
                      write_meta, write_tag)
from .value_types import CLASS, COMPLEX, CONTINUOUS, PHASE, infer_value_type  # noqa: F401


def show_history(path):
    """Print the processing lineage of a folder or file."""
    meta, _ = read_meta(path)
    if meta is None:
        print("No polsartools metadata found.")
        return
    src = meta.get("source", {})
    print(f"{src.get('sensor', '?')} {src.get('product_id', '')}  geometry: {meta.get('geometry_status')}"
          f"  geocoded: {meta.get('geocoded')}")
    for i, h in enumerate(meta.get("history", [])):
        p = ", ".join(f"{k}={v}" for k, v in h.get("params", {}).items()
                      if k not in ("in_dir", "out_dir", "folder_path", "output_folder"))
        print(f"{i:2d}. {h.get('time_utc', '')[:19]}  {h.get('step')}({p})")
    im = meta.get("index_map")
    if im:
        print("index_map:", im["rows"], "x", im["cols"], [s.get("label") for s in im["steps"]])
