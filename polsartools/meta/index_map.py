"""Pixel index map: current raster (row, col) -> original radar (line, pixel).

Stored as an ordered chain of steps from the ORIGINAL radar grid to the CURRENT
raster. Each step maps indices of the raster it produced to indices of the raster
it consumed:

* ``affine`` : prev_row = a0 + a1 * row ;  prev_col = b0 + b1 * col
               (multilook, crop, decimation; consecutive affines collapse into one)
* ``grid``   : prev_row / prev_col sampled on a coarse grid of the produced raster,
               stored in the aux npz (any non-uniform resampling, e.g. ground-range
               projection or coregistration). Evaluated by bilinear interpolation;
               inverted by scattered interpolation.

Conventions follow polsartools' block multilook (``mlook_arr``): output sample k of
an L-look average covers inputs [k*L, (k+1)*L - 1], whose centre is k*L + (L-1)/2.
"""
from __future__ import annotations

import copy
from typing import Dict, List, Optional

import numpy as np


class IndexMap:
    def __init__(self, rows: int, cols: int, steps: Optional[List[dict]] = None):
        self.rows = int(rows)
        self.cols = int(cols)
        self.steps: List[dict] = steps or []
        self._aux: Dict[str, np.ndarray] = {}

    # ------------------------------------------------------------ construction
    @classmethod
    def identity(cls, rows, cols):
        return cls(rows, cols, [])

    def copy(self) -> "IndexMap":
        m = IndexMap(self.rows, self.cols, copy.deepcopy(self.steps))
        m._aux = dict(self._aux)
        return m

    def _push_affine(self, a0, a1, b0, b1, rows, cols, label):
        if self.steps and self.steps[-1]["type"] == "affine":
            s = self.steps[-1]
            # prev = s.a0 + s.a1*(a0 + a1*row)
            s["a0"], s["a1"] = s["a0"] + s["a1"] * a0, s["a1"] * a1
            s["b0"], s["b1"] = s["b0"] + s["b1"] * b0, s["b1"] * b1
            s["label"] = s.get("label", "") + "+" + label
        else:
            self.steps.append({"type": "affine", "a0": float(a0), "a1": float(a1),
                               "b0": float(b0), "b1": float(b1), "label": label})
        self.rows, self.cols = int(rows), int(cols)
        return self

    def multilook(self, azlks: int, rglks: int):
        """Block average by (azlks, rglks) starting at row/col 0 (floor of size)."""
        azlks, rglks = int(azlks), int(rglks)
        if azlks == 1 and rglks == 1:
            return self
        return self._push_affine((azlks - 1) / 2, azlks, (rglks - 1) / 2, rglks,
                                 self.rows // azlks, self.cols // rglks, f"ml{azlks}x{rglks}")

    def crop(self, row0: int, col0: int, rows: int, cols: int):
        return self._push_affine(row0, 1, col0, 1, rows, cols, f"crop{row0},{col0}")

    def add_grid(self, prev_row: np.ndarray, prev_col: np.ndarray, sample_rows, sample_cols,
                 rows: int, cols: int, label: str = "grid"):
        """Non-affine step. prev_row/prev_col shaped (len(sample_rows), len(sample_cols))."""
        k = f"index_grid_{len(self.steps)}"
        self._aux[k + "_r"] = np.asarray(prev_row, np.float64)
        self._aux[k + "_c"] = np.asarray(prev_col, np.float64)
        self._aux[k + "_sr"] = np.asarray(sample_rows, np.float64)
        self._aux[k + "_sc"] = np.asarray(sample_cols, np.float64)
        self.steps.append({"type": "grid", "aux": k, "label": label})
        self.rows, self.cols = int(rows), int(cols)
        return self

    # ------------------------------------------------------------ evaluation
    @property
    def is_affine(self) -> bool:
        return all(s["type"] == "affine" for s in self.steps)

    def affine(self):
        """(a0, a1, b0, b1) of the whole chain when it is purely affine."""
        a0, a1, b0, b1 = 0.0, 1.0, 0.0, 1.0
        for s in self.steps:  # original -> current: compose prev(row) = a0 + a1*(s.a0 + s.a1*row)
            if s["type"] != "affine":
                raise ValueError("index map contains non-affine steps")
            a0, a1 = a0 + a1 * s["a0"], a1 * s["a1"]
            b0, b1 = b0 + b1 * s["b0"], b1 * s["b1"]
        return a0, a1, b0, b1

    def _grid(self, s):
        k = s["aux"]
        return (self._aux[k + "_r"], self._aux[k + "_c"], self._aux[k + "_sr"], self._aux[k + "_sc"])

    def to_original(self, row, col):
        """Current (row, col) -> original radar (line, pixel)."""
        r = np.asarray(row, np.float64)
        c = np.asarray(col, np.float64)
        for s in reversed(self.steps):
            if s["type"] == "affine":
                r, c = s["a0"] + s["a1"] * r, s["b0"] + s["b1"] * c
            else:
                from scipy.interpolate import RegularGridInterpolator
                gr, gc, sr, sc = self._grid(s)
                pts = np.stack([r.ravel(), c.ravel()], -1)
                fr = RegularGridInterpolator((sr, sc), gr, bounds_error=False, fill_value=None)
                fc = RegularGridInterpolator((sr, sc), gc, bounds_error=False, fill_value=None)
                r, c = fr(pts).reshape(r.shape), fc(pts).reshape(c.shape)
        return r, c

    def from_original(self, line, pixel):
        """Original radar (line, pixel) -> current (row, col)."""
        r = np.asarray(line, np.float64)
        c = np.asarray(pixel, np.float64)
        for s in self.steps:
            if s["type"] == "affine":
                r, c = (r - s["a0"]) / s["a1"], (c - s["b0"]) / s["b1"]
            else:
                from scipy.interpolate import griddata
                gr, gc, sr, sc = self._grid(s)
                SR, SC = np.meshgrid(sr, sc, indexing="ij")
                src = np.stack([gr.ravel(), gc.ravel()], -1)
                pts = np.stack([r.ravel(), c.ravel()], -1)
                nr = griddata(src, SR.ravel(), pts, method="linear")
                nc = griddata(src, SC.ravel(), pts, method="linear")
                r, c = nr.reshape(r.shape), nc.reshape(c.shape)
        return r, c

    # ------------------------------------------------------------ (de)serialise
    def to_dict(self) -> dict:
        return {"rows": self.rows, "cols": self.cols, "steps": copy.deepcopy(self.steps)}

    @classmethod
    def from_dict(cls, d: Optional[dict], aux: Optional[dict] = None) -> Optional["IndexMap"]:
        if d is None:
            return None
        m = cls(d["rows"], d["cols"], copy.deepcopy(d.get("steps", [])))
        if aux:
            for s in m.steps:
                if s["type"] == "grid":
                    for suf in ("_r", "_c", "_sr", "_sc"):
                        m._aux[s["aux"] + suf] = np.asarray(aux[s["aux"] + suf])
        return m

    def aux_arrays(self) -> Dict[str, np.ndarray]:
        return dict(self._aux)

    def __repr__(self):
        return f"IndexMap({self.rows}x{self.cols}, steps={[s.get('label', s['type']) for s in self.steps]})"
