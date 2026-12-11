"""Orbit state-vector interpolation (vectorised NumPy + Numba kernels).

Default "lagrange": sliding-window Lagrange polynomial on positions and, separately,
on the given velocities (like SNAP). Needed because some products (e.g. RADARSAT-2
predicted orbits) have velocities that differ from d(position)/dt by up to 0.4 m/s,
and the processor used the given velocities. The per-window polynomials are
precomputed once and evaluated with Horner's rule, also inside Numba kernels.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Orbit:
    ref_time: np.datetime64
    t: np.ndarray             # (N,) seconds since ref_time
    pos: np.ndarray           # (N, 3) body-fixed [m]
    vel: np.ndarray           # (N, 3) [m/s]
    order: int = 8            # Lagrange order (window = order + 1 points)
    frame: str = ""
    _tables: object = field(default=None, init=False, repr=False)

    def __post_init__(self):
        self.t = np.asarray(self.t, float)
        self.pos = np.asarray(self.pos, float).reshape(-1, 3)
        self.vel = np.asarray(self.vel, float).reshape(-1, 3)
        o = np.argsort(self.t)
        self.t, self.pos, self.vel = self.t[o], self.pos[o], self.vel[o]
        if len(self.t) < 2:
            raise ValueError("need at least two state vectors")

    # ------------------------------------------------------------------ io
    def to_dict(self):
        return {"frame": self.frame, "ref_time": str(self.ref_time) + "Z", "interp": "lagrange",
                "order": self.order, "t": self.t.tolist(), "pos": self.pos.tolist(),
                "vel": self.vel.tolist()}

    @classmethod
    def from_dict(cls, d):
        return cls(np.datetime64(d["ref_time"].rstrip("Z"), "ns"), d["t"], d["pos"], d["vel"],
                   int(d.get("order", 8)), d.get("frame", ""))

    def to_seconds(self, when):
        when = np.asarray(when, dtype="datetime64[ns]")
        return (when - self.ref_time) / np.timedelta64(1, "s")

    @property
    def time_span(self):
        return float(self.t[0]), float(self.t[-1])

    # ------------------------------------------------------------------ tables
    def tables(self):
        """Arrays for the Numba kernels.

        Returns (tnodes, win_of_j, tc, sc, cpos, cvel, cacc) where for j =
        searchsorted(tnodes, t) the window index is win_of_j[j]; per window w the
        polynomials in x = (t - tc[w]) / sc[w] have coefficients cpos[w, k, :].
        """
        if self._tables is not None:
            return self._tables
        N = len(self.t)
        n = min(self.order + 1, N)
        nwin = N - n + 1
        tc = np.empty(nwin)
        sc = np.empty(nwin)
        cpos = np.zeros((nwin, n, 3))
        cvel = np.zeros((nwin, n, 3))
        cacc = np.zeros((nwin, n, 3))
        P = np.polynomial.polynomial
        for w in range(nwin):
            tk = self.t[w:w + n]
            tc[w] = tk.mean()
            sc[w] = max(np.ptp(tk) / 2, 1e-9)
            x = (tk - tc[w]) / sc[w]
            cpos[w] = P.polyfit(x, self.pos[w:w + n], n - 1)
            cvel[w] = P.polyfit(x, self.vel[w:w + n], n - 1)
            cacc[w, :n - 1] = P.polyder(cvel[w]) / sc[w]
        j = np.arange(N + 1)
        win_of_j = np.clip(j - n // 2, 0, N - n).astype(np.int64)
        self._tables = (self.t.copy(), win_of_j, tc, sc, cpos, cvel, cacc)
        return self._tables

    # ------------------------------------------------------------------ numpy eval
    def interpolate(self, t):
        """(pos, vel, acc) at times t (any shape) -> arrays shaped t.shape + (3,)."""
        t = np.asarray(t, float)
        tn, wj, tc, sc, cpos, cvel, cacc = self.tables()
        tf = t.ravel()
        w = wj[np.searchsorted(tn, tf)]
        out = [np.empty((tf.size, 3)) for _ in range(3)]
        pv = np.polynomial.polynomial.polyval
        for ww in np.unique(w):
            m = w == ww
            x = (tf[m] - tc[ww]) / sc[ww]
            out[0][m] = pv(x, cpos[ww]).T
            out[1][m] = pv(x, cvel[ww]).T
            out[2][m] = pv(x, cacc[ww]).T
        return tuple(o.reshape(t.shape + (3,)) for o in out)
