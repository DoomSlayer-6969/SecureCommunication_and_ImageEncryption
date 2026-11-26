"""Performance and security metrics."""
from __future__ import annotations

import numpy as np


def J(t: np.ndarray, E: np.ndarray, T: float = 10.0) -> float:
    """J = (1/T) int_0^T E^T E dt (eq 58), trapezoid on the recorded grid. NaN if diverged."""
    t = np.asarray(t, float)
    E = np.atleast_2d(np.asarray(E, float))
    if E.shape[0] != t.size:
        E = E.T
    m = t <= T + 1e-12
    sq = np.sum(E[m] ** 2, axis=1)
    if not np.all(np.isfinite(sq)):
        return float("nan")
    return float(np.trapezoid(sq, t[m]) / T)
