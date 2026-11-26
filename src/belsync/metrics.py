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


def convergence_time(t: np.ndarray, E: np.ndarray, frac: float = 0.05, hold: float = 0.1) -> float:
    """First t with ||E(t)|| < frac ||E(0)|| that then stays below for >= hold seconds (A17).

    Returns inf if never (including diverged runs).
    """
    t = np.asarray(t, float)
    n = np.linalg.norm(np.asarray(E, float), axis=1)
    if not np.isfinite(n[0]):
        return float("inf")
    below = np.isfinite(n) & (n < frac * n[0])
    i, N = 0, below.size
    while i < N:
        if below[i]:
            j = i
            while j + 1 < N and below[j + 1]:
                j += 1
            if t[j] - t[i] >= hold - 1e-12:
                return float(t[i])
            i = j + 1
        else:
            i += 1
    return float("inf")


# ---------------------------------------------------------------- image metrics
def entropy(img) -> float:
    """Shannon entropy (bits) of the 8-bit grey-level histogram."""
    p = np.bincount(np.asarray(img, np.uint8).ravel(), minlength=256) / np.asarray(img).size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum()) + 0.0


def psnr(ref, test, peak: float = 255.0) -> float:
    """10 log10(peak^2 / MSE); inf for identical images."""
    mse = np.mean((np.asarray(ref, float) - np.asarray(test, float)) ** 2)
    return float("inf") if mse == 0 else float(10.0 * np.log10(peak**2 / mse))
