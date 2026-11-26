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


def adjacent_pairs(img, direction: str):
    """All horizontally ('h'), vertically ('v') or diagonally ('d', down-right) adjacent pixel pairs."""
    a = np.asarray(img)
    if direction == "h":
        x, y = a[:, :-1], a[:, 1:]
    elif direction == "v":
        x, y = a[:-1, :], a[1:, :]
    elif direction == "d":
        x, y = a[:-1, :-1], a[1:, 1:]
    else:
        raise ValueError(f"direction must be 'h', 'v' or 'd', got {direction!r}")
    return x.ravel(), y.ravel()


def adjacent_correlation(img, direction: str, n_pairs: int | None = None, rng=None) -> float:
    """Pearson correlation of adjacent pixels; all pairs by default, else n_pairs drawn with rng."""
    x, y = adjacent_pairs(img, direction)
    if n_pairs is not None:
        idx = (rng or np.random.default_rng()).choice(x.size, n_pairs, replace=False)
        x, y = x[idx], y[idx]
    return float(np.corrcoef(x.astype(float), y.astype(float))[0, 1])


def entropy_uniform_expected(n: int, levels: int = 256) -> float:
    """E[plug-in entropy] of n i.i.d. uniform symbols, to first order: log2 L - (L - 1) / (2 n ln 2)."""
    return float(np.log2(levels) - (levels - 1) / (2.0 * n * np.log(2.0)))


def chi_square_uniform(img, levels: int = 256) -> tuple[float, float]:
    """Chi-square statistic of the histogram against uniform, and its p-value (levels - 1 dof)."""
    from scipy.stats import chi2

    c = np.bincount(np.asarray(img, np.uint8).ravel(), minlength=levels).astype(float)
    e = c.sum() / levels
    stat = float(np.sum((c - e) ** 2 / e))
    return stat, float(chi2.sf(stat, levels - 1))


def npcr_uaci(c1, c2) -> dict:
    """NPCR = % of differing pixels; UACI = mean |c1 - c2| / 255, in %."""
    a, b = np.asarray(c1, float), np.asarray(c2, float)
    return {"npcr": float(100.0 * np.mean(a != b)), "uaci": float(100.0 * np.mean(np.abs(a - b)) / 255.0)}


def npcr_uaci_random(levels: int = 256) -> dict:
    """Expected NPCR / UACI between two independent uniform 8-bit images, and the NPCR std for n pixels."""
    p = (levels - 1) / levels
    mean_abs = (levels**2 - 1) / (3.0 * levels)  # E|U - V| for U, V uniform on 0..L-1
    return {"npcr": 100.0 * p, "uaci": 100.0 * mean_abs / (levels - 1),
            "npcr_std": lambda n: 100.0 * np.sqrt(p * (1 - p) / n)}


def psnr_independent_uniform(levels: int = 256, peak: float = 255.0) -> float:
    """PSNR between two independent uniform 8-bit images: MSE = 2 Var(U) = (L^2 - 1) / 6 -> 7.75 dB."""
    return float(10.0 * np.log10(peak**2 / ((levels**2 - 1) / 6.0)))


def salt_pepper(img, density: float, rng) -> np.ndarray:
    """Set round(density * size) distinct random pixels to 0 or 255 (equal odds)."""
    out = np.array(img, copy=True)
    flat = out.reshape(-1)
    n = int(round(density * flat.size))
    idx = rng.choice(flat.size, n, replace=False)
    flat[idx] = np.where(rng.random(n) < 0.5, 0, 255).astype(out.dtype)
    return out
