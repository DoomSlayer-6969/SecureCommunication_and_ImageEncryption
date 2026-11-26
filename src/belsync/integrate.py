"""Fixed-step RK4 on a stacked state vector [X(3), Y(3), V(3*nb), W(3*nb)] (A15)."""
from __future__ import annotations

from typing import Callable

import numpy as np

ESCAPE = 1e12


def pack(X, Y, V, W) -> np.ndarray:
    return np.concatenate([np.ravel(X), np.ravel(Y), np.ravel(V), np.ravel(W)]).astype(float)


def unpack(x: np.ndarray, nb: int, n_ch: int = 3):
    """x of shape (..., D) -> X, Y (..., 3), V, W (..., n_ch, nb)."""
    m = n_ch * nb
    lead = x.shape[:-1]
    X = x[..., 0:3]
    Y = x[..., 3:6]
    V = x[..., 6:6 + m].reshape(lead + (n_ch, nb))
    W = x[..., 6 + m:6 + 2 * m].reshape(lead + (n_ch, nb))
    return X, Y, V, W


def rk4(f: Callable[[float, np.ndarray], np.ndarray], x0, t0: float, T: float, dt: float,
        record_every: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Integrate x' = f(t, x) on [t0, t0 + T] with fixed step dt.

    Records every `record_every` steps (and the final step). If the state becomes non-finite or
    exceeds ESCAPE in magnitude, integration stops and the remaining records are NaN.

    Batch mode: x0 of shape (N, D) integrates N independent systems; a diverged row is set to NaN and
    carried along (rows never interact), the others continue. Output shape (n_rec, N, D).
    """
    n = int(round(T / dt))
    idx = np.arange(0, n + 1, record_every)
    if idx[-1] != n:
        idx = np.append(idx, n)
    t_rec = t0 + idx * dt
    x = np.array(x0, dtype=float)
    batch = x.ndim == 2
    out = np.full((idx.size,) + x.shape, np.nan)
    err = np.errstate(all="ignore") if batch else np.errstate()
    j = 0
    h2, h6 = dt / 2.0, dt / 6.0
    with err:
        for k in range(n + 1):
            if j < idx.size and idx[j] == k:
                out[j] = x
                j += 1
            if k == n:
                break
            t = t0 + k * dt
            k1 = f(t, x)
            k2 = f(t + h2, x + h2 * k1)
            k3 = f(t + h2, x + h2 * k2)
            k4 = f(t + dt, x + dt * k3)
            x = x + h6 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if batch:
                bad = ~np.all(np.isfinite(x), axis=1) | (np.nan_to_num(np.abs(x), nan=np.inf).max(axis=1) > ESCAPE)
                if bad.any():
                    x[bad] = np.nan
                    if bad.all():
                        break
            elif not np.all(np.isfinite(x)) or np.abs(x).max() > ESCAPE:
                break
    return t_rec, out
