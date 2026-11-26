"""Right-hand sides of the Lü (drive), Genesio–Tesi (response) and Chua systems.

Parameter dicts come from configs/default.yaml (lu: A1, genesio: A2, chua: A11).
"""
from __future__ import annotations

import numpy as np

# An IC on the Genesio–Tesi attractor (many ICs escape to infinity for the uncontrolled system).
GENESIO_ATTRACTOR_IC = [0.2, -0.3, 0.1]


# ---------------------------------------------------------------- Lü
def lu_A(p: dict) -> np.ndarray:
    a, b, c = p["a"], p["b"], p["c"]
    return np.array([[-a, a, 0.0], [0.0, b, 0.0], [0.0, 0.0, -c]])


def lu_nonlinear(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.stack([np.zeros_like(x[..., 0]), -x[..., 0] * x[..., 2], x[..., 0] * x[..., 1]], axis=-1)


def lu_rhs(x: np.ndarray, p: dict) -> np.ndarray:
    """Batch-capable: x has shape (..., 3)."""
    a, b, c = p["a"], p["b"], p["c"]
    x = np.asarray(x, dtype=float)
    x0, x1, x2 = x[..., 0], x[..., 1], x[..., 2]
    return np.stack([a * (x1 - x0), -x0 * x2 + b * x1, x0 * x1 - c * x2], axis=-1)


def lu_jac(x: np.ndarray, p: dict) -> np.ndarray:
    a, b, c = p["a"], p["b"], p["c"]
    return np.array([[-a, a, 0.0], [-x[2], b, -x[0]], [x[1], x[0], -c]])


# ---------------------------------------------------------------- Genesio–Tesi
def genesio_A(p: dict) -> np.ndarray:
    return np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-p["a"], -p["b"], -p["c"]]])


def genesio_nonlinear(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    z = np.zeros_like(y[..., 0])
    return np.stack([z, z, y[..., 0] ** 2], axis=-1)


def genesio_rhs(y: np.ndarray, p: dict, u=0.0) -> np.ndarray:
    """Batch-capable: y has shape (..., 3)."""
    a, b, c = p["a"], p["b"], p["c"]
    y = np.asarray(y, dtype=float)
    y0, y1, y2 = y[..., 0], y[..., 1], y[..., 2]
    return np.stack([y1, y2, -a * y0 - b * y1 - c * y2 + y0**2], axis=-1) + u


def genesio_jac(y: np.ndarray, p: dict) -> np.ndarray:
    return np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-p["a"] + 2 * y[0], -p["b"], -p["c"]]])


# ---------------------------------------------------------------- Chua
def chua_g(x, a: float, b: float):
    """Piecewise-linear Chua diode: slope a on |x|<1, slope b outside."""
    return b * x + 0.5 * (a - b) * (np.abs(x + 1.0) - np.abs(x - 1.0))


def chua_A(p: dict) -> np.ndarray:
    al, be, ga = p["alpha"], p["beta"], p["gamma"]
    return np.array([[-al, al, 0.0], [1.0, -1.0, 1.0], [0.0, -be, -ga]])


def chua_gvec(y_nl: float, p: dict) -> np.ndarray:
    """g_c(y) = [-alpha g(y), 0, 0]."""
    return np.array([-p["alpha"] * chua_g(y_nl, p["a"], p["b"]), 0.0, 0.0])


def chua_rhs(x: np.ndarray, p: dict, d: float = 0.0, extra=0.0, y_nl: float | None = None) -> np.ndarray:
    """Chua RHS: A_c x + g_c(y_nl) + B_d d + extra, with y_nl = x1 by default."""
    y_nl = x[0] if y_nl is None else y_nl
    out = chua_A(p) @ x + chua_gvec(y_nl, p) + extra
    out[0] += d
    return out


def chua_jac(x: np.ndarray, p: dict) -> np.ndarray:
    slope = p["a"] if abs(x[0]) < 1.0 else p["b"]
    J = chua_A(p).copy()
    J[0, 0] -= p["alpha"] * slope
    return J
