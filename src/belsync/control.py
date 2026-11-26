"""Pole-placement gain, Lyapunov matrix, robust term and control law (paper eq 32).

With B = I:  A_cl = A - k = diag(poles),  A_cl^T P + P A_cl = -Q,  s = E^T P B = P E,
u = -k E - fhat - u_r,  u_r = s / r   =>   E' = A_cl E + (f - fhat) - u_r.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_continuous_lyapunov


def design_k(A: np.ndarray, poles) -> np.ndarray:
    """Feedback gain such that A - k = diag(poles) (B = I, so k = A - A_cl)."""
    return np.asarray(A, dtype=float) - np.diag(np.asarray(poles, dtype=float))


def design_P(A_cl: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Solve A_cl^T P + P A_cl = -Q; returned symmetrised."""
    P = solve_continuous_lyapunov(np.asarray(A_cl, float).T, -np.asarray(Q, float))
    return 0.5 * (P + P.T)


def robust_term(s: np.ndarray, r: float) -> np.ndarray:
    return np.asarray(s, dtype=float) / r


def control(E, fhat, k, P, r, use_ur: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """u = -k E - fhat - u_r. Returns (u, s) with s = P E."""
    E = np.asarray(E, dtype=float)
    s = P @ E
    u = -k @ E - fhat
    if use_ur:
        u = u - robust_term(s, r)
    return u, s
