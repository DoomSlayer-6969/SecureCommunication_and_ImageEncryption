"""Brain emotional learning.

ClassicBEL         : discrete Moren–Balkenius model (paper eqs 1-6), for tests/illustration only.
EmotionalEstimator : continuous adaptive estimator shared by all arms (paper eqs 34-36):
                       fhat_i = (V_i - W_i)^T phi_i
                       dV_i/dt =  alpha phi_i max(s_i, 0)      (amygdala, non-decreasing)
                       dW_i/dt = -beta  phi_i s_i              (orbitofrontal cortex)
"""
from __future__ import annotations

from typing import Callable

import numpy as np


# ---------------------------------------------------------------- classic BEL (eqs 1-6)
class ClassicBEL:
    """A_i = S_i V_i,  A_th = max(S),  O_i = S_i W_i,  E = sum A - sum O,
    dV_i = alpha S_i max(0, R - sum A),  dW_i = beta S_i (E - R).

    The thalamic signal A_th is reported but (as in eqs 1-6 as printed) not fed into E.
    """

    def __init__(self, n: int, alpha: float, beta: float):
        self.alpha, self.beta = alpha, beta
        self.V = np.zeros(n)
        self.W = np.zeros(n)

    def step(self, S, R: float) -> dict:
        S = np.asarray(S, dtype=float)
        A = S * self.V
        O = S * self.W
        A_th = float(S.max())
        E = A.sum() - O.sum()
        self.V = self.V + self.alpha * S * max(0.0, R - A.sum())
        self.W = self.W + self.beta * S * (E - R)
        return {"A": A, "O": O, "A_th": A_th, "E": float(E)}


# ---------------------------------------------------------------- estimator (eqs 34-36)
def init_weights(bel_cfg: dict, nb: int, n_channels: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """V(0), W(0) filled with the A7 constants."""
    V = np.full((n_channels, nb), float(bel_cfg["V0"]))
    W = np.full((n_channels, nb), float(bel_cfg["W0"]))
    return V, W


class EmotionalEstimator:
    def __init__(self, basis, alpha: float, beta: float):
        self.basis = basis
        self.alpha, self.beta = float(alpha), float(beta)

    @staticmethod
    def fhat(phi: np.ndarray, V: np.ndarray, W: np.ndarray) -> np.ndarray:
        return np.einsum("...j,...j->...", V - W, phi)

    def weight_derivs(self, phi: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = np.asarray(s, dtype=float)[..., None]
        dV = self.alpha * phi * np.maximum(s, 0.0)
        dW = -self.beta * phi * s
        return dV, dW


# ---------------------------------------------------------------- scalar toy plant
def toy_tracking(basis, alpha: float, beta: float, f: Callable[[float], float],
                 lam: float = 1.0, p: float = 1.0, T: float = 20.0, dt: float = 1e-3,
                 use_ur: bool = False, r: float = 0.08, e0: float = 0.0) -> dict:
    """Scalar plant  e' = -lam e + f(t) - fhat - [s/r],  s = p e,  with the estimator on channel 0.

    Fixed-step RK4. Diverged runs return NaN from the step where the state became non-finite.
    """
    est = EmotionalEstimator(basis, alpha, beta)
    nb = basis.nb

    def unpack(x):
        return x[0], x[1:1 + nb], x[1 + nb:]

    def deriv(t, x):
        e, V, W = unpack(x)
        s = p * e
        E3, s3 = np.full(3, e), np.full(3, s)
        phi = basis(t, E3, s3)[:1]
        fh = est.fhat(phi, V[None], W[None])[0]
        dV, dW = est.weight_derivs(phi, s3[:1])
        de = -lam * e + f(t) - fh - (s / r if use_ur else 0.0)
        return np.concatenate([[de], dV[0], dW[0]]), fh

    n = int(round(T / dt))
    t = np.arange(n + 1) * dt
    x = np.concatenate([[e0], np.zeros(2 * nb)])
    E = np.full(n + 1, np.nan)
    FH = np.full(n + 1, np.nan)
    for k in range(n + 1):
        tk = t[k]
        k1, fh = deriv(tk, x)
        E[k], FH[k] = x[0], fh
        if k == n:
            break
        k2, _ = deriv(tk + dt / 2, x + dt / 2 * k1)
        k3, _ = deriv(tk + dt / 2, x + dt / 2 * k2)
        k4, _ = deriv(tk + dt, x + dt * k3)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if not np.all(np.isfinite(x)) or np.abs(x).max() > 1e12:
            break
    _, V, W = unpack(x)
    return {"t": t, "e": E, "f": np.array([f(tt) for tt in t]), "fhat": FH, "V": V, "W": W}
