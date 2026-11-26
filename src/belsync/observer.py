"""Observer-based secure communication with a Chua transmitter (paper eqs 43-48, section 4.2).

Transmitter:  X'    = A_c X + g_c(y') + B_d d(t) + L m(t),      y' = C X + m(t)
Observer:     Xhat' = A_c Xhat + L (y' - C Xhat) + g_c(y') + B_d (fhat + u_r)
Error:        e' = (A_c - L C) e + B_d (d - fhat - u_r)          (m cancels exactly)
Recovered:    m_r = y' - C Xhat = C e + m

Adaptation signal s for the single-channel emotional estimator (A12):
  oracle     : s = B_d^T P e                  (uses the unmeasurable e; diagnostic upper bound)
  innovation : s = P_11 (y' - C Xhat)         (measurable, but contains m)
  none       : fhat = u_r = 0                 (plain Luenberger observer)
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.signal import place_poles

from . import systems as S
from .bases import make_basis
from .bel import EmotionalEstimator
from .control import design_P
from .integrate import rk4

ADAPTATIONS = ("oracle", "innovation", "none")
MESSAGES = ("sine", "multifreq", "square")
C = np.array([1.0, 0.0, 0.0])
BD = np.array([1.0, 0.0, 0.0])


def chua_params(cfg: dict, gamma: str | None = None) -> dict:
    ch = cfg["chua"]
    which = gamma or ch["use_gamma"]
    key = {"alt": "gamma_alt", "printed": "gamma"}[which]
    return dict(ch, gamma=ch[key])


def observer_gain(A: np.ndarray, C_row: np.ndarray, poles) -> np.ndarray:
    """L such that eig(A - L C) = poles (pole placement on the dual pair (A^T, C^T))."""
    K = place_poles(A.T, np.asarray(C_row, float).reshape(-1, 1), np.asarray(poles, float)).gain_matrix
    return K.ravel()


def make_message(name: str, cfg: dict) -> Callable:
    ch = cfg["chua"]
    amp = float(ch["message_amp"])
    if name == "sine":
        w = float(ch["sine_freq"])
        return lambda t: amp * np.sin(w * np.asarray(t, float))
    if name == "multifreq":
        ws = np.asarray(ch["multifreq_w"], float)
        edges = np.asarray(ch["multifreq_edges"], float)

        def m(t):
            t = np.asarray(t, float)
            return amp * np.sin(ws[np.searchsorted(edges, t, side="right")] * t)
        return m
    if name == "square":
        per = float(ch["square_period"])
        return lambda t: amp * np.where(np.sin(2 * np.pi * np.asarray(t, float) / per) >= 0, 1.0, -1.0)
    raise ValueError(f"unknown message {name!r}; expected one of {MESSAGES}")


class ObserverLoop:
    """State x = [X(3), Xhat(3), V(nb), W(nb)]."""

    def __init__(self, cfg: dict, message: Callable, adaptation: str | None = None, arm: str | None = None,
                 input_mode: str | None = None, disturbance: bool = True, gamma: str | None = None):
        ch = cfg["chua"]
        self.p = chua_params(cfg, gamma)
        self.adaptation = adaptation or ch["adaptation"]
        if self.adaptation not in ADAPTATIONS:
            raise ValueError(self.adaptation)
        self.message = message
        self.disturbance = disturbance
        self.Ac = S.chua_A(self.p)
        self.L = observer_gain(self.Ac, C, ch["observer_poles"])
        self.Ao = self.Ac - np.outer(self.L, C)
        self.P = design_P(self.Ao, float(ch["q_obs"]) * np.eye(3))
        self.r = float(ch["r_obs"])
        self.basis = make_basis(arm or ch["observer_arm"], input_mode or ch["observer_input"], cfg["basis"])
        self.nb = self.basis.nb
        self.est = EmotionalEstimator(self.basis, cfg["bel"]["alpha"], cfg["bel"]["beta"])
        self.dim = 6 + 2 * self.nb
        self.X0 = np.asarray(ch["X0"], float)
        self.Xhat0 = np.asarray(ch["Xhat0"], float)

    def x0(self) -> np.ndarray:
        return np.concatenate([self.X0, self.Xhat0, np.zeros(2 * self.nb)])

    def parts(self, t: float, x: np.ndarray) -> dict:
        X, Xh = x[0:3], x[3:6]
        V, W = x[6:6 + self.nb], x[6 + self.nb:]
        m = float(self.message(t))
        yp = X[0] + m
        innov = yp - Xh[0]
        e = X - Xh
        d = np.cos(t) if self.disturbance else 0.0
        if self.adaptation == "none":
            s = fhat = ur = 0.0
            dV = dW = np.zeros(self.nb)
        else:
            if self.adaptation == "oracle":
                s, sig = float(BD @ self.P @ e), e[0]
            else:
                s, sig = float(self.P[0, 0] * innov), innov
            phi = self.basis(t, np.full(3, sig), np.full(3, s))[0]
            fhat = float((V - W) @ phi)
            ur = s / self.r
            dV2, dW2 = self.est.weight_derivs(phi[None, :], np.array([s]))
            dV, dW = dV2[0], dW2[0]
        return {"X": X, "Xhat": Xh, "e": e, "m": m, "yp": yp, "m_r": innov, "d": d, "s": s,
                "fhat": fhat, "ur": ur, "dV": dV, "dW": dW}

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        p = self.parts(t, x)
        gy = S.chua_gvec(p["yp"], self.p)
        dX = self.Ac @ p["X"] + gy + BD * p["d"] + self.L * p["m"]
        dXh = self.Ac @ p["Xhat"] + self.L * p["m_r"] + gy + BD * (p["fhat"] + p["ur"])
        return np.concatenate([dX, dXh, p["dV"], p["dW"]])


def simulate_observer(cfg: dict, message: str, adaptation: str | None = None, arm: str | None = None,
                      input_mode: str | None = None, disturbance: bool = True, gamma: str | None = None,
                      T: float | None = None) -> dict:
    loop = ObserverLoop(cfg, make_message(message, cfg), adaptation, arm, input_mode, disturbance, gamma)
    sim = cfg["sim"]
    T = float(sim["T"] if T is None else T)
    t, x = rk4(loop.rhs, loop.x0(), 0.0, T, float(sim["dt"]), record_every=int(sim["record_every"]))
    keys = ("X", "Xhat", "e")
    out = {k: np.full((t.size, 3), np.nan) for k in keys}
    for k in ("m", "yp", "m_r", "d", "s", "fhat", "ur"):
        out[k] = np.full(t.size, np.nan)
    for i in np.flatnonzero(np.all(np.isfinite(x), axis=1)):
        p = loop.parts(t[i], x[i])
        for k in out:
            out[k][i] = p[k]
    out["t"] = t
    out["diverged"] = bool(not np.all(np.isfinite(x)))
    out["L"] = loop.L
    return out
