"""Observer-based secure communication with a Chua transmitter (paper eqs 43-48, section 4.2).

Transmitter:  X'    = A_c X + g_c(y') + B_d d(t) + L m(t),      y' = C X + m(t)
Observer:     Xhat' = A_c Xhat + L (y' - C Xhat) + g_c(y') + B_d (fhat + u_r)
Error:        e' = (A_c - L C) e + B_d (d - fhat - u_r)          (m cancels exactly)
Recovered:    m_r = y' - C Xhat = C e + m

Adaptation signal s for the single-channel emotional estimator (A12):
  oracle     : s = B_d^T P e                  (uses the unmeasurable e; diagnostic upper bound)
  innovation : s = P_11 (y' - C Xhat)         (measurable, but contains m)
  none       : fhat = u_r = 0                 (plain Luenberger observer)

Encrypted channel (eqs 49-55, `simulate_encrypted`): the transmitter sends En = f1^n(m, x2) in place of m;
the receiver decrypts En_hat = y' - C Xhat with key -xhat2.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.signal import place_poles

from . import systems as S
from .bases import make_basis
from .bel import EmotionalEstimator
from .cipher import NShiftCipher
from .config import apply_overrides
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
                 input_mode: str | None = None, disturbance: bool = True, gamma: str | None = None,
                 cipher: NShiftCipher | None = None):
        ch = cfg["chua"]
        self.cipher = cipher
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

    def parts(self, t: float, x: np.ndarray, diag: bool = True) -> dict:
        X, Xh = x[0:3], x[3:6]
        V, W = x[6:6 + self.nb], x[6 + self.nb:]
        m = float(self.message(t))
        sent = m if self.cipher is None else float(self.cipher.encrypt(m, X[1]))
        yp = X[0] + sent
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
        out = {"X": X, "Xhat": Xh, "e": e, "m": m, "sent": sent, "yp": yp, "m_r": innov, "d": d, "s": s,
               "fhat": fhat, "ur": ur, "dV": dV, "dW": dW}
        if self.cipher is not None and diag:
            out.update(En=sent, En_hat=innov, Khat=Xh[1], m_hat=float(self.cipher.decrypt(innov, Xh[1])),
                       key_in_domain=bool(self.cipher.in_domain(m, X[1])))
        return out

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        p = self.parts(t, x, diag=False)
        gy = S.chua_gvec(p["yp"], self.p)
        dX = self.Ac @ p["X"] + gy + BD * p["d"] + self.L * p["sent"]
        dXh = self.Ac @ p["Xhat"] + self.L * p["m_r"] + gy + BD * (p["fhat"] + p["ur"])
        return np.concatenate([dX, dXh, p["dV"], p["dW"]])


def simulate_observer(cfg: dict, message: str, adaptation: str | None = None, arm: str | None = None,
                      input_mode: str | None = None, disturbance: bool = True, gamma: str | None = None,
                      T: float | None = None) -> dict:
    loop = ObserverLoop(cfg, make_message(message, cfg), adaptation, arm, input_mode, disturbance, gamma)
    return _run(loop, cfg, T)


def simulate_encrypted(cfg: dict, message: str | None = None, adaptation: str | None = None,
                       arm: str | None = None, input_mode: str | None = None, disturbance: bool = True,
                       gamma: str | None = None, T: float | None = None) -> dict:
    """Encrypted channel (section 4.2, eqs 49-55): the transmitter sends En = f1^n(m, x2) instead of m.

    The receiver recovers En_hat = y' - C Xhat and decrypts with key -Khat, Khat = xhat2.
    Message and amplitude come from the `cipher` config block (A20).
    """
    c = cfg["cipher"]
    cfg = apply_overrides(cfg, {"chua.message_amp": float(c["message_amp"])})
    loop = ObserverLoop(cfg, make_message(message or c["message"], cfg), adaptation, arm, input_mode,
                        disturbance, gamma, cipher=NShiftCipher.from_config(cfg))
    return _run(loop, cfg, T)


def _run(loop: ObserverLoop, cfg: dict, T: float | None) -> dict:
    sim = cfg["sim"]
    T = float(sim["T"] if T is None else T)
    t, x = rk4(loop.rhs, loop.x0(), 0.0, T, float(sim["dt"]), record_every=int(sim["record_every"]))
    keys = ("X", "Xhat", "e")
    out = {k: np.full((t.size, 3), np.nan) for k in keys}
    scalars = ["m", "sent", "yp", "m_r", "d", "s", "fhat", "ur"]
    if loop.cipher is not None:
        scalars += ["En", "En_hat", "Khat", "m_hat"]
        out["key_in_domain"] = np.zeros(t.size, bool)
    for k in scalars:
        out[k] = np.full(t.size, np.nan)
    for i in np.flatnonzero(np.all(np.isfinite(x), axis=1)):
        p = loop.parts(t[i], x[i])
        for k in out:
            out[k][i] = p[k]
    out["t"] = t
    out["diverged"] = bool(not np.all(np.isfinite(x)))
    out["L"] = loop.L
    return out


def disturbance_response(cfg: dict, omega: float = 1.0, poles=None, gamma: str | None = None) -> np.ndarray:
    """Complex steady-state gain G(j omega) = (j omega I - (A_c - L C))^{-1} B_d of the Luenberger error.

    With fhat = u_r = 0 and d = cos(omega t):  e(t) -> Re(G e^{j omega t}).  As the observer poles go to
    -inf, G_1 -> 0 but G_2 -> -1/alpha: with only x1 measured, a disturbance in the x1 equation is
    indistinguishable from alpha * e2, so the key estimate xhat2 keeps an error ~ d / alpha.
    """
    ch = cfg["chua"]
    Ac = S.chua_A(chua_params(cfg, gamma))
    L = observer_gain(Ac, C, ch["observer_poles"] if poles is None else poles)
    Ao = Ac - np.outer(L, C)
    return np.linalg.solve(1j * omega * np.eye(3) - Ao, BD.astype(complex))
