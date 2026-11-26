"""Lü (drive) -> Genesio–Tesi (response) synchronization closed loop (paper section 4.1).

State x = [X(3), Y(3), V(3*nb), W(3*nb)].  E = Y - X.
f(t) = [genesio(Y) - lu(X)] - A E   (lumped uncertainty, so E' = A E + f + u)
u    = -k E - fhat - u_r            (eq 32),  s = P E,  fhat from the emotional estimator.
`ideal=True` injects fhat = f and u_r = 0 (feedback-linearization check, Stage 4).
"""
from __future__ import annotations

import numpy as np

from . import systems as S
from .bases import make_basis
from .bel import EmotionalEstimator, init_weights
from .control import design_k, design_P
from .integrate import pack, unpack


class SyncLoop:
    def __init__(self, cfg: dict, arm: str, input_mode: str | None = None, ideal: bool = False):
        self.cfg = cfg
        self.arm = arm
        self.input_mode = input_mode or cfg["basis"]["input_mode"]
        self.ideal = ideal
        self.lu, self.gt = cfg["lu"], cfg["genesio"]
        ctl = cfg["control"]
        self.A = S.lu_A(self.lu)
        self.k = design_k(self.A, ctl["poles"])
        self.A_cl = self.A - self.k
        self.P = design_P(self.A_cl, float(ctl["q"]) * np.eye(3))
        self.r = float(ctl["r"])
        self.use_ur = bool(ctl["use_ur"]) and not ideal
        self.basis = make_basis(arm, self.input_mode, cfg["basis"])
        self.nb = self.basis.nb
        self.est = EmotionalEstimator(self.basis, cfg["bel"]["alpha"], cfg["bel"]["beta"])

    # ------------------------------------------------------------ diagnostics
    def linearized_error_matrix(self) -> np.ndarray:
        """Error dynamics with the estimator OFF and nonlinear terms dropped.

        f = dA Y + g(Y) - l(X) with dA = A_genesio - A_lu, and Y = X + E, so f carries a term dA E that
        is linear in the error. Without fhat cancelling it:  E' ~ (A_cl + dA - P/r) E + bounded terms.
        """
        dA = S.genesio_A(self.gt) - self.A
        M = self.A_cl + dA
        if self.use_ur:
            M = M - self.P / self.r
        return M

    def stability_margin(self) -> float:
        """max Re eig of linearized_error_matrix(); > 0 means the loop relies on fhat to stay stable."""
        return float(np.linalg.eigvals(self.linearized_error_matrix()).real.max())

    # ------------------------------------------------------------ pieces
    def lumped_f(self, X, Y) -> np.ndarray:
        return S.genesio_rhs(Y, self.gt) - S.lu_rhs(X, self.lu) - (Y - X) @ self.A.T

    def x0(self, X0=None, Y0=None) -> np.ndarray:
        X0 = self.cfg["ic"]["X0"] if X0 is None else X0
        Y0 = self.cfg["ic"]["Y0"] if Y0 is None else Y0
        V, W = init_weights(self.cfg["bel"], self.nb)
        return pack(X0, Y0, V, W)

    def parts(self, t: float, x: np.ndarray) -> dict:
        """All closed-loop signals at (t, x); used by rhs and for post-hoc diagnostics."""
        X, Y, V, W = unpack(x, self.nb)
        E = Y - X
        s = E @ self.P.T
        f = self.lumped_f(X, Y)
        phi = self.basis(t, E, s)
        if self.ideal:
            fhat = f
            dV = dW = np.zeros_like(V)
        else:
            fhat = self.est.fhat(phi, V, W)
            dV, dW = self.est.weight_derivs(phi, s)
        u = -(E @ self.k.T) - fhat
        if self.use_ur:
            u = u - s / self.r
        return {"X": X, "Y": Y, "E": E, "s": s, "f": f, "fhat": fhat, "u": u, "dV": dV, "dW": dW}

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        p = self.parts(t, x)
        dX = S.lu_rhs(p["X"], self.lu)
        dY = S.genesio_rhs(p["Y"], self.gt, p["u"])
        lead = x.shape[:-1]
        return np.concatenate([dX, dY, p["dV"].reshape(lead + (-1,)), p["dW"].reshape(lead + (-1,))], axis=-1)


def simulate_sync(cfg: dict, arm: str, input_mode: str | None = None, X0=None, Y0=None,
                  T: float | None = None, ideal: bool = False) -> dict:
    """Run the closed loop with fixed-step RK4; return recorded trajectories and diagnostics.

    Keys: t, X, Y, E, f, fhat, u, s (n, 3); V, W (n, 3, nb); diverged (bool).
    """
    from .integrate import rk4

    loop = SyncLoop(cfg, arm, input_mode, ideal=ideal)
    sim = cfg["sim"]
    T = float(sim["T"] if T is None else T)
    t, x = rk4(loop.rhs, loop.x0(X0, Y0), 0.0, T, float(sim["dt"]), record_every=int(sim["record_every"]))
    n = t.size
    out = {k: np.full((n, 3), np.nan) for k in ("X", "Y", "E", "f", "fhat", "u", "s")}
    out["V"] = np.full((n, 3, loop.nb), np.nan)
    out["W"] = np.full((n, 3, loop.nb), np.nan)
    ok = np.all(np.isfinite(x), axis=1)
    for i in np.flatnonzero(ok):
        p = loop.parts(t[i], x[i])
        for k in ("X", "Y", "E", "f", "fhat", "u", "s"):
            out[k][i] = p[k]
        _, _, out["V"][i], out["W"][i] = unpack(x[i], loop.nb)
    out["t"] = t
    out["diverged"] = bool(not ok.all())
    out["arm"], out["input_mode"] = arm, loop.input_mode
    out["stability_margin"] = loop.stability_margin()
    return out


def simulate_sync_batch(cfg: dict, arm: str, input_mode: str | None, X0s, Y0s, T: float | None = None) -> dict:
    """N independent runs (one per IC pair) integrated together. Same model and integrator as
    simulate_sync; rows never interact, and a diverged row is NaN-frozen without stopping the others.

    Keys: t (n,), E, u (n, N, 3), diverged (N,), stability_margin.
    """
    from .integrate import rk4

    loop = SyncLoop(cfg, arm, input_mode)
    sim = cfg["sim"]
    T = float(sim["T"] if T is None else T)
    x0 = np.stack([loop.x0(a, b) for a, b in zip(np.asarray(X0s, float), np.asarray(Y0s, float))])
    t, x = rk4(loop.rhs, x0, 0.0, T, float(sim["dt"]), record_every=int(sim["record_every"]))
    E = x[..., 3:6] - x[..., 0:3]
    u = np.full_like(E, np.nan)
    with np.errstate(all="ignore"):
        for i in range(t.size):
            u[i] = loop.parts(t[i], x[i])["u"]
    return {"t": t, "E": E, "u": u, "diverged": ~np.all(np.isfinite(x), axis=(0, 2)),
            "stability_margin": loop.stability_margin(), "arm": arm, "input_mode": loop.input_mode}
