"""Largest Lyapunov exponent via Benettin's method on the variational equation."""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp


def largest_lyapunov(rhs, jac, p, x0, T: float = 200.0, transient: float = 50.0,
                     tau: float = 1.0, rtol: float = 1e-9, atol: float = 1e-9) -> float:
    """Integrate x and a tangent vector v (dv/dt = J(x) v), renormalising v every `tau` s.

    Returns the time-averaged log growth rate over [transient, transient + T], or NaN
    if the trajectory escapes (|x| > 1e6 or non-finite).
    """
    n = len(x0)

    def f(t, z):
        x, v = z[:n], z[n:]
        return np.concatenate([rhs(x, p), jac(x, p) @ v])

    kw = dict(method="DOP853", rtol=rtol, atol=atol)
    x = np.asarray(x0, float)
    escape = 1e6
    if transient > 0:
        x = solve_ivp(lambda t, x: rhs(x, p), (0, transient), x, **kw).y[:, -1]
        if not np.all(np.isfinite(x)) or np.abs(x).max() > escape:
            return float("nan")
    v = np.ones(n) / np.sqrt(n)
    acc = 0.0
    steps = int(round(T / tau))
    for _ in range(steps):
        sol = solve_ivp(f, (0, tau), np.concatenate([x, v]), **kw)
        z = sol.y[:, -1]
        x, v = z[:n], z[n:]
        if not sol.success or not np.all(np.isfinite(z)) or np.abs(x).max() > escape:
            return float("nan")
        norm = np.linalg.norm(v)
        acc += np.log(norm)
        v = v / norm
    return acc / (steps * tau)
