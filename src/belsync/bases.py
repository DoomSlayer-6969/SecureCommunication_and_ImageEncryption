"""Basis functions phi_i(t, E, s) for the three estimator arms (paper eqs 7, 28, 33, 56-57).

Arms
  BEL   : phi_i = [s_i]                                  (plain emotional estimator, eqs 56-57)
  GAUSS : phi_i = exp(-(z - mu_j)^2 / sigma^2), j=1..5   (CRBENN, eq 7; A8)
  LEG   : phi_i = [P0(z), ..., Pm(z)]                    (eqs 28, 33)

Input z (shared by GAUSS and LEG so the comparison is apples-to-apples):
  time  : z = sin(omega t), same for all channels      (paper-faithful; A5)
  state : z_i = tanh(E_i / E_scale)                    (ablation)
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

KINDS = ("BEL", "GAUSS", "LEG")
MODES = ("time", "state")


# ---------------------------------------------------------------- primitives
def legendre(z, m: int) -> np.ndarray:
    """P0..Pm at z via (i+1) P_{i+1} = (2i+1) z P_i - i P_{i-1}. Shape z.shape + (m+1,)."""
    z = np.asarray(z, dtype=float)
    out = np.empty(z.shape + (m + 1,))
    out[..., 0] = 1.0
    if m >= 1:
        out[..., 1] = z
    for i in range(1, m):
        out[..., i + 1] = ((2 * i + 1) * z * out[..., i] - i * out[..., i - 1]) / (i + 1)
    return out


def legendre_closed(z) -> np.ndarray:
    """P0..P4 from the closed forms of eq 33."""
    z = np.asarray(z, dtype=float)
    return np.stack([
        np.ones_like(z),
        z,
        (3 * z**2 - 1) / 2,
        (5 * z**3 - 3 * z) / 2,
        (35 * z**4 - 30 * z**2 + 3) / 8,
    ], axis=-1)


def gaussian_rbf(z, centers, sigma: float) -> np.ndarray:
    """exp(-(z - mu_j)^2 / sigma^2) (eq 7). Shape z.shape + (len(centers),)."""
    z = np.asarray(z, dtype=float)[..., None]
    mu = np.asarray(centers, dtype=float)
    return np.exp(-((z - mu) ** 2) / sigma**2)


def bel_sensory(s) -> np.ndarray:
    """Plain BEL: the sensory input is s itself, one basis per channel. Shape (..., 3, 1)."""
    return np.array(s, dtype=float)[..., None]  # copy: never alias the caller's s


# ---------------------------------------------------------------- arm factory
@dataclass(frozen=True)
class Basis:
    kind: str
    input_mode: str
    nb: int
    _fn: Callable

    def __call__(self, t: float, E: np.ndarray, s: np.ndarray) -> np.ndarray:
        """E, s of shape (..., 3) -> phi of shape (..., 3, nb)."""
        return self._fn(t, E, s)


def make_basis(kind: str, input_mode: str, params: dict) -> Basis:
    """Return phi(t, E, s) -> (3, nb) for an arm. `params` is cfg['basis']."""
    if kind not in KINDS:
        raise ValueError(f"unknown basis kind {kind!r}; expected one of {KINDS}")
    if input_mode not in MODES:
        raise ValueError(f"unknown input mode {input_mode!r}; expected one of {MODES}")

    if kind == "BEL":
        return Basis(kind, input_mode, 1, lambda t, E, s: bel_sensory(s))

    omega = float(params["omega"])
    E_scale = float(params["E_scale"])
    if input_mode == "time":
        def zfun(t, E):
            return np.full(np.shape(E), np.sin(omega * t))
    else:
        def zfun(t, E):
            return np.tanh(np.asarray(E, dtype=float) / E_scale)

    if kind == "LEG":
        m = int(params["legendre_order"])
        return Basis(kind, input_mode, m + 1, lambda t, E, s: legendre(zfun(t, E), m))

    centers = np.asarray(params["gauss_centers"], dtype=float)
    sigma = float(params["gauss_sigma"])
    return Basis(kind, input_mode, centers.size, lambda t, E, s: gaussian_rbf(zfun(t, E), centers, sigma))


# ---------------------------------------------------------------- offline approximation check
def design_matrix(kind: str, z: np.ndarray, params: dict) -> np.ndarray:
    if kind == "LEG":
        return legendre(z, int(params["legendre_order"]))
    if kind == "GAUSS":
        return gaussian_rbf(z, params["gauss_centers"], float(params["gauss_sigma"]))
    raise ValueError(kind)


def approximation_rms(h: Callable, params: dict, n: int = 2001) -> dict:
    """Least-squares fit of h on [-1, 1] with the LEG and GAUSS bases; residual RMS per basis."""
    z = np.linspace(-1.0, 1.0, n)
    y = h(z)
    out = {}
    for kind in ("LEG", "GAUSS"):
        Phi = design_matrix(kind, z, params)
        c, *_ = np.linalg.lstsq(Phi, y, rcond=None)
        out[kind] = float(np.sqrt(np.mean((Phi @ c - y) ** 2)))
    return out


# ---------------------------------------------------------------- D3 parameter counts
PAPER_CLAIM_TRAINABLE = {"BEL": None, "GAUSS": 15, "LEG": 6}


def param_count_table(params: dict, n_channels: int = 3) -> list[dict]:
    """Adaptive (V, W) vs fixed design parameters per arm (discrepancy D3)."""
    nbs = {
        "BEL": 1,
        "GAUSS": len(params["gauss_centers"]),
        "LEG": int(params["legendre_order"]) + 1,
    }
    fixed = {
        "BEL": (0, "none"),
        "GAUSS": (len(params["gauss_centers"]) + 1, "centers mu_j (5), width sigma (1)"),
        "LEG": (2, "omega, order m"),
    }
    rows = []
    for arm in KINDS:
        nb = nbs[arm]
        claim = PAPER_CLAIM_TRAINABLE[arm]
        rows.append({
            "arm": arm,
            "basis_per_channel": nb,
            "adaptive_per_channel": 2 * nb,
            "adaptive_total": 2 * nb * n_channels,
            "fixed_design_params": fixed[arm][0],
            "fixed_design_desc": fixed[arm][1],
            "paper_claim_trainable": claim if claim is not None else "not stated",
        })
    return rows


def write_param_count_csv(params: dict, path: str | Path) -> Path:
    rows = param_count_table(params)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path
