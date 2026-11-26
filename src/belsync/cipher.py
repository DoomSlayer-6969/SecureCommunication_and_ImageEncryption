"""n-shift cipher (paper eqs 50, 51, 55).

f1(m, K) = m + K + 2h   if -2h <= m+K < -h
         = m + K        if -h  <= m+K <= h
         = m + K - 2h   if  h  < m+K <= 2h
En      = f1 applied n times with the same key K       (encryption, eq 51)
m_hat   = f1 applied n times to En with key -K          (decryption, eq 55)

The printed f1 is only defined for m+K in [-2h, 2h], i.e. it needs |m|, |K| <= h (A21).
  mode="strict"  : NaN outside that domain (paper as printed)
  mode="modular" : identical inside the domain; outside it, the natural extension x -> wrap(x) onto [-h, h)
On the domain, f1^n(m, K) = m + nK (mod 2h), so a key error dK becomes n*dK after decryption.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MODES = ("strict", "modular")


def wrap(x, h: float):
    """Map x onto [-h, h) modulo 2h."""
    return np.mod(np.asarray(x, float) + h, 2.0 * h) - h


def f1(m, K, h: float, mode: str = "modular"):
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    v = np.asarray(m, float) + np.asarray(K, float)
    out = np.where(v < -h, v + 2.0 * h, np.where(v > h, v - 2.0 * h, v))
    outside = (v < -2.0 * h) | (v > 2.0 * h)
    if np.any(outside):
        out = np.where(outside, np.nan if mode == "strict" else wrap(v, h), out)
    return out[()] if out.ndim == 0 else out


@dataclass(frozen=True)
class NShiftCipher:
    n: int = 30
    h: float = 2.0
    mode: str = "modular"

    @classmethod
    def from_config(cls, cfg: dict) -> "NShiftCipher":
        c = cfg["cipher"]
        return cls(n=int(c["n"]), h=float(c["h"]), mode=c.get("mode", "modular"))

    def _apply(self, x, K):
        if np.ndim(x) == 0 and np.ndim(K) == 0:
            return self._apply_scalar(float(x), float(K))
        for _ in range(self.n):
            x = f1(x, K, self.h, self.mode)
        return x

    def _apply_scalar(self, x: float, K: float) -> float:
        """Same as the array path, in plain floats (called inside the ODE right-hand side)."""
        h, h2 = self.h, 2.0 * self.h
        for _ in range(self.n):
            v = x + K
            if v < -h2 or v > h2:
                if self.mode == "strict":
                    return float("nan")
                x = (v + h) % h2 - h
            elif v < -h:
                x = v + h2
            elif v > h:
                x = v - h2
            else:
                x = v
        return x

    def encrypt(self, m, K):
        return self._apply(m, K)

    def decrypt(self, c, Khat):
        return self._apply(c, -np.asarray(Khat, float))

    def in_domain(self, m, K) -> np.ndarray | bool:
        """True where every one of the n applications of f1 stays inside [-2h, 2h] (printed domain)."""
        out = NShiftCipher(self.n, self.h, "strict").encrypt(m, K)
        res = np.isfinite(out) & (np.abs(np.asarray(m, float)) <= self.h)
        return bool(res) if np.ndim(res) == 0 else res
