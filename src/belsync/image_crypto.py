"""Image encryption with a chaotic keystream (paper eq 61).

K[n] = floor(k_hat[n] * a + b) mod 256,   a = 1.25e8, b = 539
C = P XOR K   (P flattened row-major),     P = C XOR K

k_hat is "the synchronized signal" (A13): sampled every key_dt from t = key_t0 on. Sources:
  sync : Lü drive x2 ("lu_x2") and Genesio response y2 ("genesio_y2") of the section 4.1 loop (A13 default
         uses genesio_y2), arm/input from image.key_arm / image.key_input (A22); ideal=True uses the
         feedback-linearized loop (fhat = f) as a best case.
  chua : transmitter x2 ("chua_x2") and observer estimate xhat2 ("chua_xhat2") of section 4.2, no message.
"""
from __future__ import annotations

import numpy as np

from .integrate import rk4

KEY_SIGNALS = ("lu_x2", "genesio_y2", "chua_x2", "chua_xhat2")
SOURCES = ("sync", "chua")


def load_image(cfg: dict) -> np.ndarray:
    """A14: square uint8 grey-level test image."""
    from skimage import data
    from skimage.color import rgb2gray
    from skimage.transform import resize
    from skimage.util import img_as_ubyte

    im = cfg["image"]
    img = getattr(data, im["source"])()
    if img.ndim == 3:
        img = img_as_ubyte(rgb2gray(img[..., :3]))
    n = int(im["size"])
    if img.shape != (n, n):
        img = img_as_ubyte(resize(img, (n, n), anti_aliasing=True))
    return np.ascontiguousarray(img, dtype=np.uint8)


def keystream(k, a: float, b: float) -> np.ndarray:
    """Eq 61: floor(k a + b) mod 256 as uint8 (k a + b < 2^53, so floor is exact in float64)."""
    v = np.floor(np.asarray(k, float) * float(a) + float(b))
    return np.mod(v, 256.0).astype(np.uint8)


def _check(img: np.ndarray, K: np.ndarray) -> np.ndarray:
    K = np.asarray(K, np.uint8).ravel()
    if K.size < img.size:
        raise ValueError(f"keystream has {K.size} bytes, image needs {img.size}")
    return K[: img.size]


def xor_encrypt(P: np.ndarray, K: np.ndarray) -> np.ndarray:
    P = np.asarray(P, np.uint8)
    return (P.ravel() ^ _check(P, K)).reshape(P.shape)


xor_decrypt = xor_encrypt  # XOR is an involution


def byte_mismatch(K1, K2) -> float:
    """Fraction of keystream bytes that differ."""
    return float(np.mean(np.asarray(K1, np.uint8) != np.asarray(K2, np.uint8)))


def key_signal(cfg: dict, n: int, source: str = "sync", ideal: bool = False, X0=None, Y0=None,
               arm: str | None = None, input_mode: str | None = None) -> dict:
    """Sample the key-candidate signals at t = key_t0 + i * key_dt, i = 0..n-1."""
    im, sim = cfg["image"], cfg["sim"]
    dt = float(sim["dt"])
    every = int(round(float(im["key_dt"]) / dt))
    if not np.isclose(every * dt, float(im["key_dt"])):
        raise ValueError("key_dt must be a multiple of sim.dt")
    i0 = int(round(float(im["key_t0"]) / dt))
    T = (i0 + (n - 1) * every) * dt
    if source == "sync":
        from .sync import SyncLoop

        loop = SyncLoop(cfg, arm or im["key_arm"], input_mode or im["key_input"], ideal=ideal)
        x0 = loop.x0(X0, Y0)
        names = {"lu_x2": 1, "genesio_y2": 4}
    elif source == "chua":
        from .observer import ObserverLoop

        loop = ObserverLoop(cfg, lambda t: 0.0)
        x0 = loop.x0() if X0 is None else np.concatenate([np.asarray(X0, float), loop.x0()[3:]])
        names = {"chua_x2": 1, "chua_xhat2": 4}
    else:
        raise ValueError(f"unknown source {source!r}; expected one of {SOURCES}")
    if i0 % every:
        raise ValueError("key_t0 must be a multiple of key_dt")
    t, x = rk4(loop.rhs, x0, 0.0, T, dt, record_every=every)
    sel = slice(i0 // every, i0 // every + n)
    out = {"t": t[sel], "diverged": bool(not np.all(np.isfinite(x)))}
    for name, col in names.items():
        out[name] = x[sel, col]
    return out


def flip_lsb(x: float) -> float:
    """Flip the least significant mantissa bit of a float64 (A16 '1-bit key change')."""
    return float(np.array([x], np.float64).view(np.int64).__xor__(1).view(np.float64)[0])


def ulp_shift(x: float, m: int) -> float:
    """x moved by m units in the last place (m >= 0)."""
    v = np.array([x], np.float64)
    return float((v.view(np.int64) + np.int64(m)).view(np.float64)[0])


def sync_state_at(cfg: dict, X0, T: float | None = None, arm: str | None = None,
                  input_mode: str | None = None) -> np.ndarray:
    """Full state of the 4.1 key loop at T (default key_t0), started from drive IC X0."""
    from .sync import SyncLoop

    im = cfg["image"]
    loop = SyncLoop(cfg, arm or im["key_arm"], input_mode or im["key_input"])
    T = float(im["key_t0"] if T is None else T)
    dt = float(cfg["sim"]["dt"])
    n = int(round(T / dt))
    _, x = rk4(loop.rhs, loop.x0(X0, None), 0.0, T, dt, record_every=n)
    return x[-1]


def equivalence_classes(states) -> np.ndarray:
    """Label bitwise-identical states with the same integer, in order of first appearance."""
    seen, out = {}, []
    for s in states:
        out.append(seen.setdefault(np.asarray(s, np.float64).tobytes(), len(seen)))
    return np.array(out)
