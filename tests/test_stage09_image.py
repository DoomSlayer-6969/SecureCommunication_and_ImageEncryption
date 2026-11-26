"""Stage 9: image encryption with a chaotic keystream (eq 61), Fig 16."""
import csv

import numpy as np
import pytest

from belsync.config import DEFAULT_CONFIG, RESULTS, apply_overrides, load
from belsync.image_crypto import (KEY_SIGNALS, byte_mismatch, key_signal, keystream, load_image, xor_decrypt,
                                  xor_encrypt)
from belsync.metrics import entropy, psnr

CFG = load(DEFAULT_CONFIG)
IM = CFG["image"]
A, B = IM["a"], IM["b"]


# ---------------------------------------------------------------- image (A14)
def test_load_image_shape_dtype():
    P = load_image(CFG)
    assert P.shape == (IM["size"], IM["size"]) and P.dtype == np.uint8
    assert P.std() > 10  # a real picture, not a constant
    np.testing.assert_array_equal(P, load_image(CFG))  # deterministic


# ---------------------------------------------------------------- keystream (eq 61)
def test_keystream_formula_by_hand():
    k = np.array([0.0, 1e-8, -1e-8, 0.123456789, -3.5])
    got = keystream(k, A, B)
    want = [int(np.floor(x * A + B)) % 256 for x in k]
    np.testing.assert_array_equal(got, want)
    assert got.dtype == np.uint8
    assert got[0] == 539 % 256  # floor(0*a + 539) mod 256 = 27


def test_keystream_negative_values_wrap_into_byte_range():
    k = np.linspace(-20, 20, 10001)
    K = keystream(k, A, B)
    assert K.min() >= 0 and K.max() <= 255


def test_keystream_from_chaotic_signal_looks_uniform():
    """The low byte of 1.25e8 * k is spread over all 256 values (chi-square well below the 0.1% critical)."""
    k = np.sin(np.arange(65536) * 0.001 * 37.0) * 10  # smooth, like the sampled key signal
    K = keystream(k, A, B)
    counts = np.bincount(K, minlength=256)
    exp = K.size / 256
    chi2 = np.sum((counts - exp) ** 2 / exp)
    assert chi2 < 330  # chi2(255) 0.999 quantile = 330.5


@pytest.mark.parametrize("delta_a", [0.01, 0.1, 0.5])
def test_byte_mismatch_matches_floor_theory(delta_a):
    """k vs k + delta: bytes differ with probability delta*a when delta*a < 1 (floor crosses an integer)."""
    rng = np.random.default_rng(0)
    k = rng.uniform(-10, 10, 200000)
    rate = byte_mismatch(keystream(k, A, B), keystream(k + delta_a / A, A, B))
    assert rate == pytest.approx(delta_a, abs=0.01)


def test_byte_mismatch_large_error_is_chance():
    rng = np.random.default_rng(1)
    k = rng.uniform(-10, 10, 200000)
    rate = byte_mismatch(keystream(k, A, B), keystream(k + rng.normal(0, 1e-3, k.size), A, B))
    assert rate == pytest.approx(255 / 256, abs=0.005)


# ---------------------------------------------------------------- XOR cipher
def test_xor_roundtrip_and_flattening():
    P = load_image(CFG)
    rng = np.random.default_rng(2)
    K = rng.integers(0, 256, P.size, dtype=np.uint8)
    C = xor_encrypt(P, K)
    assert C.shape == P.shape and C.dtype == np.uint8
    np.testing.assert_array_equal(xor_decrypt(C, K), P)
    # row-major flattening: pixel (i, j) uses K[i * W + j]
    i, j = 3, 7
    assert C[i, j] == P[i, j] ^ K[i * P.shape[1] + j]


def test_xor_rejects_short_keystream():
    P = load_image(CFG)
    with pytest.raises(ValueError):
        xor_encrypt(P, np.zeros(P.size - 1, np.uint8))


def test_wrong_key_bytes_corrupt_exactly_those_pixels():
    P = load_image(CFG)
    rng = np.random.default_rng(3)
    K = rng.integers(0, 256, P.size, dtype=np.uint8)
    K2 = K.copy()
    flip = rng.choice(P.size, 100, replace=False)
    K2[flip] ^= 0x5A
    D = xor_decrypt(xor_encrypt(P, K), K2)
    assert np.count_nonzero(D.ravel() != P.ravel()) == 100


# ---------------------------------------------------------------- metrics used here
def test_entropy_and_psnr_basics():
    assert entropy(np.zeros((8, 8), np.uint8)) == 0.0
    assert entropy(np.arange(256, dtype=np.uint8)) == pytest.approx(8.0)
    x = np.full((4, 4), 100, np.uint8)
    assert psnr(x, x) == np.inf
    y = x.copy()
    y[0, 0] = 110  # MSE = 100/16
    assert psnr(x, y) == pytest.approx(10 * np.log10(255**2 / (100 / 16)))


# ---------------------------------------------------------------- key signal from the synchronized systems (A13)
def test_key_signal_sampling_grid():
    ks = key_signal(CFG, n=200)
    assert set(KEY_SIGNALS) >= {"lu_x2", "genesio_y2"}
    assert ks["t"].size == 200
    assert ks["t"][0] == pytest.approx(IM["key_t0"])
    np.testing.assert_allclose(np.diff(ks["t"]), IM["key_dt"], rtol=1e-9)
    assert np.all(np.isfinite(ks["lu_x2"])) and np.all(np.isfinite(ks["genesio_y2"]))


def test_key_signal_matches_simulate_sync():
    from belsync.sync import simulate_sync

    ks = key_signal(CFG, n=100)
    ref = simulate_sync(CFG, IM["key_arm"], IM["key_input"], T=IM["key_t0"] + 0.2)
    idx = np.searchsorted(ref["t"], ks["t"][:50] - 1e-12)
    np.testing.assert_allclose(ks["genesio_y2"][:50], ref["Y"][idx, 1], atol=0)
    np.testing.assert_allclose(ks["lu_x2"][:50], ref["X"][idx, 1], atol=0)


def test_key_signal_deterministic():
    a = key_signal(CFG, n=300)
    b = key_signal(CFG, n=300)
    np.testing.assert_array_equal(keystream(a["genesio_y2"], A, B), keystream(b["genesio_y2"], A, B))


def test_ideal_sync_key_signal_option():
    ks = key_signal(CFG, n=200, ideal=True)
    # feedback-linearized loop: |E| decays at rate >= 30, so after t0 = 1 s it is at round-off level
    assert np.abs(ks["genesio_y2"] - ks["lu_x2"]).max() < 1e-9


def test_chua_key_signals():
    ks = key_signal(CFG, n=200, source="chua")
    assert {"chua_x2", "chua_xhat2"} <= set(ks)
    assert np.abs(ks["chua_x2"]).max() < 1.0


def test_assumptions_registered():
    from belsync.config import get_path

    for aid in ("A13", "A14", "A22"):
        assert CFG["assumptions"][aid]["desc"]
        for p in CFG["assumptions"][aid]["paths"]:
            get_path(CFG, p)


def test_key_signal_rejects_unknown_source():
    with pytest.raises(ValueError):
        key_signal(apply_overrides(CFG, {}), n=10, source="bogus")


# ---------------------------------------------------------------- experiment outputs
def _table(name):
    with open(RESULTS / "tables" / name) as fh:
        return list(csv.DictReader(fh))


@pytest.mark.slow
def test_image_table_written():
    rows = _table("image_keys.csv")
    scen = {r["scenario"] for r in rows}
    assert {"same_key", "sender_x2_receiver_y2"} <= scen
    for r in rows:
        assert r["mismatch_rate"] != "" and r["psnr_decrypted"] != ""
    same = [r for r in rows if r["scenario"] == "same_key"]
    assert all(float(r["mismatch_rate"]) == 0.0 for r in same)
    assert all(r["psnr_decrypted"] == "inf" for r in same)


@pytest.mark.slow
def test_cipher_entropy_near_8():
    rows = [r for r in _table("image_keys.csv") if r["scenario"] == "same_key"]
    for r in rows:
        assert float(r["entropy_cipher"]) > 7.99


@pytest.mark.slow
def test_delta_sweep_table():
    rows = _table("image_key_delta.csv")
    d = {float(r["delta"]): float(r["mismatch_rate"]) for r in rows}
    small, big = min(d), max(d)
    assert d[small] < 0.01 and d[big] > 0.99


@pytest.mark.slow
def test_two_party_decryption_needs_round_off_level_sync():
    """D8: bytes match only if |k - k_hat| < ~1/a = 8e-9. Every learned estimator leaves O(0.1) errors -> ~255/256
    of bytes wrong (decrypted image is noise, PSNR ~ 7.8 dB); only fhat = f (ideal) decrypts."""
    rows = {r["key_run"]: r for r in _table("image_keys.csv") if r["scenario"] == "sender_x2_receiver_y2"}
    for lab in ("LEG", "GAUSS", "BEL", "chua"):
        assert float(rows[lab]["mismatch_rate"]) > 0.99
        assert float(rows[lab]["rms_key_error"]) > 1e-2
        assert float(rows[lab]["psnr_decrypted"]) < 10
    ideal = rows["ideal"]
    assert float(ideal["max_abs_key_error"]) * CFG["image"]["a"] < 1e-3
    assert float(ideal["mismatch_rate"]) == 0.0


@pytest.mark.slow
def test_delta_sweep_follows_floor_theory():
    for r in _table("image_key_delta.csv"):
        th, got = float(r["theory_mismatch"]), float(r["mismatch_rate"])
        if 1e-3 <= th < 1:
            assert got == pytest.approx(th, rel=0.15)


@pytest.mark.slow
def test_candidate_entropy_table():
    rows = _table("image_candidates.csv")
    used = [r for r in rows if r["used"] == "True"]
    assert len(used) == 1 and used[0]["image"] == CFG["image"]["source"]
    assert abs(float(used[0]["entropy"]) - 7.1156) < 1e-3
