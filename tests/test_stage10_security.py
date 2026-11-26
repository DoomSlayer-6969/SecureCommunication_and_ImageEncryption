"""Stage 10: image security metrics (Tables 2-5, Figs 17-21; checks D4-D7, D9; A16 key change)."""
import csv

import numpy as np
import pytest

from belsync.config import DEFAULT_CONFIG, RESULTS, load
from belsync.image_crypto import flip_lsb, keystream, load_image, xor_encrypt
from belsync.metrics import (adjacent_correlation, adjacent_pairs, chi_square_uniform, entropy, entropy_uniform_expected,
                             npcr_uaci, npcr_uaci_random, psnr, psnr_independent_uniform, salt_pepper)
from belsync.paper import PAPER

CFG = load(DEFAULT_CONFIG)
RNG = np.random.default_rng(10)
U = RNG.integers(0, 256, (256, 256), dtype=np.uint8)


# ---------------------------------------------------------------- adjacent-pixel correlation (Table 2, D9)
def test_adjacent_pairs_directions():
    img = np.arange(9, dtype=np.uint8).reshape(3, 3)
    x, y = adjacent_pairs(img, "h")
    np.testing.assert_array_equal(x, [0, 1, 3, 4, 6, 7])
    np.testing.assert_array_equal(y, [1, 2, 4, 5, 7, 8])
    x, y = adjacent_pairs(img, "v")
    np.testing.assert_array_equal(x, [0, 1, 2, 3, 4, 5])
    np.testing.assert_array_equal(y, [3, 4, 5, 6, 7, 8])
    x, y = adjacent_pairs(img, "d")
    np.testing.assert_array_equal(x, [0, 1, 3, 4])
    np.testing.assert_array_equal(y, [4, 5, 7, 8])
    with pytest.raises(ValueError):
        adjacent_pairs(img, "q")


def test_adjacent_correlation_values():
    ramp = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
    assert adjacent_correlation(ramp, "h") == pytest.approx(1.0)
    for d in "hvd":
        assert abs(adjacent_correlation(U, d)) < 4 / 256  # ~N(0, 1/N), N ~ 65k pairs
    assert adjacent_correlation(load_image(CFG), "h") > 0.85


def test_adjacent_correlation_sampled_is_reproducible():
    a = adjacent_correlation(U, "h", n_pairs=5000, rng=np.random.default_rng(1))
    b = adjacent_correlation(U, "h", n_pairs=5000, rng=np.random.default_rng(1))
    assert a == b


# ---------------------------------------------------------------- entropy (D7)
def test_expected_entropy_of_uniform_bytes():
    assert entropy_uniform_expected(65536) == pytest.approx(7.9972, abs=1e-4)
    hs = [entropy(np.random.default_rng(i).integers(0, 256, 65536, dtype=np.uint8)) for i in range(50)]
    assert np.mean(hs) == pytest.approx(entropy_uniform_expected(65536), abs=2e-4)


def test_chi_square_uniform():
    stat, p = chi_square_uniform(U)
    assert p > 1e-4
    stat2, p2 = chi_square_uniform(load_image(CFG))
    assert p2 < 1e-10 and stat2 > stat


# ---------------------------------------------------------------- NPCR / UACI (D4)
def test_npcr_uaci_by_hand():
    a = np.zeros((2, 2), np.uint8)
    b = np.array([[0, 255], [0, 51]], np.uint8)
    r = npcr_uaci(a, b)
    assert r["npcr"] == pytest.approx(50.0)
    assert r["uaci"] == pytest.approx(100 * (255 + 51) / 255 / 4)


def test_npcr_uaci_random_reference():
    ref = npcr_uaci_random()
    assert ref["npcr"] == pytest.approx(100 * 255 / 256)
    assert ref["uaci"] == pytest.approx(33.4635, abs=1e-4)
    V = np.random.default_rng(11).integers(0, 256, U.shape, dtype=np.uint8)
    r = npcr_uaci(U, V)
    assert r["npcr"] == pytest.approx(ref["npcr"], abs=4 * ref["npcr_std"](U.size))
    assert r["uaci"] == pytest.approx(ref["uaci"], abs=0.5)


def test_one_pixel_plaintext_change_changes_one_cipher_pixel():
    """D4: the keystream does not depend on the plaintext, so differential diffusion is nil."""
    P = load_image(CFG)
    K = U.ravel()
    P2 = P.copy()
    P2[100, 100] ^= 1
    r = npcr_uaci(xor_encrypt(P, K), xor_encrypt(P2, K))
    assert r["npcr"] == pytest.approx(100 / P.size)


# ---------------------------------------------------------------- PSNR references (D5, D6)
def test_psnr_of_independent_uniform_images():
    assert psnr_independent_uniform() == pytest.approx(7.7476, abs=1e-4)
    V = np.random.default_rng(12).integers(0, 256, U.shape, dtype=np.uint8)
    assert psnr(U, V) == pytest.approx(psnr_independent_uniform(), abs=0.1)


def test_psnr_below_5db_needs_anticorrelation():
    """A PSNR < 5 dB between two images needs MSE > 20563: two independent uniform ciphers give 10922."""
    assert 255**2 / 10 ** (5 / 10) > 2 * (256**2 - 1) / 12 * 1.8
    assert psnr(U, 255 - U) < 5  # e.g. a negative image


# ---------------------------------------------------------------- salt & pepper (D5)
@pytest.mark.parametrize("density", [0.01, 0.05, 0.1])
def test_salt_pepper(density):
    noisy = salt_pepper(U, density, np.random.default_rng(3))
    changed = noisy != U
    hit = np.isin(noisy, (0, 255)) & (noisy != U)
    n = int(round(density * U.size))
    assert changed.sum() <= n and hit.sum() == changed.sum()
    assert abs(np.mean(noisy[changed] == 0) - 0.5) < 0.1
    np.testing.assert_array_equal(noisy, salt_pepper(U, density, np.random.default_rng(3)))
    assert U.dtype == noisy.dtype


def test_noise_on_cipher_corrupts_same_pixels_after_decryption():
    """XOR is pixel-wise: noise on k cipher pixels corrupts exactly those k decrypted pixels."""
    P = load_image(CFG)
    K = U.ravel()
    C = xor_encrypt(P, K)
    N = salt_pepper(C, 0.05, np.random.default_rng(4))
    D = xor_encrypt(N, K)
    np.testing.assert_array_equal(D != P, N != C)


# ---------------------------------------------------------------- 1-bit key change (A16, D6)
def test_flip_lsb():
    assert flip_lsb(1.0) == np.nextafter(1.0, 2.0)
    assert flip_lsb(flip_lsb(1.0)) == 1.0
    assert flip_lsb(539.0) != 539.0 and abs(flip_lsb(539.0) - 539.0) < 1e-12
    assert flip_lsb(1.25e8) - 1.25e8 == np.spacing(1.25e8)


def test_b_off_by_one_shifts_every_byte_by_one():
    """b -> b - 1 (flip lowest bit of 539) gives K' = K - 1 mod 256 for every byte."""
    k = np.random.default_rng(5).uniform(-10, 10, 10000)
    K = keystream(k, CFG["image"]["a"], 539)
    K2 = keystream(k, CFG["image"]["a"], 538)
    np.testing.assert_array_equal(K2, (K.astype(int) - 1) % 256)


# ---------------------------------------------------------------- paper reference values
def test_paper_values_present():
    for key in ("npcr", "uaci", "entropy_cipher", "entropy_cipher_ref", "entropy_plain", "corr_diag_table",
                "corr_diag_text", "psnr_key_sensitivity_max", "psnr_sp_ref41", "J_LEG", "J_BEL"):
        assert key in PAPER, key
    assert PAPER["psnr_sp_ref41"] == (31.8, 21.5, 18.4)


def test_assumption_A23_registered():
    from belsync.config import get_path

    assert CFG["assumptions"]["A23"]["desc"]
    for p in CFG["assumptions"]["A23"]["paths"]:
        get_path(CFG, p)


# ---------------------------------------------------------------- experiment tables
def _table(name):
    with open(RESULTS / "tables" / name) as fh:
        return list(csv.DictReader(fh))


@pytest.mark.slow
def test_table2_correlation():
    rows = _table("table2_correlation.csv")
    plain = {r["direction"]: float(r["corr"]) for r in rows if r["image"] == "plain"}
    ciph = {r["direction"]: float(r["corr"]) for r in rows if r["image"] == "cipher"}
    assert set(plain) == set(ciph) == {"h", "v", "d"}
    assert all(v > 0.8 for v in plain.values())
    assert all(abs(v) < 4 / 256 for v in ciph.values())


@pytest.mark.slow
def test_table3_entropy():
    rows = {r["quantity"]: r for r in _table("table3_entropy.csv")}
    assert float(rows["cipher"]["value"]) > 7.99
    boot = rows["bootstrap_uniform"]
    assert float(boot["value"]) == pytest.approx(7.9972, abs=3e-4)
    assert float(boot["std"]) < 1e-3


@pytest.mark.slow
def test_table4_differential():
    rows = {r["comparison"]: r for r in _table("table4_differential.csv")}
    assert float(rows["one_pixel_plaintext_change"]["npcr"]) == pytest.approx(100 / 65536, rel=1e-6)
    assert float(rows["plain_vs_cipher"]["npcr"]) > 99


@pytest.mark.slow
def test_table5_noise():
    rows = _table("table5_noise.csv")
    assert {float(r["density"]) for r in rows} == set(CFG["image"]["sp_densities"])
    for r in rows:
        assert float(r["psnr_decrypted"]) > float(r["psnr_noisy_cipher"])
        assert 6 < float(r["psnr_noisy_cipher"]) < 9


@pytest.mark.slow
def test_key_sensitivity_table():
    rows = {r["variant"]: r for r in _table("key_sensitivity.csv")}
    assert {"x0_lsb", "x0_min_surviving", "a_lsb", "b_lsb"} <= set(rows)
    # A16 as specified: the 1-ulp change of X0[0] is rounded away -> identical keystream
    assert float(rows["x0_lsb"]["mismatch_rate"]) == 0.0
    x0 = rows["x0_min_surviving"]
    assert int(x0["x0_shift_ulp"]) > 1
    # chaos needs time to amplify a ~1e-14 state offset to the 1/a = 8e-9 byte resolution
    assert int(x0["first_mismatch_index"]) > 1000
    assert float(x0["dk_growth_rate"]) == pytest.approx(1.32, rel=0.3)  # ~ Lü LLE (Stage 1)
    # 1-bit change of a: ka shifts by ~1e-7, bytes almost never change
    assert float(rows["a_lsb"]["mismatch_rate"]) < 0.01
    # b -> b - 1: every byte differs, yet the wrong-key decryption shows the image (K ^ (K - 1) has few bits set)
    assert float(rows["b_lsb"]["mismatch_rate"]) == 1.0
    assert float(rows["b_lsb"]["psnr_decrypt_wrong_key"]) > 20

# ---------------------------------------------------------------- finding: ulp-level key changes are absorbed
from belsync.image_crypto import equivalence_classes, sync_state_at, ulp_shift  # noqa: E402


def test_ulp_shift_and_classes():
    assert ulp_shift(1.0, 1) == flip_lsb(1.0)
    assert ulp_shift(1.0, 5) - 1.0 == pytest.approx(5 * 2.0**-52)
    assert list(equivalence_classes([np.zeros(2), np.ones(2), np.zeros(2), np.full(2, 2.0)])) == [0, 1, 0, 2]


def test_one_ulp_change_of_x0_is_rounded_away_before_t0():
    """A16 as specified (flip the LSB of X0[0]) leaves the state at t0 = 1 s bit-identical: the Lü flow contracts
    x1 onto x2 (rate a1 = 36) for ~0.05 s, shrinking the 2e-16 offset below half an ulp before chaos can grow it."""
    X0 = list(CFG["ic"]["X0"])
    base = sync_state_at(CFG, X0)
    X0b = [flip_lsb(X0[0])] + X0[1:]
    np.testing.assert_array_equal(sync_state_at(CFG, X0b), base)
    X0c = [ulp_shift(X0[0], 6)] + X0[1:]
    assert np.any(sync_state_at(CFG, X0c) != base)


@pytest.mark.slow
def test_key_equivalence_table():
    rows = _table("key_equivalence.csv")
    ms = [int(r["m_ulp"]) for r in rows]
    cls = [int(r["class"]) for r in rows]
    assert ms[0] == 0 and len(set(cls)) < len(ms) / 5  # many keys share one keystream
    assert cls[1] == cls[0]  # the paper's 1-bit change is an equivalent key


@pytest.mark.slow
def test_min_surviving_key_change_actually_changes_keystream():
    rows = {r["variant"]: r for r in _table("key_sensitivity.csv")}
    assert float(rows["x0_min_surviving"]["mismatch_rate"]) > 0.5
