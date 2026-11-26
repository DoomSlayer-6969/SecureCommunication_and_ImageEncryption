"""Stage 8: n-shift cipher f1 (eqs 50, 51, 55) and encrypted communication (Fig 15)."""
import csv

import numpy as np
import pytest

from belsync.cipher import NShiftCipher, f1, wrap
from belsync.config import DEFAULT_CONFIG, RESULTS, apply_overrides, load

CFG = load(DEFAULT_CONFIG)
H = CFG["cipher"]["h"]
N = CFG["cipher"]["n"]


# ---------------------------------------------------------------- f1, piecewise as printed (eq 50)
def test_f1_piecewise_branches():
    h = 2.0
    # -2h <= m+K < -h  -> +2h
    assert f1(-1.5, -1.0, h) == pytest.approx(-2.5 + 4.0)
    # -h <= m+K <= h   -> identity
    assert f1(0.3, 0.4, h) == pytest.approx(0.7)
    assert f1(1.0, 1.0, h) == pytest.approx(2.0)     # right edge kept (<= h)
    assert f1(-1.0, -1.0, h) == pytest.approx(-2.0)  # left edge kept (>= -h)
    # h < m+K <= 2h    -> -2h
    assert f1(1.5, 1.0, h) == pytest.approx(2.5 - 4.0)
    assert f1(2.0, 2.0, h) == pytest.approx(0.0)


def test_f1_strict_is_nan_outside_domain_and_modular_wraps():
    assert np.isnan(f1(2.0, 2.5, 2.0, mode="strict"))   # m+K = 4.5 > 2h
    assert np.isnan(f1(-3.0, -1.5, 2.0, mode="strict"))
    assert f1(2.0, 2.5, 2.0, mode="modular") == pytest.approx(0.5)
    assert f1(-3.0, -1.5, 2.0, mode="modular") == pytest.approx(-0.5)
    with pytest.raises(ValueError):
        f1(0.0, 0.0, 2.0, mode="bogus")


def test_f1_maps_into_range_and_is_a_bijection_for_fixed_key():
    rng = np.random.default_rng(1)
    m = rng.uniform(-H, H, 20000)
    for K in (-1.9, -0.3, 0.0, 1.2, 2.0):
        c = f1(m, K, H)
        assert np.all(np.abs(c) <= H + 1e-12)
        back = f1(c, -K, H)
        np.testing.assert_allclose(back, m, atol=1e-12)


def test_f1_agrees_with_modular_form_in_domain():
    rng = np.random.default_rng(2)
    m, K = rng.uniform(-H, H, (2, 20000))
    np.testing.assert_allclose(f1(m, K, H, mode="strict"), f1(m, K, H, mode="modular"))
    np.testing.assert_allclose(np.cos(np.pi * f1(m, K, H) / H), np.cos(np.pi * wrap(m + K, H) / H), atol=1e-12)


# ---------------------------------------------------------------- n-shift (eq 51, 55)
def test_nshift_equals_m_plus_nK_mod_2h():
    c = NShiftCipher(n=N, h=H)
    rng = np.random.default_rng(3)
    m, K = rng.uniform(-1, 1, (2, 5000))
    en = c.encrypt(m, K)
    d = en - wrap(m + N * K, H)
    # equal on the circle of length 2h (the +h / -h endpoints are the same point)
    np.testing.assert_allclose(np.minimum(np.abs(d), 2 * H - np.abs(d)), 0.0, atol=1e-9)
    assert np.all(np.abs(en) <= H + 1e-12)


@pytest.mark.parametrize("n", [1, 2, 7, 30])
def test_decrypt_inverts_encrypt(n):
    c = NShiftCipher(n=n, h=H)
    rng = np.random.default_rng(n)
    m = rng.uniform(-1.5, 1.5, 4000)
    K = rng.uniform(-H, H, 4000)
    np.testing.assert_allclose(c.decrypt(c.encrypt(m, K), K), m, atol=1e-10)


def test_key_error_is_amplified_n_times():
    """m_hat - m = n (K - Khat) on the circle: a key mismatch of 1e-4 costs n * 1e-4 = 3e-3 at n = 30."""
    c = NShiftCipher(n=N, h=H)
    m = np.linspace(-0.9, 0.9, 101)
    K = 0.37
    dk = 1e-4
    mh = c.decrypt(c.encrypt(m, K), K - dk)
    np.testing.assert_allclose(mh - m, N * dk, atol=1e-10)


def test_cipher_text_error_passes_through_unamplified():
    c = NShiftCipher(n=N, h=H)
    m = np.linspace(-0.9, 0.9, 101)
    en = c.encrypt(m, 0.8)
    np.testing.assert_allclose(c.decrypt(en + 1e-3, 0.8) - m, 1e-3, atol=1e-10)


def test_strict_cipher_flags_key_out_of_range():
    c = NShiftCipher(n=N, h=H, mode="strict")
    assert np.isnan(c.encrypt(0.5, 3.0))       # |K| > h leaves the domain on the second iteration
    assert np.isfinite(c.encrypt(0.5, 1.99))
    assert c.in_domain(0.5, 1.99) and not c.in_domain(0.5, 3.0) and not c.in_domain(2.5, 0.0)


def test_cipher_from_config():
    c = NShiftCipher.from_config(CFG)
    assert (c.n, c.h, c.mode) == (CFG["cipher"]["n"], CFG["cipher"]["h"], CFG["cipher"]["mode"])


def test_assumptions_A20_A21_registered():
    from belsync.config import get_path

    for aid in ("A20", "A21"):
        assert CFG["assumptions"][aid]["desc"]
        for path in CFG["assumptions"][aid]["paths"]:
            get_path(CFG, path)


# ---------------------------------------------------------------- encrypted channel (Chua observer)
from belsync.observer import simulate_encrypted  # noqa: E402


def test_encrypted_channel_identities():
    r = simulate_encrypted(CFG, adaptation="oracle", T=1.0)
    # the observer still recovers the cipher text up to e1 (m cancels from e', eq 48)
    np.testing.assert_allclose(r["En_hat"] - r["En"], r["e"][:, 0], atol=1e-12)
    # transmitted signal really is f1^n(m, x2)
    c = NShiftCipher.from_config(CFG)
    np.testing.assert_allclose(r["En"], c.encrypt(r["m"], r["X"][:, 1]), atol=1e-12)
    # receiver key is the observer's x2 estimate
    np.testing.assert_allclose(r["Khat"], r["Xhat"][:, 1], atol=0)
    np.testing.assert_allclose(r["m_hat"], c.decrypt(r["En_hat"], r["Khat"]), atol=1e-12)


def test_encrypted_error_dynamics_do_not_see_cipher_text():
    """e(t) is identical with and without encryption (d = cos t, oracle): the cipher only changes X."""
    from belsync.observer import simulate_observer

    plain = simulate_observer(CFG, CFG["cipher"]["message"], "oracle", T=1.0)
    enc = simulate_encrypted(CFG, adaptation="oracle", T=1.0)
    np.testing.assert_allclose(plain["e"], enc["e"], atol=1e-9)


def test_no_disturbance_perfect_decryption():
    r = simulate_encrypted(CFG, adaptation="none", disturbance=False, T=2.0)
    k = r["t"] >= 1.0
    err = r["m_hat"][k] - r["m"][k]
    assert np.abs(err).max() < 1e-6


def test_decryption_error_matches_n_times_key_error_prediction():
    """Small-error regime: m_hat - m = e1 + n * e2 (wrapped)."""
    r = simulate_encrypted(CFG, adaptation="oracle", T=3.0)
    k = r["t"] >= 1.0
    pred = wrap(r["e"][k, 0] + N * r["e"][k, 1], H)
    np.testing.assert_allclose(wrap(r["m_hat"][k] - r["m"][k], H), pred, atol=1e-8)


def test_cipher_text_is_bounded_by_h():
    r = simulate_encrypted(CFG, adaptation="oracle", T=2.0)
    assert np.nanmax(np.abs(r["En"])) <= H + 1e-12


@pytest.mark.slow
def test_encrypted_table_written():
    with open(RESULTS / "tables" / "encrypted_comm.csv") as fh:
        rows = list(csv.DictReader(fh))
    from belsync.observer import ADAPTATIONS

    assert {r["adaptation"] for r in rows} >= set(ADAPTATIONS)
    for r in rows:
        for k in ("rms_1_10", "frac_key_out_of_range", "max_abs_x2", "rms_leak", "corr_m_x2", "frac_En_saturated"):
            assert r[k] != ""


@pytest.mark.slow
@pytest.mark.xfail(strict=True, reason="Stage 8 finding: with d = cos t the key error e2 -> -d/alpha (x1-only output), "
                                       "n = 30 amplifies it past h; decryption RMS ~1.4")
def test_oracle_decryption_full_horizon():
    r = simulate_encrypted(CFG, adaptation="oracle")
    k = r["t"] >= 1.0
    err = wrap(r["m_hat"][k] - r["m"][k], H)
    assert np.isfinite(err).all()
    assert np.sqrt(np.mean(err**2)) < 0.05


def test_strict_mode_reports_domain_violations():
    cfg = apply_overrides(CFG, {"cipher.mode": "strict"})
    r = simulate_encrypted(cfg, adaptation="oracle", T=0.5)
    assert "key_in_domain" in r and r["key_in_domain"].dtype == bool


# ---------------------------------------------------------------- why decryption fails with d = cos t
from belsync.observer import disturbance_response  # noqa: E402


def test_key_error_matches_frequency_response():
    """Luenberger observer, d = cos t: simulated e2 after the transient equals Re(G2 e^{jt})."""
    r = simulate_encrypted(CFG, adaptation="none", T=3.0)
    k = r["t"] >= 1.0
    G = disturbance_response(CFG)
    pred = np.real(G[None, :] * np.exp(1j * r["t"][k])[:, None])
    np.testing.assert_allclose(r["e"][k], pred, atol=1e-6)


@pytest.mark.parametrize("scale", [1, 10, 100])
def test_key_error_floor_independent_of_observer_speed(scale):
    """|G2(j)| stays ~ 1/alpha however fast the poles: x1-only output cannot separate d from alpha*e2."""
    poles = scale * np.asarray(CFG["chua"]["observer_poles"], float)
    G = disturbance_response(CFG, poles=poles)
    alpha = CFG["chua"]["alpha"]
    assert abs(G[1]) == pytest.approx(1 / alpha, rel=0.1)
    assert N * abs(G[1]) > 0.5 * H  # amplified key error is a sizeable fraction of the whole cipher range


# ---------------------------------------------------------------- finding: transmitter slides onto the wrap seam
def test_transmitter_slides_onto_cipher_seam_and_leaks_plaintext():
    """L*En(t) with En = wrap(m + n x2) drives x2 onto m + n x2 = h (mod 2h): x2 = (h - m)/n carries m,
    and En chatters between -h and +h. Read m from the carrier with no key: wrap(h - n x2)."""
    r = simulate_encrypted(CFG, adaptation="none", disturbance=False, T=3.0)
    k = r["t"] >= 1.0
    assert np.corrcoef(r["m"][k], r["X"][k, 1])[0, 1] < -0.99
    assert np.mean(np.abs(r["En"][k]) > 0.95 * H) > 0.95
    leak = wrap(H - N * r["X"][k, 1], H)
    assert np.sqrt(np.mean((leak - r["m"][k]) ** 2)) < 0.1
    assert np.abs(r["X"]).max() < 2.0  # captured on the seam: no chaotic double scroll (free Chua |x1| ~ 3)


def _table(name):
    with open(RESULTS / "tables" / name) as fh:
        return list(csv.DictReader(fh))


@pytest.mark.slow
def test_leak_tightens_as_dt_shrinks():
    """The seam capture is a dynamical sliding mode, not an RK4 artifact: chatter (and leak error) shrinks with dt."""
    rows = [r for r in _table("encrypted_comm.csv")
            if r["adaptation"] == "none" and r["disturbance"] == "False" and r["gamma"] == "alt"
            and r["mode"] == "modular"]
    by_dt = {float(r["dt"]): r for r in rows}
    coarse, fine = by_dt[max(by_dt)], by_dt[min(by_dt)]
    assert float(fine["dt"]) < float(coarse["dt"])
    assert float(fine["rms_leak"]) < 0.01 < float(coarse["rms_leak"])
    assert float(fine["corr_m_x2"]) < -0.9999


@pytest.mark.slow
def test_n_sweep_error_linear_in_n_before_wrap():
    rows = [r for r in _table("encrypted_n_sweep.csv") if r["adaptation"] == "oracle" and r["disturbance"] == "True"]
    rms = {int(r["n"]): float(r["rms_1_10"]) for r in rows}
    assert rms[10] == pytest.approx(10 * rms[1], rel=0.05)
    assert rms[30] > 1.0  # wrapped: the plaintext is lost at the paper's n


@pytest.mark.slow
def test_pole_table_floor():
    rows = _table("encrypted_poles.csv")
    fast = max(rows, key=lambda r: float(r["pole_scale"]))
    assert float(fast["abs_G2"]) == pytest.approx(1 / CFG["chua"]["alpha"], rel=1e-3)
    assert fast["exceeds_h"] == "True"


@pytest.mark.slow
def test_oracle_learned_bias_persists_without_disturbance():
    """d = 0: the plain observer decrypts exactly, the oracle estimator leaves a residual f_hat != 0."""
    rows = {(r["adaptation"], r["disturbance"]): r for r in _table("encrypted_comm.csv")
            if r["gamma"] == "alt" and r["mode"] == "modular" and r["input"] == "time" and float(r["dt"]) == 1e-4}
    assert float(rows[("none", "False")]["rms_1_10"]) < 1e-6
    assert float(rows[("oracle", "False")]["rms_1_10"]) > 1e-3
