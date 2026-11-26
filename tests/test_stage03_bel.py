import numpy as np
import pytest

from belsync import bases as B
from belsync.bel import ClassicBEL, EmotionalEstimator, init_weights, toy_tracking
from belsync.config import DEFAULT_CONFIG, load

CFG = load(DEFAULT_CONFIG)
BP = CFG["basis"]
ALPHA, BETA = CFG["bel"]["alpha"], CFG["bel"]["beta"]


# ---------------------------------------------------------------- classic BEL (eqs 1-6)
def test_classic_thalamus_is_max_of_inputs():
    bel = ClassicBEL(n=4, alpha=0.1, beta=0.1)
    S = np.array([0.2, 1.5, -0.3, 0.7])
    out = bel.step(S, R=0.0)
    assert out["A_th"] == 1.5


def test_classic_output_is_amygdala_minus_ofc():
    rng = np.random.default_rng(0)
    bel = ClassicBEL(n=3, alpha=0.1, beta=0.1)
    bel.V[:] = rng.uniform(0, 1, 3)
    bel.W[:] = rng.uniform(0, 1, 3)
    S = rng.uniform(0, 1, 3)
    A, O = S * bel.V, S * bel.W  # weights BEFORE the update
    out = bel.step(S, R=0.4)
    np.testing.assert_allclose(out["A"], A)
    np.testing.assert_allclose(out["O"], O)
    assert out["E"] == pytest.approx(A.sum() - O.sum())


def test_classic_V_increases_when_reward_exceeds_amygdala():
    bel = ClassicBEL(n=3, alpha=0.2, beta=0.1)
    S = np.array([0.5, 1.0, 0.25])
    V0 = bel.V.copy()
    bel.step(S, R=10.0)  # R > sum(A) = 0
    assert np.all(bel.V > V0)
    np.testing.assert_allclose(bel.V - V0, 0.2 * S * 10.0)  # dV = alpha S max(0, R - sum A)


def test_classic_V_never_decreases():
    rng = np.random.default_rng(1)
    bel = ClassicBEL(n=4, alpha=0.3, beta=0.2)
    prev = bel.V.copy()
    for _ in range(500):
        bel.step(rng.uniform(0, 2, 4), R=rng.normal() * 3)
        assert np.all(bel.V >= prev - 1e-15)
        prev = bel.V.copy()


def test_classic_W_update_formula():
    bel = ClassicBEL(n=2, alpha=0.1, beta=0.5)
    bel.V[:] = [1.0, 2.0]
    S = np.array([0.4, 0.3])
    out = bel.step(S, R=0.2)
    np.testing.assert_allclose(bel.W, 0.5 * S * (out["E"] - 0.2))  # dW = beta S (E - R)


# ---------------------------------------------------------------- estimator (eqs 34-36)
RNG = np.random.default_rng(2)
PHI = RNG.uniform(0, 1, (3, 5))
S = np.array([0.8, -0.6, 0.0])


def test_estimator_shapes_and_fhat():
    est = EmotionalEstimator(B.make_basis("LEG", "time", BP), ALPHA, BETA)
    V, W = RNG.normal(size=(3, 5)), RNG.normal(size=(3, 5))
    fh = est.fhat(PHI, V, W)
    assert fh.shape == (3,)
    np.testing.assert_allclose(fh, ((V - W) * PHI).sum(axis=1))
    dV, dW = est.weight_derivs(PHI, S)
    assert dV.shape == dW.shape == (3, 5)


def test_amygdala_non_decreasing_for_nonneg_phi():
    est = EmotionalEstimator(None, ALPHA, BETA)
    for _ in range(200):
        phi = RNG.uniform(0, 1, (3, 5))
        s = RNG.normal(size=3) * 10
        dV, _ = est.weight_derivs(phi, s)
        assert np.all(dV >= 0)


def test_weight_derivative_formulas():
    est = EmotionalEstimator(None, 0.3, 2.0)
    dV, dW = est.weight_derivs(PHI, S)
    np.testing.assert_allclose(dV, 0.3 * PHI * np.maximum(S, 0)[:, None])
    np.testing.assert_allclose(dW, -2.0 * PHI * S[:, None])
    np.testing.assert_allclose(dV - dW, 0.3 * PHI * np.maximum(S, 0)[:, None] + 2.0 * PHI * S[:, None])


def test_zero_initial_weights_give_zero_estimate():
    V, W = init_weights(CFG["bel"], nb=5)
    assert V.shape == W.shape == (3, 5) and not V.any() and not W.any()  # A7
    est = EmotionalEstimator(None, ALPHA, BETA)
    np.testing.assert_array_equal(est.fhat(PHI, V, W), 0.0)


def test_bel_arm_estimator_is_adaptive_gain_on_s():
    est = EmotionalEstimator(B.make_basis("BEL", "time", BP), ALPHA, BETA)
    s = np.array([0.5, -1.0, 2.0])
    phi = est.basis(0.0, np.zeros(3), s)
    V, W = np.full((3, 1), 0.7), np.full((3, 1), 0.2)
    np.testing.assert_allclose(est.fhat(phi, V, W), 0.5 * s)


# ---------------------------------------------------------------- adaptive tracking on a toy plant
TOY_ALPHA, TOY_BETA = 0.01, 20.0  # documented in NOTES Stage 3


def _f(t):
    return 2 * np.sin(t) + 0.5


def test_toy_tracking_leg_converges():
    """e' = -lam e + f(t) - fhat, s = e.  LEG basis with z = sin(t) represents f exactly."""
    res = toy_tracking(B.make_basis("LEG", "time", dict(BP, omega=1.0)), TOY_ALPHA, TOY_BETA, f=_f, T=20.0)
    last = res["t"] >= 15.0
    rms = np.sqrt(np.mean((res["f"][last] - res["fhat"][last]) ** 2))
    assert rms < 0.2, rms


def test_toy_tracking_sign_matters():
    """Reversing the learning sign must make tracking worse: proves the update law's sign is right."""
    phi = B.make_basis("LEG", "time", BP)
    good = toy_tracking(phi, TOY_ALPHA, TOY_BETA, f=_f, T=20.0)
    bad = toy_tracking(phi, -TOY_ALPHA, -TOY_BETA, f=_f, T=20.0)
    rms = lambda r: np.sqrt(np.mean((r["f"][r["t"] >= 15] - r["fhat"][r["t"] >= 15]) ** 2))
    assert not np.isfinite(rms(bad)) or rms(bad) > 10 * rms(good)


def test_toy_tracking_deterministic():
    phi = B.make_basis("GAUSS", "time", BP)
    a = toy_tracking(phi, TOY_ALPHA, TOY_BETA, f=_f, T=5.0)
    b = toy_tracking(phi, TOY_ALPHA, TOY_BETA, f=_f, T=5.0)
    np.testing.assert_array_equal(a["fhat"], b["fhat"])


# ---------------------------------------------------------------- audit additions
def _rms_tail(r, t0):
    m = r["t"] >= t0
    return float(np.sqrt(np.mean((r["f"][m] - r["fhat"][m]) ** 2)))


@pytest.mark.slow
def test_leg_identifies_true_coefficients():
    """f = 0.5 P0 + 2 P1 (z = sin t): LEG weights must converge to [0.5, 2, 0, 0, 0], i.e. it *learns* f
    rather than tracking it by high gain."""
    r = toy_tracking(B.make_basis("LEG", "time", BP), 0.01, 5.0, f=_f, T=200.0)
    np.testing.assert_allclose(r["V"] - r["W"], [0.5, 2.0, 0.0, 0.0, 0.0], atol=1e-2)


def test_bel_arm_gain_is_monotone_nondecreasing():
    """For phi = s: d(V-W)/dt = alpha max(s,0) s + beta s^2 >= 0 for ANY s, so plain BEL is an
    adaptive proportional gain that can only grow (cannot represent f)."""
    est = EmotionalEstimator(B.make_basis("BEL", "time", BP), ALPHA, BETA)
    for _ in range(500):
        s = RNG.normal(size=3) * 10 ** RNG.uniform(-3, 3)
        dV, dW = est.weight_derivs(est.basis(0.0, np.zeros(3), s), s)
        assert np.all(dV - dW >= 0)


def test_bel_arm_on_toy_plant_gain_grows_and_error_persists():
    r = toy_tracking(B.make_basis("BEL", "time", BP), 0.01, 20.0, f=_f, T=20.0)
    leg = toy_tracking(B.make_basis("LEG", "time", BP), 0.01, 20.0, f=_f, T=20.0)
    assert (r["V"] - r["W"])[0] > 5.0  # gain has grown large
    assert _rms_tail(r, 15) > _rms_tail(leg, 15)


def test_toy_divergence_returns_nan_tail_without_raising():
    r = toy_tracking(B.make_basis("LEG", "time", BP), -5.0, -500.0, f=_f, T=20.0)
    assert np.isnan(r["fhat"][-1]) and np.isnan(r["e"][-1])


def test_robust_term_reduces_error():
    phi = B.make_basis("LEG", "time", BP)
    plain = toy_tracking(phi, ALPHA, BETA, f=_f, T=10.0)
    ur = toy_tracking(phi, ALPHA, BETA, f=_f, T=10.0, use_ur=True, r=CFG["control"]["r"])
    tail = lambda r: np.sqrt(np.mean(r["e"][r["t"] >= 5] ** 2))
    assert tail(ur) < tail(plain)


def test_paper_gains_track_slowly():
    """Paper alpha=0.01, beta=1: learning is slow. Recorded (NOTES Stage 3), not tuned away."""
    r = toy_tracking(B.make_basis("LEG", "time", BP), ALPHA, BETA, f=_f, T=20.0)
    assert 0.2 < _rms_tail(r, 15) < 1.0
