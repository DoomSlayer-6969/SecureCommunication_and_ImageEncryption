import csv

import numpy as np
import pytest

from belsync import systems as S
from belsync.config import DEFAULT_CONFIG, RESULTS, apply_overrides, load
from belsync.observer import (ADAPTATIONS, MESSAGES, ObserverLoop, chua_params, make_message, observer_gain,
                              simulate_observer)

CFG = load(DEFAULT_CONFIG)
CH = CFG["chua"]
C = np.array([1.0, 0.0, 0.0])


def _rms(r, t0=1.0):
    k = r["t"] >= t0
    return float(np.sqrt(np.mean((r["m_r"][k] - r["m"][k]) ** 2)))


# ---------------------------------------------------------------- design
@pytest.mark.parametrize("gamma_key", ["gamma", "gamma_alt"])
def test_observer_poles_placed(gamma_key):
    p = dict(CH, gamma=CH[gamma_key])
    L = observer_gain(S.chua_A(p), C, CH["observer_poles"])
    ev = np.sort(np.linalg.eigvals(S.chua_A(p) - np.outer(L, C)).real)
    np.testing.assert_allclose(ev, np.sort(CH["observer_poles"]), atol=1e-8)


@pytest.mark.parametrize("gamma_key", ["gamma", "gamma_alt"])
def test_chua_observable_from_x1(gamma_key):
    A = S.chua_A(dict(CH, gamma=CH[gamma_key]))
    O = np.vstack([C, C @ A, C @ A @ A])
    assert np.linalg.matrix_rank(O) == 3


def test_chua_params_uses_configured_gamma():
    assert chua_params(CFG)["gamma"] == CH[{"alt": "gamma_alt", "printed": "gamma"}[CH["use_gamma"]]]
    printed = apply_overrides(CFG, {"chua.use_gamma": "printed"})
    assert chua_params(printed)["gamma"] == CH["gamma"]


# ---------------------------------------------------------------- messages
def test_messages():
    t = np.array([0.0, 1.0, 2.9, 3.0, 6.9, 7.0, 9.5])
    np.testing.assert_allclose(make_message("sine", CFG)(t), np.sin(20 * t))
    w = np.array([1, 1, 1, 10, 10, 50, 50])
    np.testing.assert_allclose(make_message("multifreq", CFG)(t), np.sin(w * t))
    sq = make_message("square", CFG)(np.array([0.1, 0.9, 1.1, 1.9, 2.1]))
    np.testing.assert_array_equal(sq, [1, 1, -1, -1, 1])
    assert set(MESSAGES) == {"sine", "multifreq", "square"}


# ---------------------------------------------------------------- core identities
def test_message_cancels_from_error_dynamics():
    """d = 0, no estimator: e(t) identical for two very different messages (m does not enter e')."""
    a = simulate_observer(CFG, "sine", "none", disturbance=False, T=3.0)
    b = simulate_observer(CFG, "square", "none", disturbance=False, T=3.0)
    np.testing.assert_allclose(a["e"], b["e"], rtol=0, atol=1e-9)
    assert np.abs(a["X"] - b["X"]).max() > 0.1  # the transmitters themselves differ


def test_recovered_message_identity():
    """m_r = y' - C xhat = C e + m, exactly."""
    r = simulate_observer(CFG, "multifreq", "oracle", T=0.5)
    np.testing.assert_allclose(r["m_r"] - r["m"], r["e"][:, 0], atol=1e-12)


def test_error_dynamics_closed_form():
    loop = ObserverLoop(CFG, make_message("sine", CFG), "oracle")
    rng = np.random.default_rng(0)
    x = rng.normal(size=loop.dim)
    t = 0.7
    p = loop.parts(t, x)
    dx = loop.rhs(t, x)
    de = dx[0:3] - dx[3:6]
    Bd = np.array([1.0, 0.0, 0.0])
    expect = loop.Ao @ p["e"] + Bd * (p["d"] - p["fhat"] - p["ur"])
    np.testing.assert_allclose(de, expect, atol=1e-10)


def test_no_disturbance_perfect_recovery():
    r = simulate_observer(CFG, "multifreq", "none", disturbance=False, T=3.0)
    k = r["t"] >= 1.0
    assert np.abs(r["m_r"][k] - r["m"][k]).max() < 1e-6


# ---------------------------------------------------------------- with disturbance d = cos t
@pytest.mark.slow
def test_oracle_rejects_disturbance():
    r = simulate_observer(CFG, "sine", "oracle")
    assert _rms(r) < 0.05, _rms(r)


@pytest.mark.slow
@pytest.mark.parametrize("adaptation", ["innovation", "none"])
def test_other_variants_finite(adaptation):
    r = simulate_observer(CFG, "sine", adaptation)
    assert np.isfinite(_rms(r))


@pytest.mark.slow
def test_comm_table_written():
    with open(RESULTS / "tables" / "comm_rms.csv") as fh:
        rows = list(csv.DictReader(fh))
    keys = {(r["message"], r["adaptation"]) for r in rows}
    assert keys >= {(m, a) for m in MESSAGES for a in ADAPTATIONS}
    assert all(r["rms_1_10"] != "" for r in rows)


# ---------------------------------------------------------------- audit additions
def test_assumptions_A18_A19_registered():
    from belsync.config import get_path

    for aid in ("A18", "A19"):
        for path in CFG["assumptions"][aid]["paths"]:
            get_path(CFG, path)


@pytest.mark.parametrize("m", [4, 8])
def test_cos_disturbance_orthogonal_to_any_legendre_of_sin(m):
    """Functions of sin t are symmetric under t -> pi - t; cos t is antisymmetric. So the LEG basis with
    z = sin(t) has zero projection on d = cos t at any order: the estimator cannot learn d (best RMS = 1/sqrt 2)."""
    from belsync.bases import legendre

    t = np.linspace(0, 2 * np.pi, 20001)[:-1]
    Phi = legendre(np.sin(t), m)
    c, *_ = np.linalg.lstsq(Phi, np.cos(t), rcond=None)
    np.testing.assert_allclose(c, 0.0, atol=1e-10)
    assert np.sqrt(np.mean((Phi @ c - np.cos(t)) ** 2)) == pytest.approx(1 / np.sqrt(2), abs=1e-6)


def test_recovery_error_independent_of_message_with_disturbance():
    """Cancellation also holds with d = cos t and the oracle estimator: the error never sees m."""
    a = simulate_observer(CFG, "sine", "oracle", T=2.0)
    b = simulate_observer(CFG, "square", "oracle", T=2.0)
    np.testing.assert_allclose(a["m_r"] - a["m"], b["m_r"] - b["m"], atol=1e-9)


def test_innovation_leak_scales_with_message():
    """innovation: s contains m, so the recovery error grows in proportion to the message amplitude."""
    small = simulate_observer(apply_overrides(CFG, {"chua.message_amp": 0.1}), "sine", "innovation", T=3.0)
    big = simulate_observer(CFG, "sine", "innovation", T=3.0)
    assert _rms(big) > 5 * _rms(small)


@pytest.mark.parametrize("gamma", ["alt", "printed"])
def test_transmitter_on_attractor_without_message(gamma):
    r = simulate_observer(apply_overrides(CFG, {"chua.message_amp": 0.0}), "sine", "none", gamma=gamma, T=10.0)
    assert np.abs(r["X"][:, 1]).max() < 1.0


@pytest.mark.slow
def test_unit_square_message_drives_transmitter_off_attractor():
    """Recorded finding: L m injection (|L| ~ 1e3) pushes the 3-segment Chua into its unbounded outer regime."""
    r = simulate_observer(CFG, "square", "none", disturbance=False, T=10.0)
    assert np.abs(r["X"]).max() > 1e3
    k = r["t"] >= 1.0
    assert np.abs(r["m_r"][k] - r["m"][k]).max() < 1e-6  # recovery still exact
