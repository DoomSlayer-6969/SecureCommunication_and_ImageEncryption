import numpy as np
import pytest

from belsync import systems as S
from belsync.config import DEFAULT_CONFIG, apply_overrides, load
from belsync.control import control, design_k, design_P, robust_term
from belsync.integrate import pack, rk4, unpack
from belsync.metrics import J
from belsync.sync import SyncLoop

CFG = load(DEFAULT_CONFIG)
A = S.lu_A(CFG["lu"])


# ---------------------------------------------------------------- design
@pytest.mark.parametrize("poles", [[-30, -30, -30], [-10, -20, -50], [-100, -100, -100]])
def test_design_k_places_poles(poles):
    k = design_k(A, poles)
    ev = np.sort(np.linalg.eigvals(A - k).real)
    np.testing.assert_allclose(ev, np.sort(poles), atol=1e-9)
    np.testing.assert_allclose(A - k, np.diag(poles), atol=1e-12)  # B = I => A_cl = diag(poles)


@pytest.mark.parametrize("q", [1.0, 1e2, 1e4])
def test_design_P_solves_lyapunov_and_is_spd(q):
    A_cl = np.diag([-10.0, -30.0, -50.0]) + np.triu(np.ones((3, 3)), 1)  # non-normal case too
    Q = q * np.eye(3)
    P = design_P(A_cl, Q)
    assert np.linalg.norm(A_cl.T @ P + P @ A_cl + Q) < 1e-9 * max(1.0, q)
    np.testing.assert_allclose(P, P.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(P) > 0)


def test_design_P_diagonal_closed_form():
    P = design_P(np.diag([-30.0] * 3), 2.0 * np.eye(3))
    np.testing.assert_allclose(P, np.eye(3) * 2.0 / 60.0, atol=1e-14)  # p = q / (2|lambda|)


def test_robust_term_and_control_law():
    E = np.array([0.5, -1.0, 2.0])
    k = design_k(A, [-30, -30, -30])
    P = design_P(A - k, np.eye(3))
    fhat = np.array([0.1, 0.2, -0.3])
    r = 0.08
    s = P @ E  # s = E^T P B with B = I, P symmetric
    np.testing.assert_allclose(robust_term(s, r), s / r)
    u, s_out = control(E, fhat, k, P, r)
    np.testing.assert_allclose(s_out, s)
    np.testing.assert_allclose(u, -k @ E - fhat - s / r)
    u0, _ = control(E, fhat, k, P, r, use_ur=False)
    np.testing.assert_allclose(u0, -k @ E - fhat)
    # robust term opposes the error: E^T u_r > 0 for any E != 0 (P SPD)
    rng = np.random.default_rng(0)
    for _ in range(100):
        e = rng.normal(size=3)
        assert e @ robust_term(P @ e, r) > 0


# ---------------------------------------------------------------- integrator
def test_rk4_exponential_accuracy():
    t, x = rk4(lambda t, x: -x, np.array([1.0]), 0.0, 1.0, 1e-3)
    assert t[-1] == pytest.approx(1.0)
    assert abs(x[-1, 0] - np.exp(-1.0)) < 1e-10


def test_rk4_fourth_order():
    """Non-autonomous x' = x cos t, x(2) = e^{sin 2}. (x' = -x + sin t is a poor choice: its leading
    error terms cancel near dt ~ 0.15, so coarse-step ratios are meaningless; see NOTES Stage 4.)"""
    def err(dt):
        _, x = rk4(lambda t, x: x * np.cos(t), np.array([1.0]), 0.0, 2.0, dt)
        return abs(x[-1, 0] - np.exp(np.sin(2.0)))

    for dt in (0.1, 0.05):
        ratio = err(dt) / err(dt / 2)
        assert 15.0 < ratio < 17.5, (dt, ratio)


def test_rk4_record_every_and_time_grid():
    t, x = rk4(lambda t, x: np.zeros_like(x), np.array([3.0, 4.0]), 0.5, 1.0, 0.01, record_every=10)
    np.testing.assert_allclose(t, 0.5 + np.arange(11) * 0.1, atol=1e-12)
    assert x.shape == (11, 2)


def test_rk4_flags_divergence_with_nan():
    t, x = rk4(lambda t, x: x**2, np.array([1.0]), 0.0, 2.0, 1e-3)  # blows up at t = 1
    assert np.isnan(x[-1, 0]) and np.isfinite(x[0, 0])


def test_pack_unpack_roundtrip():
    rng = np.random.default_rng(3)
    X, Y = rng.normal(size=3), rng.normal(size=3)
    V, W = rng.normal(size=(3, 5)), rng.normal(size=(3, 5))
    x = pack(X, Y, V, W)
    assert x.shape == (6 + 30,)
    X2, Y2, V2, W2 = unpack(x, nb=5)
    for a, b in ((X, X2), (Y, Y2), (V, V2), (W, W2)):
        np.testing.assert_array_equal(a, b)


# ---------------------------------------------------------------- closed loop
def test_lumped_uncertainty_identity():
    """E' = A E + f + u with f = [genesio(Y) - lu(X)] - A E (section 2.1)."""
    loop = SyncLoop(CFG, "LEG")
    rng = np.random.default_rng(4)
    X, Y, u = rng.normal(size=3) * 5, rng.normal(size=3) * 5, rng.normal(size=3)
    Edot = S.genesio_rhs(Y, CFG["genesio"], u) - S.lu_rhs(X, CFG["lu"])
    np.testing.assert_allclose(Edot, A @ (Y - X) + loop.lumped_f(X, Y) + u, atol=1e-12)


def test_ideal_feedback_linearization_decays_at_designed_rate():
    """f_hat = f, u_r = 0  =>  E' = A_cl E, so ||E(t)|| <= ||E(0)|| e^{lambda_max t}."""
    loop = SyncLoop(CFG, "LEG", ideal=True)
    t, x = rk4(loop.rhs, loop.x0(), 0.0, 0.5, CFG["sim"]["dt"])
    E = x[:, 3:6] - x[:, 0:3]
    nrm = np.linalg.norm(E, axis=1)
    lam = max(CFG["control"]["poles"])
    bound = nrm[0] * np.exp(lam * t) * (1 + 1e-6) + 1e-11
    assert np.all(nrm <= bound), np.max(nrm / bound)
    # and it is not decaying *faster* than designed either (exact for diagonal A_cl)
    early = t <= 0.3
    np.testing.assert_allclose(nrm[early], nrm[0] * np.exp(lam * t[early]), rtol=1e-6)


def test_closed_loop_state_layout():
    loop = SyncLoop(CFG, "GAUSS")
    x0 = loop.x0()
    X, Y, V, W = unpack(x0, loop.nb)
    np.testing.assert_array_equal(X, CFG["ic"]["X0"])
    np.testing.assert_array_equal(Y, CFG["ic"]["Y0"])
    assert V.shape == (3, 5) and not V.any() and not W.any()
    assert loop.rhs(0.0, x0).shape == x0.shape


def _J_at(cfg, dt, arm):
    cfg = apply_overrides(cfg, {"sim.dt": dt})
    loop = SyncLoop(cfg, arm)
    t, x = rk4(loop.rhs, loop.x0(), 0.0, cfg["sim"]["T"], dt, record_every=max(1, int(round(1e-3 / dt))))
    return J(t, x[:, 3:6] - x[:, 0:3], T=cfg["metrics"]["J_T"])


# Stable settings (linearized margin < 0). The pre-calibration default (-30, q=1) is unstable; see below.
STABLE = {
    "p50_q1": {"control.poles": [-50.0] * 3, "control.q": 1.0},
    "p30_q1e4": {"control.poles": [-30.0] * 3, "control.q": 1e4},  # high gain: checks gain*dt
}


@pytest.mark.slow
@pytest.mark.parametrize("setting", list(STABLE))
@pytest.mark.parametrize("arm", ["BEL", "GAUSS", "LEG"])
def test_dt_convergence_of_J(arm, setting):
    """A15: J at dt and dt/2 differ by < 1%."""
    cfg = apply_overrides(CFG, STABLE[setting])
    dt = cfg["sim"]["dt"]
    j1, j2 = _J_at(cfg, dt, arm), _J_at(cfg, dt / 2, arm)
    assert np.isfinite(j1) and np.isfinite(j2)
    assert abs(j1 - j2) / j2 < 0.01, (j1, j2)


# ---------------------------------------------------------------- finding: lumped f grows with E
PRECAL = apply_overrides(CFG, {"control.poles": [-30.0] * 3, "control.q": CFG["calibration"]["precalibration_q"]})

def test_linearized_margin_matches_hand_analysis():
    """dA = A_genesio - A_lu enters f linearly in E. Default (-30, q=1): margin ~ +5.9 (unstable)."""
    loop = SyncLoop(PRECAL, "LEG")
    dA = S.genesio_A(CFG["genesio"]) - A
    q, p, r = PRECAL["control"]["q"], PRECAL["control"]["poles"][0], PRECAL["control"]["r"]
    M = np.diag(PRECAL["control"]["poles"]) + dA - q / (2 * abs(p) * r) * np.eye(3)
    np.testing.assert_allclose(loop.linearized_error_matrix(), M, atol=1e-12)
    assert loop.stability_margin() == pytest.approx(5.90, abs=0.01)
    for setting in STABLE.values():
        assert SyncLoop(apply_overrides(CFG, setting), "LEG").stability_margin() < 0


def test_f_contains_term_linear_in_E():
    """f(X, X+E) - f(X, X) = dA E + [g(X+E) - g(X)]: grows with E (not a bounded disturbance)."""
    loop = SyncLoop(CFG, "LEG")
    X = np.array([1.0, 2.0, 3.0])
    E = np.array([0.0, 1.0, 0.0])  # y1 unchanged => Genesio nonlinearity unchanged
    dA = S.genesio_A(CFG["genesio"]) - A
    for c in (1.0, 10.0, 100.0):
        np.testing.assert_allclose(loop.lumped_f(X, X + c * E) - loop.lumped_f(X, X), c * dA @ E, atol=1e-9)


@pytest.mark.slow
def test_precalibration_default_does_not_synchronize():
    """Recorded finding: with the paper's alpha, beta the estimator is too slow to cancel dA E, so the
    unstable default (-30, q=1) diverges for GAUSS/LEG. Stage 5 calibration must pick stable poles/q."""
    loop = SyncLoop(PRECAL, "LEG")
    t, x = rk4(loop.rhs, loop.x0(), 0.0, 2.0, CFG["sim"]["dt"], record_every=10)
    E = x[:, 3:6] - x[:, 0:3]
    assert not np.all(np.isfinite(E)) or np.linalg.norm(E[-1]) > np.linalg.norm(E[0])


# ---------------------------------------------------------------- audit additions
def test_rk4_records_final_step_when_not_multiple():
    t, x = rk4(lambda t, x: -x, np.array([1.0]), 0.0, 1.0, 0.1, record_every=3)
    np.testing.assert_allclose(t, [0.0, 0.3, 0.6, 0.9, 1.0], atol=1e-12)
    assert x[-1, 0] == pytest.approx(np.exp(-1.0), abs=1e-6)


def test_J_is_nan_for_diverged_run():
    t = np.linspace(0, 10, 11)
    E = np.ones((11, 3))
    E[7:] = np.nan
    assert np.isnan(J(t, E))


def test_loop_control_matches_control_function():
    rng = np.random.default_rng(5)
    for arm in ("BEL", "GAUSS", "LEG"):
        loop = SyncLoop(CFG, arm)
        X, Y = rng.normal(size=3) * 5, rng.normal(size=3) * 5
        V, W = rng.normal(size=(3, loop.nb)), rng.normal(size=(3, loop.nb))
        p = loop.parts(0.37, pack(X, Y, V, W))
        u, s = control(Y - X, p["fhat"], loop.k, loop.P, loop.r)
        np.testing.assert_allclose(p["u"], u, atol=1e-12)
        np.testing.assert_allclose(p["s"], s, atol=1e-12)


def test_ideal_mode_freezes_weights_and_drops_ur():
    loop = SyncLoop(CFG, "LEG", ideal=True)
    d = loop.rhs(0.1, loop.x0())
    assert not d[6:].any() and not loop.use_ur


def test_use_ur_false_respected():
    cfg = apply_overrides(CFG, {"control.use_ur": False})
    loop = SyncLoop(cfg, "LEG")
    p = loop.parts(0.0, loop.x0())
    np.testing.assert_allclose(p["u"], -loop.k @ p["E"] - p["fhat"], atol=1e-12)
