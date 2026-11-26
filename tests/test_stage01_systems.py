import csv

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from belsync.config import DEFAULT_CONFIG, RESULTS, load
from belsync.lyapunov import largest_lyapunov
from belsync import systems as S

CFG = load(DEFAULT_CONFIG)
LU, GT, CH = CFG["lu"], CFG["genesio"], CFG["chua"]


def test_lu_rhs_hand_computed():
    np.testing.assert_allclose(S.lu_rhs(np.array([1.0, 2.0, 3.0]), LU), [36, 37, -7])


def test_genesio_rhs_hand_computed():
    np.testing.assert_allclose(S.genesio_rhs(np.array([1.0, 0.0, 0.0]), GT), [0, 0, -5])


def test_genesio_control_enters_additively():
    y = np.array([0.3, -0.2, 0.5])
    u = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(S.genesio_rhs(y, GT, u) - S.genesio_rhs(y, GT), u)


@pytest.mark.parametrize("seed", range(5))
def test_linear_parts_match_A(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=3) * 5
    np.testing.assert_allclose(S.lu_rhs(x, LU) - S.lu_nonlinear(x), S.lu_A(LU) @ x, atol=1e-12)
    np.testing.assert_allclose(
        S.genesio_rhs(x, GT) - S.genesio_nonlinear(x), S.genesio_A(GT) @ x, atol=1e-12
    )
    # Chua: linear part + g-term
    np.testing.assert_allclose(
        S.chua_rhs(x, CH) - S.chua_gvec(x[0], CH), S.chua_A(CH) @ x, atol=1e-12
    )


def test_chua_A_matches_paper():
    np.testing.assert_allclose(
        S.chua_A(CH), [[-10, 10, 0], [1, -1, 1], [0, -15, -0.385]]
    )


def test_chua_g_continuity_and_slopes():
    a, b = CH["a"], CH["b"]
    for x0 in (-1.0, 1.0):
        lo, hi = S.chua_g(x0 - 1e-9, a, b), S.chua_g(x0 + 1e-9, a, b)
        assert abs(hi - lo) < 1e-8
    h = 1e-6
    for x in (-0.5, 0.0, 0.7):
        assert abs((S.chua_g(x + h, a, b) - S.chua_g(x - h, a, b)) / (2 * h) - a) < 1e-6
    for x in (-3.0, 1.5, 4.0):
        assert abs((S.chua_g(x + h, a, b) - S.chua_g(x - h, a, b)) / (2 * h) - b) < 1e-6


def test_origin_is_equilibrium():
    z = np.zeros(3)
    np.testing.assert_allclose(S.lu_rhs(z, LU), 0)
    np.testing.assert_allclose(S.genesio_rhs(z, GT), 0)
    np.testing.assert_allclose(S.chua_rhs(z, CH), 0)


@pytest.mark.parametrize("name", ["lu", "genesio", "chua"])
def test_jacobian_matches_finite_difference(name):
    rhs, jac, p = {
        "lu": (S.lu_rhs, S.lu_jac, LU),
        "genesio": (S.genesio_rhs, S.genesio_jac, GT),
        "chua": (S.chua_rhs, S.chua_jac, CH),
    }[name]
    x = np.array([0.37, -0.81, 0.52])  # |x1| < 1 and away from Chua kinks
    J = jac(x, p)
    h = 1e-6
    for j in range(3):
        dx = np.zeros(3)
        dx[j] = h
        np.testing.assert_allclose((rhs(x + dx, p) - rhs(x - dx, p)) / (2 * h), J[:, j], atol=1e-6)


def test_lu_bounded():
    sol = solve_ivp(lambda t, x: S.lu_rhs(x, LU), (0, 100), CFG["ic"]["X0"],
                    method="DOP853", rtol=1e-9, atol=1e-9, max_step=0.01)
    assert sol.success and np.abs(sol.y).max() < 100


def test_genesio_bounded_from_attractor_ic():
    sol = solve_ivp(lambda t, y: S.genesio_rhs(y, GT), (0, 100), S.GENESIO_ATTRACTOR_IC,
                    method="DOP853", rtol=1e-9, atol=1e-9, max_step=0.01)
    assert sol.success and np.abs(sol.y).max() < 20


def _lle_row(label, rhs, jac, p, x0, T, transient):
    return label, largest_lyapunov(rhs, jac, p, x0, T=T, transient=transient)


@pytest.mark.slow
def test_chaos_lyapunov_table():
    """LLE for every system/variant; written to results/tables/lle.csv (A1, A2, A11)."""
    rows = [
        ("lu", "A1 default", S.lu_rhs, S.lu_jac, LU, CFG["ic"]["X0"]),
        ("genesio", "A2 default c=%g" % GT["c"], S.genesio_rhs, S.genesio_jac, GT, S.GENESIO_ATTRACTOR_IC),
        ("genesio", "A2 alt c=%g" % GT["c_alt"], S.genesio_rhs, S.genesio_jac, dict(GT, c=GT["c_alt"]), S.GENESIO_ATTRACTOR_IC),
        ("chua", "A11 printed gamma=%g" % CH["gamma"], S.chua_rhs, S.chua_jac, CH, CH["X0"]),
        ("chua", "A11 alt gamma=%g" % CH["gamma_alt"], S.chua_rhs, S.chua_jac, dict(CH, gamma=CH["gamma_alt"]), CH["X0"]),
    ]
    res = []
    for system, label, rhs, jac, p, x0 in rows:
        lam = largest_lyapunov(rhs, jac, p, x0, T=1000.0, transient=100.0)
        res.append((system, label, lam))
    path = RESULTS / "tables" / "lle.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["system", "variant", "lle", "chaotic(lle>0.05)"])
        for system, label, lam in res:
            w.writerow([system, label, f"{lam:.5f}", bool(lam > 0.05)])
    by = {}
    for system, label, lam in res:
        by.setdefault(system, []).append(lam)
    assert by["lu"][0] > 0.1, res
    assert max(by["genesio"]) > 0.05, res
    assert max(by["chua"]) > 0.05, res


def test_lle_nan_on_escape():
    p = dict(GT, c=1.0)  # escapes to infinity from this IC
    lam = largest_lyapunov(S.genesio_rhs, S.genesio_jac, p, S.GENESIO_ATTRACTOR_IC, T=50.0, transient=50.0)
    assert np.isnan(lam)


def _lorenz_rhs(x, p):
    s, r, b = p["s"], p["r"], p["b"]
    return np.array([s * (x[1] - x[0]), x[0] * (r - x[2]) - x[1], x[0] * x[1] - b * x[2]])


def _lorenz_jac(x, p):
    s, r, b = p["s"], p["r"], p["b"]
    return np.array([[-s, s, 0.0], [r - x[2], -1.0, -x[0]], [x[1], x[0], -b]])


@pytest.mark.slow
def test_lle_estimator_on_lorenz_reference():
    """Validates the Benettin estimator itself: classic Lorenz LLE ≈ 0.9056."""
    p = dict(s=10.0, r=28.0, b=8.0 / 3.0)
    lam = largest_lyapunov(_lorenz_rhs, _lorenz_jac, p, [1.0, 1.0, 1.0], T=500.0, transient=50.0)
    assert abs(lam - 0.9056) < 0.05, lam


def test_lle_of_stable_linear_system_is_its_slowest_eigenvalue():
    p = {}
    A = np.diag([-0.5, -2.0, -3.0])
    lam = largest_lyapunov(lambda x, p: A @ x, lambda x, p: A, p, [1.0, 1.0, 1.0],
                           T=40.0, transient=0.0)
    assert abs(lam - (-0.5)) < 0.02, lam


@pytest.mark.parametrize("gamma_key", ["gamma", "gamma_alt"])
def test_chua_bounded(gamma_key):
    p = dict(CH, gamma=CH[gamma_key])
    sol = solve_ivp(lambda t, x: S.chua_rhs(x, p), (0, 200), CH["X0"],
                    method="DOP853", rtol=1e-9, atol=1e-9, max_step=0.01)
    assert sol.success and np.abs(sol.y).max() < 20


def test_chua_jacobian_outer_slope():
    x = np.array([2.3, 0.4, -0.7])  # |x1| > 1: slope b
    J = S.chua_jac(x, CH)
    h = 1e-6
    for j in range(3):
        dx = np.zeros(3)
        dx[j] = h
        np.testing.assert_allclose((S.chua_rhs(x + dx, CH) - S.chua_rhs(x - dx, CH)) / (2 * h),
                                   J[:, j], atol=1e-6)


def test_chua_rhs_inputs():
    """d enters x1 only (B_d = e1), extra is additive, y_nl replaces x1 in g only (eqs 43-44)."""
    x = np.array([0.3, -0.2, 0.5])
    base = S.chua_rhs(x, CH)
    np.testing.assert_allclose(S.chua_rhs(x, CH, d=0.7) - base, [0.7, 0, 0])
    extra = np.array([1.0, -2.0, 3.0])
    np.testing.assert_allclose(S.chua_rhs(x, CH, extra=extra) - base, extra)
    y_nl = 1.8
    expect = S.chua_A(CH) @ x + np.array([-CH["alpha"] * S.chua_g(y_nl, CH["a"], CH["b"]), 0, 0])
    np.testing.assert_allclose(S.chua_rhs(x, CH, y_nl=y_nl), expect)


def test_attractor_figure_exists():
    assert (RESULTS / "figures" / "attractors.png").stat().st_size > 10_000
