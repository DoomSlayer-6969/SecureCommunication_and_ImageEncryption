import csv

import numpy as np
import pytest
from numpy.polynomial import legendre as npleg

from belsync import bases as B
from belsync.config import DEFAULT_CONFIG, load

CFG = load(DEFAULT_CONFIG)
BP = CFG["basis"]
RNG = np.random.default_rng(0)
Z = RNG.uniform(-1, 1, 1000)


# ---------------------------------------------------------------- Legendre
@pytest.mark.parametrize("m", range(9))
def test_legendre_matches_numpy(m):
    P = B.legendre(Z, m)
    assert P.shape == (Z.size, m + 1)
    for i in range(m + 1):
        c = np.zeros(i + 1)
        c[i] = 1.0
        np.testing.assert_allclose(P[:, i], npleg.legval(Z, c), atol=1e-12, rtol=0)


def test_legendre_scalar_shape():
    assert B.legendre(0.3, 4).shape == (5,)


def test_recursion_equals_closed_forms_eq33():
    np.testing.assert_allclose(B.legendre(Z, 4), B.legendre_closed(Z), atol=1e-12, rtol=0)


def test_legendre_orthogonality():
    x, w = npleg.leggauss(20)  # exact for polynomial degree <= 39
    P = B.legendre(x, 8)
    G = (P * w[:, None]).T @ P
    expected = np.diag([2.0 / (2 * i + 1) for i in range(9)])
    np.testing.assert_allclose(G, expected, atol=1e-13)


def test_legendre_bounded_and_unit_at_one():
    zz = np.linspace(-1, 1, 2001)
    P = B.legendre(zz, 8)
    assert np.abs(P).max() <= 1.0 + 1e-12
    np.testing.assert_allclose(B.legendre(1.0, 8), np.ones(9), atol=1e-14)
    np.testing.assert_allclose(B.legendre(-1.0, 8), (-1.0) ** np.arange(9), atol=1e-14)


# ---------------------------------------------------------------- Gaussian RBF
def test_gaussian_peak_at_centers():
    mu = np.array(BP["gauss_centers"])
    G = B.gaussian_rbf(mu, mu, BP["gauss_sigma"])
    np.testing.assert_allclose(np.diag(G), 1.0)
    assert np.all(G <= 1.0)


def test_gaussian_symmetric_and_formula():
    mu, sig = np.array(BP["gauss_centers"]), BP["gauss_sigma"]
    d = 0.37
    for j, m in enumerate(mu):
        a = B.gaussian_rbf(m + d, mu, sig)[j]
        b = B.gaussian_rbf(m - d, mu, sig)[j]
        assert a == pytest.approx(b, abs=1e-15)
        assert a == pytest.approx(np.exp(-d**2 / sig**2), abs=1e-15)  # eq 7: exp(-(z-mu)^2/sigma^2)
    # centers symmetric about 0  =>  phi(-z) is phi(z) reversed
    np.testing.assert_allclose(B.gaussian_rbf(-Z, mu, sig), B.gaussian_rbf(Z, mu, sig)[:, ::-1], atol=1e-15)


# ---------------------------------------------------------------- make_basis
E = np.array([0.4, -2.0, 7.0])
S = np.array([0.1, -0.3, 0.5])


@pytest.mark.parametrize("kind,nb", [("BEL", 1), ("GAUSS", 5), ("LEG", 5)])
@pytest.mark.parametrize("mode", ["time", "state"])
def test_make_basis_shapes(kind, nb, mode):
    phi = B.make_basis(kind, mode, BP)
    assert phi.nb == nb
    out = phi(0.7, E, S)
    assert out.shape == (3, nb) and np.all(np.isfinite(out))


def test_bel_basis_is_sensory_input():
    for mode in ("time", "state"):
        np.testing.assert_array_equal(B.make_basis("BEL", mode, BP)(1.3, E, S), S[:, None])
    np.testing.assert_array_equal(B.bel_sensory(S), S[:, None])


def test_time_mode_uses_sin_omega_t_for_all_channels():
    t, w = 0.9, 2.5
    p = dict(BP, omega=w)
    z = np.sin(w * t)
    leg = B.make_basis("LEG", "time", p)(t, E, S)
    np.testing.assert_allclose(leg, np.tile(B.legendre(z, 4), (3, 1)))
    gau = B.make_basis("GAUSS", "time", p)(t, E, S)
    np.testing.assert_allclose(gau, np.tile(B.gaussian_rbf(z, BP["gauss_centers"], BP["gauss_sigma"]), (3, 1)))


def test_state_mode_uses_tanh_of_error_per_channel():
    p = dict(BP, E_scale=2.0)
    z = np.tanh(E / 2.0)
    leg = B.make_basis("LEG", "state", p)(123.0, E, S)  # t must not matter
    np.testing.assert_allclose(leg, B.legendre(z, 4))
    gau = B.make_basis("GAUSS", "state", p)(0.0, E, S)
    np.testing.assert_allclose(gau, B.gaussian_rbf(z, BP["gauss_centers"], BP["gauss_sigma"]))


def test_legendre_order_from_params():
    phi = B.make_basis("LEG", "time", dict(BP, legendre_order=7))
    assert phi.nb == 8 and phi(0.1, E, S).shape == (3, 8)


def test_invalid_kind_or_mode_raises():
    with pytest.raises(ValueError):
        B.make_basis("RBF", "time", BP)
    with pytest.raises(ValueError):
        B.make_basis("LEG", "space", BP)


# ---------------------------------------------------------------- static approximation (paper's claim, offline)
def _h(z):
    return np.sin(3 * z) + z**2


def test_function_approximation_both_bases():
    """Plan: both RMS < 0.05. Finding (NOTES Stage 2): LEG P0..P4 gives 0.0546, GAUSS(sigma=.5) 0.0483.
    Here we assert the fits work (< 0.1) and that GAUSS meets the plan's 0.05."""
    res = B.approximation_rms(_h, BP)
    assert set(res) == {"LEG", "GAUSS"}
    assert res["LEG"] < 0.1 and res["GAUSS"] < 0.1, res
    assert res["GAUSS"] < 0.05, res


def test_legendre_approximation_matches_numpy_legfit():
    z = np.linspace(-1, 1, 2001)
    c = npleg.legfit(z, _h(z), BP["legendre_order"])
    ref = np.sqrt(np.mean((npleg.legval(z, c) - _h(z)) ** 2))
    assert B.approximation_rms(_h, BP)["LEG"] == pytest.approx(ref, abs=1e-10)


def test_legendre_residual_is_the_missing_odd_P5_term():
    """sin(3z) is odd: going from order 4 to 5 captures P5 and drops RMS below the plan's 0.05;
    order 5 -> 6 (even P6) changes nothing because h - z^2 has no even part beyond P2."""
    rms = {m: B.approximation_rms(_h, dict(BP, legendre_order=m))["LEG"] for m in (4, 5, 6)}
    assert rms[4] > 0.05 > rms[5]
    assert rms[6] == pytest.approx(rms[5], rel=1e-6)


# ---------------------------------------------------------------- D3 parameter counts
def test_param_count_table(tmp_path):
    rows = {r["arm"]: r for r in B.param_count_table(BP)}
    assert set(rows) == {"BEL", "GAUSS", "LEG"}
    # only V and W adapt (eqs 35-36): 2 * nb per channel, 3 channels
    assert rows["BEL"]["adaptive_per_channel"] == 2 and rows["BEL"]["adaptive_total"] == 6
    assert rows["GAUSS"]["adaptive_per_channel"] == 10 and rows["GAUSS"]["adaptive_total"] == 30
    assert rows["LEG"]["adaptive_per_channel"] == 10 and rows["LEG"]["adaptive_total"] == 30
    assert rows["GAUSS"]["fixed_design_params"] == 6   # 5 centers + 1 width
    assert rows["LEG"]["fixed_design_params"] == 2     # omega + order
    assert rows["GAUSS"]["paper_claim_trainable"] == 15
    assert rows["LEG"]["paper_claim_trainable"] == 6
    path = B.write_param_count_csv(BP, tmp_path / "params.csv")
    with open(path) as fh:
        got = list(csv.DictReader(fh))
    assert len(got) == 3 and all(all(v != "" for v in r.values()) for r in got)


# ---------------------------------------------------------------- audit additions
@pytest.mark.parametrize("kind", ["GAUSS", "LEG"])
@pytest.mark.parametrize("mode", ["time", "state"])
def test_basis_bounded_for_any_input(kind, mode):
    """|phi| <= 1 for any t and any E (incl. huge/diverging errors): needed for estimator stability."""
    phi = B.make_basis(kind, mode, BP)
    rng = np.random.default_rng(1)
    for _ in range(200):
        t = rng.uniform(0, 1e3)
        E = rng.normal(size=3) * 10 ** rng.uniform(-6, 6)
        out = phi(t, E, S)
        assert np.all(np.isfinite(out)) and np.abs(out).max() <= 1.0 + 1e-12


def test_bel_basis_does_not_alias_input():
    s = S.copy()
    out = B.make_basis("BEL", "time", BP)(0.0, E, s)
    out[:] = 99.0
    np.testing.assert_array_equal(s, S)


def test_basis_accepts_lists():
    out = B.make_basis("LEG", "state", BP)(0.0, list(E), list(S))
    np.testing.assert_allclose(out, B.legendre(np.tanh(E / BP["E_scale"]), 4))


def test_stage2_output_tables_exist():
    from belsync.config import RESULTS

    with open(RESULTS / "tables" / "basis_param_counts.csv") as fh:
        assert {r["arm"] for r in csv.DictReader(fh)} == {"BEL", "GAUSS", "LEG"}
    with open(RESULTS / "tables" / "basis_approx.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert sum(r["is_default"] == "True" for r in rows) == 2
    assert all(float(r["rms_residual"]) >= 0 for r in rows)
