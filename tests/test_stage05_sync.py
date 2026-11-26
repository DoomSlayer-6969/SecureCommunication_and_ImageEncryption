import csv

import numpy as np
import pytest

from belsync.config import DEFAULT_CONFIG, RESULTS, load
from belsync.metrics import J, convergence_time
from belsync.sync import SyncLoop, simulate_sync

CFG = load(DEFAULT_CONFIG)
PAPER_J_BEL = 0.226
ARMS = [("BEL", "time"), ("GAUSS", "time"), ("LEG", "time"), ("GAUSS", "state"), ("LEG", "state")]


# ---------------------------------------------------------------- metric unit tests (synthetic)
def test_J_synthetic_exponential():
    t = np.arange(0, 10 + 1e-12, 1e-4)
    E = np.stack([np.exp(-t), 0 * t, 0 * t], axis=1)
    assert J(t, E, T=10.0) == pytest.approx((1 - np.exp(-20)) / 20, abs=1e-6)


def test_J_ignores_samples_after_T():
    t = np.linspace(0, 20, 20001)
    E = np.stack([np.where(t <= 10, 1.0, 100.0), 0 * t, 0 * t], axis=1)
    assert J(t, E, T=10.0) == pytest.approx(1.0, abs=1e-2)


def test_convergence_time_exponential():
    t = np.arange(0, 10 + 1e-12, 1e-3)
    E = np.stack([np.exp(-t), 0 * t, 0 * t], axis=1)
    for frac in (0.01, 0.05, 0.10):
        assert convergence_time(t, E, frac, hold=0.1) == pytest.approx(np.log(1 / frac), abs=2e-3)


def test_convergence_time_requires_hold():
    t = np.arange(0, 5 + 1e-12, 1e-3)
    n = np.ones_like(t)
    n[(t >= 1.0) & (t < 1.05)] = 0.01  # brief dip shorter than hold
    n[t >= 2.0] = 0.01                  # stays below from t = 2
    E = np.stack([n, 0 * t, 0 * t], axis=1)
    assert convergence_time(t, E, 0.05, hold=0.1) == pytest.approx(2.0, abs=1e-9)


def test_convergence_time_never():
    t = np.linspace(0, 1, 101)
    E = np.ones((101, 3))
    assert convergence_time(t, E, 0.05, hold=0.1) == np.inf


# ---------------------------------------------------------------- simulate_sync
def test_simulate_sync_outputs_short_run():
    out = simulate_sync(CFG, "LEG", "time", T=0.05)
    n = out["t"].size
    for key in ("X", "Y", "E", "f", "fhat", "u", "s"):
        assert out[key].shape == (n, 3), key
    assert out["V"].shape == out["W"].shape == (n, 3, 5)
    np.testing.assert_allclose(out["E"], out["Y"] - out["X"])
    assert out["diverged"] is False
    np.testing.assert_array_equal(out["X"][0], CFG["ic"]["X0"])


def test_frozen_config_is_calibrated_and_stable():
    cal = CFG["calibration"]
    assert cal["target_J_BEL"] == PAPER_J_BEL
    assert SyncLoop(CFG, "BEL").stability_margin() < 0


# ---------------------------------------------------------------- frozen-config experiment (slow)
@pytest.fixture(scope="module")
def runs():
    return {(arm, mode): simulate_sync(CFG, arm, mode) for arm, mode in ARMS}


@pytest.mark.slow
def test_calibration_hits_paper_bel_J(runs):
    j = J(runs[("BEL", "time")]["t"], runs[("BEL", "time")]["E"], T=CFG["metrics"]["J_T"])
    assert abs(j - PAPER_J_BEL) / PAPER_J_BEL < 0.10, j


# Recorded findings (NOTES Stage 5) are strict xfails: if a later change makes them pass, the suite fails.
NO_1PCT = pytest.mark.xfail(strict=True, reason="finding: ||E(10)||/||E(0)|| = 3.6% (BEL) .. 11% (GAUSS/LEG time)")
NO_TRACK = pytest.mark.xfail(strict=True, reason="finding: estimator barely contributes; corr(f, fhat) < 0.9")


@pytest.mark.slow
@pytest.mark.parametrize("arm,mode", ARMS)
def test_each_arm_bounded_and_error_reduced(runs, arm, mode):
    r = runs[(arm, mode)]
    assert not r["diverged"]
    assert np.linalg.norm(r["E"][-1]) < 0.15 * np.linalg.norm(r["E"][0])


@pytest.mark.slow
@pytest.mark.parametrize("arm,mode", [pytest.param(a, m, marks=NO_1PCT) for a, m in ARMS])
def test_each_arm_synchronizes_to_1pct(runs, arm, mode):
    """Plan criterion: ||E(10)|| < 1% ||E(0)||."""
    E = runs[(arm, mode)]["E"]
    assert np.linalg.norm(E[-1]) < 0.01 * np.linalg.norm(E[0]), np.linalg.norm(E[-1])


@pytest.mark.slow
@pytest.mark.parametrize("arm,mode", [
    pytest.param("GAUSS", "time", marks=NO_TRACK),
    pytest.param("LEG", "time", marks=NO_TRACK),
    pytest.param("GAUSS", "state", marks=NO_TRACK),
    ("LEG", "state"),
])
def test_fhat_tracks_f(runs, arm, mode):
    r = runs[(arm, mode)]
    last = r["t"] >= 5.0
    for i in range(3):
        c = np.corrcoef(r["f"][last, i], r["fhat"][last, i])[0, 1]
        assert c > 0.9, (i, c)


@pytest.mark.slow
def test_reproducible_bit_identical(runs):
    again = simulate_sync(CFG, "LEG", "time")
    np.testing.assert_array_equal(again["E"], runs[("LEG", "time")]["E"])


@pytest.mark.slow
def test_sync_table_written():
    with open(RESULTS / "tables" / "sync_J.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert {(r["arm"], r["input"]) for r in rows} >= {("BEL", "n/a"), ("LEG", "time"), ("GAUSS", "time")}
    for r in rows:
        for col in ("J", "conv_1pct", "conv_5pct", "conv_10pct", "max_abs_u"):
            assert r[col] != "", col


# ---------------------------------------------------------------- audit additions
def test_convergence_time_inf_for_diverged():
    t = np.linspace(0, 1, 101)
    E = np.ones((101, 3))
    E[50:] = np.nan
    assert convergence_time(t, E, 0.05, hold=0.1) == np.inf


@pytest.mark.slow
def test_perfect_estimator_floor():
    """fhat = f, u_r = 0  =>  E = E0 e^{-30 t}, J = ||E0||^2 (1 - e^{-600}) / (60 T) = 0.15667.
    No estimator can beat this at poles -30 without the robust term; paper's LEG J = 0.1661 sits just above."""
    r = simulate_sync(CFG, "LEG", ideal=True)
    E0 = np.array(CFG["ic"]["Y0"]) - np.array(CFG["ic"]["X0"])
    floor = E0 @ E0 / (2 * 30.0 * CFG["metrics"]["J_T"])
    assert J(r["t"], r["E"]) == pytest.approx(floor, rel=1e-3)


@pytest.mark.slow
def test_simulate_sync_flags_divergence():
    precal = load(DEFAULT_CONFIG, overrides={"control.q": CFG["calibration"]["precalibration_q"]})
    r = simulate_sync(precal, "GAUSS")
    assert r["diverged"] is True and r["stability_margin"] > 0
    assert np.isnan(J(r["t"], r["E"]))


def test_calibration_grid_recorded():
    with open(RESULTS / "tables" / "calibration_grid.csv") as fh:
        rows = list(csv.DictReader(fh))
    q = CFG["control"]["q"]
    chosen = [r for r in rows if float(r["q"]) == q and float(r["poles"]) == CFG["control"]["poles"][0]]
    assert chosen and abs(float(chosen[0]["J_BEL"]) - PAPER_J_BEL) / PAPER_J_BEL < 0.01
    assert float(chosen[0]["stability_margin"]) < 0


def test_sync_table_relative_changes_consistent():
    with open(RESULTS / "tables" / "sync_J.csv") as fh:
        rows = {(r["arm"], r["input"]): r for r in csv.DictReader(fh)}
    jb = float(rows[("BEL", "n/a")]["J"])
    for r in rows.values():
        assert float(r["rel_change_vs_BEL"]) == pytest.approx((float(r["J"]) - jb) / jb, rel=1e-4, abs=1e-9)
