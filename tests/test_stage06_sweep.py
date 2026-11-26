import numpy as np
import pytest

from belsync import bases as B
from belsync.bel import toy_tracking
from belsync.config import DEFAULT_CONFIG, apply_overrides, load
from belsync.integrate import rk4
from belsync.metrics import J
from belsync.sweep import (FACTORS, ROW_KEYS, bootstrap_median_ci, build_cells, paired_table, paired_wilcoxon,
                           run_sweep, sample_attractor_ics, summarize_cells)
from belsync.sync import simulate_sync, simulate_sync_batch

CFG = load(DEFAULT_CONFIG)
BP = CFG["basis"]


# ---------------------------------------------------------------- batching (performance refactor)
def test_basis_batch_shapes_match_single():
    rng = np.random.default_rng(0)
    E, s = rng.normal(size=(4, 3)), rng.normal(size=(4, 3))
    for kind in ("BEL", "GAUSS", "LEG"):
        for mode in ("time", "state"):
            phi = B.make_basis(kind, mode, BP)
            out = phi(0.3, E, s)
            assert out.shape == (4, 3, phi.nb)
            for i in range(4):
                np.testing.assert_array_equal(out[i], phi(0.3, E[i], s[i]))


def test_rk4_batch_freezes_only_diverged_rows():
    t, x = rk4(lambda t, x: x**2, np.array([[1.0], [0.1]]), 0.0, 2.0, 1e-3)
    assert x.shape == (t.size, 2, 1)
    assert np.isnan(x[-1, 0, 0]) and np.isfinite(x[-1, 1, 0])
    assert x[-1, 1, 0] == pytest.approx(0.1 / (1 - 0.1 * 2.0), rel=1e-9)


@pytest.mark.parametrize("arm,mode", [("BEL", "time"), ("GAUSS", "state"), ("LEG", "time")])
def test_batch_matches_single_runs(arm, mode):
    rng = np.random.default_rng(1)
    X0s = rng.uniform(-5, 5, (3, 3))
    Y0s = rng.uniform(-1, 1, (3, 3))
    b = simulate_sync_batch(CFG, arm, mode, X0s, Y0s, T=0.5)
    for i in range(3):
        s = simulate_sync(CFG, arm, mode, X0=X0s[i], Y0=Y0s[i], T=0.5)
        np.testing.assert_allclose(b["E"][:, i], s["E"], rtol=0, atol=1e-10)
        np.testing.assert_allclose(b["u"][:, i], s["u"], rtol=0, atol=1e-8)
    assert b["diverged"].shape == (3,) and not b["diverged"].any()


# ---------------------------------------------------------------- initial conditions
def test_attractor_ics_deterministic_and_on_attractor():
    X0s, Y0s = sample_attractor_ics(CFG, 5, np.random.default_rng(7))
    X1s, Y1s = sample_attractor_ics(CFG, 5, np.random.default_rng(7))
    np.testing.assert_array_equal(X0s, X1s)
    np.testing.assert_array_equal(Y0s, Y1s)
    assert X0s.shape == Y0s.shape == (5, 3)
    assert np.all(np.isfinite(X0s)) and np.all(np.isfinite(Y0s))
    assert np.abs(X0s).max() < 60 and np.abs(Y0s).max() < 20
    assert len({tuple(np.round(x, 6)) for x in X0s}) == 5  # distinct
    assert np.abs(X0s).max() > 1.0  # not collapsed to an equilibrium


# ---------------------------------------------------------------- cells
def test_build_cells_structure():
    cells = build_cells(CFG)
    ids = [c["cell_id"] for c in cells]
    assert len(ids) == len(set(ids))
    for c in cells:
        apply_overrides(CFG, c["overrides"])  # every override path resolves
        assert c["factor"] in FACTORS
    defaults = {(c["arm"], c["input"]) for c in cells if c["factor"] == "default"}
    assert defaults == {("BEL", "n/a"), ("GAUSS", "time"), ("GAUSS", "state"), ("LEG", "time"), ("LEG", "state")}
    assert all(c["input"] == "time" for c in cells if c["factor"] == "omega")
    assert all(c["arm"] == "GAUSS" for c in cells if c["factor"] == "sigma")
    assert all(c["arm"] == "LEG" for c in cells if c["factor"] == "order")
    # one-factor-at-a-time: each non-default cell overrides exactly one config path
    assert all(len(c["overrides"]) == 1 for c in cells if c["factor"] != "default")


# ---------------------------------------------------------------- driver
def test_sweep_driver_one_row_per_cell_and_ic_and_flags_divergence():
    X0s, Y0s = sample_attractor_ics(CFG, 3, np.random.default_rng(2), settle_T=5.0)
    cells = [
        {"cell_id": "ok", "factor": "default", "value": "default", "arm": "LEG", "input": "time", "overrides": {}},
        # dt = 0.05 makes RK4 unstable for the frozen gains -> numerical divergence within a few steps
        {"cell_id": "boom", "factor": "default", "value": "dt", "arm": "GAUSS", "input": "time",
         "overrides": {"sim.dt": 0.05, "sim.record_every": 1}},
    ]
    rows = run_sweep(CFG, cells, X0s, Y0s, T=0.3, workers=1)
    assert len(rows) == 6
    for r in rows:
        assert set(ROW_KEYS) <= set(r)
        assert all(r[k] is not None and r[k] != "" for k in ROW_KEYS)
    boom = [r for r in rows if r["cell_id"] == "boom"]
    assert all(r["diverged"] for r in boom) and all(r["J"] == np.inf for r in boom)
    assert not any(r["diverged"] for r in rows if r["cell_id"] == "ok")
    summ = {s["cell_id"]: s for s in summarize_cells(rows)}
    assert summ["boom"]["frac_diverged"] == 1.0 and summ["ok"]["frac_diverged"] == 0.0


def test_sweep_J_matches_direct_simulation():
    X0s, Y0s = sample_attractor_ics(CFG, 2, np.random.default_rng(3), settle_T=5.0)
    cell = {"cell_id": "c", "factor": "default", "value": "default", "arm": "LEG", "input": "state", "overrides": {}}
    rows = run_sweep(CFG, [cell], X0s, Y0s, T=0.4, workers=1)
    s = simulate_sync(CFG, "LEG", "state", X0=X0s[1], Y0=Y0s[1], T=0.4)
    assert rows[1]["J"] == pytest.approx(J(s["t"], s["E"], T=0.4), rel=1e-9)


# ---------------------------------------------------------------- stats helpers
def test_wilcoxon_identical_is_one_and_shift_is_significant():
    a = np.arange(1.0, 21.0)
    assert paired_wilcoxon(a, a) == 1.0
    assert paired_wilcoxon(a + 1.0 + 0.01 * a, a) < 0.001


def test_bootstrap_ci_contains_true_median():
    rng = np.random.default_rng(4)
    x = rng.normal(0.0, 1.0, 200)
    med, lo, hi = bootstrap_median_ci(x, np.random.default_rng(5))
    assert lo < 0.0 < hi and lo <= med <= hi
    assert bootstrap_median_ci(x, np.random.default_rng(5)) == (med, lo, hi)  # deterministic


def test_paired_table_on_synthetic_rows():
    rows = []
    for ic in range(10):
        for arm, j in (("GAUSS", 1.0 + ic), ("LEG", 0.9 * (1.0 + ic)), ("BEL", 2.0)):
            rows.append({"cell_id": f"{arm}-d", "factor": "default", "value": "default", "arm": arm,
                         "input": "time" if arm != "BEL" else "n/a", "ic": ic, "J": j, "diverged": False})
    tab = paired_table(rows, np.random.default_rng(0))
    lg = [r for r in tab if r["comparison"] == "LEG_vs_GAUSS" and r["input"] == "time"][0]
    assert lg["n_pairs"] == 10 and lg["median_rel_diff"] == pytest.approx(-0.1)
    assert lg["frac_first_better"] == 1.0 and lg["wilcoxon_p"] < 0.01


# ---------------------------------------------------------------- toy problem: order (paper remark after eq 36)
def _f3(t):
    return 0.5 + 2 * np.sin(t) + 0.8 * np.sin(3 * t)  # = cubic in z = sin t


def test_static_approximation_error_nonincreasing_in_order():
    z = np.sin(np.linspace(0, 2 * np.pi, 4001))
    y = _f3(np.arcsin(z))
    prev = np.inf
    for m in range(1, 9):
        Phi = B.legendre(z, m)
        c, *_ = np.linalg.lstsq(Phi, y, rcond=None)
        rms = np.sqrt(np.mean((Phi @ c - y) ** 2))
        assert rms <= prev + 1e-12
        prev = rms


@pytest.mark.slow
def test_dynamic_toy_error_drops_once_representable_then_plateaus():
    """use_ur = False. Finding: not strictly monotone beyond m = 3 (finite learning time)."""
    rms = {}
    for m in (1, 2, 3, 4, 5, 7):
        r = toy_tracking(B.make_basis("LEG", "time", dict(BP, legendre_order=m)), 0.01, 20.0, f=_f3, T=40.0)
        k = r["t"] >= 35.0
        rms[m] = float(np.sqrt(np.mean((r["f"][k] - r["fhat"][k]) ** 2)))
    assert rms[2] < rms[1]
    assert rms[3] < 0.3 * rms[2]
    hi = [rms[m] for m in (3, 4, 5, 7)]
    assert max(hi) < 1.25 * min(hi), rms


# ---------------------------------------------------------------- divergence classification
def test_classify_divergence():
    from belsync.sweep import classify_divergence

    assert classify_divergence(0.0, None) == "none"
    assert classify_divergence(0.95, 0.0) == "numerical"
    assert classify_divergence(1.0, 1.0) == "dynamical"
    assert classify_divergence(0.8, 0.4) == "mixed"
    assert classify_divergence(0.5, None) == "unchecked"


def test_recheck_cells_only_diverged_with_smaller_step():
    from belsync.sweep import recheck_cells

    cells = build_cells(CFG)[:3]
    summary = [{"cell_id": c["cell_id"], "frac_diverged": 0.5 if i == 1 else 0.0} for i, c in enumerate(cells)]
    rc = recheck_cells(cells, summary, CFG)
    assert len(rc) == 1 and rc[0]["parent"] == cells[1]["cell_id"]
    assert rc[0]["overrides"]["sim.dt"] == CFG["sim"]["dt"] / 4
    assert rc[0]["overrides"]["sim.record_every"] == CFG["sim"]["record_every"] * 4
    assert cells[1]["overrides"] == build_cells(CFG)[1]["overrides"]  # original not mutated


# ---------------------------------------------------------------- audit additions
def test_levels_never_duplicate_frozen_default():
    from belsync.sweep import LEVELS

    dflt = {"control.q": CFG["control"]["q"], "control.poles": CFG["control"]["poles"],
            "basis.omega": CFG["basis"]["omega"], "basis.gauss_sigma": CFG["basis"]["gauss_sigma"],
            "control.use_ur": CFG["control"]["use_ur"], "basis.legendre_order": CFG["basis"]["legendre_order"],
            "bel.beta": CFG["bel"]["beta"]}
    for factor, (path, levels) in LEVELS.items():
        assert dflt[path] not in levels, factor


def test_summarize_with_diverged_rows_raises_no_warnings():
    import warnings

    rows = [{"cell_id": "c", "factor": "q", "value": "1", "arm": "LEG", "input": "time", "ic": i,
             "J": np.inf if i < 3 else 1.0 + i, "conv_5pct": np.inf, "E_final_rel": np.inf, "diverged": i < 3,
             "stability_margin": 5.9, "wall_per_sim_s": 0.1} for i in range(4)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = summarize_cells(rows)[0]
    assert s["frac_diverged"] == 0.75 and s["median_J"] == np.inf


def test_csv_roundtrip_for_replot(tmp_path):
    from experiments.e2_fair_sweep import read_csv, write_csv

    rows = [{"cell_id": "LEG-time-q=1", "value": "1", "median_J": np.inf, "IQR_J": np.nan, "frac": 0.25,
             "ok": True, "n_pairs": 4, "n_first_diverged": 16, "n_second_diverged": 0}]
    write_csv(rows, tmp_path / "t.csv")
    back = read_csv(tmp_path / "t.csv")[0]
    assert back["median_J"] == np.inf and np.isnan(back["IQR_J"]) and back["ok"] is True
    assert back["value"] == "1" and back["n_pairs"] == 4 and back["frac"] == 0.25


@pytest.mark.slow
def test_sweep_tables_complete():
    """Run after experiments/e2_fair_sweep.py: every (cell, IC) present, nothing blank, divergences classified."""
    import csv

    from belsync.config import RESULTS

    cells = build_cells(CFG)
    with open(RESULTS / "tables" / "fair_sweep.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(cells) * CFG["ic"]["n_random"]
    assert {r["cell_id"] for r in rows} == {c["cell_id"] for c in cells}
    assert all(v != "" for r in rows for v in r.values())
    assert all(r["J"] == "inf" for r in rows if r["diverged"] == "True")
    with open(RESULTS / "tables" / "fair_sweep_summary.csv") as fh:
        summ = list(csv.DictReader(fh))
    kinds = {s["divergence_kind"] for s in summ}
    assert kinds <= {"none", "numerical", "dynamical", "mixed"}
    for s in summ:
        assert (s["divergence_kind"] == "none") == (float(s["frac_diverged"]) == 0.0)
