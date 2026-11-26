"""Stage 6 fair comparison: one-factor-at-a-time sweep around the frozen config, 20 attractor ICs.

Every arm shares the frozen config; a cell changes exactly one config path for one arm x input.
Diverged runs are flagged (J = inf), never dropped.
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import wilcoxon

from . import systems as S
from .config import apply_overrides
from .metrics import J, convergence_time
from .sync import simulate_sync_batch

FACTORS = ("default", "q", "poles", "omega", "sigma", "use_ur", "order", "beta")
ARM_INPUTS = [("BEL", "n/a"), ("GAUSS", "time"), ("GAUSS", "state"), ("LEG", "time"), ("LEG", "state")]
# factor -> (config path, non-default levels). The frozen default is the "default" cell.
LEVELS = {
    "q": ("control.q", [1.0, 1e2, 1e3, 1e4]),                       # A6
    "poles": ("control.poles", [[-10.0] * 3, [-50.0] * 3, [-100.0] * 3]),  # A4
    "omega": ("basis.omega", [0.5, 2.0, 5.0, 10.0]),                 # A5 (time input only)
    "sigma": ("basis.gauss_sigma", [0.25, 1.0]),                     # A8 (GAUSS only)
    "use_ur": ("control.use_ur", [False]),
    "order": ("basis.legendre_order", [3, 5, 7]),                    # LEG only
    "beta": ("bel.beta", [10.0, 100.0]),                             # addition: estimator learning rate
}
ROW_KEYS = ("cell_id", "factor", "value", "arm", "input", "ic", "J", "conv_1pct", "conv_5pct", "conv_10pct",
            "E_final_rel", "max_abs_u", "diverged", "stability_margin", "wall_per_sim_s")


# ---------------------------------------------------------------- initial conditions
def _settle(rhs, p, x0, T):
    with np.errstate(all="ignore"):
        sol = solve_ivp(lambda t, x: rhs(x, p), (0.0, T), x0, method="DOP853", rtol=1e-9, atol=1e-9,
                        events=_escape_event)
    x = sol.y[:, -1]
    ok = sol.status == 0 and np.all(np.isfinite(x)) and np.abs(x).max() < 50.0
    return x, ok


def _escape_event(t, x):
    return 50.0 - np.abs(x).max()


_escape_event.terminal = True


def sample_attractor_ics(cfg: dict, n: int, rng: np.random.Generator, settle_T: float | None = None):
    """n (X0, Y0) pairs on the free-running attractors: random start, run settle_T s, take the final state.

    Lü starts uniform in [-10, 10]^3. Genesio–Tesi starts near a known attractor point (many starts escape);
    escaping starts are rejected and redrawn.
    """
    T = float(cfg["ic"]["settle_T"] if settle_T is None else settle_T)
    X0s, Y0s = [], []
    while len(X0s) < n:
        x, okx = _settle(S.lu_rhs, cfg["lu"], rng.uniform(-10.0, 10.0, 3), T)
        y, oky = _settle(S.genesio_rhs, cfg["genesio"], np.array(S.GENESIO_ATTRACTOR_IC) + rng.normal(0, 0.2, 3), T)
        if okx and oky:
            X0s.append(x)
            Y0s.append(y)
    return np.array(X0s), np.array(Y0s)


# ---------------------------------------------------------------- cells
def _label(v) -> str:
    if isinstance(v, list):
        return f"{v[0]:g}"
    if isinstance(v, bool):
        return str(v)
    return f"{v:g}"


def build_cells(cfg: dict) -> list[dict]:
    cells = []
    for arm, inp in ARM_INPUTS:
        def add(factor, value, overrides):
            cells.append({"cell_id": f"{arm}-{inp}-{factor}={value}", "factor": factor, "value": value,
                          "arm": arm, "input": inp, "overrides": overrides})

        add("default", "default", {})
        for factor, (path, levels) in LEVELS.items():
            if factor == "omega" and (arm == "BEL" or inp != "time"):
                continue
            if factor == "sigma" and arm != "GAUSS":
                continue
            if factor == "order" and arm != "LEG":
                continue
            for v in levels:
                add(factor, _label(v), {path: v})
    return cells


# ---------------------------------------------------------------- driver
def run_cell(args) -> list[dict]:
    cfg, cell, X0s, Y0s, T = args
    c = apply_overrides(cfg, cell["overrides"])
    T = float(c["sim"]["T"] if T is None else T)
    mode = "time" if cell["input"] == "n/a" else cell["input"]
    t0 = time.perf_counter()
    b = simulate_sync_batch(c, cell["arm"], mode, X0s, Y0s, T=T)
    wall = time.perf_counter() - t0
    m = c["metrics"]
    JT = min(float(m["J_T"]), T)
    rows = []
    for i in range(len(X0s)):
        E = b["E"][:, i]
        div = bool(b["diverged"][i])
        n0 = float(np.linalg.norm(E[0]))
        rows.append({
            "cell_id": cell["cell_id"], "factor": cell["factor"], "value": cell["value"],
            "arm": cell["arm"], "input": cell["input"], "ic": i,
            "J": np.inf if div else J(b["t"], E, T=JT),
            "conv_1pct": convergence_time(b["t"], E, 0.01, m["conv_hold"]),
            "conv_5pct": convergence_time(b["t"], E, 0.05, m["conv_hold"]),
            "conv_10pct": convergence_time(b["t"], E, 0.10, m["conv_hold"]),
            "E_final_rel": np.inf if div else float(np.linalg.norm(E[-1]) / n0),
            "max_abs_u": np.inf if div else float(np.max(np.abs(b["u"][:, i]))),
            "diverged": div,
            "stability_margin": float(b["stability_margin"]),
            "wall_per_sim_s": wall / (len(X0s) * T),
        })
    return rows


def run_sweep(cfg: dict, cells: list[dict], X0s, Y0s, T: float | None = None, workers: int | None = None) -> list[dict]:
    jobs = [(cfg, cell, X0s, Y0s, T) for cell in cells]
    if workers == 1:
        out = [run_cell(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            out = list(ex.map(run_cell, jobs))
    return [r for rows in out for r in rows]


# ---------------------------------------------------------------- statistics
def paired_wilcoxon(a, b) -> float:
    """Two-sided Wilcoxon signed-rank p-value. scipy returns NaN when every difference is zero; we return 1.0."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size == 0:
        return float("nan")
    if np.all(a - b == 0):
        return 1.0
    return float(wilcoxon(a, b).pvalue)


def bootstrap_median_ci(x, rng: np.random.Generator, n_boot: int = 2000, level: float = 0.95):
    x = np.asarray(x, float)
    idx = rng.integers(0, x.size, (n_boot, x.size))
    meds = np.median(x[idx], axis=1)
    lo, hi = np.percentile(meds, [50 * (1 - level), 50 * (1 + level)])
    return float(np.median(x)), float(lo), float(hi)


def summarize_cells(rows: list[dict]) -> list[dict]:
    out = []
    for cid in dict.fromkeys(r["cell_id"] for r in rows):
        rs = [r for r in rows if r["cell_id"] == cid]
        Js = np.array([r["J"] for r in rs], float)
        fin = Js[np.isfinite(Js)]
        with np.errstate(invalid="ignore"):  # inf (diverged) J values are kept on purpose
            q25, q75 = np.percentile(Js, [25, 75])
        out.append({
            "cell_id": cid, "factor": rs[0]["factor"], "value": rs[0]["value"], "arm": rs[0]["arm"],
            "input": rs[0]["input"], "n": len(rs),
            "median_J": float(np.median(Js)), "J_q25": float(q25), "J_q75": float(q75),
            "IQR_J": float(q75 - q25), "median_J_finite": float(np.median(fin)) if fin.size else np.inf,
            "median_conv_5pct": float(np.median([r["conv_5pct"] for r in rs])),
            "median_E_final_rel": float(np.median([r["E_final_rel"] for r in rs])),
            "frac_diverged": float(np.mean([r["diverged"] for r in rs])),
            "stability_margin": rs[0]["stability_margin"],
            "wall_per_sim_s": float(np.mean([r["wall_per_sim_s"] for r in rs])),
        })
    return out


def _pair(rows, first, second, rng, comparison, factor, value, inp):
    a = {r["ic"]: r for r in rows if r["cell_id"] == first}
    b = {r["ic"]: r for r in rows if r["cell_id"] == second}
    ics = sorted(set(a) & set(b))
    Ja = np.array([a[i]["J"] for i in ics], float)
    Jb = np.array([b[i]["J"] for i in ics], float)
    ok = np.isfinite(Ja) & np.isfinite(Jb)
    rel = (Ja[ok] - Jb[ok]) / Jb[ok]
    if rel.size:
        med, lo, hi = bootstrap_median_ci(rel, rng)
        p = paired_wilcoxon(Ja[ok], Jb[ok])
        better = float(np.mean(Ja[ok] < Jb[ok]))
    else:
        med = lo = hi = p = better = float("nan")
    return {"comparison": comparison, "factor": factor, "value": value, "input": inp,
            "first_cell": first, "second_cell": second, "n_pairs": int(ok.sum()),
            "n_first_diverged": int(np.sum(~np.isfinite(Ja))), "n_second_diverged": int(np.sum(~np.isfinite(Jb))),
            "median_rel_diff": med, "ci95_lo": lo, "ci95_hi": hi, "wilcoxon_p": p, "frac_first_better": better}


def paired_table(rows: list[dict], rng: np.random.Generator) -> list[dict]:
    """LEG vs GAUSS and LEG vs BEL, paired by IC, for every matching (factor, value, input).

    rel diff = (J_first - J_second) / J_second, negative = first is better.
    Factors that exist for one arm only (sigma: GAUSS, order: LEG, omega: not BEL) are paired against the
    other arm's default cell.
    """
    cells = {}
    for r in rows:
        cells.setdefault((r["arm"], r["input"], r["factor"], r["value"]), r["cell_id"])
    out = []
    for (arm, inp, factor, value), cid in cells.items():
        if arm == "GAUSS" and factor == "sigma":
            leg = cells.get(("LEG", inp, "default", "default"))
            if leg:
                out.append(_pair(rows, leg, cid, rng, "LEG_vs_GAUSS", factor, value, inp))
        if arm != "LEG":
            continue
        g = cells.get(("GAUSS", inp, factor, value)) or (
            cells.get(("GAUSS", inp, "default", "default")) if factor == "order" else None)
        if g:
            out.append(_pair(rows, cid, g, rng, "LEG_vs_GAUSS", factor, value, inp))
        bel = cells.get(("BEL", "n/a", factor, value)) or (
            cells.get(("BEL", "n/a", "default", "default")) if factor in ("omega", "order") else None)
        if bel:
            out.append(_pair(rows, cid, bel, rng, "LEG_vs_BEL", factor, value, inp))
    return out


# ---------------------------------------------------------------- divergence classification
def recheck_cells(cells: list[dict], summary: list[dict], cfg: dict, factor: int = 4) -> list[dict]:
    """Copies of every cell with any divergence, re-run at dt/factor (same recording interval)."""
    div = {s["cell_id"] for s in summary if s["frac_diverged"] > 0}
    out = []
    for c in cells:
        if c["cell_id"] in div:
            ov = dict(c["overrides"])
            ov["sim.dt"] = float(cfg["sim"]["dt"]) / factor
            ov["sim.record_every"] = int(cfg["sim"]["record_every"]) * factor
            out.append(dict(c, cell_id=c["cell_id"] + f"@dt/{factor}", overrides=ov, parent=c["cell_id"]))
    return out


def classify_divergence(frac: float, frac_recheck: float | None) -> str:
    """none: no divergence; numerical: vanishes at the smaller step; dynamical: persists; mixed: partly."""
    if frac == 0:
        return "none"
    if frac_recheck is None:
        return "unchecked"
    if frac_recheck == 0:
        return "numerical"
    if frac_recheck >= frac:
        return "dynamical"
    return "mixed"
