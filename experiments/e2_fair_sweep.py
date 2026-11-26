"""Stage 6: fair Gaussian vs Legendre vs plain-BEL comparison (one factor at a time, 20 attractor ICs).

Outputs
  results/tables/sweep_ics.csv            the 20 (X0, Y0) pairs
  results/tables/fair_sweep.csv           one row per (cell, IC); diverged runs flagged, J = inf
  results/tables/fair_sweep_summary.csv   per cell: median J, IQR, median t_conv(5%), frac diverged, wall time
  results/tables/fair_sweep_paired.csv    LEG vs GAUSS and LEG vs BEL: median rel diff, bootstrap 95% CI, Wilcoxon p
  results/figures/sweep_<factor>.png      median J (IQR band) vs factor level, one line per arm x input, log-y
  results/figures/sweep_paired.png        forest plot of paired relative differences
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from belsync.config import RESULTS, Run, load, make_rng
from belsync.sweep import (ARM_INPUTS, LEVELS, build_cells, classify_divergence, paired_table, recheck_cells,
                           run_sweep, sample_attractor_ics, summarize_cells)

COLOR = {"BEL": "#257de0", "GAUSS": "#f47230", "LEG": "#00b894"}
STYLE = {"n/a": "-", "time": "-", "state": "--"}
MARK = {"n/a": "o", "time": "o", "state": "s"}
IC_SEED_OFFSET = 6
BOOT_SEED_OFFSET = 66


def fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (float, np.floating)):
        return "inf" if np.isinf(v) else ("nan" if np.isnan(v) else f"{v:.6g}")
    return v


def write_csv(rows, path):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(v) for k, v in r.items()})


def default_levels(cfg):
    return {"q": cfg["control"]["q"], "poles": cfg["control"]["poles"][0], "omega": cfg["basis"]["omega"],
            "sigma": cfg["basis"]["gauss_sigma"], "order": cfg["basis"]["legendre_order"],
            "beta": cfg["bel"]["beta"], "use_ur": True}


def _style(ax):
    ax.grid(True, lw=0.4, color="#dddddd")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_factor(factor, summary, cfg, figdir):
    dflt = default_levels(cfg)
    by = {(s["arm"], s["input"], s["factor"], s["value"]): s for s in summary}
    fig, ax = plt.subplots(figsize=(7, 4))
    cat = factor == "use_ur"
    for arm, inp in ARM_INPUTS:
        pts = [(dflt[factor], by[(arm, inp, "default", "default")])]
        for v in LEVELS[factor][1]:
            lab = str(v) if isinstance(v, bool) else (f"{v[0]:g}" if isinstance(v, list) else f"{v:g}")
            if (arm, inp, factor, lab) in by:
                pts.append((v[0] if isinstance(v, list) else v, by[(arm, inp, factor, lab)]))
        name = "BEL" if arm == "BEL" else f"{arm} ({inp})"
        if len(pts) == 1:  # factor does not apply: show this arm's default as a reference line
            ax.axhline(pts[0][1]["median_J"], color=COLOR[arm], ls=":", lw=1.0, label=f"{name}, default (n/a)")
            continue
        pts.sort(key=lambda p: (not p[0]) if cat else p[0])
        xs = np.arange(len(pts)) if cat else np.array([p[0] for p in pts], float)
        med = np.array([p[1]["median_J"] for p in pts])
        lo = np.array([p[1]["J_q25"] for p in pts])
        hi = np.array([p[1]["J_q75"] for p in pts])
        fin = np.isfinite(med)
        ax.plot(xs[fin], med[fin], color=COLOR[arm], ls=STYLE[inp], marker=MARK[inp], ms=5, lw=1.4, label=name)
        band = fin & np.isfinite(lo) & np.isfinite(hi)
        ax.fill_between(xs[band], lo[band], hi[band], color=COLOR[arm], alpha=0.12, lw=0)
        for x, p in zip(xs, pts):
            if p[1]["frac_diverged"] > 0:
                ax.annotate(f"{p[1]['frac_diverged']:.0%} div.", (x, np.nanmax(med[fin]) if fin.any() else 1),
                            fontsize=7, color=COLOR[arm], xytext=(0, 6), textcoords="offset points", ha="center")
    ax.set_yscale("log")
    if cat:
        ax.set_xticks([0, 1], ["use_ur = True (default)", "use_ur = False"])
    else:
        if factor in ("q", "beta", "omega"):
            ax.set_xscale("log")
        ax.axvline(dflt[factor], color="#999999", lw=0.8, ls=":")
        ax.set_xlabel(f"{factor}  (dotted = frozen default {dflt[factor]:g})")
    ax.set_ylabel("J  (median over 20 ICs, IQR band)")
    ax.set_title(f"Fair sweep: J vs {factor}", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(figdir / f"sweep_{factor}.png", dpi=130)
    plt.close(fig)


def fig_paired(paired, figdir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 9), sharey=False)
    for ax, comp, title in ((axes[0], "LEG_vs_GAUSS", "LEG vs GAUSS"), (axes[1], "LEG_vs_BEL", "LEG vs BEL")):
        rs = [r for r in paired if r["comparison"] == comp]
        rs.sort(key=lambda r: (r["factor"] != "default", r["factor"], r["value"], r["input"]))
        y = np.arange(len(rs))[::-1]
        for yi, r in zip(y, rs):
            if r["n_pairs"] == 0:
                ax.annotate(f"no finite pairs: diverged LEG {r['n_first_diverged']}/20, other {r['n_second_diverged']}/20",
                            (0.02, yi), xycoords=ax.get_yaxis_transform(), fontsize=7, color="#666666",
                            ha="left", va="center")
                continue
            m, lo, hi = 100 * r["median_rel_diff"], 100 * r["ci95_lo"], 100 * r["ci95_hi"]
            col = "#191919" if r["wilcoxon_p"] < 0.05 else "#9c9c9c"
            ax.plot([lo, hi], [yi, yi], color=col, lw=1.4)
            ax.plot(m, yi, marker=MARK[r["input"]], color=col, ms=5)
            if r["n_pairs"] < 20:
                ax.annotate(f"n={r['n_pairs']}", (hi, yi), fontsize=6, color="#666666", xytext=(4, 0),
                            textcoords="offset points", va="center")
        ax.axvline(0, color="#666666", lw=0.8)
        ax.set_yticks(y, [f"{r['factor']}={r['value']} [{r['input']}]" for r in rs], fontsize=7)
        ax.set_xlabel("median rel. diff. in J, %  (< 0: LEG better; bar: bootstrap 95% CI)")
        ax.set_title(f"{title} (paired over 20 ICs; black: Wilcoxon p<0.05, gray: n.s.)", fontsize=9)
        if comp == "LEG_vs_BEL":
            ax.set_xscale("symlog", linthresh=10)
        _style(ax)
    fig.tight_layout()
    fig.savefig(figdir / "sweep_paired.png", dpi=130)
    plt.close(fig)


def read_csv(path):
    """Read a table written by write_csv back with numeric/bool types (for --replot)."""
    def conv(v):
        if v in ("True", "False"):
            return v == "True"
        try:
            return float(v)
        except ValueError:
            return v
    with open(path) as fh:
        rows = [{k: conv(v) for k, v in r.items()} for r in csv.DictReader(fh)]
    for r in rows:  # labels stay strings
        for k in ("value", "cell_id", "first_cell", "second_cell"):
            if k in r and not isinstance(r[k], str):
                r[k] = f"{r[k]:g}" if isinstance(r[k], float) else str(r[k])
        for k in ("n_pairs", "n_first_diverged", "n_second_diverged"):
            if k in r:
                r[k] = int(r[k])
    return rows


def plot_all(cfg, summary, paired, figdir):
    for factor in LEVELS:
        fig_factor(factor, summary, cfg, figdir)
    fig_paired(paired, figdir)


def main():
    import sys

    cfg = load()
    if "--replot" in sys.argv:
        t = RESULTS / "tables"
        plot_all(cfg, read_csv(t / "fair_sweep_summary.csv"), read_csv(t / "fair_sweep_paired.csv"),
                 RESULTS / "figures")
        return
    rec = Run.start("e2_fair_sweep", cfg)
    tables, figdir = RESULTS / "tables", RESULTS / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)

    n = int(cfg["ic"]["n_random"])
    X0s, Y0s = sample_attractor_ics(cfg, n, make_rng(cfg, IC_SEED_OFFSET))
    write_csv([{"ic": i, **{f"X0_{k}": X0s[i, k] for k in range(3)}, **{f"Y0_{k}": Y0s[i, k] for k in range(3)},
                "E0_norm": float(np.linalg.norm(Y0s[i] - X0s[i]))} for i in range(n)], tables / "sweep_ics.csv")

    cells = build_cells(cfg)
    print(f"{len(cells)} cells x {n} ICs = {len(cells) * n} runs")
    rows = run_sweep(cfg, cells, X0s, Y0s)
    summary = summarize_cells(rows)
    # Diverged cells: re-run at dt/4 to separate numerical (RK4 step) from dynamical (controller) divergence.
    rc = recheck_cells(cells, summary, cfg)
    rc_sum = {c["parent"]: s for c, s in zip(rc, summarize_cells(run_sweep(cfg, rc, X0s, Y0s)))} if rc else {}
    for s in summary:
        r = rc_sum.get(s["cell_id"])
        s["frac_diverged_dt_quarter"] = r["frac_diverged"] if r else (0.0 if s["frac_diverged"] == 0 else np.nan)
        s["median_J_dt_quarter"] = r["median_J"] if r else np.nan
        s["divergence_kind"] = classify_divergence(s["frac_diverged"], r["frac_diverged"] if r else None)
    paired = paired_table(rows, make_rng(cfg, BOOT_SEED_OFFSET))
    write_csv(rows, tables / "fair_sweep.csv")
    write_csv(summary, tables / "fair_sweep_summary.csv")
    write_csv(paired, tables / "fair_sweep_paired.csv")
    plot_all(cfg, summary, paired, figdir)

    rec.results = {"n_cells": len(cells), "n_runs": len(rows),
                   "n_diverged": int(sum(r["diverged"] for r in rows)),
                   "divergence_kinds": {s["cell_id"]: s["divergence_kind"] for s in summary
                                        if s["divergence_kind"] != "none"},
                   "default_LEG_vs_GAUSS": [{k: r[k] for k in ("input", "median_rel_diff", "ci95_lo", "ci95_hi",
                                                                "wilcoxon_p")}
                                            for r in paired if r["comparison"] == "LEG_vs_GAUSS"
                                            and r["factor"] == "default"]}
    print(rec.finish())


if __name__ == "__main__":
    main()
