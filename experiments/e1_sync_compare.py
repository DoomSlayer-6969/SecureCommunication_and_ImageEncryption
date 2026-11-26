"""Stage 5: Lü -> Genesio synchronization under the frozen config (paper section 4.1, Figs 6-11).

Outputs
  results/tables/sync_J.csv         J, convergence times (1/5/10 %), max|u|, f-fhat correlation per arm x input
  results/figures/fig06-08_state_x{i}.png   x_i vs y_i (all arms, time input) with 0-0.6 s inset
  results/figures/fig09-11_error_e{i}.png   e_i for every arm x input with 0-0.6 s inset
  results/figures/fig_sync_fhat.png         f_i vs fhat_i (GAUSS, LEG; time input)
  results/figures/fig_sync_weights.png      ||V - W|| per channel over time
"""
import csv
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from belsync.config import RESULTS, Run, load
from belsync.metrics import J, convergence_time
from belsync.sync import simulate_sync

ARMS = [("BEL", "time"), ("GAUSS", "time"), ("LEG", "time"), ("GAUSS", "state"), ("LEG", "state")]
PAPER = {"BEL": {"J": 0.226, "conv": 0.6}, "LEG": {"J": 0.1661, "conv": 0.03}}
# Reference categorical palette (dataviz skill), fixed per arm; input mode = line style.
COLOR = {"BEL": "#257de0", "GAUSS": "#f47230", "LEG": "#00b894"}
DRIVE = "#191919"
STYLE = {"time": "-", "state": "--"}
INSET_T = 0.6


def label(arm, mode):
    return "BEL" if arm == "BEL" else f"{arm} ({mode})"


def run(args):
    arm, mode = args
    r = simulate_sync(load(), arm, mode)
    keep = ("t", "X", "Y", "E", "f", "fhat", "u", "V", "W", "diverged")
    return (arm, mode), {k: r[k] for k in keep}


def summarize(cfg, runs):
    m = cfg["metrics"]
    rows = []
    for (arm, mode), r in runs.items():
        t, E = r["t"], r["E"]
        last = t >= 5.0
        corr = [np.corrcoef(r["f"][last, i], r["fhat"][last, i])[0, 1] for i in range(3)]
        n0 = np.linalg.norm(E[0])
        rows.append({
            "arm": arm,
            "input": "n/a" if arm == "BEL" else mode,
            "J": J(t, E, T=m["J_T"]),
            "J_paper": PAPER.get(arm, {}).get("J", ""),
            "conv_1pct": convergence_time(t, E, 0.01, m["conv_hold"]),
            "conv_5pct": convergence_time(t, E, 0.05, m["conv_hold"]),
            "conv_10pct": convergence_time(t, E, 0.10, m["conv_hold"]),
            "conv_paper": PAPER.get(arm, {}).get("conv", ""),
            "max_abs_u": float(np.nanmax(np.abs(r["u"]))),
            "E_final_rel": float(np.linalg.norm(E[-1]) / n0),
            "corr_f_fhat_min": float(np.min(corr)),
            "corr_f_fhat_mean": float(np.mean(corr)),
            "weight_norm_final": float(np.linalg.norm(r["V"][-1] - r["W"][-1])),
            "diverged": r["diverged"],
        })
    j_bel = next(x["J"] for x in rows if x["arm"] == "BEL")
    for x in rows:
        x["rel_change_vs_BEL"] = (x["J"] - j_bel) / j_bel
        g = next((y["J"] for y in rows if y["arm"] == "GAUSS" and y["input"] == x["input"]), None)
        x["rel_change_vs_GAUSS_same_input"] = (x["J"] - g) / g if g else ""
    return rows


def write_table(rows, path):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for x in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in x.items()})


def _style(ax):
    ax.grid(True, lw=0.4, color="#dddddd")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _main_and_zoom():
    """Main 0-10 s panel plus a separate 0-0.6 s zoom panel (the paper's inset, without occluding data)."""
    fig, (ax, ins) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [3, 1.2]})
    ins.set_xlim(0, INSET_T)
    ins.set_title(f"zoom 0–{INSET_T} s", fontsize=9)
    ins.set_xlabel("t (s)")
    _style(ins)
    return fig, ax, ins


def fig_states(runs, figdir):
    for i in range(3):
        fig, ax, ins = _main_and_zoom()
        base = runs[("LEG", "time")]
        for a in (ax, ins):
            a.plot(base["t"], base["X"][:, i], color=DRIVE, lw=2.4, alpha=0.35, label=f"drive x{i+1} (Lü)")
            for arm in ("BEL", "GAUSS", "LEG"):
                r = runs[(arm, "time")]
                a.plot(r["t"], r["Y"][:, i], color=COLOR[arm], lw=1.0, label=f"y{i+1}, {label(arm, 'time')}")
        m = base["t"] <= INSET_T
        vals = np.concatenate([base["X"][m, i]] + [runs[(a, "time")]["Y"][m, i] for a in ("BEL", "GAUSS", "LEG")])
        pad = 0.05 * (vals.max() - vals.min() + 1e-9)
        ins.set_ylim(vals.min() - pad, vals.max() + pad)
        ax.set_xlabel("t (s)")
        ax.set_ylabel(f"x{i+1}, y{i+1}")
        ax.set_title(f"Fig {6+i} (replication): drive x{i+1} vs response y{i+1}, frozen config", fontsize=10)
        ax.legend(loc="lower left", fontsize=7, frameon=False, ncol=2)
        _style(ax)
        fig.tight_layout()
        fig.savefig(figdir / f"fig{6+i:02d}_state_x{i+1}.png", dpi=140)
        plt.close(fig)


def fig_errors(runs, figdir):
    for i in range(3):
        fig, ax, ins = _main_and_zoom()
        for (arm, mode), r in runs.items():
            for a in (ax, ins):
                a.plot(r["t"], r["E"][:, i], color=COLOR[arm], ls=STYLE[mode], lw=1.0, label=label(arm, mode))
        m = runs[("BEL", "time")]["t"] <= INSET_T
        vals = np.concatenate([r["E"][m, i] for r in runs.values()])
        pad = 0.05 * (vals.max() - vals.min() + 1e-9)
        ins.set_ylim(vals.min() - pad, vals.max() + pad)
        ax.axhline(0, color="#999999", lw=0.5)
        ax.set_xlabel("t (s)")
        ax.set_ylabel(f"e{i+1} = y{i+1} - x{i+1}")
        ax.set_title(f"Fig {9+i} (replication): synchronization error e{i+1}", fontsize=10)
        ax.legend(loc="lower left", fontsize=7, frameon=False, ncol=3)
        _style(ax)
        fig.tight_layout()
        fig.savefig(figdir / f"fig{9+i:02d}_error_e{i+1}.png", dpi=140)
        plt.close(fig)


def fig_fhat(runs, figdir):
    fig, axes = plt.subplots(3, 2, figsize=(11, 7), sharex=True)
    for col, arm in enumerate(("GAUSS", "LEG")):
        r = runs[(arm, "time")]
        for i in range(3):
            ax = axes[i, col]
            ax.plot(r["t"], r["f"][:, i], color=DRIVE, lw=1.6, alpha=0.4, label=f"f{i+1} (true)")
            ax.plot(r["t"], r["fhat"][:, i], color=COLOR[arm], lw=1.0, label=f"f̂{i+1}, {arm}")
            ax.set_ylabel(f"channel {i+1}")
            ax.legend(loc="upper right", fontsize=7, frameon=False)
            _style(ax)
        axes[0, col].set_title(f"{arm} (time input): lumped uncertainty f vs estimate f̂", fontsize=10)
        axes[2, col].set_xlabel("t (s)")
    fig.tight_layout()
    fig.savefig(figdir / "fig_sync_fhat.png", dpi=130)
    plt.close(fig)


def fig_weights(runs, figdir):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharex=True)
    for i in range(3):
        ax = axes[i]
        for (arm, mode), r in runs.items():
            ax.plot(r["t"], np.linalg.norm(r["V"][:, i] - r["W"][:, i], axis=1), color=COLOR[arm],
                    ls=STYLE[mode], lw=1.0, label=label(arm, mode))
        ax.set_title(f"‖V{i+1} − W{i+1}‖ (channel {i+1})", fontsize=10)
        ax.set_xlabel("t (s)")
        _style(ax)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(figdir / "fig_sync_weights.png", dpi=130)
    plt.close(fig)


def main():
    cfg = load()
    rec = Run.start("e1_sync_compare", cfg)
    with ProcessPoolExecutor() as ex:
        runs = dict(ex.map(run, ARMS))
    rows = summarize(cfg, runs)
    tables, figdir = RESULTS / "tables", RESULTS / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)
    write_table(rows, tables / "sync_J.csv")
    fig_states(runs, figdir)
    fig_errors(runs, figdir)
    fig_fhat(runs, figdir)
    fig_weights(runs, figdir)
    rec.results = {f"{x['arm']}/{x['input']}": {k: x[k] for k in ("J", "conv_5pct", "corr_f_fhat_mean")} for x in rows}
    print(rec.finish())
    for x in rows:
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in x.items()})


if __name__ == "__main__":
    main()
