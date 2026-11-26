"""Stage 7: observer-based secure communication with a Chua transmitter (paper section 4.2, Figs 12-14).

Outputs
  results/tables/comm_rms.csv                 message x adaptation x gamma x amplitude (+ arm rows for oracle)
  results/figures/fig12_sine.png              m vs m_r, three adaptation variants
  results/figures/fig13_multifreq.png         same, with zoom panels around t = 3 and t = 7
  results/figures/fig14_square.png            same
  results/figures/fig_transmitter_growth.png  max|X(t)| for unit vs 0.01 amplitude messages
"""
import csv
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from belsync.config import RESULTS, Run, apply_overrides, load
from belsync.observer import ADAPTATIONS, MESSAGES, simulate_observer

VAR_COLOR = {"oracle": "#00b894", "innovation": "#f47230", "none": "#257de0"}
MSG_INK = "#191919"
KEEP = ("t", "m", "m_r", "X", "e", "fhat", "ur", "diverged")


def job(args):
    message, adaptation, gamma, amp, arm = args
    cfg = apply_overrides(load(), {"chua.message_amp": amp})
    r = simulate_observer(cfg, message, adaptation, arm=arm, gamma=gamma)
    return args, {k: r[k] for k in KEEP}


def jobs():
    out = []
    for message in MESSAGES:
        for adaptation in ADAPTATIONS:
            for gamma in ("alt", "printed"):
                for amp in (1.0, 0.01):
                    out.append((message, adaptation, gamma, amp, None))
        for arm in ("GAUSS", "BEL"):
            out.append((message, "oracle", "alt", 1.0, arm))
    return out


def row(args, r, cfg):
    message, adaptation, gamma, amp, arm = args
    k = r["t"] >= 1.0
    err = r["m_r"][k] - r["m"][k]
    return {
        "message": message, "adaptation": adaptation, "gamma": gamma, "message_amp": amp,
        "arm": arm or cfg["chua"]["observer_arm"],
        "rms_1_10": float(np.sqrt(np.mean(err**2))),
        "rms_rel_to_amp": float(np.sqrt(np.mean(err**2)) / amp),
        "max_err_1_10": float(np.max(np.abs(err))),
        "max_abs_X": float(np.nanmax(np.abs(r["X"]))),
        "x2_min": float(np.nanmin(r["X"][:, 1])), "x2_max": float(np.nanmax(r["X"][:, 1])),
        "transmitter_bounded_10": bool(np.nanmax(np.abs(r["X"])) < 10.0),
        "diverged": r["diverged"],
    }


def _style(ax):
    ax.grid(True, lw=0.4, color="#dddddd")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_message(name, runs, figdir, fignum, zooms=()):
    ncol = 1 + len(zooms)
    fig, axes = plt.subplots(3, ncol, figsize=(4.2 * ncol + 4, 7.5), squeeze=False,
                             gridspec_kw={"width_ratios": [3] + [1.3] * len(zooms)})
    for i, ad in enumerate(ADAPTATIONS):
        r = runs[(name, ad, "alt", 1.0, None)]
        k = r["t"] >= 1.0
        rms = np.sqrt(np.mean((r["m_r"][k] - r["m"][k]) ** 2))
        for j in range(ncol):
            ax = axes[i, j]
            ax.plot(r["t"], r["m"], color=MSG_INK, lw=2.2, alpha=0.3, label="m(t) sent")
            ax.plot(r["t"], r["m_r"], color=VAR_COLOR[ad], lw=0.9, label=f"m_r(t), {ad}")
            if j > 0:
                c = zooms[j - 1]
                ax.set_xlim(c - 0.15, c + 0.15)
                ax.set_title(f"zoom t = {c:g}", fontsize=8)
            _style(ax)
        axes[i, 0].set_ylabel(f"{ad}\nRMS[1,10] = {rms:.2g}", fontsize=8)
        axes[i, 0].legend(loc="upper right", fontsize=7, frameon=False)
    for j in range(ncol):
        axes[-1, j].set_xlabel("t (s)")
    axes[0, 0].set_title(f"Fig {fignum} (replication): {name} message, sent vs recovered (gamma = 0.0385, d = cos t)",
                         fontsize=10)
    fig.tight_layout()
    fig.savefig(figdir / f"fig{fignum}_{name}.png", dpi=130)
    plt.close(fig)


def fig_growth(runs, figdir):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    colors = {"sine": "#257de0", "multifreq": "#00b894", "square": "#f47230"}
    for name in MESSAGES:
        for amp, ls in ((1.0, "-"), (0.01, ":")):
            r = runs[(name, "none", "alt", amp, None)]
            ax.plot(r["t"], np.abs(r["X"]).max(axis=1), color=colors[name], ls=ls, lw=1.1,
                    label=f"{name}, amplitude {amp:g}")
    ax.set_yscale("log")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("max_i |X_i(t)|  (transmitter)")
    ax.set_title("Chua transmitter driven by L·m(t): unit-amplitude messages leave the attractor", fontsize=10)
    ax.legend(fontsize=7, frameon=False, ncol=2)
    _style(ax)
    fig.tight_layout()
    fig.savefig(figdir / "fig_transmitter_growth.png", dpi=130)
    plt.close(fig)


def main():
    cfg = load()
    rec = Run.start("e3_secure_comm", cfg)
    with ProcessPoolExecutor() as ex:
        runs = dict(ex.map(job, jobs()))
    rows = [row(a, r, cfg) for a, r in runs.items()]
    tables, figdir = RESULTS / "tables", RESULTS / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)
    with open(tables / "comm_rms.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for x in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in x.items()})
    fig_message("sine", runs, figdir, 12)
    fig_message("multifreq", runs, figdir, 13, zooms=(3.0, 7.0))
    fig_message("square", runs, figdir, 14)
    fig_growth(runs, figdir)
    rec.results = {f"{x['message']}/{x['adaptation']}/{x['gamma']}/{x['message_amp']}/{x['arm']}": x["rms_1_10"]
                   for x in rows}
    print(rec.finish())
    for x in rows:
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in x.items()})


if __name__ == "__main__":
    main()
