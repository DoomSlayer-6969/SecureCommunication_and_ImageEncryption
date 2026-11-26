"""Stage 8: encrypted communication with the n-shift cipher over the Chua observer channel (Fig 15).

Outputs
  results/tables/encrypted_comm.csv      adaptation x disturbance x gamma (+ strict-mode and state-input rows)
  results/tables/encrypted_n_sweep.csv   decryption RMS vs n, exact post hoc from e (m_hat - m = wrap(e1 + n e2))
  results/tables/encrypted_poles.csv     analytic |G1|, |G2| and predicted decryption error vs observer pole speed
  results/figures/fig15_encrypted.png    m, En, m_hat, key error (oracle with d = cos t, and d = 0), and the
                                         plaintext read straight off the carrier, m_leak = wrap(h - n x2)

Finding checked here: the injection L*En(t) slides the transmitter onto the cipher's wrap seam m + n x2 = h
(mod 2h), so x2 = (h - m)/n carries the plaintext and En chatters between -h and +h.
"""
import csv
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from belsync.cipher import wrap
from belsync.config import RESULTS, Run, apply_overrides, load
from belsync.observer import ADAPTATIONS, disturbance_response, simulate_encrypted

KEEP = ("t", "m", "En", "En_hat", "m_hat", "X", "Xhat", "e", "key_in_domain", "diverged")
N_SWEEP = (1, 2, 5, 10, 30)
POLE_SCALES = (0.25, 0.5, 1, 2, 5, 10, 100)


def job(args):
    adaptation, disturbance, gamma, mode, input_mode, dt_div = args
    base = load()
    dt = base["sim"]["dt"] / dt_div
    cfg = apply_overrides(base, {"cipher.mode": mode, "sim.dt": dt,
                                 "sim.record_every": int(base["sim"]["record_every"]) * dt_div})
    r = simulate_encrypted(cfg, adaptation=adaptation, disturbance=disturbance, gamma=gamma,
                           input_mode=input_mode)
    return args, {k: r[k] for k in KEEP}


def jobs():
    out = [(ad, dist, g, "modular", None, 1) for ad in ADAPTATIONS for dist in (True, False)
           for g in ("alt", "printed")]
    out += [("oracle", True, "alt", "strict", None, 1), ("oracle", True, "alt", "modular", "state", 1),
            ("oracle", True, "alt", "modular", None, 4), ("none", False, "alt", "modular", None, 4)]
    return out


def leak(r, cfg):
    """Plaintext read off the true transmitter state: m_leak = wrap(h - n x2) (eavesdropper upper bound)."""
    h, n = cfg["cipher"]["h"], cfg["cipher"]["n"]
    return wrap(h - n * r["X"][:, 1], h)


def _rms(x):
    return float(np.sqrt(np.nanmean(np.asarray(x) ** 2)))


def row(args, r, cfg):
    adaptation, disturbance, gamma, mode, input_mode, dt_div = args
    h = cfg["cipher"]["h"]
    k = r["t"] >= 1.0
    err = wrap(r["m_hat"][k] - r["m"][k], h)
    return {
        "adaptation": adaptation, "disturbance": disturbance, "gamma": gamma, "mode": mode,
        "input": input_mode or cfg["chua"]["observer_input"], "dt": cfg["sim"]["dt"] / dt_div,
        "rms_1_10": _rms(err),
        "rms_rel_to_amp": _rms(err) / cfg["cipher"]["message_amp"],
        "max_err_1_10": float(np.nanmax(np.abs(err))),
        "rms_cipher_text_err": _rms(r["En_hat"][k] - r["En"][k]),
        "rms_e1": _rms(r["e"][k, 0]), "rms_e2": _rms(r["e"][k, 1]),
        "n_rms_e2": cfg["cipher"]["n"] * _rms(r["e"][k, 1]),
        "frac_key_out_of_range": float(1.0 - np.mean(r["key_in_domain"])),
        "max_abs_x2": float(np.nanmax(np.abs(r["X"][:, 1]))),
        "max_abs_X": float(np.nanmax(np.abs(r["X"]))),
        "frac_En_saturated": float(np.mean(np.abs(r["En"][k]) > 0.95 * h)),
        "corr_m_x2": float(np.corrcoef(r["m"][k], r["X"][k, 1])[0, 1]),
        "rms_leak": _rms(wrap(leak(r, cfg)[k] - r["m"][k], h)),
        "diverged": r["diverged"],
    }


def n_sweep(runs, cfg):
    h = cfg["cipher"]["h"]
    out = []
    for (ad, dist, g, mode, inp, dt_div), r in runs.items():
        if g != "alt" or mode != "modular" or inp is not None or dt_div != 1:
            continue
        k = r["t"] >= 1.0
        for n in N_SWEEP:
            err = wrap(r["e"][k, 0] + n * r["e"][k, 1], h)
            out.append({"adaptation": ad, "disturbance": dist, "n": n, "rms_1_10": _rms(err)})
    return out


def pole_table(cfg):
    base = np.asarray(cfg["chua"]["observer_poles"], float)
    n, h = cfg["cipher"]["n"], cfg["cipher"]["h"]
    out = []
    for s in POLE_SCALES:
        G = disturbance_response(cfg, poles=s * base)
        amp = abs(G[0] + n * G[1])
        out.append({"pole_scale": float(s), "poles": " ".join(f"{p:g}" for p in s * base),
                    "abs_G1": float(abs(G[0])), "abs_G2": float(abs(G[1])), "abs_G3": float(abs(G[2])),
                    "decrypt_err_amp": float(amp), "exceeds_h": bool(amp > h),
                    "max_d_for_1pct": float(0.01 * cfg["cipher"]["message_amp"] / amp)})
    return out


def _style(ax):
    ax.grid(True, lw=0.4, color="#dddddd")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig15(runs, cfg, figdir):
    on = runs[("oracle", True, "alt", "modular", None, 1)]
    off = runs[("oracle", False, "alt", "modular", None, 1)]
    h = cfg["cipher"]["h"]
    fig, axes = plt.subplots(5, 1, figsize=(10, 11), sharex=True)
    ax = axes[0]
    ax.plot(on["t"], on["En"], color="#7a5cff", lw=0.4, alpha=0.6, label="En(t) cipher text (n = 30)")
    ax.plot(on["t"], on["m"], color="#191919", lw=1.6, label="m(t) plaintext", zorder=3)
    sat = np.mean(np.abs(on["En"][on["t"] >= 1.0]) > 0.95 * h)
    ax.text(0.01, 0.04, f"En chatters between -h and +h: |En| > 0.95h on {100 * sat:.1f}% of samples (t >= 1 s)",
            transform=ax.transAxes, fontsize=7, bbox=dict(fc="white", ec="none", alpha=0.85))
    ax.set_ylabel("transmitted")
    ax.legend(loc="upper right", fontsize=7, frameon=False)
    ax = axes[1]
    ax.plot(off["t"], off["m"], color="#191919", lw=2.2, alpha=0.3, label="m(t)")
    ax.plot(off["t"], off["m_hat"], color="#257de0", lw=0.9, label="m_hat(t), d = 0")
    ax.set_ylabel("decrypted\nno disturbance")
    ax.legend(loc="upper right", fontsize=7, frameon=False)
    ax = axes[2]
    ax.plot(on["t"], on["m"], color="#191919", lw=2.2, alpha=0.3, label="m(t)")
    ax.plot(on["t"], on["m_hat"], color="#f47230", lw=0.6, label="m_hat(t), d = cos t")
    ax.set_ylabel("decrypted\nd = cos t")
    ax.legend(loc="upper right", fontsize=7, frameon=False)
    ax = axes[3]
    n = cfg["cipher"]["n"]
    ax.plot(on["t"], on["e"][:, 1], color="#f47230", lw=0.9, label="key error e2 = x2 - xhat2, d = cos t")
    ax.plot(on["t"], -np.cos(on["t"]) / cfg["chua"]["alpha"], color="#191919", ls=":", lw=1,
            label="-d(t)/alpha (fast-observer limit)")
    ax.plot(off["t"], off["e"][:, 1], color="#257de0", lw=0.9, label="e2, d = 0")
    ax.axhline(h / n, color="#999999", lw=0.6, ls="--")
    ax.axhline(-h / n, color="#999999", lw=0.6, ls="--", label="+-h/n (key error that wraps the whole range)")
    ax.set_ylim(-0.3, 0.3)
    ax.set_ylabel("key error")
    ax.legend(loc="upper right", fontsize=7, frameon=False)
    ax = axes[4]
    ax.plot(on["t"], on["m"], color="#191919", lw=2.2, alpha=0.3, label="m(t)")
    ax.plot(on["t"], leak(on, cfg), color="#d63031", lw=0.8, label="wrap(h - n x2(t)): no key needed")
    ax.set_ylabel("plaintext in\ncarrier x2")
    ax.set_xlabel("t (s)")
    ax.legend(loc="upper right", fontsize=7, frameon=False)
    for a in axes:
        _style(a)
    axes[0].set_title("Fig 15 (replication): n-shift encrypted channel, oracle LEG observer, gamma = 0.0385",
                      fontsize=10)
    fig.tight_layout()
    fig.savefig(figdir / "fig15_encrypted.png", dpi=130)
    plt.close(fig)


def _write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for x in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in x.items()})


def main():
    cfg = load()
    rec = Run.start("e4_encrypted_comm", cfg)
    with ProcessPoolExecutor() as ex:
        runs = dict(ex.map(job, jobs()))
    rows = [row(a, r, cfg) for a, r in runs.items()]
    tables, figdir = RESULTS / "tables", RESULTS / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)
    _write(tables / "encrypted_comm.csv", rows)
    ns = n_sweep(runs, cfg)
    _write(tables / "encrypted_n_sweep.csv", ns)
    pt = pole_table(cfg)
    _write(tables / "encrypted_poles.csv", pt)
    fig15(runs, cfg, figdir)
    rec.results = {f"{x['adaptation']}/{x['disturbance']}/{x['gamma']}/{x['mode']}/{x['input']}": x["rms_1_10"]
                   for x in rows}
    print(rec.finish())
    for tab in (rows, ns, pt):
        for x in tab:
            print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in x.items()})


if __name__ == "__main__":
    main()
