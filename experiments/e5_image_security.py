"""Stages 9-10: image encryption with the synchronized chaotic keystream (eq 61) and its security metrics.

Stage 9 outputs
  results/tables/image_keys.csv        per key source: same-key vs two-party (sender x2, receiver y2 / xhat2)
  results/tables/image_key_delta.csv   byte mismatch and decrypted PSNR vs an injected key error delta (D8)
  results/tables/image_candidates.csv  entropy of candidate test images vs the paper's 6.9830 (A14)
  results/figures/fig16_image.png      original, encrypted, decrypted (same key / receiver keys)

Key signals are cached in results/cache/ (keyed by config hash); pass --fresh to recompute.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from belsync.config import RESULTS, Run, config_hash, load
from belsync.image_crypto import byte_mismatch, key_signal, keystream, load_image, xor_decrypt, xor_encrypt
from belsync.metrics import entropy, psnr

CACHE = RESULTS / "cache"
PAPER_ENTROPY_PLAIN = 6.9830
# (label, source, arm, ideal): the 4.1 loop under each estimator, the best case fhat = f, and the 4.2 observer
KEY_RUNS = (("LEG", "sync", "LEG", False), ("GAUSS", "sync", "GAUSS", False), ("BEL", "sync", "BEL", False),
            ("ideal", "sync", "LEG", True), ("chua", "chua", None, False))
PAIRS = {"sync": ("lu_x2", "genesio_y2"), "chua": ("chua_x2", "chua_xhat2")}
DELTAS = np.logspace(-13, -3, 21)
CANDIDATES = ("camera", "astronaut", "coins", "chelsea", "coffee", "page", "grass", "gravel", "rocket")


# ---------------------------------------------------------------- key signals (cached)
def _key_job(args):
    label, source, arm, ideal, n = args
    return label, key_signal(load(), n, source=source, ideal=ideal, arm=arm)


def key_signals(cfg, n, fresh=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"key_signals_{config_hash(cfg)}_{n}.npz"
    if path.exists() and not fresh:
        z = np.load(path)
        return {lab: {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(lab + "/")} for lab, *_ in KEY_RUNS}
    with ProcessPoolExecutor() as ex:
        out = dict(ex.map(_key_job, [(lab, src, arm, ideal, n) for lab, src, arm, ideal in KEY_RUNS]))
    np.savez(path, **{f"{lab}/{k}": np.asarray(v) for lab, d in out.items() for k, v in d.items()})
    return out


# ---------------------------------------------------------------- stage 9 tables
def image_rows(P, sigs, cfg):
    im = cfg["image"]
    a, b = im["a"], im["b"]
    rows, dec = [], {}
    for label, source, arm, ideal in KEY_RUNS:
        s = sigs[label]
        sender, receiver = PAIRS[source]
        main = im["key_signal"] if source == "sync" else sender  # A13: the synchronized signal y2
        scen = (("same_key", main, main), ("sender_x2_receiver_y2", sender, receiver))
        for name, enc, decsig in scen:
            Ke, Kd = keystream(s[enc], a, b), keystream(s[decsig], a, b)
            C = xor_encrypt(P, Ke)
            D = xor_decrypt(C, Kd)
            err = np.abs(s[enc] - s[decsig])
            dec[(label, name)] = (C, D)
            rows.append({
                "key_run": label, "source": source, "arm": arm or cfg["chua"]["observer_arm"], "ideal": ideal,
                "scenario": name, "enc_signal": enc, "dec_signal": decsig,
                "rms_key_error": float(np.sqrt(np.mean(err**2))), "max_abs_key_error": float(err.max()),
                "median_abs_key_error_x_a": float(np.median(err) * a),
                "frac_key_error_below_1_over_a": float(np.mean(err * a < 1.0)),
                "mismatch_rate": byte_mismatch(Ke, Kd), "psnr_decrypted": psnr(P, D),
                "entropy_cipher": entropy(C), "diverged": bool(s["diverged"]),
            })
    return rows, dec


def delta_rows(P, sigs, cfg):
    im = cfg["image"]
    a, b = im["a"], im["b"]
    k = sigs["LEG"][im["key_signal"]]
    K = keystream(k, a, b)
    C = xor_encrypt(P, K)
    out = []
    for d in DELTAS:
        K2 = keystream(k + d, a, b)
        out.append({"delta": float(d), "delta_x_a": float(d * a), "mismatch_rate": byte_mismatch(K, K2),
                    "theory_mismatch": float(min(d * a, 1.0)),  # constant shift: floor crosses w.p. d*a
                    "psnr_decrypted": psnr(P, xor_decrypt(C, K2))})
    return out


def candidate_rows(cfg):
    from belsync.config import apply_overrides

    out = []
    for name in CANDIDATES:
        img = load_image(apply_overrides(cfg, {"image.source": name}))
        out.append({"image": name, "size": img.shape[0], "entropy": entropy(img),
                    "diff_vs_paper": entropy(img) - PAPER_ENTROPY_PLAIN, "used": name == cfg["image"]["source"]})
    return out


# ---------------------------------------------------------------- figure 16
def fig16(P, dec, rows, figdir):
    by = {(r["key_run"], r["scenario"]): r for r in rows}
    C, D = dec[("LEG", "same_key")]
    panels = [(P, "original (A14: camera 256x256)"), (C, "encrypted, key = Genesio y2 (A13)"),
              (D, "decrypted, same keystream")]
    for lab, title in (("LEG", "receiver key y2, LEG sync"), ("chua", "receiver key xhat2, Chua observer"),
                       ("ideal", "receiver key y2, ideal sync (fhat = f)")):
        r = by[(lab, "sender_x2_receiver_y2")]
        p = r["psnr_decrypted"]
        panels.append((dec[(lab, "sender_x2_receiver_y2")][1],
                       f"{title}\nbyte mismatch {100 * r['mismatch_rate']:.2f}%, PSNR "
                       + ("inf" if np.isinf(p) else f"{p:.1f} dB")))
    fig, axes = plt.subplots(2, 3, figsize=(11, 8.6), layout="constrained")
    for ax, (img, title) in zip(axes.ravel(), panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(title, fontsize=8)
        ax.axis("off")
    fig.suptitle("Fig 16 (replication): XOR image cipher with keystream floor(1.25e8 k + 539) mod 256\n"
                 "top: sender and receiver share one keystream; bottom: sender uses the drive x2, "
                 "receiver its synchronized estimate", fontsize=10)
    fig.savefig(figdir / "fig16_image.png", dpi=130)
    plt.close(fig)


def _write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for x in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in x.items()})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true", help="recompute cached key signals")
    args = ap.parse_args(argv)
    cfg = load()
    rec = Run.start("e5_image_security", cfg)
    P = load_image(cfg)
    sigs = key_signals(cfg, P.size, fresh=args.fresh)
    tables, figdir = RESULTS / "tables", RESULTS / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)
    rows, dec = image_rows(P, sigs, cfg)
    _write(tables / "image_keys.csv", rows)
    dr = delta_rows(P, sigs, cfg)
    _write(tables / "image_key_delta.csv", dr)
    cr = candidate_rows(cfg)
    _write(tables / "image_candidates.csv", cr)
    fig16(P, dec, rows, figdir)
    rec.results = {f"{r['key_run']}/{r['scenario']}": {"mismatch": r["mismatch_rate"], "psnr": r["psnr_decrypted"],
                                                       "entropy_cipher": r["entropy_cipher"]} for r in rows}
    rec.results["entropy_plain"] = entropy(P)
    print(rec.finish())
    for tab in (rows, dr, cr):
        for x in tab:
            print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in x.items()})


if __name__ == "__main__":
    main()
