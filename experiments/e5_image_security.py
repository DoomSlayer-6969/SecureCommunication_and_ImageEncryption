"""Stages 9-10: image encryption with the synchronized chaotic keystream (eq 61) and its security metrics.

Stage 9 outputs
  results/tables/image_keys.csv        per key source: same-key vs two-party (sender x2, receiver y2 / xhat2)
  results/tables/image_key_delta.csv   byte mismatch and decrypted PSNR vs an injected key error delta (D8)
  results/tables/image_candidates.csv  entropy of candidate test images vs the paper's 6.9830 (A14)
  results/figures/fig16_image.png      original, encrypted, decrypted (same key / receiver keys)

Stage 10 outputs (paper table/figure numbers for 3, 4 and 17-21 are inferred from the brief, see NOTES)
  results/tables/table2_correlation.csv   adjacent-pixel correlation, plain vs cipher (D9)
  results/tables/table3_entropy.csv       entropy vs a bootstrap over random keystreams (D7), chi-square
  results/tables/table4_differential.csv  NPCR / UACI: true differential, plain vs cipher, key change (D4)
  results/tables/table5_noise.csv         salt & pepper: PSNR of decrypted vs of noisy cipher (D5)
  results/tables/key_sensitivity.csv      1-bit changes of X0[0], a, b (A16, D6) + smallest surviving X0[0] change
  results/tables/key_equivalence.csv      X0[0] + m ulp, m = 0..ulp_scan_max: bitwise state classes at key_t0
  results/figures/fig17_histograms.png, fig18_correlation.png, fig19_key_sensitivity.png,
  results/figures/fig20_noise.png, fig21_references.png

Key signals are cached in results/cache/ (keyed by config hash); pass --fresh to recompute.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from belsync.config import RESULTS, Run, config_hash, load, make_rng
from belsync.image_crypto import (byte_mismatch, equivalence_classes, flip_lsb, key_signal, keystream, load_image,
                                  sync_state_at, ulp_shift, xor_decrypt, xor_encrypt)
from belsync.metrics import (adjacent_correlation, adjacent_pairs, chi_square_uniform, entropy,
                             entropy_uniform_expected, npcr_uaci, npcr_uaci_random, psnr, psnr_independent_uniform,
                             salt_pepper)
from belsync.paper import PAPER

CACHE = RESULTS / "cache"
PAPER_ENTROPY_PLAIN = PAPER["entropy_plain"]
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


# ================================================================ Stage 10: security metrics
def _state_job(m):
    cfg = load()
    X0 = list(map(float, cfg["ic"]["X0"]))
    X0[0] = ulp_shift(X0[0], m)
    return sync_state_at(cfg, X0)


def equivalence_scan(cfg):
    """X0[0] + m ulp for m = 0..ulp_scan_max: which keys give a bitwise-identical state at key_t0 (same keystream)."""
    ms = list(range(int(cfg["image"]["ulp_scan_max"]) + 1))
    with ProcessPoolExecutor() as ex:
        states = list(ex.map(_state_job, ms))
    # classes on (X, Y): estimator weights can differ by an ulp at t0 and still be absorbed later (checked:
    # X0[0] + 3 ulp differs only in V, W at t0 and gives a bit-identical keystream over all 65 536 bytes)
    cls = equivalence_classes([st[:6] for st in states])
    full = equivalence_classes(states)
    return [{"m_ulp": m, "X0_0": repr(ulp_shift(float(cfg["ic"]["X0"][0]), m)), "class": int(c),
             "class_full_state": int(f)} for m, c, f in zip(ms, cls, full)]


def _variant_job(args):
    m, n = args
    cfg = load()
    X0 = list(map(float, cfg["ic"]["X0"]))
    X0[0] = ulp_shift(X0[0], m)
    return m, key_signal(cfg, n, X0=X0)


def key_variant_signals(cfg, n, ms, fresh=False):
    """Genesio y2 key signals with X0[0] shifted by m ulp (cached per m). m = 1 is A16's 1-bit change."""
    out, todo = {}, []
    for m in ms:
        path = CACHE / f"key_x0_{m}ulp_{config_hash(cfg)}_{n}.npz"
        if path.exists() and not fresh:
            out[m] = dict(np.load(path))
        else:
            todo.append(m)
    if todo:
        with ProcessPoolExecutor() as ex:
            for m, sig in ex.map(_variant_job, [(m, n) for m in todo]):
                np.savez(CACHE / f"key_x0_{m}ulp_{config_hash(cfg)}_{n}.npz",
                         **{k: np.asarray(v) for k, v in sig.items()})
                out[m] = sig
    return out


def table2(P, C, cfg):
    rng = make_rng(cfg, 20)
    rows = []
    for name, img in (("plain", P), ("cipher", C)):
        for d in "hvd":
            npairs = adjacent_pairs(img, d)[0].size
            paper = {("cipher", "d"): f"{PAPER['corr_diag_table']} (Table 2) / {PAPER['corr_diag_text']} (text)"}
            rows.append({"image": name, "direction": d, "corr": adjacent_correlation(img, d),
                         "corr_sampled": adjacent_correlation(img, d, int(cfg["image"]["corr_pairs_plot"]), rng),
                         "n_pairs": npairs, "noise_sd_1_over_sqrtN": 1 / np.sqrt(npairs),
                         "paper": paper.get((name, d), "")})
    return rows


def table3(P, C, sigs, cfg):
    im = cfg["image"]
    rng = make_rng(cfg, 30)
    boot = np.array([entropy(xor_encrypt(P, rng.integers(0, 256, P.size, dtype=np.uint8)))
                     for _ in range(int(im["n_bootstrap"]))])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    stat, pval = chi_square_uniform(C)
    rows = [{"quantity": "plain", "value": entropy(P), "std": "", "lo": "", "hi": "",
             "paper": PAPER["entropy_plain"], "note": f"A14 image {im['source']}"},
            {"quantity": "cipher", "value": entropy(C), "std": "", "lo": "", "hi": "",
             "paper": PAPER["entropy_cipher"], "note": "LEG key (A13, A22)"}]
    for lab in ("GAUSS", "BEL", "chua"):
        sig = sigs[lab][PAIRS["chua" if lab == "chua" else "sync"][0 if lab == "chua" else 1]]
        rows.append({"quantity": f"cipher_{lab}_key", "value": entropy(xor_encrypt(P, keystream(sig, im["a"], im["b"]))),
                     "std": "", "lo": "", "hi": "", "paper": "", "note": ""})
    rows += [
        {"quantity": "bootstrap_uniform", "value": float(boot.mean()), "std": float(boot.std(ddof=1)),
         "lo": float(lo), "hi": float(hi), "paper": "",
         "note": f"{boot.size} uniform random keystreams; paper {PAPER['entropy_cipher']} at percentile "
                 f"{100 * np.mean(boot <= PAPER['entropy_cipher']):.0f}, ref {PAPER['entropy_cipher_ref']} at "
                 f"{100 * np.mean(boot <= PAPER['entropy_cipher_ref']):.0f}"},
        {"quantity": "expected_uniform_analytic", "value": entropy_uniform_expected(P.size), "std": "", "lo": "",
         "hi": "", "paper": "", "note": "8 - 255/(2 N ln 2)"},
        {"quantity": "paper_difference_in_sd", "value": (PAPER["entropy_cipher"] - PAPER["entropy_cipher_ref"])
         / float(boot.std(ddof=1)), "std": "", "lo": "", "hi": "", "paper": "", "note": "(7.9973 - 7.9972) / sd"},
        {"quantity": "chi_square_cipher", "value": stat, "std": "", "lo": "", "hi": "", "paper": "",
         "note": f"p = {pval:.3g} (255 dof)"},
    ]
    return rows, boot


def table4(P, C, K, Kx0, m_min, cfg):
    ref = npcr_uaci_random()
    sd = ref["npcr_std"](P.size)
    P2 = P.copy()
    i, j = P.shape[0] // 2, P.shape[1] // 2
    P2[i, j] = (int(P2[i, j]) + 1) % 256
    comps = {
        "one_pixel_plaintext_change": npcr_uaci(C, xor_encrypt(P2, K)),
        "plain_vs_cipher": npcr_uaci(P, C),
        f"cipher_vs_cipher_key_change_x0_{m_min}ulp": npcr_uaci(C, xor_encrypt(P, Kx0)),
        "random_reference": {"npcr": ref["npcr"], "uaci": ref["uaci"]},
        "paper": {"npcr": PAPER["npcr"], "uaci": PAPER["uaci"]},
    }
    return [{"comparison": k, "npcr": v["npcr"], "uaci": v["uaci"], "npcr_z_vs_random": (v["npcr"] - ref["npcr"]) / sd,
             "paper_npcr": PAPER["npcr"], "paper_uaci": PAPER["uaci"]} for k, v in comps.items()]


def table5(P, C, K, cfg):
    rows, imgs = [], []
    for n, (dens, ref41) in enumerate(zip(cfg["image"]["sp_densities"], PAPER["psnr_sp_ref41"])):
        N = salt_pepper(C, float(dens), make_rng(cfg, 50 + n))
        D = xor_decrypt(N, K)
        imgs.append((dens, N, D))
        rows.append({"density": float(dens), "psnr_decrypted": psnr(P, D), "psnr_noisy_cipher": psnr(P, N),
                     "psnr_cipher_vs_noisy_cipher": psnr(C, N), "frac_pixels_corrupted": float(np.mean(D != P)),
                     "paper_approx": PAPER["psnr_sp_approx"], "ref41_as_reported": ref41})
    return rows, imgs


def key_sensitivity(P, C, sigs, kv, m_min, cfg):
    im = cfg["image"]
    a, b = float(im["a"]), float(im["b"])
    k = sigs["LEG"][im["key_signal"]]
    K = keystream(k, a, b)
    t = sigs["LEG"]["t"]
    variants = {"x0_lsb": (kv[1][im["key_signal"]], a, b),
                "x0_min_surviving": (kv[m_min][im["key_signal"]], a, b),
                "a_lsb": (k, flip_lsb(a), b), "b_lsb": (k, a, float(int(b) ^ 1))}
    rows, keys = [], {}
    for name, (kk, aa, bb) in variants.items():
        K2 = keystream(kk, aa, bb)
        keys[name] = K2
        C2 = xor_encrypt(P, K2)
        diff = np.flatnonzero(K != K2)
        first = int(diff[0]) if diff.size else -1
        dk = np.abs(kk - k)
        r = {"variant": name, "x0_shift_ulp": {"x0_lsb": 1, "x0_min_surviving": m_min}.get(name, 0),
             "mismatch_rate": byte_mismatch(K, K2), "first_mismatch_index": first,
             "first_mismatch_t": float(t[first]) if first >= 0 else "", "first_mismatch_row": first // P.shape[1],
             "frac_rows_before_first_mismatch": (first // P.shape[1]) / P.shape[0] if first >= 0 else 1.0,
             "psnr_cipher_pair": psnr(C, C2), **{f"{m}_cipher_pair": v for m, v in npcr_uaci(C, C2).items()},
             "psnr_decrypt_wrong_key": psnr(P, xor_decrypt(C, K2)),
             "psnr_ref_independent_uniform": psnr_independent_uniform(),
             "paper_psnr_max": PAPER["psnr_key_sensitivity_max"], "dk_growth_rate": ""}
        if name.startswith("x0"):  # exponential growth of the key difference: compare with the Lü LLE (Stage 1)
            m = (dk > 1e-13) & (dk < 1e-3)
            if m.sum() > 10:
                r["dk_growth_rate"] = float(np.polyfit(t[m], np.log(dk[m]), 1)[0])
        rows.append(r)
    return rows, keys


# ---------------------------------------------------------------- stage 10 figures
def _hist(ax, img, color, title):
    ax.bar(np.arange(256), np.bincount(img.ravel(), minlength=256), width=1.0, color=color)
    ax.set_xlim(0, 255)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("grey level")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def fig17(P, C, figdir):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    _hist(axes[0], P, "#257de0", f"plain image (entropy {entropy(P):.4f})")
    _hist(axes[1], C, "#7a5cff", f"cipher image (entropy {entropy(C):.4f})")
    axes[1].axhline(P.size / 256, color="#191919", lw=0.8, ls=":", label="uniform")
    axes[1].legend(fontsize=7, frameon=False)
    axes[0].set_ylabel("count")
    fig.suptitle("Fig 17 (replication): grey-level histograms", fontsize=10)
    fig.savefig(figdir / "fig17_histograms.png", dpi=130)
    plt.close(fig)


def fig18(P, C, cfg, figdir):
    rng = make_rng(cfg, 21)
    n = int(cfg["image"]["corr_pairs_plot"])
    names = {"h": "horizontal", "v": "vertical", "d": "diagonal"}
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.2), layout="constrained")
    for i, (lab, img, col) in enumerate((("plain", P, "#257de0"), ("cipher", C, "#7a5cff"))):
        for j, d in enumerate("hvd"):
            x, y = adjacent_pairs(img, d)
            idx = rng.choice(x.size, n, replace=False)
            ax = axes[i, j]
            ax.scatter(x[idx], y[idx], s=1, color=col, alpha=0.5, rasterized=True)
            ax.set_xlim(0, 255)
            ax.set_ylim(0, 255)
            ax.set_aspect("equal")
            ax.set_title(f"{lab}, {names[d]}: r = {adjacent_correlation(img, d):+.4f}", fontsize=9)
            ax.set_xlabel("pixel (i)", fontsize=8)
            ax.set_ylabel("adjacent pixel", fontsize=8)
    fig.suptitle(f"Fig 18 (replication): adjacent-pixel scatter ({n} random pairs; r over all pairs)", fontsize=10)
    fig.savefig(figdir / "fig18_correlation.png", dpi=130)
    plt.close(fig)


def fig19(P, C, K, keys, ks_rows, sigs, kv, m_min, cfg, figdir):
    im = cfg["image"]
    by = {r["variant"]: r for r in ks_rows}
    v = "x0_min_surviving"
    C2 = xor_encrypt(P, keys[v])
    fig, axes = plt.subplots(2, 3, figsize=(11, 8), layout="constrained")
    panels = [(C, f"cipher, key k\n(identical with X0[0] + 1 ulp, A16: byte mismatch "
                  f"{100 * by['x0_lsb']['mismatch_rate']:.0f}%)"),
              (C2, f"cipher, key with X0[0] + {m_min} ulp\n(smallest change that survives to t0)"),
              (np.abs(C.astype(int) - C2.astype(int)).astype(np.uint8),
               f"|difference|: first {by[v]['first_mismatch_row']} rows identical"),
              (xor_decrypt(C, keys[v]), f"decrypt with X0[0] + {m_min} ulp key: PSNR {by[v]['psnr_decrypt_wrong_key']:.1f} dB"),
              (xor_decrypt(C, keys["b_lsb"]), f"decrypt with b = 538: PSNR {by['b_lsb']['psnr_decrypt_wrong_key']:.1f} dB")]
    for ax, (img, title) in zip(axes.ravel(), panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(title, fontsize=8)
        ax.axis("off")
    ax = axes[1, 2]
    t = sigs["LEG"]["t"]
    dk = np.abs(kv[m_min][im["key_signal"]] - sigs["LEG"][im["key_signal"]])
    ax.semilogy(t, np.where(dk > 0, dk, np.nan), color="#f47230", lw=0.8, label=f"|k' - k|, X0[0] + {m_min} ulp")
    ax.axhline(1 / im["a"], color="#191919", ls=":", lw=0.9, label="1/a: byte resolution")
    rate = by[v]["dk_growth_rate"]
    if rate != "":
        ax.set_title(f"key difference grows at {rate:.2f}/s (Lü LLE 1.32/s)", fontsize=8)
    ax.set_xlabel("t (s)")
    ax.legend(fontsize=7, frameon=False)
    ax.grid(True, lw=0.4, color="#dddddd")
    fig.suptitle("Fig 19 (replication): key sensitivity (1-bit and 1-ulp-scale key changes)", fontsize=10)
    fig.savefig(figdir / "fig19_key_sensitivity.png", dpi=130)
    plt.close(fig)


def fig20(P, imgs, t5, figdir):
    fig, axes = plt.subplots(2, len(imgs), figsize=(3.6 * len(imgs), 7.4), layout="constrained")
    for j, ((dens, N, D), r) in enumerate(zip(imgs, t5)):
        for i, (img, title) in enumerate(((N, f"noisy cipher, density {dens:g}\nPSNR(original, this) "
                                              f"{r['psnr_noisy_cipher']:.2f} dB"),
                                          (D, f"decrypted\nPSNR(original, this) {r['psnr_decrypted']:.2f} dB "
                                              f"([41]: {r['ref41_as_reported']:g})"))):
            axes[i, j].imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            axes[i, j].set_title(title, fontsize=8)
            axes[i, j].axis("off")
    fig.suptitle("Fig 20 (replication): salt-and-pepper noise on the cipher image", fontsize=10)
    fig.savefig(figdir / "fig20_noise.png", dpi=130)
    plt.close(fig)


def fig21(boot, C, t4, t5, ks_rows, figdir):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    ax = axes[0]
    ax.hist(boot, bins=20, color="#bbbbbb")
    for v, lab, col in ((entropy(C), "replication cipher", "#7a5cff"), (PAPER["entropy_cipher"], "paper", "#d63031"),
                        (PAPER["entropy_cipher_ref"], "paper's reference", "#00b894")):
        ax.axvline(v, color=col, lw=1.4, label=f"{lab} {v:.4f}")
    ax.set_title(f"entropy: {boot.size} uniform random keystreams", fontsize=9)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    ax.ticklabel_format(axis="x", useOffset=False)
    ax.legend(fontsize=7, frameon=False)
    ax = axes[1]
    labels = [r["comparison"].replace("_", " ") for r in t4]
    y = np.arange(len(t4))
    ax.barh(y - 0.2, [r["npcr"] for r in t4], 0.4, color="#257de0", label="NPCR %")
    ax.barh(y + 0.2, [r["uaci"] for r in t4], 0.4, color="#f47230", label="UACI %")
    ax.set_yticks(y, labels, fontsize=7)
    ax.set_title("NPCR / UACI", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    ax = axes[2]
    dens = [r["density"] for r in t5]
    ax.plot(dens, [r["psnr_decrypted"] for r in t5], "o-", color="#257de0", label="decrypted (replication)")
    ax.plot(dens, [r["psnr_noisy_cipher"] for r in t5], "s-", color="#7a5cff", label="noisy cipher (replication)")
    ax.plot(dens, PAPER["psnr_sp_ref41"], "^--", color="#00b894", label="[41] as reported by paper")
    ax.axhline(PAPER["psnr_sp_approx"], color="#d63031", ls=":", label="paper, ~8 dB")
    kr = {r["variant"]: r for r in ks_rows}["x0_min_surviving"]
    kx = kr["psnr_cipher_pair"]
    ax.axhline(kx, color="#191919", lw=0.8, ls="-.",
               label=f"cipher pair, X0[0] + {kr['x0_shift_ulp']} ulp: {kx:.2f} dB (paper: < 5)")
    ax.set_xlabel("salt & pepper density")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("PSNR references", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False)
    for a in axes:
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.suptitle("Fig 21 (replication): reported security numbers vs reference distributions", fontsize=10)
    fig.savefig(figdir / "fig21_references.png", dpi=130)
    plt.close(fig)


def stage10(P, sigs, cfg, tables, figdir, fresh=False):
    im = cfg["image"]
    K = keystream(sigs["LEG"][im["key_signal"]], im["a"], im["b"])
    C = xor_encrypt(P, K)
    eq = equivalence_scan(cfg)
    m_min = next(r["m_ulp"] for r in eq if r["class"] != eq[0]["class"])
    kv = key_variant_signals(cfg, P.size, (1, m_min), fresh=fresh)
    t2 = table2(P, C, cfg)
    t3, boot = table3(P, C, sigs, cfg)
    ks_rows, keys = key_sensitivity(P, C, sigs, kv, m_min, cfg)
    t4 = table4(P, C, K, keys["x0_min_surviving"], m_min, cfg)
    t5, imgs = table5(P, C, K, cfg)
    for name, rows in (("table2_correlation", t2), ("table3_entropy", t3), ("table4_differential", t4),
                       ("table5_noise", t5), ("key_sensitivity", ks_rows), ("key_equivalence", eq)):
        _write(tables / f"{name}.csv", rows)
    fig17(P, C, figdir)
    fig18(P, C, cfg, figdir)
    fig19(P, C, K, keys, ks_rows, sigs, kv, m_min, cfg, figdir)
    fig20(P, imgs, t5, figdir)
    fig21(boot, C, t4, t5, ks_rows, figdir)
    n_cls = len({r["class"] for r in eq})
    return {"table2": t2, "table3": t3, "table4": t4, "table5": t5, "key_sensitivity": ks_rows,
            "key_equivalence_summary": [{"keys": len(eq), "distinct_XY_states_at_t0": n_cls,
                                         "distinct_full_states_at_t0": len({r["class_full_state"] for r in eq}),
                                         "m_min_surviving": m_min}]}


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
    s10 = stage10(P, sigs, cfg, tables, figdir, fresh=args.fresh)
    rec.results = {f"{r['key_run']}/{r['scenario']}": {"mismatch": r["mismatch_rate"], "psnr": r["psnr_decrypted"],
                                                       "entropy_cipher": r["entropy_cipher"]} for r in rows}
    rec.results["entropy_plain"] = entropy(P)
    rec.results["stage10"] = s10
    print(rec.finish())
    for tab in (rows, dr, cr, *s10.values()):
        for x in tab:
            print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in x.items()})


if __name__ == "__main__":
    main()
