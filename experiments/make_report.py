"""Stage 11: build REPORT.md from results/tables/*.csv, the frozen config and belsync.paper.PAPER.

Every number in the report's tables is read from a CSV (or the config / paper module); nothing is typed in by hand.
    python -m experiments.make_report
"""
from __future__ import annotations

import csv
import math

from belsync.config import RESULTS, ROOT, config_hash, get_path, load
from belsync.paper import PAPER

TABLES = RESULTS / "tables"
REPORT = ROOT / "REPORT.md"

FIGURES = {
    "attractors.png": "Stage 1: Lü, Genesio–Tesi (A2 default and c = 1.15) and Chua (printed and alt γ) attractors",
    "fig06_state_x1.png": "Fig 6: drive x1 vs response y1, all arms",
    "fig07_state_x2.png": "Fig 7: drive x2 vs response y2",
    "fig08_state_x3.png": "Fig 8: drive x3 vs response y3",
    "fig09_error_e1.png": "Fig 9: synchronization error e1",
    "fig10_error_e2.png": "Fig 10: synchronization error e2",
    "fig11_error_e3.png": "Fig 11: synchronization error e3",
    "fig_sync_fhat.png": "Lumped uncertainty f vs estimate f̂ per arm",
    "fig_sync_weights.png": "Estimator weight norms ‖V − W‖ (BEL grows monotonically)",
    "sweep_paired.png": "Paired LEG vs GAUSS / LEG vs BEL differences over 20 ICs, every factor",
    "sweep_q.png": "Sweep over q (A6)",
    "sweep_poles.png": "Sweep over closed-loop poles (A4)",
    "sweep_omega.png": "Sweep over ω (A5)",
    "sweep_sigma.png": "Sweep over Gaussian σ (A8)",
    "sweep_order.png": "Sweep over Legendre order",
    "sweep_beta.png": "Sweep over β (added factor)",
    "sweep_use_ur.png": "With and without the robust term u_r",
    "fig12_sine.png": "Fig 12: sine message, sent vs recovered, three adaptation variants",
    "fig13_multifreq.png": "Fig 13: multi-frequency message",
    "fig14_square.png": "Fig 14: square-wave message",
    "fig_transmitter_growth.png": "Chua transmitter leaves its attractor under unit-amplitude L·m(t)",
    "fig15_encrypted.png": "Fig 15: n-shift encrypted channel; key error; plaintext read off the carrier",
    "fig16_image.png": "Fig 16: image encryption; same-key vs two-party decryption",
    "fig17_histograms.png": "Fig 17 (inferred): grey-level histograms",
    "fig18_correlation.png": "Fig 18 (inferred): adjacent-pixel scatter",
    "fig19_key_sensitivity.png": "Fig 19 (inferred): key sensitivity",
    "fig20_noise.png": "Fig 20 (inferred): salt-and-pepper noise attack",
    "fig21_references.png": "Fig 21 (inferred): reported numbers vs reference distributions",
}


# ---------------------------------------------------------------- helpers
def read(name: str) -> list[dict]:
    with open(TABLES / name) as fh:
        return list(csv.DictReader(fh))


def f(x, nd: int = 4) -> str:
    """Format a CSV/float value with nd significant digits; pass strings like 'inf'/'' through."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if math.isinf(v):
        return "∞" if v > 0 else "−∞"
    if math.isnan(v):
        return "n/a"
    if v == 0:
        return "0"
    s = f"{v:.{nd}g}"
    return s.replace("-", "−")


def pct(x, nd: int = 3) -> str:
    return f(100 * float(x), nd) + "%"


def spct(x, nd: int = 3) -> str:
    """Signed percentage: +4.5% / −1.3%."""
    return ("+" if float(x) > 0 else "") + pct(x, nd)


def ratio(rel_diff) -> str:
    """Relative difference d -> J ratio 1 + d, e.g. '×5.43'."""
    return "×" + f(1.0 + float(rel_diff), 3)


def _cell(c) -> str:
    return str(c).replace("|", "\\|")  # a bare | inside a cell would split the column


def md_table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(_cell(h) for h in header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(_cell(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


MIN_PAIRS = 10  # paired cells with fewer finite (non-diverged) pairs are not summarized


def paired_ok(r) -> bool:
    return r["median_rel_diff"] != "nan" and int(r["n_pairs"]) >= MIN_PAIRS


def fig(name: str) -> str:
    return f"![{FIGURES[name]}](results/figures/{name})"


# ---------------------------------------------------------------- data
def load_data() -> dict:
    d = {"cfg": load()}
    d["sync"] = {(r["arm"], r["input"]): r for r in read("sync_J.csv")}
    d["paired"] = {(r["comparison"], r["factor"], r["value"], r["input"]): r for r in read("fair_sweep_paired.csv")}
    d["params"] = {r["arm"]: r for r in read("basis_param_counts.csv")}
    d["lle"] = read("lle.csv")
    d["comm"] = read("comm_rms.csv")
    d["enc"] = read("encrypted_comm.csv")
    d["enc_poles"] = read("encrypted_poles.csv")
    d["enc_n"] = read("encrypted_n_sweep.csv")
    d["imgkeys"] = {(r["key_run"], r["scenario"]): r for r in read("image_keys.csv")}
    d["delta"] = read("image_key_delta.csv")
    d["cand"] = read("image_candidates.csv")
    d["t2"] = {(r["image"], r["direction"]): r for r in read("table2_correlation.csv")}
    d["t3"] = {r["quantity"]: r for r in read("table3_entropy.csv")}
    d["t4"] = {r["comparison"]: r for r in read("table4_differential.csv")}
    d["t5"] = read("table5_noise.csv")
    d["ks"] = {r["variant"]: r for r in read("key_sensitivity.csv")}
    d["eq"] = read("key_equivalence.csv")
    return d


def comm_rms(d, message, adaptation, arm="LEG"):
    for r in d["comm"]:
        if (r["message"], r["adaptation"], r["gamma"], r["arm"]) == (message, adaptation, "alt", arm) \
                and float(r["message_amp"]) == 1.0:
            return r["rms_1_10"]
    raise KeyError((message, adaptation, arm))


def enc_row(d, adaptation, disturbance, dt=1e-4):
    for r in d["enc"]:
        if (r["adaptation"], r["disturbance"], r["gamma"], r["mode"], r["input"]) == \
                (adaptation, str(disturbance), "alt", "modular", "time") and math.isclose(float(r["dt"]), dt):
            return r
    raise KeyError((adaptation, disturbance, dt))


def x0_change_row(d):
    return next(r for k, r in d["t4"].items() if k.startswith("cipher_vs_cipher_key_change"))


# ---------------------------------------------------------------- paper vs replication
def comparison_rows(d) -> tuple[list[list], set[str]]:
    """One row per reported number. Returns rows and the set of PAPER keys covered."""
    s, t3, t4, ks = d["sync"], d["t3"], d["t4"], d["ks"]
    t5 = d["t5"]
    leg_t, leg_s, bel = s[("LEG", "time")], s[("LEG", "state")], s[("BEL", "n/a")]
    paper_rel = (PAPER["J_LEG"] - PAPER["J_BEL"]) / PAPER["J_BEL"]
    x0 = x0_change_row(d)
    sp_dec = " / ".join(f(r["psnr_decrypted"], 3) for r in t5)
    sp_noisy = " / ".join(f(r["psnr_noisy_cipher"], 3) for r in t5)
    rows, covered = [], set()

    def add(key, quantity, paper, repl, match, src):
        if key:
            covered.add(key)
        rows.append([quantity, paper, repl, match, src])

    add("J_LEG", "J (eq 58), Legendre estimator", f(PAPER["J_LEG"]),
        f"{f(leg_t['J'])} (time input), {f(leg_s['J'])} (state input)",
        f"**no** ({f(float(leg_t['J']) / PAPER['J_LEG'], 2)}× the paper)", "sync_J.csv")
    add("J_BEL", "J, emotional estimator without Legendre", f(PAPER["J_BEL"]), f(bel["J"]),
        "calibrated (q chosen to hit it)", "sync_J.csv")
    add("mse_reduction_claim_pct", "MSE reduction LEG vs BEL (D1)",
        f"{f(PAPER['mse_reduction_claim_pct'], 2)}% (text); {pct(paper_rel)} from its own J values",
        f"{spct(leg_t['rel_change_vs_BEL'])} (LEG worse)", "**no**", "sync_J.csv")
    add("t_conv_LEG", "convergence time, LEG", f"≈ {f(PAPER['t_conv_LEG'])} s",
        f"{f(leg_t['conv_5pct'])} s (5% rule, A17)", "**no**", "sync_J.csv")
    add("t_conv_BEL", "convergence time, BEL", f"≈ {f(PAPER['t_conv_BEL'])} s", f"{f(bel['conv_5pct'])} s",
        "roughly", "sync_J.csv")
    p = d["params"]
    add("params_GAUSS", "trainable parameters, Gaussian (D3)", f(PAPER["params_GAUSS"]),
        f"{p['GAUSS']['adaptive_total']} adaptive + {p['GAUSS']['fixed_design_params']} fixed", "**no**",
        "basis_param_counts.csv")
    add("params_LEG", "trainable parameters, Legendre (D3)", f(PAPER["params_LEG"]),
        f"{p['LEG']['adaptive_total']} adaptive + {p['LEG']['fixed_design_params']} fixed", "**no**",
        "basis_param_counts.csv")
    add(None, "Figs 12–14: message recovered by the observer", "accurate recovery",
        f"oracle RMS {f(comm_rms(d, 'sine', 'oracle'), 2)}; plain Luenberger {f(comm_rms(d, 'sine', 'none'), 2)}; "
        f"implementable adaptive (innovation) {f(comm_rms(d, 'sine', 'innovation'), 2)}",
        "only without the estimator's help", "comm_rms.csv")
    e_on = enc_row(d, "oracle", True)
    add(None, "Fig 15: encrypted message recovered", "accurate recovery",
        f"RMS {f(e_on['rms_1_10'], 3)} with d = cos t (h = 2); 0 with d = 0", "**no** (with the paper's d)",
        "encrypted_comm.csv")
    two = d["imgkeys"][("LEG", "sender_x2_receiver_y2")]
    add(None, "Fig 16: receiver decrypts the image", "decrypted image shown",
        f"same keystream: exact; receiver's synchronized key: {pct(two['mismatch_rate'])} bytes wrong, "
        f"PSNR {f(two['psnr_decrypted'], 3)} dB", "only with a shared keystream", "image_keys.csv")
    add("entropy_plain", "entropy, plain image", f(PAPER["entropy_plain"], 5), f(t3["plain"]["value"], 5),
        "different image (A14)", "table3_entropy.csv")
    add("entropy_cipher", "entropy, cipher image", f(PAPER["entropy_cipher"], 5), f(t3["cipher"]["value"], 5),
        "yes (within noise)", "table3_entropy.csv")
    boot = t3["bootstrap_uniform"]
    add("entropy_cipher_ref", "entropy, comparison method (D7)", f(PAPER["entropy_cipher_ref"], 5),
        f"any uniform cipher: {f(boot['value'], 5)} ± {f(boot['std'], 2)}", "difference is noise",
        "table3_entropy.csv")
    add("corr_diag_table", "diagonal correlation, cipher (Table 2, D9)", f(PAPER["corr_diag_table"]),
        f"{f(d['t2'][('cipher', 'd')]['corr'], 2)} (noise sd {f(d['t2'][('cipher', 'd')]['noise_sd_1_over_sqrtN'], 2)})",
        "yes (both ≈ 0)", "table2_correlation.csv")
    add("corr_diag_text", "diagonal correlation, cipher (text, D9)", f(PAPER["corr_diag_text"]), "sign is noise",
        "typo", "table2_correlation.csv")
    pc = t4["plain_vs_cipher"]
    add("npcr", "NPCR (D4)", f(PAPER["npcr"], 6),
        f"true differential {f(t4['one_pixel_plaintext_change']['npcr'], 2)}%; plain vs cipher {f(pc['npcr'], 6)}%",
        "**no** as a differential test", "table4_differential.csv")
    add("uaci", "UACI (D4)", f(PAPER["uaci"], 6),
        f"true differential {f(t4['one_pixel_plaintext_change']['uaci'], 2)}%; plain vs cipher {f(pc['uaci'], 4)}%; "
        f"key change {f(x0['uaci'], 4)}%", "**no**", "table4_differential.csv")
    add("psnr_sp_approx", "S&P noise PSNR (Table 5, D5)", f"≈ {f(PAPER['psnr_sp_approx'])} dB",
        f"decrypted: {sp_dec} dB; noisy cipher vs original: {sp_noisy} dB",
        "matches the noisy-cipher PSNR, not decryption", "table5_noise.csv")
    add("psnr_sp_ref41", "S&P PSNR of method [41] (as reported, D5)",
        " / ".join(f(v, 3) for v in PAPER["psnr_sp_ref41"]) + " dB", f"this cipher, decrypted: {sp_dec} dB",
        "[41]'s numbers ≈ what this cipher actually gives", "table5_noise.csv")
    add("psnr_key_sensitivity_max", "key sensitivity: PSNR of two cipher images (D6)",
        f"< {f(PAPER['psnr_key_sensitivity_max'])} dB",
        f"1-bit change of X0[0]: identical ciphers (∞); smallest surviving change (+{ks['x0_min_surviving']['x0_shift_ulp']} ulp): "
        f"{f(ks['x0_min_surviving']['psnr_cipher_pair'], 3)} dB; independent uniform: {f(ks['x0_lsb']['psnr_ref_independent_uniform'], 3)} dB",
        "**no** (impossible)", "key_sensitivity.csv")
    return rows, covered


# ---------------------------------------------------------------- sections
def section_verdict(d) -> str:
    pr = d["paired"]
    dflt = pr[("LEG_vs_GAUSS", "default", "default", "time")]
    b100 = pr[("LEG_vs_GAUSS", "beta", "100", "time")]
    st = pr[("LEG_vs_GAUSS", "default", "default", "state")]
    lg = [r for k, r in pr.items() if k[0] == "LEG_vs_GAUSS" and k[3] == "time" and paired_ok(r)]
    lg_pub = [float(r["median_rel_diff"]) for r in lg if r["factor"] != "beta"]
    n_leg_better = sum(float(r["median_rel_diff"]) < 0 for r in lg)
    lb = [float(r["median_rel_diff"]) for k, r in pr.items() if k[0] == "LEG_vs_BEL" and paired_ok(r)]
    leg_t, bel = d["sync"][("LEG", "time")], d["sync"][("BEL", "n/a")]
    two = d["imgkeys"][("LEG", "sender_x2_receiver_y2")]
    e_on = enc_row(d, "oracle", True)
    return f"""## 1. Verdict

**The paper's central claim, that the Legendre-polynomial emotional estimator synchronizes better than the
Gaussian (CRBENN) and plain emotional estimators, does not replicate in any practically meaningful sense.**

- **Legendre vs Gaussian (D2), fair comparison, all arms on one frozen config, 20 attractor ICs.** With the paper's
  time input z = sin(ωt), LEG has the lower median J in {n_leg_better} of {len(lg)} cells, but by only
  {spct(dflt['median_rel_diff'])} at the frozen point (95% CI {spct(dflt['ci95_lo'])} to {spct(dflt['ci95_hi'])}).
  Over all factor levels at the published α, β the median difference ranges from {spct(min(lg_pub))} to
  {spct(max(lg_pub))}. It reaches {spct(b100['median_rel_diff'])} only with β raised 100×. With state input there is no
  consistent winner (frozen point {spct(st['median_rel_diff'])}, p = {f(st['wilcoxon_p'], 2)}). At the published gains
  the estimators barely contribute: f̂ hardly tracks f, and J is set by the linear feedback and the robust term.
- **Legendre vs plain BEL (the comparison the paper actually reports, §4.1).** BEL has the *lower* J in every
  cell with at least {MIN_PAIRS} finite pairs: LEG's J is {ratio(min(lb))} to {ratio(max(lb))} BEL's (median over ICs).
  The paper's J_LEG = {f(PAPER['J_LEG'])} is not
  reproduced (here {f(leg_t['J'])}); J_BEL = {f(bel['J'])} matches only because q was calibrated to it. BEL "wins" as a
  monotone adaptive gain (φ = s makes d(V−W)/dt ≥ 0), not by learning f.
- **Secure communication (§4.2).** The message cancels exactly from the observer error, so recovery works, but the
  estimator adds nothing over a plain Luenberger observer. With z = sin t the disturbance d = cos t is orthogonal to
  every Legendre function of z, so it cannot be learned. The only implementable adaptive variant leaks the message.
- **Encrypted communication.** With d = cos t, decryption fails (RMS {f(e_on['rms_1_10'], 3)} on a range of ±2). The
  x1-only output cannot separate d from α·e2, so the key estimate carries an error ≈ d/α at any observer speed, and n =
  30 multiplies it. Injecting L·En also drives the transmitter onto the cipher's wrap seam, so x2 carries the
  plaintext (m = h − n·x2) with no key.
- **Image encryption.** With one shared keystream, encryption and decryption are exact and the statistics are those
  of any uniform cipher. A receiver using its *synchronized* key gets {pct(two['mismatch_rate'])} of bytes wrong
  (PSNR {f(two['psnr_decrypted'], 3)} dB): the multiplier a = 1.25·10⁸ needs |k − k̂| < 8·10⁻⁹, which no estimator reaches.
  Several reported security numbers are noise-level, mislabelled, or impossible (D4–D7, D9; Sections 2, 3 and 6).
"""


def section_d(d) -> str:
    leg_t, bel = d["sync"][("LEG", "time")], d["sync"][("BEL", "n/a")]
    pr = d["paired"]
    dflt = pr[("LEG_vs_GAUSS", "default", "default", "time")]
    t3, t4, t5, ks = d["t3"], d["t4"], d["t5"], d["ks"]
    p = d["params"]
    paper_rel = (PAPER["J_LEG"] - PAPER["J_BEL"]) / PAPER["J_BEL"]
    two = d["imgkeys"][("LEG", "sender_x2_receiver_y2")]
    rows = [
        ["D1", f"\"{f(PAPER['mse_reduction_claim_pct'], 2)}% reduction\"",
         f"The paper's own J values give {pct(paper_rel)}. Here LEG is {spct(leg_t['rel_change_vs_BEL'])} vs BEL.",
         "claim inconsistent with its own numbers"],
        ["D2", "Legendre beats Gaussian",
         f"Paired over 20 ICs (time input): {spct(dflt['median_rel_diff'])}, consistent in sign, ~1–3% at the published "
         "gains; no consistent winner with state input. The paper never runs a Gaussian arm.", "tiny or none"],
        ["D3", "Gaussian 15 vs Legendre 6 trainable",
         f"Only V, W adapt: GAUSS {p['GAUSS']['adaptive_total']}, LEG {p['LEG']['adaptive_total']} adaptive; fixed design "
         f"{p['GAUSS']['fixed_design_params']} vs {p['LEG']['fixed_design_params']}.", "count not reproducible"],
        ["D4", f"NPCR {f(PAPER['npcr'], 6)} / UACI {f(PAPER['uaci'], 6)}",
         f"True differential NPCR {f(t4['one_pixel_plaintext_change']['npcr'], 2)}% (one pixel). Plain vs cipher "
         f"{f(t4['plain_vs_cipher']['npcr'], 5)} / {f(t4['plain_vs_cipher']['uaci'], 4)}%. Paper UACI matches no comparison.",
         "no diffusion; UACI unexplained"],
        ["D5", f"S&P PSNR ≈ {f(PAPER['psnr_sp_approx'])} dB, 'comparable or better' than [41]",
         f"PSNR(original, noisy cipher) {f(t5[0]['psnr_noisy_cipher'], 3)}–{f(t5[-1]['psnr_noisy_cipher'], 3)} dB = paper; "
         f"actual decryption {f(t5[0]['psnr_decrypted'], 3)} / {f(t5[1]['psnr_decrypted'], 3)} / {f(t5[2]['psnr_decrypted'], 3)} dB ≈ [41].",
         "wrong quantity, and lower is worse"],
        ["D6", f"key-change cipher PSNR < {f(PAPER['psnr_key_sensitivity_max'])} dB",
         f"Independent uniform images: {f(ks['x0_lsb']['psnr_ref_independent_uniform'], 4)} dB analytically; < 5 dB needs "
         f"anti-correlation. The 1-bit change of X0[0] gives an identical keystream; +{ks['x0_min_surviving']['x0_shift_ulp']} ulp gives "
         f"{f(ks['x0_min_surviving']['psnr_cipher_pair'], 3)} dB.", "impossible as stated"],
        ["D7", f"entropy {f(PAPER['entropy_cipher'], 5)} better than {f(PAPER['entropy_cipher_ref'], 5)}",
         f"Uniform-cipher distribution {f(t3['bootstrap_uniform']['value'], 5)} ± {f(t3['bootstrap_uniform']['std'], 2)}; "
         f"difference = {f(t3['paper_difference_in_sd']['value'], 2)} sd.", "noise"],
        ["D8", "receiver decrypts with the synchronized estimate",
         f"Needs |k − k̂| ≲ 1/a = 8e-9; LEG sync error RMS {f(two['rms_key_error'], 3)} → {pct(two['mismatch_rate'])} bytes "
         "wrong. Only f̂ = f (exact cancellation) decrypts.", "fails"],
        ["D9", f"diagonal correlation {f(PAPER['corr_diag_text'])} (text) vs {f(PAPER['corr_diag_table'])} (table)",
         f"Here {f(d['t2'][('cipher', 'd')]['corr'], 2)} with noise sd {f(d['t2'][('cipher', 'd')]['noise_sd_1_over_sqrtN'], 2)}.",
         "typo; sign is noise"],
    ]
    return "## 3. Consistency checks D1–D9\n\n" + md_table(["ID", "paper", "finding", "verdict"], rows) + "\n"


def section_sync(d) -> str:
    s = d["sync"]
    rows = []
    for key in (("BEL", "n/a"), ("GAUSS", "time"), ("LEG", "time"), ("GAUSS", "state"), ("LEG", "state")):
        r = s[key]
        rows.append([key[0], key[1], f(r["J"]), f(r["J_paper"]) if r["J_paper"] else "—",
                     f"{f(r['conv_1pct'], 3)} / {f(r['conv_5pct'], 3)} / {f(r['conv_10pct'], 3)}",
                     f(r["conv_paper"]) if r["conv_paper"] else "—", pct(r["E_final_rel"]), f(r["corr_f_fhat_mean"], 3)])
    pr = d["paired"]
    prow = []
    order = [("default", "default"), ("q", "100"), ("q", "1000"), ("q", "10000"), ("poles", "-10"), ("poles", "-50"),
             ("poles", "-100"), ("omega", "0.5"), ("omega", "2"), ("omega", "5"), ("omega", "10"), ("sigma", "0.25"),
             ("sigma", "1"), ("order", "3"), ("order", "5"), ("order", "7"), ("beta", "10"), ("beta", "100")]
    for fac, val in order:
        cells = []
        for inp in ("time", "state"):
            r = pr.get(("LEG_vs_GAUSS", fac, val, inp))
            if r is None:
                cells += ["—", "—"]
                continue
            cells += [f"{spct(r['median_rel_diff'])} [{spct(r['ci95_lo'])}, {spct(r['ci95_hi'])}]", f(r["wilcoxon_p"], 2)]
        b = pr.get(("LEG_vs_BEL", fac, val, "time"))  # sigma varies only the GAUSS arm: no LEG-vs-BEL pair
        prow.append([fac, val, *cells, ratio(b["median_rel_diff"]) if b and paired_ok(b) else "—"])
    return f"""## 4. Synchronization: Legendre vs Gaussian vs plain BEL (Stages 5–6)

Lü drive (A1) → Genesio–Tesi response (A2), control u = −kE − f̂ − u_r (eq 32), poles −30 (A4), q = {f(d['cfg']['control']['q'])}
(A6, calibrated once so BEL hits the paper's J = 0.226, then frozen for every arm), α = 0.01, β = 1, r = 0.08 (paper).

{md_table(["arm", "input", "J", "paper J", "t_conv 1/5/10% (s)", "paper t_conv", "‖E(10)‖/‖E(0)‖", "corr(f, f̂)"], rows)}

Paired comparison over 20 attractor ICs, one factor at a time around the frozen point (`fair_sweep_paired.csv`):
median relative difference in J, bootstrap 95% CI, Wilcoxon p (n = 20; 1.9e-6 is the minimum possible). Negative = LEG better.
The last column is the median ratio of LEG's J to BEL's ("—" where fewer than 10 of 20 pairs are finite).

{md_table(["factor", "value", "LEG vs GAUSS, time", "p", "LEG vs GAUSS, state", "p", "J_LEG / J_BEL, time"], prow)}

q = 1 and use_ur = False are omitted: GAUSS/LEG diverge there (dynamically, confirmed at dt/4), except LEG-state without
u_r, which survives where GAUSS-state diverges. That is the one qualitative LEG advantage found.

{fig('fig09_error_e1.png')}

{fig('sweep_paired.png')}
"""


def section_comm(d) -> str:
    rows = [[ad] + [f(comm_rms(d, m, ad), 2) for m in ("sine", "multifreq", "square")]
            for ad in ("oracle", "innovation", "none")]
    pole = [[r["poles"], f(r["abs_G1"], 2), f(r["abs_G2"], 3), f(r["decrypt_err_amp"], 3)] for r in d["enc_poles"]]
    erows = []
    for ad in ("oracle", "innovation", "none"):
        for dist in (True, False):
            r = enc_row(d, ad, dist)
            erows.append([ad, "cos t" if dist else "0", f(r["rms_1_10"], 3), f(r["rms_e2"], 2), f(r["corr_m_x2"], 4),
                          f(r["rms_leak"], 2)])
    fine = enc_row(d, "none", False, dt=2.5e-5)
    return f"""## 5. Observer-based secure communication (Stages 7–8)

Chua transmitter (γ = 0.0385, A11: the printed 0.385 is not chaotic), observer poles −20/−25/−30 (A10), d = cos t.
RMS(m_r − m) over [1, 10] s, unit-amplitude messages (`comm_rms.csv`):

{md_table(["adaptation (A12)", "sine", "multifreq", "square"], rows)}

`oracle` needs the unmeasurable error e (diagnostic only); `innovation` is implementable but leaks m into the adaptation;
`none` is a plain Luenberger observer. Unit-amplitude messages also push the transmitter off its attractor
(`fig_transmitter_growth.png`); recovery stays exact because m cancels from the error dynamics.

**n-shift encryption** (n = 30, h = 2, key x2; `encrypted_comm.csv`, dt = 1e-4):

{md_table(["adaptation", "d", "decryption RMS", "RMS e2 (key error)", "corr(m, x2)", "RMS of m read off x2"], erows)}

At dt/4 the plaintext read straight off the carrier, wrap(h − n·x2), has RMS error {f(fine['rms_leak'], 2)} and corr(m, x2) =
{f(fine['corr_m_x2'], 6)}: the transmitter slides on the cipher's wrap seam. Analytic key-error gain vs observer speed
(`encrypted_poles.csv`): |G2(j)| tends to 1/α = 0.1, never to 0.

{md_table(["observer poles", "|G1(j)|", "|G2(j)|", "decryption error amplitude"], pole)}

{fig('fig13_multifreq.png')}

{fig('fig15_encrypted.png')}
"""


def section_image(d) -> str:
    ik = d["imgkeys"]
    krows = []
    for lab, name in (("LEG", "LEG sync, y2"), ("GAUSS", "GAUSS sync, y2"), ("BEL", "BEL sync, y2"),
                      ("chua", "Chua observer, x̂2"), ("ideal", "ideal f̂ = f, y2")):
        r = ik[(lab, "sender_x2_receiver_y2")]
        krows.append([name, f(r["rms_key_error"], 3), pct(r["mismatch_rate"]), f(r["psnr_decrypted"], 3)])
    t2 = d["t2"]
    corr = [[img] + [f(t2[(img, dd)]["corr"], 3) for dd in "hvd"] for img in ("plain", "cipher")]
    t3 = d["t3"]
    ent = [[q.replace("_", " "), f(t3[q]["value"], 6), f(t3[q]["std"], 2) if t3[q]["std"] else "",
            f(t3[q]["paper"], 5) if t3[q]["paper"] else "", t3[q]["note"]]
           for q in ("plain", "cipher", "cipher_GAUSS_key", "cipher_BEL_key", "cipher_chua_key", "bootstrap_uniform",
                     "expected_uniform_analytic", "paper_difference_in_sd", "chi_square_cipher")]
    t4 = [[k.replace("_", " "), f(r["npcr"], 6), f(r["uaci"], 6)] for k, r in d["t4"].items()]
    t5 = [[f(r["density"]), f(r["psnr_decrypted"], 4), f(r["psnr_noisy_cipher"], 4), f(r["ref41_as_reported"], 3)]
          for r in d["t5"]]
    ks = [[k, r["x0_shift_ulp"], pct(r["mismatch_rate"]),
           "none" if int(r["first_mismatch_index"]) < 0 else r["first_mismatch_index"], f(r["psnr_cipher_pair"], 4),
           f(r["psnr_decrypt_wrong_key"], 4)] for k, r in d["ks"].items()]
    n_cls = len({r["class"] for r in d["eq"]})
    m_min = d["ks"]["x0_min_surviving"]["x0_shift_ulp"]
    cam = next(r for r in d["cand"] if r["used"] == "True")
    close = min(d["cand"], key=lambda r: abs(float(r["diff_vs_paper"])))
    return f"""## 6. Image encryption and its security metrics (Stages 9–10)

Keystream K = floor(1.25·10⁸·k̂ + 539) mod 256 from the LEG-synchronized Genesio y2 sampled every 1 ms after t = 1 s
(A13, A22), XOR with the 256×256 camera image (A14; entropy {f(cam['entropy'], 5)} vs the paper's {f(PAPER['entropy_plain'], 5)},
so not the paper's image; the closest skimage candidate is {close['image']} at {f(close['entropy'], 5)}).

**Two parties** (sender keys with the drive x2, receiver with its synchronized estimate; `image_keys.csv`):

{md_table(["receiver key", "RMS key error", "bytes wrong", "PSNR(original, decrypted) dB"], krows)}

**Adjacent-pixel correlation** (Table 2; noise sd ≈ {f(t2[('cipher', 'd')]['noise_sd_1_over_sqrtN'], 2)}):

{md_table(["image", "horizontal", "vertical", "diagonal"], corr)}

**Entropy** (`table3_entropy.csv`):

{md_table(["quantity", "value", "sd", "paper", "note"], ent)}

**NPCR / UACI in %** (`table4_differential.csv`):

{md_table(["comparison", "NPCR", "UACI"], t4)}

**Salt-and-pepper noise on the cipher** (Table 5; densities A23):

{md_table(["density", "PSNR(original, decrypted)", "PSNR(original, noisy cipher)", "[41] as reported"], t5)}

**Key sensitivity** (A16; `key_sensitivity.csv`). Of the {len(d['eq'])} keys X0[0] + m ulp (m = 0…{len(d['eq']) - 1}) only
**{n_cls}** give distinct states at t0 (`key_equivalence.csv`): the Lü flow first contracts, and rounding erases small
offsets. The smallest change that survives is +{m_min} ulp.

{md_table(["variant", "X0[0] shift (ulp)", "key bytes changed", "first changed byte", "PSNR(cipher, cipher') dB", "PSNR(original, wrong-key decryption) dB"], ks)}

{fig('fig16_image.png')}

{fig('fig19_key_sensitivity.png')}

{fig('fig21_references.png')}
"""


def section_assumptions(d) -> str:
    cfg = d["cfg"]
    rows = []
    for aid, entry in sorted(cfg["assumptions"].items(), key=lambda kv: int(kv[0][1:])):
        vals = "; ".join(f"`{p}` = {get_path(cfg, p)}" for p in entry["paths"])
        rows.append([aid, entry["desc"], vals])
    return ("## 7. Assumptions register\n\nEvery value the paper leaves out lives in `configs/default.yaml` "
            f"(config hash `{config_hash(cfg)}`).\n\n" + md_table(["ID", "what", "value(s)"], rows) + "\n")


def section_deviations(d) -> str:
    lle = {(r["system"], r["variant"]): r for r in d["lle"]}
    gt = next(r for (s, v), r in lle.items() if s == "genesio" and "default" in v)
    ch = next(r for (s, v), r in lle.items() if s == "chua" and "printed" in v)
    return f"""## 8. Deviations, decisions and limitations

- **Source of the paper's numbers.** The paper PDF is not in this repository. The reported values used here are the
  ones quoted in `REPLICATION_WORKFLOW.md` (`src/belsync/paper.py`). Paper Tables 3/4 and Figs 17–21 are mapped to
  the replication's outputs by inference.
- **A2.** The "standard" Genesio–Tesi (6, 2.92, 1.2) is periodic (LLE {f(gt['lle'], 2)}), not chaotic. It is kept
  as the default because that is what the paper most likely used; c = 1.15 is chaotic and is in the config as `c_alt`.
- **A11.** Chua with the printed γ = 0.385 is not chaotic (LLE {f(ch['lle'], 2)}). Stages 7–8 use γ = 0.0385 and report both.
- **Calibration (A6).** The pre-calibration default (q = 1) does not synchronize: the lumped uncertainty contains a
  term linear in the error that the slow estimator cannot cancel. q was set once, on the BEL arm, to reproduce the
  paper's J_BEL, then frozen for all arms.
- **Added sweep factor.** β ∈ {{10, 100}}, applied identically to all arms, to test whether LEG wins once learning
  is actually active. It does so only modestly (time input, β = 100).
- **Strict expected failures.** Criteria from the plan that the replication refutes are recorded as strict xfails
  (the suite fails if they start passing): final error < 1% and corr(f, f̂) > 0.9 for most arms (Stage 5), and oracle
  decryption with d = cos t (Stage 8).
- **Observer adaptation (A12).** The paper does not say what drives the observer's estimator; three variants are reported.
- **Key sensitivity (A16).** Flipping the last bit of X0[0] = 1.0 is absorbed by the integrator. The smallest change that
  survives is used as an additional variant.
- **LLE table.** `lle.csv` is written by the slow Stage 1 test, not by an experiment script.
- Full stage-by-stage log: `NOTES.md`.
"""


def section_repro() -> str:
    return """## 9. Reproduction

```
uv venv .venv && .venv/bin/pip install -e .[dev]
.venv/bin/python -m pytest -q -m "slow or not slow"   # full suite (~14 min); default run skips slow tests
.venv/bin/python -m experiments.run_all               # regenerate every table and figure, then this report (~30 min)
.venv/bin/python -m experiments.run_all --report      # rebuild REPORT.md only
```

All randomness goes through `numpy.random.default_rng(seed)` with the seed from the config; re-running reproduces
identical tables. Each experiment writes a run record (config hash, seed, git commit, wall time) to `results/runs/`.
"""


def section_figures() -> str:
    rows = [[f"[{name}](results/figures/{name})", cap] for name, cap in FIGURES.items()]
    return "## 10. Figure index\n\n" + md_table(["figure", "content"], rows) + "\n"


def render() -> tuple[str, set[str]]:
    d = load_data()
    comp, covered = comparison_rows(d)
    head = """# Replication report: Legendre-polynomial BEL chaos synchronization and image encryption

Paper: Rahiman, Majidi, Khorashadizadeh, *"Secure communication and image encryption using emotional learning-based
chaos synchronization"*, Multimedia Tools and Applications (2026) 85:680, doi:10.1007/s11042-026-21846-x.
Replication in Python following `REPLICATION_WORKFLOW.md`; generated by `experiments/make_report.py` from
`results/tables/*.csv`. Do not edit by hand.
"""
    comp_sec = ("## 2. Paper vs replication: every reported number\n\n"
                + md_table(["quantity", "paper", "replication", "match", "source table"], comp) + "\n")
    parts = [head, section_verdict(d), comp_sec, section_d(d), section_sync(d), section_comm(d), section_image(d),
             section_assumptions(d), section_deviations(d), section_repro(), section_figures()]
    return "\n".join(parts), covered


def main():
    text, _ = render()
    REPORT.write_text(text)
    print(REPORT)


if __name__ == "__main__":
    main()
