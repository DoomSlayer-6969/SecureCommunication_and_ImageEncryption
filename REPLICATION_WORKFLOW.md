# Replication Workflow — Legendre-Polynomial BEL Chaos Synchronization & Image Encryption

**Paper:** Rahiman, Majidi, Khorashadizadeh, *"Secure communication and image encryption using emotional learning-based chaos synchronization"*, Multimedia Tools and Applications (2026) 85:680, doi:10.1007/s11042-026-21846-x
**Target language:** Python 3.11+ (numpy, scipy, scikit-image, matplotlib, pytest, pyyaml; optional: hypothesis)
**Audience:** a terminal coding agent. Work through the stages in order. Each stage has a goal, what to build, unit tests, and a gate that must pass before moving on.

---

## 0. Instructions for the coding agent (read first)

1. **Work stage by stage.** Do not start stage N+1 until `pytest -q` is fully green for stages 0…N and the stage gate is met.
2. **Test first.** For each stage, write the listed tests, watch them fail, then implement.
3. **Never tune arms separately.** The point of the study is a *fair* comparison of Gaussian vs Legendre bases. All arms share one frozen config (gains, poles, P, Q, r, α, β, ICs, dt). Any tuning happens once, on a declared calibration arm, and is then frozen.
4. **Every unspecified value is an assumption.** The paper leaves many parameters out. Each one lives in `configs/default.yaml` with an assumption ID (`A1`, `A2`, …, listed in §3). Never hard-code them.
5. **Log as you go.** Append a short entry to `NOTES.md` at the end of every stage: what was built, test results, surprises, and any deviation from this plan with the reason.
6. **Determinism.** All randomness goes through `numpy.random.default_rng(seed)` with the seed from config. Re-running an experiment must reproduce identical numbers.
7. **Don't silently "fix" the paper.** Where the paper's reported numbers look inconsistent (§4), implement *both* the paper-faithful computation and the corrected one, report both, and say which matches the paper's numbers.
8. **Final deliverable:** `REPORT.md` with a paper-vs-replication table for every reported number, all figures regenerated, and a clear verdict on the Legendre-vs-Gaussian claim.

---

## 1. Repository layout

```
replication/
├── pyproject.toml              # package "belsync", pytest config
├── configs/
│   └── default.yaml            # all parameters + assumption IDs
├── src/belsync/
│   ├── systems.py              # Lü, Genesio–Tesi, Chua right-hand sides
│   ├── integrate.py            # fixed-step RK4 on a stacked state vector
│   ├── lyapunov.py             # largest Lyapunov exponent (Benettin)
│   ├── bases.py                # Legendre, Gaussian RBF, plain-BEL "sensory" basis
│   ├── bel.py                  # classic BEL (eqs 1–6) + adaptive estimator (eqs 34–36)
│   ├── control.py              # gain k, Lyapunov P, robust term u_r, control law (eq 32)
│   ├── sync.py                 # Lü → Genesio synchronization experiment
│   ├── observer.py             # Chua transmitter + observer (eqs 43–48)
│   ├── cipher.py               # n-shift cipher f1 (eqs 50, 51, 55)
│   ├── image_crypto.py         # keystream (eq 61), XOR encrypt/decrypt
│   └── metrics.py              # J, convergence time, histogram, corr, entropy, NPCR/UACI, PSNR
├── experiments/
│   ├── e1_sync_compare.py      # Figs 6–11, J values
│   ├── e2_fair_sweep.py        # robustness study: Gaussian vs Legendre vs plain BEL
│   ├── e3_secure_comm.py       # Figs 12–14
│   ├── e4_encrypted_comm.py    # Fig 15
│   └── e5_image_security.py    # Fig 16–21, Tables 2–5
├── tests/                      # test_stage01_*.py … test_stage11_*.py
├── results/                    # generated: figures/*.png, tables/*.csv, runs/*.json
├── NOTES.md
└── REPORT.md
```

Run everything with: `pip install -e .[dev] && pytest -q && python -m experiments.e1_sync_compare` etc.

---

## 2. The method in clean form (implementation reference)

The PDF has extraction-garbled and partly inconsistent equations. Implement the forms below; they are the paper's equations rewritten consistently.

### 2.1 Drive and response systems (eqs 37–42)

Drive (Lü):
```
ẋ1 = a1 (x2 − x1)
ẋ2 = −x1 x3 + b1 x2
ẋ3 =  x1 x2 − c1 x3              A = [[−a1, a1, 0], [0, b1, 0], [0, 0, −c1]]
```
Response (Genesio–Tesi) with control u ∈ R³ (B = I₃):
```
ẏ1 = y2 + u1
ẏ2 = y3 + u2
ẏ3 = −a2 y1 − b2 y2 − c2 y3 + y1² + u3
```
Synchronization error `E = Y − X`. **Compute the lumped uncertainty directly** rather than through the paper's ΔA matrix (eq 40 has typos):
```
f(t) = [Genesio_rhs(Y) − Lu_rhs(X)] − A·E          # so that  Ė = A E + f(t) + u
```

### 2.2 Controller (eq 32) and Lyapunov design

```
u   = −k E − f̂ − u_r
k   : chosen so that A_cl = A − k has the desired poles (B = I ⇒ k = A − A_cl, A_cl = diag(poles))
P   : solves A_clᵀ P + P A_cl = −Q             (scipy.linalg.solve_continuous_lyapunov(A_cl.T, -Q))
s   = Eᵀ P B                                   (row vector, one entry per channel)
u_r = (1/r) s                                  (robust term; sign chosen so it opposes the error)
⇒  Ė = A_cl E + (f − f̂) − u_r
```
The paper's eqs 19–21 (Riccati-type condition with ρ) are optional; implement as a check only (A9).

### 2.3 Emotional estimator, shared by all arms (eqs 34–36)

Per channel i ∈ {1,2,3}, with basis vector φ_i(t, E):
```
f̂_i = (V_i − W_i)ᵀ φ_i
V̇_i =  α φ_i max(s_i, 0)        # amygdala: non-decreasing learning
Ẇ_i = −β φ_i s_i                # orbitofrontal cortex
```
Paper values: α = 0.01, β = 1, r = 0.08. Weights start at zero (A7).

### 2.4 The three bases (the "arms")

| Arm | Paper source | φ_i | # basis per channel |
|---|---|---|---|
| `BEL` | eqs 56–57 ("emotional estimator **without** Legendre") | `[s_i]` (sensory input = s) | 1 |
| `GAUSS` | CRBENN, eq 7 | `exp(−(z − μ_j)² / σ_j²)`, j = 1..5 | 5 |
| `LEG` | eqs 28, 33 | `[1, P1(z), P2(z), P3(z), P4(z)]` | 5 |

Input `z`: paper uses `z = sin(ωt)` for Legendre (A5). Implement both input modes for both GAUSS and LEG so the comparison is apples-to-apples:
- `input: time` → `z = sin(ω t)` (paper-faithful)
- `input: state` → `z = tanh(E_i / E_scale)` (ablation, keeps z in [−1, 1])

Legendre closed forms (eq 33): `P1 = z`, `P2 = (3z² − 1)/2`, `P3 = (5z³ − 3z)/2`, `P4 = (35z⁴ − 30z² + 3)/8`; general recursion `(i+1)P_{i+1} = (2i+1) z P_i − i P_{i−1}`.

### 2.5 Metric (eq 58)
```
J = (1/T) ∫₀ᵀ Eᵀ(t) E(t) dt,   T = 10 s
```
Paper: `J_LEG = 0.1661`, `J_BEL (without Legendre) = 0.226`; convergence ≈ 0.03 s (LEG) vs ≈ 0.6 s (BEL).

### 2.6 Observer-based secure communication (eqs 43–48, §4.2)

Chua transmitter, `g(x1) = b x1 + 0.5 (a − b)(|x1 + 1| − |x1 − 1|)`, disturbance `d(t) = cos t`:
```
A_c = [[−10, 10, 0], [1, −1, 1], [0, −15, −0.385]]
g_c(y) = [−10·g(y), 0, 0]ᵀ,   C = [1, 0, 0],   B_d = [1, 0, 0]ᵀ

Transmitter:  Ẋ  = A_c X + g_c(y′) + B_d d(t) + L m(t),   y′ = C X + m(t)
Observer:     X̂̇ = A_c X̂ + L (y′ − C X̂) + g_c(y′) + B_d (f̂ + u_r)
Error e = X − X̂:   ė = (A_c − L C) e + B_d (d − f̂ − u_r)        # m(t) cancels exactly
Recovered:    m_r = y′ − C X̂ = C e + m(t)
```
L from pole placement on (A_cᵀ, Cᵀ) (A10). Messages: `sin(20t)`; piecewise sine with ω = 1, 10, 50 on [0,3), [3,7), [7,10]; square wave.

### 2.7 Encrypted communication (eqs 49–55)

```
f1(m, K) = m + K + 2h   if −2h ≤ m+K < −h
         = m + K        if −h  ≤ m+K ≤  h
         = m + K − 2h   if  h  < m+K ≤ 2h
En(t)  = f1 applied n times with key K(t) = x2(t)          (n = 30, h = 2)
m̂(t)   = f1 applied n times to Ên(t) with key −K̂(t),  K̂ = x̂2
```
Transmitter uses `L·En(t)` and `y′ = C X + En(t)`; observer as in 2.6; `Ên = y′ − C X̂`.

### 2.8 Image encryption (eq 61)
```
K[n] = floor(k̂[n] · a + b) mod 256,   a = 125·10⁶,  b = 539
C = P XOR K      (P flattened to 1-D),    P = C XOR K
```
`k̂` = "the synchronized signal" (A13).

---

## 3. Assumptions register (put all of these in `configs/default.yaml`)

| ID | Missing / ambiguous in paper | Default | Sweep / note |
|---|---|---|---|
| A1 | Lü parameters a1, b1, c1 | 36, 20, 3 (standard Lü) | must be chaotic (Stage 1 test) |
| A2 | Genesio–Tesi a2, b2, c2 | 6, 2.92, 1.2 (standard) | must be chaotic |
| A3 | Initial conditions X(0), Y(0) | X0 = [1, 2, 3], Y0 = [−5, 5, 10] | Stage 6: 20 random ICs on the attractors |
| A4 | Closed-loop poles of A − k | [−30, −30, −30] | {−10, −30, −50, −100} |
| A5 | ω in z = sin(ωt) | 1.0 | {0.5, 1, 2, 5, 10} |
| A6 | Q (Lyapunov) | q·I, q = 1 | q ∈ {1, 10², 10³, 10⁴} — see §5 (paper's α, β are tiny relative to s) |
| A7 | Initial weights V(0), W(0) | zeros | — |
| A8 | Gaussian centers / widths | μ = linspace(−1, 1, 5), σ = 0.5 | σ ∈ {0.25, 0.5, 1.0} |
| A9 | ρ in eqs 20–21 | not used (verify 2ρ² ≥ r if implemented) | — |
| A10 | Observer gain L (Chua) | poles [−20, −25, −30] | {−5…−50} |
| A11 | Chua a, b (eq 59) | a = −1.27, b = −0.68 | Stage 1 checks chaos; if LLE ≤ 0 try γ = 0.0385 (likely typo for 0.385) and log it |
| A12 | Adaptation signal in the observer (e not measurable) | three variants: `oracle` (s = B_dᵀ P e, diagnostic), `innovation` (s from y′ − C X̂, leaks m), `none` (Luenberger only) | report all three |
| A13 | Which signal is "the synchronized signal" k̂ | Lü→Genesio slave state y2 after t = 1 s, sampled every Δ = 1 ms | also try observer x̂2 from Chua |
| A14 | Test image | `skimage.data.camera()` resized to 256×256, uint8 | paper's image not named; original entropy 6.9830 — compare |
| A15 | Integrator / step | fixed-step RK4, dt = 1e-4 s | dt-halving check (Stage 4) |
| A16 | Definition of "1-bit key change" | flip the least significant mantissa bit of X0[0] (float64) | also: flip lowest bit of the byte keystream seed |
| A17 | Convergence time definition | first t with ‖E(t)‖ < 5% of ‖E(0)‖ and staying below for ≥ 0.1 s | report 1%, 5%, 10% |

---

## 4. Reported numbers that need checking (implement both versions)

| ID | Paper claim | Why it needs checking | What to compute |
|---|---|---|---|
| D1 | "6% reduction in MSE" (abstract, §4.1) | 0.226 → 0.1661 is a **26.5%** reduction | report the actual relative change |
| D2 | Legendre beats **Gaussian** | §4.1 compares against eq 56 (plain BEL with s as input), not Gaussian CRBENN | run all three arms (Stage 5–6) |
| D3 | Gaussian has 15 trainable params vs Legendre 6 | In both adaptive laws only V, W adapt; μ, σ (and ω) are fixed design choices | table: adaptive params vs design hyper-params per arm |
| D4 | NPCR 99.6628 / UACI 24.6310 (differential attack) | With plaintext-independent XOR, changing 1 plaintext pixel changes exactly 1 cipher pixel (NPCR ≈ 0.0015%) | NPCR/UACI for (a) cipher(P) vs cipher(P with 1 pixel changed) and (b) plain vs cipher (section title suggests b) |
| D5 | S&P noise PSNR ≈ 8 dB, "comparable or better" than [41] (31.8 / 21.5 / 18.4 dB) | Higher PSNR of the decrypted image is better, so 8 dB is worse; ~8 dB is what you get comparing the original to the *noisy cipher* | PSNR(original, decrypted-noisy) **and** PSNR(original, noisy cipher) |
| D6 | Key sensitivity: PSNR between two cipher images < 5 dB | Two independent uniform 8-bit images give PSNR ≈ 7.75 dB analytically | compute and compare with 7.75 dB |
| D7 | Entropy 7.9973 better than 7.9972 | Expected entropy of any uniform-random 65 536-pixel image ≈ 7.9972 ± 0.0005; the difference is noise | bootstrap over 100 random keystreams |
| D8 | Receiver decrypts using the synchronized estimate | Multiplier a = 1.25·10⁸ ⇒ key bytes match only if \|k − k̂\| ≲ 4·10⁻⁹ | byte-mismatch rate vs sync error (Stage 10) |
| D9 | Correlation diagonal "0.0002" (text) vs "−0.0002" (Table 2) | Typo | report sign as computed |

---

## 5. Notes from a preliminary check (so you know what to expect)

- With the paper's α = 0.01, β = 1 and P from a Lyapunov equation with Q = I, **the learned estimator barely contributes**: all three arms gave J within ~1% of each other at every pole setting (e.g. poles at −100: J ≈ 1.99 for all). The linear feedback −kE dominates.
- Raising Q (which scales both s and u_r) shrinks J sharply (q = 10⁴, poles −30: J ≈ 0.0077 for GAUSS and LEG), but the Gaussian–Legendre difference stays around 1–2%. Plain BEL sometimes did *better* (its φ = s turns it into extra adaptive proportional gain) and sometimes diverged.
- Very high gains make RK4 unstable at dt = 2·10⁻⁴ (NaNs) — a numerical issue, not a controller result. Keep `gain·dt < ~2` or switch to a stiff solver.
- Image metrics with an XOR keystream from the Lü x2 signal: cipher entropy 7.9975; adjacent-pixel correlation ≈ 0.003; true differential NPCR = 0.0015%; plain-vs-cipher NPCR = 99.56%, UACI = 33.2%; salt-and-pepper PSNR of the decrypted image = 30.6 / 20.6 / 17.8 dB vs PSNR(original, noisy cipher) = 7.8 / 7.6 / 7.4 dB. The latter pair matches the paper's Table 5 values; the former closely matches the competing method [41] the paper reports.
- Chua with a = −1.27, b = −0.68, γ = 0.385 gave only a weakly positive LLE (~0.04) in a short run; γ = 0.0385 is clearly chaotic (~0.29). Confirm with a longer run in Stage 1.

These are indications under assumed parameters, not conclusions.

---

## 6. Stages

Stage 0 Scaffolding/config · 1 Chaotic systems · 2 Bases · 3 Emotional learning core · 4 Controller/Lyapunov/integrator · 5 Sync experiment (Figs 6–11) · 6 Fair comparison sweep · 7 Observer secure comm (Figs 12–14) · 8 n-shift cipher (Fig 15) · 9 Image encryption (Fig 16) · 10 Security metrics (Tables 2–5, Figs 17–21) · 11 Report.

(Full per-stage test lists were given in the original brief; each stage's tests live in `tests/test_stageNN_*.py` and are the executable form of that brief.)

---

## 7. Suggested agent prompt

> You are replicating the paper described in `REPLICATION_WORKFLOW.md`. Follow its stages in order, test-first, in Python. After each stage, run the full test suite, append to `NOTES.md`, and stop to summarize what you found before continuing. Do not tune comparison arms independently; all assumptions live in `configs/default.yaml`. Where the paper's numbers look inconsistent, compute both the paper-faithful and the corrected versions and report both.
