# Replication notes

Log of each stage: what was built, test results, surprises, deviations from `REPLICATION_WORKFLOW.md`.

## Stage 0: scaffolding and config (2026-11-25)

- Built: `pyproject.toml` (package `belsync`, src layout, pytest config with a `slow` marker excluded by default), `configs/default.yaml`, `belsync.config` (`load`, `apply_overrides`, `config_hash`, `make_rng`, `Run`).
- Environment: Python 3.12 venv at `.venv` (system Python is 3.14 without numpy), created with `uv`.
- Assumption IDs: the YAML has an `assumptions:` index that maps each ID A1–A17 to a description and the config paths it governs. The test checks that every ID is present and that every path resolves, which can't be done with YAML comments.
- Chua transmitter/observer ICs aren't given in the paper either; filed under A3 (`chua.X0`, `chua.Xhat0`).
- `Run` records config hash, seed, git commit (`no-git`: the project isn't a git repository yet), and wall time to `results/runs/*.json`.
- Tests: 4 passed.

## Stage 1: chaotic systems (2026-11-25)

- Built: `systems.py` (Lü, Genesio–Tesi, Chua right-hand sides, linear parts `*_A`, nonlinear parts, Jacobians, `chua_g`), `lyapunov.py` (Benettin on the variational equation, DOP853 with rtol = atol = 1e-9, renormalised every 1 s, returns NaN if the trajectory escapes), `experiments/e0_attractors.py` → `results/figures/attractors.png`.
- Tests: 22 passed, slow tests included (hand-computed RHS, linear parts match A, Chua A matches the paper's matrix, `chua_g` continuity/slopes, origin equilibria, analytic Jacobian vs finite differences, boundedness, LLE table, NaN on escape).
- LLE over T = 1000 s after a 100 s transient (`results/tables/lle.csv`):

  | system | variant | LLE | chaotic? |
  |---|---|---|---|
  | Lü | A1 (36, 20, 3) | 1.322 | yes |
  | Genesio–Tesi | A2 default (6, 2.92, 1.2) | −0.0001 | **no: periodic orbit** |
  | Genesio–Tesi | A2 alt c = 1.15 | 0.0995 | yes |
  | Chua | γ = 0.385 (as printed in A_c) | 0.0030 | **no: quasi-periodic torus** |
  | Chua | γ = 0.0385 (A11 alt) | 0.350 | yes (double scroll) |

- **Surprise 1 (A2).** The "standard" Genesio–Tesi parameters (6, 2.92, 1.2) sit in a periodic window: LLE ≈ 0 from 5 different ICs, and the y1 peaks repeat with period ~4. Nearby (6, 2.92, 1.15), (6, 2.85, 1.2) and (6.5, 2.92, 1.2) are chaotic (LLE ≈ 0.1); c ≤ 1.05 escapes to infinity. **Decision:** keep (6, 2.92, 1.2) as the default. These are the values the sync literature (and probably the paper) uses, and the response system is driven onto the Lü trajectory, so its free-running chaos doesn't affect the sync experiment. `genesio.c_alt = 1.15` is available for a sensitivity check. Deviation from plan: the plan's "Genesio LLE > 0.1" test is replaced by "Lü LLE > 0.1, and at least one Genesio variant > 0.05". Also, with the plan's threshold of 0.1, even the chaotic alt (0.0995) would fail narrowly.
- **Surprise 2 (A11).** Chua with γ = 0.385 (a = −1.27, b = −0.68) is not chaotic: LLE 0.002–0.006 over 600 s from 8 different ICs, and the attractor is a torus band. γ = 0.0385 gives the double scroll (LLE 0.35). This confirms §5's preliminary hint and supports the "0.0385 typo" hypothesis. Config keeps the printed value in `chua.gamma` (so the A_c test matches the paper) and `chua.gamma_alt = 0.0385`. Which one Stage 7 uses is decided there; both will be reported.
- The plan wanted the Chua chaos test to write to NOTES.md. Instead it writes to `results/tables/lle.csv`, so test runs don't append to the notes; the values are copied above by hand.

## Stages 0–1 audit (2026-11-26)

- Re-ran the full suite (slow included): 22/22 green before changes.
- Added 9 tests for gaps in the Stage 0–1 coverage:
  - `apply_overrides` returns a copy and raises on unknown paths (Stage 6 sweeps depend on this). The config hash ignores key order.
  - **LLE estimator validated against classic Lorenz** (σ=10, ρ=28, β=8/3): matches 0.9056 within 0.05. A stable linear system returns its slowest eigenvalue. So the Stage 1 "not chaotic" findings for Genesio (6, 2.92, 1.2) and Chua γ=0.385 are not artifacts of the estimator.
  - Chua is bounded for both γ values. The Chua Jacobian is correct on the outer (slope b) segment. `chua_rhs` inputs work as eqs 43–44 need: `d` enters x1 only, `extra` is additive, `y_nl` replaces x1 inside g only.
  - The gate figure `attractors.png` exists.
- Tests: 31 passed (`-m "slow or not slow"`, ~28 s).

## Stage 2: basis functions (2026-11-26)

- Built: `bases.py` with `legendre(z, m)` (recursion), `legendre_closed` (eq 33), `gaussian_rbf` (eq 7: exp(−(z−μ)²/σ²)), `bel_sensory`, and `make_basis(kind, input_mode, params)`. The factory returns a callable `Basis` with `.nb`; φ(t, E, s) → (3, nb). It also has `approximation_rms`, `param_count_table`, and `write_param_count_csv`. `experiments/e0_bases.py` writes `results/tables/basis_param_counts.csv` and `basis_approx.csv`.
- Test-first: the tests failed (ImportError), then I implemented. Tests: 37 in stage 2, **68 passed in total** (slow included).
- **Finding (offline approximation, deviation from plan).** The plan wanted RMS < 0.05 for both bases when fitting h(z) = sin(3z) + z² on [−1, 1] with 5 functions. Results:

  | basis | setting | n | RMS |
  |---|---|---|---|
  | LEG | order 4 (paper, P0..P4) | 5 | **0.0546** (fails 0.05) |
  | LEG | order 5 | 6 | 0.0032 |
  | LEG | order 7 | 8 | 0.0001 |
  | GAUSS | σ = 0.25 | 5 | 0.176 |
  | GAUSS | σ = 0.5 (default) | 5 | 0.0483 |
  | GAUSS | σ = 1.0 | 5 | 0.0136 |

  I verified the LEG value two ways: numpy `legfit` matches to 1e-10, and the continuous L2 projection gives 0.0545. The residual is the odd P5 component of sin(3z), which P0..P4 can't represent. So with equal basis counts, **the static approximation test does not favour Legendre**: Gaussian with σ = 1 is 4× better. The result depends strongly on the test function and on σ, so it is weak evidence either way. The dynamic comparison in Stages 5–6 is what counts. Test changed to: fits work (< 0.1), GAUSS meets 0.05, LEG matches legfit, and LEG crosses 0.05 at order 5 (this pins down the cause).
- **D3 (parameter counts).** Only V and W adapt (eqs 35–36), so GAUSS and LEG both have 2·5 = 10 adaptive parameters per channel (30 in total); BEL has 2 per channel (6 in total). The fixed design choices are μ (5) + σ (1) = 6 for GAUSS and ω + order = 2 for LEG. Neither count reproduces the paper's "15 vs 6 trainable". If the paper counts the Gaussian's fixed μ and σ as trainable, that's a property of a *different* algorithm (a CRBENN with adaptive centers), not the one being compared here.
- Audit fix: `bel_sensory` returned a view of `s`, so modifying φ in place would have corrupted `s`. The new test caught it, and the function now copies. Also added: |φ| ≤ 1 for any t and E (including |E| up to 1e6) in both input modes, list inputs, and output-CSV checks.

## Stage 3: emotional learning core (2026-11-26)

- Built: `bel.py` with
  - `ClassicBEL` (eqs 1–6: A = S·V, A_th = max S, O = S·W, E = ΣA − ΣO, ΔV = αS·max(0, R − ΣA), ΔW = βS(E − R)). A_th is reported but, as in the printed eqs, it is not added into E.
  - `EmotionalEstimator` (eqs 34–36) with `fhat` and `weight_derivs`.
  - `init_weights` (A7).
  - `toy_tracking`: a scalar plant e' = −λe + f − f̂ [− s/r], with s = p·e, integrated with fixed-step RK4. Diverged runs give a NaN tail. Stage 6 will reuse it.
- Test-first: collection failed (ImportError), then I implemented. **87 tests pass** (slow included, ~63 s).
- Toy plant: f = 2 sin t + 0.5, LEG basis with z = sin t, so f = 0.5·P0 + 2·P1 exactly. RMS(f − f̂) over t ∈ [15, 20] s, α = 0.01:

  | β | LEG | GAUSS | BEL (φ = s) |
  |---|---|---|---|
  | 1 (paper) | 0.303 | 0.283 | 0.382 |
  | 5 | 0.124 | 0.102 | 0.229 |
  | 20 (test value) | 0.079 | 0.123 | 0.146 |
  | 100 | 0.022 | 0.033 | 0.086 |

  The test uses **α = 0.01, β = 20**. With the paper's β = 1 the plan's 0.2 bar isn't met within 20 s. Learning is slow, but it does converge: at T = 200 s with β = 1, RMS = 0.004 and the weights reach [0.50, 2.00, 0, 0, 0].
- **Finding: plain BEL is a monotone adaptive gain, not an estimator.** With φ = s the combined weight obeys d(V − W)/dt = α·max(s,0)·s + β·s² ≥ 0 for *any* s. So f̂ = θ·s with θ non-decreasing, and it can't represent f. Its low tracking error comes from high-gain feedback: e → 0 as θ grows. On the toy plant θ reaches 29 after 200 s and keeps growing, and the error persists (RMS e 0.05). LEG, by contrast, **identifies** the true coefficients: at β = 5, T = 200 s, the weights are [0.5, 2, 0, 0, 0] and RMS e ≈ 1e-6. This explains §5's note that "plain BEL sometimes did better, sometimes diverged". For Stage 5, comparing J alone can't tell learning from gain. Also report the weight trajectories and corr(f, f̂).
- Sign check: reversing the learning sign makes tracking diverge (NaN), which proves the update law has the right sign.
- The robust term s/r lowers the toy error at the paper's gains.

## Stage 4: controller, Lyapunov design, integrator (2026-11-26)

- Built:
  - `control.py`: `design_k` (k = A − diag(poles), B = I), `design_P` (solve_continuous_lyapunov, symmetrised), `robust_term` (s/r), `control` (u = −kE − f̂ − u_r, s = PE).
  - `integrate.py`: `rk4` (fixed step; records every `record_every` steps plus the final one; stops and fills NaN on non-finite values or |x| > 1e12), `pack`/`unpack`.
  - `metrics.J` (eq 58, trapezoid; NaN if diverged).
  - `sync.SyncLoop`: the closed-loop RHS on [X, Y, V, W], with `ideal=True` mode (f̂ = f, u_r = 0), `parts()` for diagnostics, and `linearized_error_matrix`/`stability_margin`. `SyncLoop` was pulled forward from Stage 5 because two Stage 4 tests need the full loop.
- Test-first: collection failed (ImportError), then I implemented. **117 tests pass** (fast suite + slow suite run separately, ~5 min).
- Test-design fix: the RK4 order check on x' = −x + sin t gave an error ratio of 9.8 instead of 16. The integrator is fine: that problem's leading error terms cancel near dt ≈ 0.15 (the error changes sign between dt = 0.2 and 0.1), and its ratios approach 16 as dt shrinks (13.5, 14.9). x' = −x and x' = x·cos t give 16.1–16.3. The test now uses x' = x·cos t (non-autonomous).
- The ideal feedback-linearization check passes: ‖E(t)‖ = ‖E0‖·e^{−30t} to a relative error of 1e-6.
- **Finding: the pre-calibration default (poles −30, q = 1) does not synchronize.** GAUSS and LEG diverge to NaN, and BEL reaches J = 2e7 (its gain grows until it catches the error, as in Stage 3). Cause: the lumped uncertainty f = ΔA·Y + g(Y) − l(X) with ΔA = A_Genesio − A_Lü, and since Y = X + E, **f contains ΔA·E, which is linear in the error** (ΔA has entries 36, −35, −20). The paper's proof treats f as a bounded disturbance, but it isn't one. With the estimator off, E' ≈ (A_cl + ΔA − P/r)·E. Max Re eig of that matrix:

  | poles \ q | 1 | 1e2 | 1e3 | 1e4 |
  |---|---|---|---|---|
  | −10 | +25.5 | −36.4 | −599 | −6224 |
  | −30 | **+5.9** | −14.7 | −202 | −2077 |
  | −50 | −14.0 | −26.4 | −139 | −1264 |
  | −100 | −64.0 | −70.1 | −126 | −689 |

  With the paper's α = 0.01, β = 1 the estimator learns too slowly (Stage 3) to cancel ΔA·E, so every point with a positive margin is unstable in simulation. **Stage 5 calibration must exclude those points** (`SyncLoop.stability_margin()` flags them). I have *not* changed the frozen defaults here, because choosing poles and q is Stage 5's calibration step.
- Stable points: poles −50/q 1 gives J ≈ 8.90 for all arms (|E(10)| ≈ 2.8: bounded, *not* synchronized). Poles −30/q 1e2 gives BEL 3.20, GAUSS 8.07, LEG 7.83 (BEL best again: monotone gain). Poles −30/q 1e4 gives BEL 0.0049, GAUSS 0.0093, LEG 0.0093. This matches §5: GAUSS and LEG are within ~1% of each other. The paper's J = 0.226 is between these, so the calibration grid will need q in roughly [1e2, 1e4].
- dt convergence (A15): J at dt = 1e-4 vs 5e-5 differs by ≤ 3e-4 (relative) at both stable settings, for all arms. dt = 1e-4 stays.
- Open question for Stage 5: if the plan's A (the Lü linear part) were replaced by the Genesio linear part, f would lose the ΔA·E term (only the y1² nonlinearity would grow with E). The plan's §2.1 specifies the Lü A, so I kept it. I'll note this as a possible reading of the garbled eq 40, not implement it.
- Performance: one 10 s run at dt = 1e-4 takes 10–25 s (pure numpy, ~400k RHS calls). Stage 6 (~1000+ runs) will need a faster RHS (specialised per-arm kernels or vectorising over ICs). I'll deal with that at Stage 6.

## Stage 5: synchronization experiment and calibration (2026-11-26)

- Built:
  - `metrics.convergence_time` (A17: first t with ‖E‖ < frac·‖E0‖ that holds for ≥ 0.1 s; inf if never).
  - `sync.simulate_sync` (returns t, X, Y, E, f, f̂, u, s, V, W, diverged, stability_margin).
  - `experiments/e1_calibrate.py` (grid + bisection) and `experiments/e1_sync_compare.py` (table + figs 06–11 + f̂/weight figures).
- **Calibration** (rule fixed before running: keep A4 poles −30, bisect log10 q so BEL J = 0.226, stable points only, α/β/r as published): **q = 455 → J_BEL = 0.2256** (−0.2%), margin −88.7. Frozen into `configs/default.yaml` (`control.q`, plus a `calibration:` block). Full grid in `results/tables/calibration_grid.csv`. At fixed q, J depends mainly on q (via u_r = P E / r) and only weakly on the poles. The point poles −10 / q 1e4 blew up numerically: its linear margin is −6224, but BEL's monotone gain grows until RK4 becomes unstable (§5 "plain BEL sometimes diverged"). The two Stage 4 tests about the pre-calibration default now pin q = 1 explicitly.
- **Results under the frozen config** (`results/tables/sync_J.csv`):

  | arm | input | J | paper J | t_conv 1/5/10 % (s) | ‖E(10)‖/‖E0‖ | corr(f, f̂) mean |
  |---|---|---|---|---|---|---|
  | BEL | n/a | 0.2256 | 0.226 | 0.49 / 0.41 / 0.29 | 3.6% | 0.999 |
  | GAUSS | time | 1.268 | — | ∞ / 0.46 / 0.43 | 10.9% | 0.10 |
  | LEG | time | 1.250 | 0.1661 | ∞ / 0.46 / 0.43 | 10.9% | 0.06 |
  | GAUSS | state | 1.135 | — | ∞ / 0.46 / 0.43 | 9.5% | 0.89 |
  | LEG | state | 1.136 | 0.1661 | ∞ / 0.46 / 0.43 | 9.9% | 0.93 |

  Paper convergence: BEL ≈ 0.6 s, LEG ≈ 0.03 s. Here BEL 5% = 0.41 s, LEG 5% = 0.46 s.
- **D1.** Paper: 0.226 → 0.1661 is a **−26.5%** change, not the "6%" stated. Here LEG vs BEL is **+454%** (time input) / +403% (state): LEG is ~5× *worse*.
- **D2.** LEG vs GAUSS, same input: **−1.4%** (time), **+0.1%** (state). No meaningful difference.
- **Why.** With the paper's α = 0.01, β = 1, the GAUSS and LEG estimators barely contribute (`fig_sync_fhat.png`). f swings by ±400 at chaotic speed while f̂ stays near 0. With time input, z = sin(t) can't represent a chaotic f at all (corr ≈ 0.06–0.10). J is therefore set by −kE − u_r alone, which is why GAUSS ≈ LEG. BEL's φ = s turns into a monotone adaptive gain (Stage 3): ‖V − W‖ jumps to ~25 in 0.3 s and keeps growing (`fig_sync_weights.png`). That adds feedback gain, so f̂ = θ·s ≈ f via high gain (corr 0.999) and J is lower. BEL "wins" through gain, not learning.
- **Reference floors** (perfect estimator f̂ = f): without u_r, J = ‖E0‖²/(60·T) = 0.1567 (test passes, matches to 1e-3). With u_r at q = 455, the decay rate is 30 + P/r = 124.8, giving J = 0.038. The paper's LEG J = 0.1661 sits just above the no-u_r floor. That's consistent with near-perfect cancellation at poles ≈ −30 *without* a robust term, or with different ICs/poles. It can't be reproduced with the published α, β under these assumptions.
- Plan criteria that fail, recorded as **strict xfails** (the suite fails if they start passing): ‖E(10)‖ < 1% for every arm, and corr(f, f̂) > 0.9 for GAUSS-time, LEG-time, GAUSS-state. LEG-state passes (min corr 0.926).
- Figures: the paper's inset is drawn as a separate 0–0.6 s zoom panel, because an inset hid t = 6–10 s data. Colours are fixed per arm (BEL blue, GAUSS orange, LEG aqua) and input mode is shown by line style.
- Tests: **138 passed + 8 xfailed** (slow included, ~7 min). Reproducibility is bit-identical.
- Implication for Stage 6: the verdict can't rest on this one calibrated point. The sweep over q, poles, α/β-related factors, and ICs decides whether LEG ever beats GAUSS or BEL.

## Stage 6: fair comparison sweep (2026-11-26)

- Built:
  - `sweep.py`: `sample_attractor_ics`, `build_cells`, `run_cell`/`run_sweep`, `summarize_cells`, `paired_table`, `paired_wilcoxon`, `bootstrap_median_ci`, `recheck_cells`, `classify_divergence`.
  - `experiments/e2_fair_sweep.py`, with `--replot` to rebuild figures from the CSVs.
  - `sync.simulate_sync_batch`.
- **Performance refactor.** The model code is now batch-capable (state (N, D)): Lü/Genesio RHS, bases, estimator, `unpack`, `rk4` (diverged rows NaN-frozen, others continue), and `SyncLoop`. It's one implementation; single runs are N = 1 without the batch axis. A test checks batch vs single to 1e-10. A batch of 20 ICs takes 25–36 s (≈7× faster). Full sweep: 73 cells × 20 ICs = 1460 runs in ~6.5 min on 16 cores, plus ~3 min for the dt/4 re-checks.
- Test-first: collection failed (ImportError), then I implemented. pytest's `pythonpath` now includes the repo root, so tests can import `experiments/`.
- **ICs:** Lü starts uniform in [−10, 10]³, Genesio starts at a known attractor point + N(0, 0.2²), escapes are rejected, then each runs 50 s. ‖E0‖ = 8.7–41.6 (`sweep_ics.csv`), larger than the default IC's 9.7.
- **Factors** (one at a time around the frozen point): q {1, 1e2, 1e3, 1e4}, poles {−10, −50, −100}, ω {0.5, 2, 5, 10} (time input only), σ {0.25, 1} (GAUSS only), use_ur {False}, Legendre order {3, 5, 7} (LEG only; read "m" as the polynomial order), plus **β {10, 100} (an addition to the plan)**. Stage 5 showed the published β = 1 leaves the estimators idle, so β is needed to see whether LEG beats GAUSS once learning actually happens. It's applied identically to all arms. β = 1000 was left out: the weight-dynamics rate β·nb·P·dt ≈ 3.8 exceeds RK4's stability limit at dt = 1e-4.
- **Divergence classification** (cells with any divergence re-run at dt/4):
  - BEL q = 1e4: 95% diverged at dt = 1e-4 → 0% at dt/4 → **numerical**. BEL's monotone gain grows by ~β·s² ≈ 1e7/s and blows up RK4 within 1 ms. At dt/4 the median J is 0.033, still below GAUSS/LEG (0.037).
  - GAUSS/LEG q = 1 (80%), and GAUSS-time, GAUSS-state, LEG-time with use_ur = False (100%) → **dynamical**: identical divergence times at both dt values, and positive linear margins (+5.9 / +6.1, Stage 4).
  - LEG-state with use_ur = False survives (J = 11.1, 0/20 diverged) while GAUSS-state diverges 20/20. This is the one qualitative LEG advantage found.
- **Paired LEG vs GAUSS** (median relative difference in J over 20 ICs, bootstrap 95% CI, Wilcoxon; `fair_sweep_paired.csv`, `sweep_paired.png`):
  - Time input (paper-faithful): LEG is lower in **every** cell, almost always on all 20 ICs (p = 1.9e-6, the minimum possible for n = 20). The size is tiny at the published gains: default **−1.3% [−1.55, −1.21]**, ω −1.3 to −1.5%, order −1.3 to −1.5%, poles −0.6 to −1.2%, q −0.2 to −3.2%, σ = 0.25 −2.5%, σ = 1 **+0.3%** (GAUSS better). It grows only once learning is turned up: β = 10 −2.4%, **β = 100 −17.0% [−18.4, −15.0]**.
  - State input: no consistent winner. Default +0.17% (p = 0.053); β = 100 +0.14% (p = 0.65); q = 100 −11.8%; σ = 0.25 −6.7%; β = 10 +3.6%; σ = 1 +2.3%; poles −10 +1.0%.
- **Paired LEG vs BEL:** BEL is better in every cell with finite pairs, by +29% (poles −100) up to +2924% (use_ur = False, state). LEG never beats BEL. More learning helps BEL more (β = 100: BEL 0.038 vs LEG 0.34–0.91).
- **ω and Legendre order have almost no effect** (J changes < 1%). This is consistent with the estimator barely contributing at the published gains.
- Dynamic toy (paper remark after eq 36, use_ur = False): the static approximation error is non-increasing in the order, as it must be for nested subspaces. The dynamic tracking error drops once f is representable (order 1: 0.46, order 2: 0.27, order 3: 0.061) and then plateaus but is *not* monotone (order 4: 0.062 > order 3: 0.061), because more weights take longer to learn.
- **Verdict (Stage 6 gate).** *Does LEG beat GAUSS?* With the paper's time input z = sin(ωt): yes, consistently in sign across all 20 ICs and every factor level except σ = 1, but by only ~1–3% at the published α, β. That's far below the J differences the paper reports, and below what any practical criterion would notice. The gap grows to ~17% only when β is raised 100×. With state input there's no consistent winner (−12% to +4% depending on the factor; n.s. at the default). *Is it robust?* The time-input sign is robust; the size is not (it depends on β, σ, and q). *Does LEG beat the plain-BEL estimator, the comparison the paper actually reports (§4.1)?* **No**: BEL has lower J in every non-divergent cell. The cause is structural (Stage 3): with φ = s, BEL is a monotone adaptive gain, not an estimator. The paper's headline (LEG J = 0.1661 < BEL J = 0.226) does not replicate under these assumptions.
- Tests: **158 passed + 8 xfailed** (slow included, ~12 min). The tests also check that the sweep tables are complete (one row per cell × IC, nothing blank, every divergence classified).
- Side effect: the slow Stage 1 test regenerates `lle.csv`. After the batch refactor, the Genesio c = 1.15 LLE reads 0.0985 instead of 0.0995 (−1%), while Lü and Chua are unchanged to 5 digits. This is consistent with a last-bit floating-point difference in the refactored Genesio RHS, amplified over the 1000 s chaotic trajectory. It's within finite-time LLE noise, and the chaotic/non-chaotic classification is unchanged.

## Stage 7: observer-based secure communication (2026-11-26)

- Built:
  - `observer.py`: `chua_params`, `observer_gain` (place_poles on (A_cᵀ, Cᵀ)), `make_message`, `ObserverLoop` with three adaptation variants, `simulate_observer`.
  - `experiments/e3_secure_comm.py` → `comm_rms.csv`, fig12/13/14, `fig_transmitter_growth.png`.
- New assumptions: **A18** (message amplitude 1, square period 2 s) and **A19** (observer estimator: Q = I, r = 0.08, LEG basis, time input). The paper gives none of these.
- **γ decision (A11):** `chua.use_gamma: alt` (0.0385). A chaotic carrier is the point of the scheme, and the printed 0.385 is quasi-periodic (Stage 1). Both are reported. Since g_c(y′) appears identically in the transmitter and the observer, the error dynamics ė = (A_c − LC)e + B_d(d − f̂ − u_r) don't depend on the transmitter state at all. γ enters only through A_c, so the RMS differs by just ~5% between γ values.
- Observer poles placed at [−20, −25, −30] for both γ. (A_c, C) is observable. L = [64.0, 176.8, 1382.0] for γ = 0.0385.
- Test-first: collection failed (ImportError), then I implemented. **22 Stage 7 tests pass.**
- **Message cancellation verified:** with d = 0 and no estimator, e(t) is identical (≤ 1e-9) for sine vs square messages, while the transmitters differ. With d = cos t and the oracle estimator, the recovery error is still message-independent. m_r − m = e₁ exactly.
- **Results (γ = 0.0385, d = cos t, RMS(m_r − m) over [1, 10] s, `comm_rms.csv`):**

  | variant | sine | multifreq | square |
  |---|---|---|---|
  | oracle (LEG) | 0.00051 | 0.00051 | 0.00051 |
  | innovation (LEG) | **0.44** | **0.32** | **0.22** |
  | none (Luenberger) | 0.00066 | 0.00066 | 0.00066 |

  Oracle with GAUSS: 0.000512; with BEL: 0.000518 (LEG ~1% and 2% better). Oracle and none are identical across messages, which is the cancellation property again. The plan's oracle threshold of 0.05 is met with a 100× margin.
- **Finding: the estimator contributes almost nothing here.** Fast observer poles alone suppress d to ~7e-4. Also, with z = sin(ωt), ω = 1, **d = cos t is exactly orthogonal to every function of sin t** over a period (symmetry t → π − t), so the LEG estimator can't represent d at *any* order (tested: projection coefficients are 0 to 1e-10). The 23% gain of oracle over none comes from the robust term u_r, not from learning.
- **Finding: the innovation variant leaks the message.** s ∝ y′ − Cx̂ = e₁ + m, so f̂ and u_r are driven by m and distort recovery by 22–44% of the message amplitude. The error scales with the amplitude (tested). `oracle` is not implementable (it needs e). So the paper's scheme has no implementable adaptive variant that beats plain Luenberger.
- **Finding: unit-amplitude messages drive the transmitter off its attractor.** With m = 0, |x₂| < 0.6 for both γ. The injection L·m with |L| ~ 1e3 pushes the 3-segment Chua into its outer regions, where the dynamics are unstable saddle-foci. Max|X| over 10 s: sine 755, multifreq 748, square 3.3e4. For the square wave the growth is exponential (~0.22 s⁻¹; 3.3e5 by t = 20 s). Recovery stays exact (1.6e-9) because e never sees X, but a physical circuit would saturate. A sine at amplitude 0.01 stays bounded (max|X| ≈ 5), but then the disturbance-induced error is 5–7% of the message. Even a 0.01 square wave leaves the attractor (350): the discontinuity in L·m kicks x₃.
- **Consequence for Stage 8:** the cipher key is K = x₂ with precondition |x₂| ≤ h = 2, and the encrypted signal |En| ≤ 2 is injected as the message. Expect the transmitter to leave the attractor and K to violate the range. Stage 8's range test will catch that.
- Tests: **180 passed + 8 xfailed** (full suite, slow included, ~13 min).

## Stage 8: n-shift cipher and encrypted communication (2026-11-26)

- Built:
  - `cipher.py`: `wrap`, `f1` (eq 50, piecewise as printed), `NShiftCipher` (encrypt eq 51 / decrypt eq 55, `in_domain`, scalar fast path for use inside the ODE RHS).
  - `observer.py`: `ObserverLoop(cipher=...)`. The transmitter injects L·En with En = f1ⁿ(m, x2), the receiver decrypts Ên = y′ − Cx̂ with key −x̂2. Added `simulate_encrypted` and `disturbance_response` (analytic G(jω) of the Luenberger error).
  - `experiments/e4_encrypted_comm.py` → `encrypted_comm.csv`, `encrypted_n_sweep.csv`, `encrypted_poles.csv`, `fig15_encrypted.png`.
- New assumptions: **A20** (Fig 15 message: sin 20t, amplitude 1; the paper doesn't say which) and **A21** (f1 outside its printed domain |m+K| ≤ 2h: `strict` = NaN, `modular` = wrap; the two are identical inside the domain).
- Test-first: collection failed (ImportError), then I implemented. Cipher identities hold: f1 is a bijection on [−h, h] for fixed K, f1ⁿ(m, K) = m + nK (mod 2h), decrypt∘encrypt = id, a key error ΔK costs exactly n·ΔK, and a cipher-text error passes through unamplified.
- **Channel identities:** Ên − En = e₁ exactly, and e(t) is the same with and without encryption (≤ 1e-9), so cancellation survives the cipher. Decryption error = wrap(e₁ + n·e₂), checked against the simulation to 1e-8.
- **Finding 1: with d = cos t, decryption fails for every variant.** Decryption RMS over [1, 10] s: oracle 1.42, innovation 1.10, none 1.33. That's at the scale of the whole cipher range (h = 2), i.e. the output is noise. The cause is structural, not tuning. Only x₁ is measured, and d enters the x₁ equation, so at the output d is indistinguishable from α·e₂. As the observer poles → −∞, G₁(j) → 0 but **G₂(j) → −1/α = −0.1** (`encrypted_poles.csv`: |G₂| = 0.093 at the A10 poles, 0.0999 at 10× faster). The key error is therefore ≈ 0.1·cos t whatever L is, and n = 30 turns it into a ±3 shift. With n = 1 the error would be 0.05 RMS; it grows linearly in n until it wraps (`encrypted_n_sweep.csv`). Keeping the error under 1% at n = 30 would need |d| ≲ 0.0036. Stage 7's e₁-based RMS (5e-4) hid this, because the plain channel never uses x̂₂.
- With d = 0: `none` decrypts exactly (RMS 0). `oracle` leaves 0.011 because the estimator's weights learned during the transient keep injecting f̂ ≠ 0 (V is monotone, φ = Legendre(sin t) is persistent). `innovation` fails (1.23) because s contains En.
- **Finding 2: the cipher feedback captures the transmitter, and the carrier leaks the plaintext.** Injecting L·En with |L₂·h| ≈ 350 makes x₂ slide onto the cipher's wrap seam m + n·x₂ = h (mod 2h). So x₂ = (h − m)/n, En chatters between −h and +h (|En| > 0.95h on 99.3% of samples), and the Chua loses its double scroll (|X| < 1 vs |x₁| ≈ 3 free). Anyone with an estimate of x₂ reads the message as wrap(h − n·x₂) without the cipher. With the true x₂: corr(m, x₂) = −0.997, leak RMS 0.053 at dt = 1e-4. At dt/4 these become **−0.99999 and 0.0034**: the chatter shrinks with dt, so this is a real sliding mode, not an RK4 artifact. This also explains why the key never leaves its domain (|x₂| ≤ 0.103 < h, `frac_key_out_of_range` = 0), contrary to the Stage 7 expectation, and why `strict` and `modular` give identical results.
- γ printed vs alt: within 1–5% everywhere, the same as Stage 7. State input (z = tanh e₁) doesn't help either (oracle 1.43).
- Plan criterion that fails, recorded as a **strict xfail**: oracle decryption RMS < 0.05 with d = cos t.
- Fig 15 (replication): transmitted En vs m, decryption with d = 0 and d = cos t, the key error against the −d/α limit, and the plaintext read off x₂.
- Tests: **210 passed + 9 xfailed** (full suite, slow included, ~14 min). Stage 8 adds 31 tests (30 pass, 1 strict xfail).

## Stage 9: image encryption (2026-11-26)

- Built:
  - `image_crypto.py`: `load_image` (A14), `keystream` (eq 61), `xor_encrypt` / `xor_decrypt` (row-major flattening), `byte_mismatch`, `key_signal`. `key_signal` samples the key candidates every `key_dt` from `key_t0` on: Lü x₂ and Genesio y₂ from the §4.1 loop under any arm or the ideal f̂ = f loop, or Chua x₂ and x̂₂ from the §4.2 observer.
  - `metrics.entropy`, `metrics.psnr`.
  - `experiments/e5_image_security.py` (Stage 9 part) → `image_keys.csv`, `image_key_delta.csv`, `image_candidates.csv`, `fig16_image.png`. Key signals are cached in `results/cache/` (gitignored, keyed by config hash). A fresh run takes ~3 min on 5 processes; 65 536 samples need 66.5 s of simulated time.
- New assumption **A22**: the key signal comes from the LEG arm with time input, i.e. the paper's method (`image.key_arm`, `image.key_input`).
- Config fix: `image.a` was written `125.0e6`, which PyYAML (YAML 1.1) loads as a **string**. It's now `1.25e+8`; `keystream` also casts a and b to float. Nothing used it before this stage.
- Test-first: collection failed (ImportError), then I implemented.
- **Test image (A14).** camera resized to 256×256 has entropy **7.1156** vs the paper's 6.9830, so it isn't the paper's image. Among the skimage candidates, chelsea (6.9847) and grass (7.0105) come closest. That's suggestive, not an identification, so I kept camera as A14 specifies (`image_candidates.csv`).
- **Same keystream on both sides (A13, paper-faithful):** exact decryption for every key source. Cipher entropy is 7.9971–7.9978 (paper 7.9973; that comparison is Stage 10, D7).
- **D8, two parties (sender keys with the drive x₂, receiver with its synchronized estimate):**

  | key source | RMS key error | byte mismatch | PSNR(original, decrypted) |
  |---|---|---|---|
  | LEG sync (y₂) | 0.548 | 99.64% | 7.80 dB |
  | GAUSS sync (y₂) | 0.550 | 99.60% | 7.80 dB |
  | BEL sync (y₂) | 0.133 | 99.58% | 7.82 dB |
  | Chua observer (x̂₂) | 0.055 | 99.60% | 7.79 dB |
  | ideal f̂ = f (y₂) | 4.5e-15 (max 2.8e-13) | **0%** | ∞ |

  With a = 1.25e8, a byte matches only if |k − k̂| ≲ 1/a = 8e-9. Measured mismatch vs an injected key offset δ follows the floor-crossing law P = δ·a (`image_key_delta.csv`, within 15% over 1e-3 ≤ δa < 1). Full garbage starts at δ ≈ 1e-8. Every learned estimator leaves a key error 7–8 orders of magnitude too large, so the receiver's image is noise (about 255/256 of bytes wrong, the chance rate). Only exact feedback linearization (f̂ = f, which needs both full states) decrypts: E decays at rate 30 and is at round-off level by t₀ = 1 s. **The paper's scheme decrypts only if the receiver regenerates the sender's exact signal, which defeats the purpose of synchronization.** The Chua observer fails for the reason found in Stage 8: e₂ → −d/α.
- Fig 16 (replication): original, encrypted, same-key decryption (top row), and receiver decryptions with the LEG, Chua, and ideal keys (bottom row).
- Tests: **235 passed + 9 xfailed** (full suite, slow included, ~13.5 min). Stage 9 adds 25 tests.

## Stage 10: image security metrics (2026-11-26)

- Built:
  - `metrics`: `adjacent_pairs`, `adjacent_correlation`, `entropy_uniform_expected`, `chi_square_uniform`, `npcr_uaci`, `npcr_uaci_random`, `psnr_independent_uniform`, `salt_pepper`.
  - `image_crypto`: `flip_lsb`, `ulp_shift`, `sync_state_at`, `equivalence_classes`.
  - `belsync/paper.py`: the paper's reported numbers, as quoted in the brief. The PDF isn't in the repo, so only those values are available.
  - `e5_image_security.py` Stage 10 part → `table2_correlation`, `table3_entropy`, `table4_differential`, `table5_noise`, `key_sensitivity`, `key_equivalence` (CSV), Figs 17–21.
- **Numbering:** Table 2 (correlation) and Table 5 (S&P noise) are named in the brief. Tables 3/4 (entropy, NPCR/UACI) and Figs 17–21 (histograms, scatter, key sensitivity, noise, references) are my **inferred** mapping.
- New assumption **A23**: S&P densities 0.01 / 0.05 / 0.1. The paper reports three levels without values; these reproduce the [41] column closely (below). Config also gains `n_bootstrap` (100), `corr_pairs_plot` (5000), `ulp_scan_max` (256).
- Test-first: collection failed (ImportError), then I implemented. Two of my own test expectations were wrong and were corrected: 10·log₁₀(255²/10922.5) = **7.7476** dB (not 7.7484), and the ulp of 1.25e8 is 2⁻²⁶ (not 1.25e8·2⁻⁵²).
- Cipher = camera ⊕ keystream(LEG y₂) (A13/A22). Results:
  - **D9 / Table 2.** Plain h/v/d correlations are 0.975 / 0.985 / 0.965. Cipher: −0.0029 / −0.0030 / **+0.0058**. The noise scale is 1/√N ≈ 0.0039, so every cipher value is consistent with zero and the sign of the paper's ±0.0002 carries no information.
  - **D7 / Table 3.** Cipher entropy is 7.99709 (paper 7.9973). Over 100 uniform random keystreams, entropy = 7.99719 ± 0.00029 (95% range 7.99662–7.99772), and the analytic 8 − 255/(2N ln 2) = 7.99719. The paper's 7.9973 sits at the 65th percentile and its comparator's 7.9972 at the 52nd. Their difference is **0.35 sd**, i.e. noise. Chi-square of the cipher histogram: 264.6, p = 0.33 (uniform). The GAUSS/BEL/Chua keys give 7.9971–7.9974.
  - **D4 / Table 4.**
    - The true differential (one plaintext pixel +1, same key) gives NPCR **0.0015%** = 1/65 536 and UACI 2e-5%. The keystream ignores the plaintext, so there is no diffusion.
    - Plain vs cipher: NPCR 99.62%, UACI 33.17%. For two independent uniform images the reference is NPCR 99.609%, UACI 33.46%.
    - The paper's NPCR 99.6628 is +2.2 sd from the random reference. Its **UACI 24.63 matches none of the comparisons**: plain-vs-cipher gives 33.2%, and two ciphers under different keys give 26.5% (82% NPCR, 5-ulp key, see below).
    - The paper's numbers are therefore not a plaintext-differential test of this cipher.
  - **D5 / Table 5** (densities 0.01 / 0.05 / 0.1):
    - PSNR(original, decrypted noisy cipher) = **27.8 / 20.9 / 17.7 dB**. That's close to what the paper attributes to method [41] (31.8 / 21.5 / 18.4).
    - PSNR(original, noisy cipher) = **7.77 / 7.61 / 7.38 dB**, which matches the paper's "≈ 8 dB".
    - So the paper's Table 5 most likely reports the noisy cipher against the original (lower is worse, not "comparable or better"), and [41]'s numbers are what this XOR cipher's actual decryption gives. XOR is pixel-wise, so noise corrupts exactly the hit pixels (tested).
  - **D6 / A16, key sensitivity: the 1-bit key change does nothing.**
    - Flipping the LSB of X0[0] = 1.0 (+2.2e-16) gives a **bit-identical keystream**: 0 of 65 536 bytes differ. For the first ~0.05 s the Lü flow pulls x₁ onto x₂ at rate a₁ = 36. That shrinks the offset below half an ulp, and RK4 rounding erases it by t ≈ 0.06 s, before chaos can amplify it.
    - Scanning X0[0] + m ulp for m = 0…256 gives only **10 distinct (X, Y) states at t₀** (`key_equivalence.csv`). Whole runs of neighbouring keys (up to ~70 ulps) produce the same keystream, so the effective key space along X0[0] is ~25× coarser than float64.
    - The full state including weights has 49 classes, but a weight-only ulp difference is also absorbed: m = 3 differs only in V, W at t₀ and still gives an identical keystream (checked). Classes are therefore defined on (X, Y).
    - The smallest surviving change, **+5 ulp**, leaves the first **5237 bytes (20 rows, 7.8%) identical**: the key difference needs until t = 6.2 s to grow from ~1e-15 to 1/a = 8e-9, at 1.09 /s, close to the Lü LLE of 1.32. Overall 82.3% of bytes differ.
    - PSNR between the two cipher images is **8.77 dB** vs the paper's claim < 5 dB. Two independent uniform images give 7.75 dB analytically, and < 5 dB would need MSE > 20 563, i.e. *anti*-correlated ciphers. The claim is not achievable by any XOR keystream cipher whose output looks uniform.
    - A 1-bit change of a (ulp of 1.25e8) changes no bytes at all.
    - b = 539 → 538 changes every byte, but only by K ⊕ (K−1), which sets few bits. The wrong-key decryption shows the image at **24.3 dB** (Fig 19).
- Tests: Stage 10 adds 27 tests (20 fast, 7 slow). Full suite: **262 passed + 9 xfailed** (slow included, ~13.5 min). Regenerating the Stage 9 outputs with the new config left them byte-identical.

## Stage 11: report (2026-11-26)

- Built:
  - `experiments/make_report.py` writes `REPORT.md` entirely from `results/tables/*.csv`, the frozen config, and `belsync.paper`. Every number in its tables comes from a file, and the verdict text pulls its figures from the same values.
  - `experiments/run_all.py` runs every experiment in order plus the LLE test, then the report; `--report` rebuilds the report only.
  - `paper.py` gains the D3 parameter counts (15 / 6).
- Report contents: verdict; a paper-vs-replication row for **every** number in `PAPER` plus the qualitative Figs 12–16 claims; D1–D9 table; synchronization (single run + paired sweep); secure and encrypted communication; image security; assumptions register A1–A23 with values; deviations and limitations; reproduction commands; figure index.
- **Full regeneration from scratch** (`run_all`, ~26 min; image key signals recomputed, not cached): every table is identical to the committed one except the `wall_per_sim_s` timing column of the two sweep tables. That confirms instruction 6 (determinism) across all 11 stages. The sweep PNGs were rewritten too.
- Report fixes caught on review:
  - Pipes inside cells (|k − k̂|, |m+K|, |G(j)|) broke the markdown tables and are now escaped.
  - A hand-typed "7.5×" is now computed.
  - LEG-vs-BEL is shown as a J ratio (×1.29 to ×30.2) and summarized only over cells with ≥ 10 of 20 finite pairs; the mostly-diverged q = 1 and q = 1e4 BEL cells are excluded.
- Tests (`test_stage11_report.py`, 10):
  - `REPORT.md` equals a fresh render (no stale report).
  - Every `PAPER` key appears in the comparison table, and D1–D9 and every assumption are listed.
  - The figure index matches `results/figures/` exactly, every link resolves, and every cited CSV exists.
  - The headline numbers match the CSVs, and `run_all` covers every `experiments/e*.py`.
  - The verdict's fixed sentences still hold on the data.
- **Verdict:** see REPORT.md §1. LEG vs GAUSS is about −1.3% (time input, consistent in sign, practically negligible) and has no consistent sign with state input. BEL beats LEG everywhere it can be compared. The paper's J_LEG = 0.1661 is not reproduced. The secure-communication, encryption, and image-security claims fail or are noise-level as detailed.
- Tests: **272 passed + 9 xfailed** (full suite, slow included, ~13.5 min).
