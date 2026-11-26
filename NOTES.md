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
