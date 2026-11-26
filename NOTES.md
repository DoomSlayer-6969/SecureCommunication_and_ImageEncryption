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
