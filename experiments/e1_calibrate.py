"""Stage 5 calibration (run once, then freeze into configs/default.yaml).

Rule (fixed before looking at results): keep the A4 default poles and choose q (A6) by bisection on
log10(q) so the BEL arm gives the paper's J = 0.226, holding alpha, beta, r at the published values.
Only stable points (linearized margin < 0, Stage 4) are eligible. A coarse poles x q grid is also
recorded for context.
"""
import csv
import math
from concurrent.futures import ProcessPoolExecutor

from belsync.config import RESULTS, apply_overrides, load
from belsync.metrics import J
from belsync.sync import SyncLoop, simulate_sync

TARGET = 0.226
POLES = [-10.0, -30.0, -50.0, -100.0]
QS = [1.0, 1e2, 1e3, 1e4]


def bel_J(args):
    pole, q = args
    cfg = apply_overrides(load(), {"control.poles": [pole] * 3, "control.q": q})
    margin = SyncLoop(cfg, "BEL").stability_margin()
    r = simulate_sync(cfg, "BEL")
    return pole, q, margin, J(r["t"], r["E"], T=cfg["metrics"]["J_T"]), r["diverged"]


def main():
    cfg = load()
    grid = [(p, q) for p in POLES for q in QS]
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(bel_J, grid))
    pole = cfg["control"]["poles"][0]
    # bracket at the default pole
    at = sorted((q, j) for p, q, m, j, d in rows if p == pole and m < 0 and math.isfinite(j))
    lo = max(q for q, j in at if j > TARGET)
    hi = min(q for q, j in at if j < TARGET)
    a, b = math.log10(lo), math.log10(hi)
    for _ in range(12):
        mid = 0.5 * (a + b)
        _, q, m, j, d = bel_J((pole, 10**mid))
        rows.append((pole, q, m, j, d))
        print(f"bisect q={q:.4g} J={j:.5f}")
        if j > TARGET:
            a = mid
        else:
            b = mid
        if abs(j - TARGET) / TARGET < 0.002:
            break
    q_star = float(f"{10 ** (0.5 * (a + b)):.3g}")
    final = bel_J((pole, q_star))
    rows.append(final)
    path = RESULTS / "tables" / "calibration_grid.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["poles", "q", "stability_margin", "J_BEL", "diverged"])
        for p, q, m, j, d in sorted(rows):
            w.writerow([p, f"{q:.6g}", f"{m:.4f}", f"{j:.6g}", d])
    print(path)
    print(f"CHOSEN poles={pole} q={q_star} J_BEL={final[3]:.5f} margin={final[2]:.3f}")


if __name__ == "__main__":
    main()
