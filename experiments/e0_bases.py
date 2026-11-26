"""Stage 2 outputs: D3 parameter-count table and offline approximation RMS (LEG vs GAUSS)."""
import csv

import numpy as np

from belsync import bases as B
from belsync.config import RESULTS, load


def h(z):
    return np.sin(3 * z) + z**2


def main():
    bp = load()["basis"]
    tables = RESULTS / "tables"
    print(B.write_param_count_csv(bp, tables / "basis_param_counts.csv"))

    rows = []
    for m in (3, 4, 5, 6, 7):
        p = dict(bp, legendre_order=m)
        rows.append(("LEG", f"order={m}", m + 1, B.approximation_rms(h, p)["LEG"]))
    for sig in (0.25, 0.5, 1.0):
        p = dict(bp, gauss_sigma=sig)
        rows.append(("GAUSS", f"sigma={sig}", len(bp["gauss_centers"]), B.approximation_rms(h, p)["GAUSS"]))
    path = tables / "basis_approx.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["basis", "setting", "n_basis", "rms_residual", "is_default"])
        for kind, setting, nb, rms in rows:
            default = setting in (f"order={bp['legendre_order']}", f"sigma={bp['gauss_sigma']}")
            w.writerow([kind, setting, nb, f"{rms:.6f}", default])
    print(path)
    for r in rows:
        print(*r)


if __name__ == "__main__":
    main()
