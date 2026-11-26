"""Stage 1 figure: attractors of Lü, Genesio–Tesi (default + alt) and Chua (printed + alt gamma)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from belsync import systems as S
from belsync.config import RESULTS, load


def traj(rhs, p, x0, T=150.0, skip=50.0):
    t = np.linspace(skip, T, 40000)
    sol = solve_ivp(lambda _, x: rhs(x, p), (0, T), x0, method="DOP853",
                    rtol=1e-9, atol=1e-9, t_eval=t)
    return sol.y


def main():
    cfg = load()
    lu, gt, ch = cfg["lu"], cfg["genesio"], cfg["chua"]
    panels = [
        ("Lü (A1)", traj(S.lu_rhs, lu, cfg["ic"]["X0"])),
        (f"Genesio–Tesi c={gt['c']} (A2 default)", traj(S.genesio_rhs, gt, S.GENESIO_ATTRACTOR_IC)),
        (f"Genesio–Tesi c={gt['c_alt']} (A2 alt)", traj(S.genesio_rhs, dict(gt, c=gt["c_alt"]), S.GENESIO_ATTRACTOR_IC)),
        (f"Chua γ={ch['gamma']} (printed)", traj(S.chua_rhs, ch, ch["X0"])),
        (f"Chua γ={ch['gamma_alt']} (A11 alt)", traj(S.chua_rhs, dict(ch, gamma=ch["gamma_alt"]), ch["X0"])),
    ]
    fig = plt.figure(figsize=(17, 3.6))
    for i, (title, y) in enumerate(panels, 1):
        ax = fig.add_subplot(1, len(panels), i, projection="3d")
        ax.plot(*y, lw=0.3)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.set_zlabel("x3")
    fig.tight_layout()
    out = RESULTS / "figures" / "attractors.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
