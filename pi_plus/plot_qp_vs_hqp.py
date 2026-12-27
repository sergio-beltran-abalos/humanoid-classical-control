"""Draw the comparison of compare_qp_hqp.py (figs/qp_vs_hqp.npz -> .png).

Usage:
    python plot_qp_vs_hqp.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import proxsuite  # noqa: F401  (load before matplotlib)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
FIGS = HERE / "figs"
NPZ = FIGS / "qp_vs_hqp.npz"
OUT = FIGS / "qp_vs_hqp.png"

C_QP = "#d62728"     # red   -> weighted QP
C_HQ = "#1f77b4"     # blue  -> hierarchical HQP
# The HQP is dashed so that it is visible when both curves match (which is
# exactly what is being checked).
EST_QP = dict(color=C_QP, lw=1.6, ls="-")
EST_HQ = dict(color=C_HQ, lw=1.6, ls="--")


def main() -> None:
    d = np.load(NPZ)
    t, s = d["t"], int(d["s"])

    fig, ax = plt.subplots(2, 3, figsize=(16.5, 8.5))
    fig.suptitle("PI Plus, LIPM/ZMP walk:  weighted QP (red)  vs  "
                 "hierarchical HQP + null space (blue)", fontsize=13)

    def sombra(a):
        """Mark the first cycle: it does not count as steady state."""
        a.axvspan(0, t[s], color="0.85", zorder=0)
        a.grid(alpha=0.3)

    # 1) Feet error ----------------------------------------------------------
    a = ax[0, 0]
    a.plot(t, d["feet_qp"], label="weighted QP", **EST_QP)
    a.plot(t, d["feet_hq"], label="HQP", **EST_HQ)
    a.set_title("Feet error (max of L and R)")
    a.set_ylabel("mm")
    sombra(a)
    a.legend(fontsize=8)

    # 2) CoM error -----------------------------------------------------------
    a = ax[0, 1]
    a.plot(t, d["com_qp"], **EST_QP)
    a.plot(t, d["com_hq"], **EST_HQ)
    a.set_title("CoM error (x,y) vs LIPM")
    a.set_ylabel("mm")
    sombra(a)

    # 3) ZMP error -----------------------------------------------------------
    a = ax[0, 2]
    a.plot(t, d["zmp_qp"], **EST_QP)
    a.plot(t, d["zmp_hq"], **EST_HQ)
    a.set_title("Error of the implicit ZMP vs the reference")
    a.set_ylabel("mm")
    sombra(a)

    # 4) leak of the highest priority task -----------------------------------
    a = ax[1, 0]
    a.plot(t, d["leak_qp"], label="weighted QP (it drags the feet)", **EST_QP)
    a.plot(t, d["leak_hq"], label="HQP (exact hierarchy)", **EST_HQ)
    a.set_title("Leak of the feet task:  ||Jc v - k e||")
    a.set_ylabel("mm/s")
    a.set_xlabel("t [s]")
    sombra(a)
    a.legend(fontsize=8)

    # 5) Summary as bars -----------------------------------------------------
    a = ax[1, 1]
    etiquetas = ["feet max", "CoM max", "ZMP median"]
    x = np.arange(len(etiquetas))
    bar = d["bar"]
    b1 = a.bar(x - 0.2, bar[0], 0.4, color=C_QP, label="weighted QP")
    b2 = a.bar(x + 0.2, bar[1], 0.4, color=C_HQ, label="HQP")
    a.bar_label(b1, fmt="%.2f", fontsize=7)
    a.bar_label(b2, fmt="%.2f", fontsize=7)
    a.set_xticks(x, etiquetas, fontsize=9)
    a.set_ylabel("mm")
    a.set_title(f"Steady state.  ZMP inside: "
                f"QP {d['inside'][0]:.0f}%  vs  HQP {d['inside'][1]:.0f}%")
    a.grid(alpha=0.3, axis="y")
    a.legend(fontsize=8)

    # 6) Table --------------------------------------------------------------
    a = ax[1, 2]
    a.axis("off")
    a.text(0.0, 0.98, "\n".join(str(d["texto"]).splitlines()),
           family="monospace", fontsize=8.6, va="top")

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT, dpi=130)
    print(f"Plot saved to {OUT}")


if __name__ == "__main__":
    main()
