"""Draw the comparison of compare_mpc_dcm.py (figs/mpc_vs_dcm.npz -> .png).

Usage:
    python plot_mpc_dcm.py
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
NPZ = FIGS / "mpc_vs_dcm.npz"
OUT = FIGS / "mpc_vs_dcm.png"

EST = {
    "ff": dict(color="#7f7f7f", lw=1.5, ls=":", label="open loop (analytic)"),
    "mpc": dict(color="#ff7f0e", lw=1.5, ls="--", label="MPC (ZMP feedback)"),
    "cp": dict(color="#2ca02c", lw=1.8, ls="-", label="MPC + capture point"),
}


def main() -> None:
    d = np.load(NPZ)
    t = d["t"]
    k_push = int(d["k_push"])
    t_push = t[k_push]
    v_push = float(d["push"][0])

    fig, ax = plt.subplots(2, 3, figsize=(16.5, 8.5))
    fig.suptitle(f"PI Plus: push of {v_push:+.2f} m/s to the CoM at t={t_push:.2f} s, "
                 f"analytic pattern vs MPC vs MPC + capture point", fontsize=13)

    def marca(a):
        a.axvline(t_push, color="k", lw=1.0, alpha=0.6)
        a.axvspan(0, t_push, color="0.93", zorder=0)
        a.grid(alpha=0.3)

    # 1) CoM deviation in the push direction ---------------------------------
    a = ax[0, 0]
    for c in ("ff", "mpc", "cp"):
        a.plot(t, d[f"dev_x_{c}"], **EST[c])
    marca(a)
    a.set_title("CoM deviation in x from the nominal walk")
    a.set_ylabel("mm")
    a.set_xlabel("t [s]")
    a.legend(fontsize=8)

    # 2) Norm of the deviation (log scale: the open loop diverges) -----------
    a = ax[0, 1]
    for c in ("ff", "mpc", "cp"):
        a.semilogy(t, np.maximum(d[f"dev_n_{c}"], 1e-3), **EST[c])
    marca(a)
    a.set_title("Norm of the CoM deviation (log)")
    a.set_ylabel("mm")
    a.set_xlabel("t [s]")

    # 3) Planned ZMP against the support limits ------------------------------
    a = ax[0, 2]
    a.fill_between(t, d["box_lo_nom"], d["box_hi_nom"], color="0.75", alpha=0.7,
                   label="nominal support (box)")
    a.fill_between(t, d["box_lo_cp"], d["box_hi_cp"], color="#2ca02c", alpha=0.18,
                   label="support with capture point")
    a.plot(t, d["zmp_x_nom"], color="#1f77b4", lw=1.2, label="analytic ZMP")
    a.plot(t, d["zmp_x_mpc"], **EST["mpc"])
    a.plot(t, d["zmp_x_cp"], **EST["cp"])
    marca(a)
    a.set_title("Planned ZMP vs support polygon in x")
    a.set_ylabel("m")
    a.set_xlabel("t [s]")
    a.legend(fontsize=7)

    # 4) Feet: the long step of the capture point ---------------------------
    a = ax[1, 0]
    a.plot(t, d["PLx_nom"], color="0.6", lw=1.2, label="left foot, nominal")
    a.plot(t, d["PRx_nom"], color="0.35", lw=1.2, label="right foot, nominal")
    a.plot(t, d["PLx_cp"], color="#2ca02c", lw=1.4, ls="-", label="left foot, with CP")
    a.plot(t, d["PRx_cp"], color="#17becf", lw=1.4, ls="-", label="right foot, with CP")
    marca(a)
    a.set_title("Footsteps: the capture point makes the step longer")
    a.set_ylabel("x [m]")
    a.set_xlabel("t [s]")
    a.legend(fontsize=7)

    # 5) Bars: implicit ZMP inside the polygon ------------------------------
    a = ax[1, 1]
    nombres = ["open\nloop", "MPC", "MPC +\ncapture point"]
    met = d["met"]
    claves = [str(x) for x in d["met_names"]]
    dentro = met[:, claves.index("zmp_dentro")]
    b = a.bar(nombres, dentro, color=[EST[c]["color"] for c in ("ff", "mpc", "cp")])
    a.bar_label(b, fmt="%.0f%%", fontsize=9)
    a.set_ylim(0, 112)
    a.set_title("Time with the implicit ZMP INSIDE the support\n(= the robot does not fall)")
    a.set_ylabel("%")
    a.grid(alpha=0.3, axis="y")

    # 6) Summary of values --------------------------------------------------
    a = ax[1, 2]
    a.axis("off")
    pasos = [("desvio_max", "max CoM deviation [mm]"),
             ("desvio_fin", "final CoM deviation [mm]"),
             ("zmp_fuera", "ZMP outside the foot [mm]"),
             ("sat", "saturated ZMP [%]"),
             ("adj_max", "longer step [mm]")]
    lineas = [f"push: {v_push:+.2f} m/s at t={t_push:.2f} s", ""]
    for i, etq_larga in enumerate(("open loop", "MPC", "MPC + capture point")):
        lineas.append(f"{etq_larga}:")
        for clave, etq in pasos:
            lineas.append(f"   {etq:<24}{met[i, claves.index(clave)]:10.1f}")
        lineas.append("")
    a.text(0.0, 0.98, "\n".join(lineas), family="monospace", fontsize=9.0, va="top")

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT, dpi=130)
    print(f"Plot saved to {OUT}")


if __name__ == "__main__":
    main()
