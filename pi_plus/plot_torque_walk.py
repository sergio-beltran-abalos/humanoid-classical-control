"""Plots of the torque-controlled walk.

Reads the data saved by
    python sim_torque_walk.py --headless --dump figs/torque_walk.npz
and draws the CoM error, the vertical force on the feet, the measured and planned CoP, the
friction use, the torques and the motion of the base.

Usage:
    python plot_torque_walk.py [data.npz] [output.png]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import proxsuite  # noqa: F401  (it loads a DLL that matplotlib/Pillow need
                  #             to write PNG files in this environment)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    npz = sys.argv[1] if len(sys.argv) > 1 else "figs/torque_walk.npz"
    out = sys.argv[2] if len(sys.argv) > 2 else "figs/torque_walk.png"

    # If there is no data, it is generated: the simulation runs in another process, so it does
    # not clash with matplotlib.  This way the script can run on its own.
    if not Path(npz).exists():
        import subprocess
        from pathlib import Path as _P

        sim = _P(__file__).resolve().parent / "sim_torque_walk.py"
        print(f"{npz} not found: generating the data with {sim.name} --headless...")
        subprocess.run([sys.executable, str(sim), "--headless", "--dump", npz],
                       check=True, cwd=sim.parent)

    d = np.load(npz)
    t = d["t"]
    dt = float(d["dt"])
    peso = float(d["peso"])
    fig, ax = plt.subplots(3, 2, figsize=(13.5, 11), constrained_layout=True)
    fig.suptitle("Torque-controlled walk of the PI Plus "
                 "(floating base)", fontsize=13)

    # ---- 1) CoM tracking error --------------------------------------------
    a = ax[0, 0]
    a.plot(t, d["ex"], lw=1.2, label="x")
    a.plot(t, d["ey"], lw=1.2, label="y")
    a.plot(t, d["ez"], lw=1.0, alpha=0.8, label="z")
    a.plot(t, d["ecom"], lw=1.8, color="k",
           label="|error| in x,y  (the one that decides the balance)")
    a.axhspan(-10, 10, color="tab:green", alpha=0.12, lw=0)
    a.axhline(0, color="k", lw=0.6)
    a.set_title(f"1) CoM tracking error\n"
                f"x,y: mean {d['ecom'].mean():.1f} mm, max {d['ecom'].max():.1f} mm"
                f"  |  with z: max {d['ecom3'].max():.1f} mm")
    a.set_xlabel("time [s]")
    a.set_ylabel("real - plan [mm]")
    a.legend(ncol=2, fontsize=8)
    a.grid(alpha=0.3)

    # ---- 2) vertical force -------------------------------------------------
    a = ax[0, 1]
    a.plot(t, d["fz"], lw=1.0, color="tab:blue", label="measured (PyBullet)")
    a.plot(t, d["fzq"], lw=1.0, color="tab:orange", alpha=0.8,
           label="requested by the QP")
    fz4 = np.convolve(np.nan_to_num(d["fz"]), np.ones(4) / 4.0, mode="same")
    a.plot(t, fz4, lw=1.6, color="tab:green", alpha=0.9,
           label="measured, 17 ms mean")
    a.axhline(100, color="k", lw=1.2, ls="--", label="100% = the weight")
    a.set_title(f"2) Vertical force on the feet  "
                f"(mean {d['fz'].mean():.1f}% of the weight)\n"
                f"the 1-step peak is contact stiffness; "
                f"the QP asks for <= {np.nanmax(d['fzq']):.0f}%")
    a.set_xlabel("time [s]")
    a.set_ylabel("Fz [% of the weight]")
    a.set_ylim(0, min(800, max(400, np.nanpercentile(d["fz"], 99.9) * 1.2)))
    a.legend(fontsize=8)
    a.grid(alpha=0.3)

    # ---- 3) CoP ------------------------------------------------------------
    a = ax[1, 0]
    a.plot(t, d["copx"], lw=1.0, color="tab:blue", label="measured")
    a.plot(t, d["qcopx"], lw=1.0, color="tab:orange", alpha=0.85,
           label="from the QP")
    a.plot(t, d["PL"][:, 0], lw=0.8, color="0.6", ls=":", label="left foot (x)")
    a.set_title("3) CoP in x: measured vs QP vs the footprint")
    a.set_xlabel("time [s]")
    a.set_ylabel("x [mm]")
    a.legend(fontsize=8, ncol=3)
    a.grid(alpha=0.3)

    a = ax[1, 1]
    a.plot(t, d["copy"], lw=1.0, color="tab:blue", label="measured")
    a.plot(t, d["qcppy"], lw=1.0, color="tab:orange", alpha=0.85,
           label="from the QP")
    # limits of each footprint (y) while it is in support
    for pie, col in (("PL", "tab:red"), ("PR", "tab:purple")):
        a.plot(t, d[pie][:, 1], lw=0.8, color=col, ls=":",
               label=f"{pie} (y)")
    a.set_title("3b) CoP in y: the one that decides the sideways fall")
    a.set_xlabel("time [s]")
    a.set_ylabel("y [mm]")
    a.legend(fontsize=8, ncol=4)
    a.grid(alpha=0.3)

    # ---- 4) friction -------------------------------------------------------
    a = ax[2, 0]
    a.plot(t, d["mu"], lw=1.0, color="tab:red")
    a.axhline(1.0, color="k", lw=1.2, ls="--", label="slips (margin 1)")
    a.set_title(f"4) Friction margin |Ft|/(mu*Fz)  "
                f"(max {np.nanmax(d['mu']):.3f})")
    a.set_xlabel("time [s]")
    a.set_ylabel("margin (1 = at the limit)")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)

    # ---- 5) torque ---------------------------------------------------------
    a = ax[2, 1]
    tl = float(d["tl"].max())
    a.plot(t, d["tau"], lw=1.2, color="tab:blue",
           label="max |torque| of the 24 joints")
    a.axhline(tl, color="tab:red", lw=1.2, ls="--",
              label=f"URDF limit ({tl:.0f} N*m)")
    # the most loaded joint of the whole run
    ta = np.abs(d["tau_all"])
    ij = np.unravel_index(int(np.argmax(ta)), ta.shape)
    nm = str(d["names"][ij[1]])
    a.annotate(f"largest: {nm}\n{ta[ij]:.1f} N*m at t={t[ij[0]]:.2f} s "
               f"({100 * ta[ij] / tl:.0f}% of the limit)",
               xy=(t[ij[0]], ta[ij]), xytext=(0.30, 0.42),
               textcoords="axes fraction", fontsize=8.5,
               bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.6",
                         alpha=0.9),
               arrowprops=dict(arrowstyle="->", lw=0.9))
    a.set_title(f"5) Joint torques  (max {d['tau'].max():.2f} N*m, "
                f"mean {d['tau'].mean():.2f})")
    a.set_xlabel("time [s]")
    a.set_ylabel("|torque| [N*m]")
    a.set_ylim(0, tl * 1.3)
    a.legend(fontsize=8, loc="upper right")
    a.grid(alpha=0.3)

    fig.savefig(out, dpi=130)
    plt.close(fig)

    # ---------------------------------------------------------------------
    # Numeric summary of the same run, next to the PNG.
    # ---------------------------------------------------------------------
    print(f"Figure saved to: {out}")
    print(f"  CoM error x,y  : {d['ecom'].mean():6.2f} mm mean / "
          f"{d['ecom'].max():6.2f} mm max   (with z: {d['ecom3'].max():.2f} max)")
    print(f"  left/right foot: {d['efootL'].max():6.2f} mm / "
          f"{d['efootR'].max():6.2f} mm (max)")
    print(f"  Fz on the feet : {d['fz'].mean():6.1f}% of the weight, mean  "
          f"({d['fz'].max():.0f}% peak in 1 step)")
    ok = d["cop_ok"] & np.isfinite(d["qcopx"])
    print(f"  CoP inside     : {100 * d['cop_in'][ok].mean():5.0f}% of the "
          f"measurable instants")
    dcop = np.hypot(d["copx"] - d["qcopx"], d["copy"] - d["qcppy"])[ok]
    print(f"  |CoP QP - real|: {np.median(dcop):6.1f} mm median / "
          f"{dcop.max():6.1f} mm max")
    print(f"  friction       : {np.nanmax(d['mu']):6.3f} max (1 = slips)")
    print(f"  torque         : {d['tau'].max():6.2f} of {tl:.0f} N*m")
    print(f"  base height    : {d['base'][:, 2].min():6.1f} .. "
          f"{d['base'][:, 2].max():.1f} mm")
    print(f"  base advance x : {d['base'][-1, 0] - d['base'][0, 0]:+6.1f} mm")
    if int(d["nbad"]):
        print(f"  Warning: {int(d['nbad'])} step(s) with an infeasible QP")


if __name__ == "__main__":
    main()
