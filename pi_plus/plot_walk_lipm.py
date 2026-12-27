"""Plots of the LIPM/ZMP walk (without PyBullet): top view with footprints, ZMP and CoM, tracking
errors and lateral sway.

Usage:
    python plot_walk_lipm.py
    python plot_walk_lipm.py --cycles 4 --out figs/reporte.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

import pi_plus_lipm as plip
import pi_plus_pin as ppin
import pi_plus_robot as ppr
import pi_plus_wbc as pwbc

DT = 1.0 / 240.0
BASE_MASK = np.array([False, False, True, True, True, True])


def run(cycles=3.0, T=1.5, step=0.08, height=0.04, w_com=1000.0, k_com=30.0):
    model, data = ppin.build_model()
    ids = ppin.joint_ids(model)
    names = ppin.joint_names(model)
    wbc = pwbc.WholeBodyController(model, data, dt=DT)

    qj0 = np.array([ppr.DEFAULT_ANGLES.get(n, 0.0) for n in names])
    # Computed with the origin of the root link (see pi_plus_pin.base_com_lever).
    dz_vec = np.array([0.0, 0.0, ppin.base_com_lever(model)[2]])
    bp = np.array([0.0, 0.0, ppr.START_HEIGHT]) - dz_vec
    bq = np.array([0.0, 0.0, 0.0, 1.0])
    q = ppin.q_from_state(model, bp, bq, qj0, ids)
    ppin.update_kinematics(model, data, q)
    pL0, R_L = ppin.frame_pose(data, wbc.fL)
    pR0, R_R = ppin.frame_pose(data, wbc.fR)
    com0 = ppin.com_position(model, data, q)
    z_c = float(com0[2])

    plan = plip.WalkPlan(pL0, pR0, bp, T=T, step_len=step, step_height=height)
    PL, PR, B, Z = plan.build(DT, cycles * T)
    com_ref, _, omega = plip.reference_com(Z, DT, z_c, com0[:2])
    N = len(com_ref)

    arm_mask = np.array([any(k in nm for k in ("shoulder", "upper_arm", "elbow", "wrist"))
                         for nm in names])
    q_arm = qj0.copy()

    qj = qj0.copy()
    out = {k: np.zeros(N) for k in
           ("eL", "eR", "ce", "ze", "inside")}
    com_h = np.zeros((N, 2))
    pL_h = np.zeros((N, 2))
    pR_h = np.zeros((N, 2))
    gz = float(pL0[2])
    contact_L = PL[:, 2] < gz + 0.005
    contact_R = PR[:, 2] < gz + 0.005

    for k in range(N):
        q = ppin.q_from_state(model, bp, bq, qj, ids)
        com_k = np.array([com_ref[k, 0], com_ref[k, 1], z_c])
        v = wbc.solve(q, (PL[k], PR[k]), (R_L, R_R),
                      np.array([B[k][0], 0.0, ppr.START_HEIGHT]) - dz_vec,
                      np.eye(3),
                      posture=(q_arm, arm_mask, 5.0),
                      com=(com_k, w_com, k_com), base_mask=BASE_MASK)
        bp, bq, qj = ppin.integrate(model, bp, bq, qj, v, DT)
        q = ppin.q_from_state(model, bp, bq, qj, ids)
        ppin.update_kinematics(model, data, q)
        pL_n = ppin.frame_pose(data, wbc.fL)[0]
        pR_n = ppin.frame_pose(data, wbc.fR)[0]
        com_n = ppin.com_position(model, data, q)
        out["eL"][k] = np.linalg.norm(pL_n - PL[k])
        out["eR"][k] = np.linalg.norm(pR_n - PR[k])
        com_h[k] = com_n[:2]
        out["ce"][k] = np.linalg.norm(com_n[:2] - com_ref[k])
        pL_h[k] = pL_n[:2]
        pR_h[k] = pR_n[:2]
        rects = []
        if contact_L[k]:
            rects.append(plip.foot_rect(pL_n[:2]))
        if contact_R[k]:
            rects.append(plip.foot_rect(pR_n[:2]))
        hull = plip.support_polygon(rects)
        out["inside"][k] = 1.0 if plip.point_in_convex(Z[k], hull) else 0.0

    zimp = plip.implied_zmp(com_h, DT, z_c)
    out["ze"] = np.linalg.norm(zimp - Z, axis=1)
    out.update(t=np.arange(N) * DT, Z=Z, zimp=zimp, com_h=com_h,
               com_ref=com_ref, pL=pL_h, pR=pR_h, contact_L=contact_L,
               contact_R=contact_R, omega=omega, z_c=z_c)
    return out


def report(r, out_path: Path, t_skip=1.5):
    t = r["t"]
    s = int(t_skip / DT)
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("LIPM/ZMP walk of the PI Plus: tracking report", fontsize=14)

    # (1) Top view (x-y)
    a = ax[0, 0]
    for k in range(0, len(t), 30):
        for P, on in ((r["pL"][k], r["contact_L"][k]), (r["pR"][k], r["contact_R"][k])):
            if on:
                a.add_patch(Polygon(plip.foot_rect(P), closed=True, fill=False,
                                    ec="0.75", lw=0.7))
    a.plot(r["Z"][:, 0], r["Z"][:, 1], "-", color="crimson", lw=2, label="requested ZMP")
    zimp_p = r["zimp"].copy()
    zimp_p[:int(0.25 / DT)] = np.nan   # cuts the initial transient
    a.plot(zimp_p[:, 0], zimp_p[:, 1], "-", color="darkorange", lw=1.2,
           label="implicit ZMP")
    a.plot(r["com_h"][:, 0], r["com_h"][:, 1], "-", color="royalblue", lw=1.5,
           label="real CoM")
    a.plot(r["com_ref"][:, 0], r["com_ref"][:, 1], "--", color="0.5", lw=1,
           label="reference CoM")
    a.set_title("(1) Top view: footprints + ZMP + CoM")
    a.set_xlabel("x [m]"); a.set_ylabel("y [m]")
    a.axis("equal"); a.legend(fontsize=8); a.grid(alpha=0.3)

    # (2) Errors vs time
    a = ax[0, 1]
    a.plot(t, r["eL"] * 1000, label="foot L")
    a.plot(t, r["eR"] * 1000, label="foot R")
    a.plot(t, r["ce"] * 1000, label="CoM")
    a.plot(t, r["ze"] * 1000, label="ZMP")
    a.set_title("(2) Tracking error (target - achieved)")
    a.set_xlabel("t [s]"); a.set_ylabel("error [mm]")
    a.legend(fontsize=8); a.grid(alpha=0.3)

    # (3) Lateral sway
    a = ax[1, 0]
    a.plot(t, r["Z"][:, 1] * 1000, color="crimson", label="ZMP y")
    a.plot(t, r["com_h"][:, 1] * 1000, color="royalblue", label="CoM y")
    a.axhline(+82, color="0.6", ls=":", label="feet y=+/-82 mm")
    a.axhline(-82, color="0.6", ls=":")
    a.set_title("(3) Lateral sway: the ZMP goes to the stance foot")
    a.set_xlabel("t [s]"); a.set_ylabel("y [mm]")
    a.legend(fontsize=8); a.grid(alpha=0.3)

    # (4) Summary
    a = ax[1, 1]
    a.axis("off")
    ins = r["inside"][s:]
    lines = [
        "SUMMARY (steady state, without the 1st cycle)",
        "",
        f"omega = {r['omega']:.2f} rad/s    z_c = {r['z_c']:.3f} m",
        f"Feet error  L/R : {max(r['eL'][s:].max(), r['eR'][s:].max())*1000:6.1f} mm (max)",
        f"CoM error       : {r['ce'][s:].max()*1000:6.1f} mm (max) / "
        f"{r['ce'][s:].mean()*1000:.1f} mm mean",
        f"ZMP error       : {r['ze'][s:].max()*1000:6.1f} mm (max) / "
        f"{np.median(r['ze'][s:]):.1f} mm median",
        "",
        f"ZMP INSIDE the polygon : {ins.mean()*100:5.1f}% of the time",
        f"ZMP OUTSIDE the polygon: {(1-ins.mean())*100:5.1f}%  "
        f"({int((1-ins).sum())} steps of {len(ins)})",
        "",
        "Notes:",
        " - feet: almost exact (WBC with a high weight)",
        " - CoM: follows the LIPM within a few mm",
        " - ZMP: the peak is at the support change; the median is ~0",
        " - 'OUTSIDE' marks steps where the ZMP would leave the foot",
        "   (this kinematic simulation has no physical fall)",
    ]
    a.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=10,
           family="monospace")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot report of the LIPM/ZMP walk")
    ap.add_argument("--cycles", type=float, default=3.0)
    ap.add_argument("--out", default="figs/walk_lipm_reporte.png")
    args = ap.parse_args()

    r = run(cycles=args.cycles)
    path = report(r, Path(args.out))
    s = int(1.5 / DT)
    print(f"Report saved to: {path}")
    print(f"  ZMP outside the polygon: {(1 - r['inside'][s:].mean()) * 100:.1f}% of the time")


if __name__ == "__main__":
    main()
