"""Gráficas de la marcha LIPM/ZMP (sin PyBullet): vista de planta con huellas, ZMP y
CoM, errores de seguimiento y balanceo lateral.

Uso:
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
    # Se calcula con el origen del link raíz (ver pi_plus_pin.base_com_lever).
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
    fig.suptitle("Marcha LIPM/ZMP del PI Plus — informe de seguimiento", fontsize=14)

    # (1) Planta (x-y)
    a = ax[0, 0]
    for k in range(0, len(t), 30):
        for P, on in ((r["pL"][k], r["contact_L"][k]), (r["pR"][k], r["contact_R"][k])):
            if on:
                a.add_patch(Polygon(plip.foot_rect(P), closed=True, fill=False,
                                    ec="0.75", lw=0.7))
    a.plot(r["Z"][:, 0], r["Z"][:, 1], "-", color="crimson", lw=2, label="ZMP pedido")
    zimp_p = r["zimp"].copy()
    zimp_p[:int(0.25 / DT)] = np.nan   # recorta el transitorio inicial
    a.plot(zimp_p[:, 0], zimp_p[:, 1], "-", color="darkorange", lw=1.2,
           label="ZMP implicito")
    a.plot(r["com_h"][:, 0], r["com_h"][:, 1], "-", color="royalblue", lw=1.5,
           label="CoM real")
    a.plot(r["com_ref"][:, 0], r["com_ref"][:, 1], "--", color="0.5", lw=1,
           label="CoM referencia")
    a.set_title("(1) Planta: huellas + ZMP + CoM")
    a.set_xlabel("x [m]"); a.set_ylabel("y [m]")
    a.axis("equal"); a.legend(fontsize=8); a.grid(alpha=0.3)

    # (2) Errores vs tiempo
    a = ax[0, 1]
    a.plot(t, r["eL"] * 1000, label="pie L")
    a.plot(t, r["eR"] * 1000, label="pie R")
    a.plot(t, r["ce"] * 1000, label="CoM")
    a.plot(t, r["ze"] * 1000, label="ZMP")
    a.set_title("(2) Error de seguimiento (objetivo - logrado)")
    a.set_xlabel("t [s]"); a.set_ylabel("error [mm]")
    a.legend(fontsize=8); a.grid(alpha=0.3)

    # (3) Vaiven lateral
    a = ax[1, 0]
    a.plot(t, r["Z"][:, 1] * 1000, color="crimson", label="ZMP y")
    a.plot(t, r["com_h"][:, 1] * 1000, color="royalblue", label="CoM y")
    a.axhline(+82, color="0.6", ls=":", label="pies y=+/-82 mm")
    a.axhline(-82, color="0.6", ls=":")
    a.set_title("(3) Vaiven lateral: el ZMP va al pie de apoyo")
    a.set_xlabel("t [s]"); a.set_ylabel("y [mm]")
    a.legend(fontsize=8); a.grid(alpha=0.3)

    # (4) Resumen
    a = ax[1, 1]
    a.axis("off")
    ins = r["inside"][s:]
    lines = [
        "RESUMEN (en regimen, sin el 1er ciclo)",
        "",
        f"omega = {r['omega']:.2f} rad/s    z_c = {r['z_c']:.3f} m",
        f"Error pies  L/R : {max(r['eL'][s:].max(), r['eR'][s:].max())*1000:6.1f} mm (max)",
        f"Error CoM       : {r['ce'][s:].max()*1000:6.1f} mm (max) / "
        f"{r['ce'][s:].mean()*1000:.1f} mm medio",
        f"Error ZMP       : {r['ze'][s:].max()*1000:6.1f} mm (max) / "
        f"{np.median(r['ze'][s:]):.1f} mm mediana",
        "",
        f"ZMP DENTRO del poligono: {ins.mean()*100:5.1f}% del tiempo",
        f"ZMP FUERA  del poligono: {(1-ins.mean())*100:5.1f}%  "
        f"({int((1-ins).sum())} pasos de {len(ins)})",
        "",
        "Interpretacion:",
        " - pies: casi exacto (WBC con peso alto)",
        " - CoM: sigue al LIPM con pocos mm",
        " - ZMP: el pico es en el cambio de apoyo; la mediana es ~0",
        " - 'FUERA' indica pasos donde el ZMP saldria del pie",
        "   (en esta sim cinematica no hay caida fisica)",
    ]
    a.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=10,
           family="monospace")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Informe grafico de la marcha LIPM/ZMP")
    ap.add_argument("--cycles", type=float, default=3.0)
    ap.add_argument("--out", default="figs/walk_lipm_reporte.png")
    args = ap.parse_args()

    r = run(cycles=args.cycles)
    path = report(r, Path(args.out))
    s = int(1.5 / DT)
    print(f"Informe guardado en: {path}")
    print(f"  ZMP fuera del poligono: {(1 - r['inside'][s:].mean()) * 100:.1f}% del tiempo")


if __name__ == "__main__":
    main()
