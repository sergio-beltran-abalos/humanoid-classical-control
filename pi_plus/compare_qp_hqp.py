"""Compara el QP ponderado (pi_plus_wbc) con el HQP (pi_plus_hqp) en la misma marcha.

Se miden los errores de pies, CoM y ZMP, y cuánto se incumple la tarea de los pies
(||Jc v - k e||). En el QP ponderado las tareas compiten; en el HQP las de menor
prioridad solo usan el espacio nulo.

Guarda figs/qp_vs_hqp.npz y dibuja con plot_qp_vs_hqp.py en otro proceso, porque
aquí matplotlib falla al guardar si PyBullet está cargado.

Uso:
    python compare_qp_hqp.py
    python compare_qp_hqp.py --cycles 3 --step 0.10
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

import pi_plus_hqp as phqp
import pi_plus_lipm as plip
import pi_plus_pin as ppin
import pi_plus_robot as ppr
import sim_walk_lipm as swl
from sim_hqp_walk import key_metrics, tabla

DT = swl.DT
HERE = Path(__file__).resolve().parent
FIGS = HERE / "figs"
BASE_MASK = swl.BASE_MASK


# ---------------------------------------------------------------------------
def run_case(factory, args):
    """Calcula la marcha con un controlador, envuelto en la sonda de fuga."""
    holder = {}

    def wbc_factory(model, data, dt):
        ctrl = factory(model, data, dt)
        holder["ctrl"] = ctrl
        probe = phqp.PriorityProbe(ctrl, model, data)
        holder["probe"] = probe
        return probe

    p = swl.plan_walk(args.cycles, args.T, args.step, args.height,
                      args.w_com, args.k_com,
                      wbc_factory=wbc_factory, verbose=False)
    return p, holder["probe"], holder["ctrl"]


def curves(p):
    """(t, error CoM [mm], error ZMP [mm], error pies max [mm]) de una marcha."""
    t = np.arange(p["N"]) * DT
    com_e = np.linalg.norm(p["com_hist"][:, :2] - p["com_ref"][:, :2], axis=1) * 1000
    zmp = plip.implied_zmp(p["com_hist"][:, :2], DT, p["z_c"])
    zmp_e = np.linalg.norm(zmp - p["Z"], axis=1) * 1000
    feet_e = np.maximum(p["err_L"], p["err_R"]) * 1000
    return t, com_e, zmp_e, feet_e


def test_conflicto(factory, com_off=0.10, arm_off=1.5, k_com=30.0):
    """Test estatico de conflicto entre tareas (una sola resolucion, sin marcha).

    Se piden a la vez cosas incompatibles:
        - pies: quietos donde estan (prioridad alta)
        - CoM : 10 cm a un lado (imposible sin mover los pies)
        - brazos: 1.5 rad de golpe
    Devuelve (fuga_norma, fuga_posicion_mm_s, fuga_com_mm_s): quien incumple a quien.
    """
    model, data = ppin.build_model()
    names = ppin.joint_names(model)
    ids = ppin.joint_ids(model)
    qj = np.array([ppr.DEFAULT_ANGLES.get(n, 0.0) for n in names])
    base_pos = np.array([0.0, 0.0, ppr.START_HEIGHT])
    q = ppin.q_from_state(model, base_pos, [0, 0, 0, 1], qj, ids)
    ppin.update_kinematics(model, data, q)

    ctrl = factory(model, data)
    pL, RL = ppin.frame_pose(data, ctrl.fL)
    pR, RR = ppin.frame_pose(data, ctrl.fR)
    com0 = ppin.com_position(model, data, q)

    arm_mask = np.array([any(k in nm for k in ("shoulder", "upper_arm", "elbow", "wrist"))
                         for nm in names])
    q_arm = qj.copy()
    q_arm[arm_mask] += arm_off

    com_ref = np.array([com0[0] + com_off, com0[1], com0[2]])
    v = ctrl.solve(q, (pL, pR), (RL, RR),
                   np.array([0.0, 0.0, ppr.START_HEIGHT]), np.eye(3),
                   posture=(q_arm, arm_mask, 5.0),
                   com=(com_ref, 1000.0, k_com),
                   base_mask=BASE_MASK)

    Jc = np.vstack([ppin.frame_jacobian(model, data, ctrl.fL),
                    ppin.frame_jacobian(model, data, ctrl.fR)])
    pL2, RL2 = ppin.frame_pose(data, ctrl.fL)
    pR2, RR2 = ppin.frame_pose(data, ctrl.fR)
    e_feet = np.r_[pL - pL2, ppin.orientation_error(RL, RL2),
                   pR - pR2, ppin.orientation_error(RR, RR2)]
    k_feet = getattr(ctrl, "k_feet", 25.0)
    resid = Jc @ v - k_feet * e_feet
    fuga_pos = float(np.linalg.norm(np.r_[resid[0:3], resid[6:9]])) * 1000.0

    # Cuanto le queda al CoM por cumplir (mm/s): el "perdedor" de la jerarquia.
    p_com = ppin.com_position(model, data, q)
    J_com = ppin.com_jacobian(model, data, q, getattr(ctrl, "mass", None))[:2]
    e_com = com_ref[:2] - p_com[:2]
    fuga_com = float(np.linalg.norm(J_com @ v - k_com * e_com)) * 1000.0
    return float(np.linalg.norm(resid)), fuga_pos, fuga_com


def main() -> None:
    ap = argparse.ArgumentParser(description="QP ponderado vs HQP jerarquico")
    ap.add_argument("--cycles", type=float, default=6.0)
    ap.add_argument("--T", type=float, default=1.5)
    ap.add_argument("--step", type=float, default=0.08)
    ap.add_argument("--height", type=float, default=0.04)
    ap.add_argument("--w-com", type=float, default=1000.0)
    ap.add_argument("--k-com", type=float, default=30.0)
    ap.add_argument("--order", default=",".join(phqp.ORDEN_DEFECTO),
                    help="orden de prioridad del HQP, de mas a menos prioridad")
    ap.add_argument("--no-plot", action="store_true", help="no lanzar el grafico")
    args = ap.parse_args()
    order = tuple(x.strip() for x in args.order.split(",") if x.strip())

    print("1/2  marcha con QP ponderado (pi_plus_wbc)...")
    import pi_plus_wbc  # noqa: E402  (se carga aqui para no confundir el orden)
    p_qp, probe_qp, _ctrl_qp = run_case(
        lambda m, d, dt: pi_plus_wbc.WholeBodyController(m, d, dt=dt), args)
    print("2/2  marcha con HQP jerarquico (pi_plus_hqp)...")
    p_hq, probe_hq, ctrl_hq = run_case(
        lambda m, d, dt: phqp.HierarchicalQP(m, d, dt=dt, order=order), args)

    m_qp, m_hq = key_metrics(p_qp), key_metrics(p_hq)

    print("\n" + "=" * 60)
    print(tabla(m_qp, m_hq))
    print("=" * 60)
    print("\nFuga de la tarea de maxima prioridad (pies):")
    print(f"  QP ponderado : {probe_qp.summary().strip()}")
    print(f"  HQP          : {probe_hq.summary().strip()}")
    print("\nEspacio nulo / redundancia (lo que ve el HQP por dentro):")
    print("  QP ponderado : no hay proyector explicito (la prioridad es el peso)")
    for linea in ctrl_hq.summary().strip().splitlines():
        print(f"  HQP          : {linea.strip()}")

    # --- Test de conflicto: aqui si se ven las diferencias ------------------
    print("\nPrueba con tareas incompatibles (una sola resolucion):")
    print("  pies quietos + CoM 100 mm hacia un lado + brazos 1.5 rad")
    f_qp, fp_qp, fc_qp = test_conflicto(
        lambda m, d: pi_plus_wbc.WholeBodyController(m, d, dt=DT))
    f_hq, fp_hq, fc_hq = test_conflicto(
        lambda m, d: phqp.HierarchicalQP(m, d, dt=DT, order=order))
    print(f"  incumplimiento de los PIES   QP: {fp_qp:9.3f} mm/s   HQP: {fp_hq:9.3f} mm/s")
    print(f"  incumplimiento del CoM       QP: {fc_qp:9.3f} mm/s   HQP: {fc_hq:9.3f} mm/s")
    print(f"  (norma completa de la fuga de pies: QP {f_qp:.3e}  HQP {f_hq:.3e})")
    print("  El QP ponderado reparte el error entre las dos tareas (los pesos son")
    print("     parecidos).  El HQP no reparte: con order=pies>com, los pies se")
    print("     cumplen exactos y el que se queda corto es el CoM.  Si inviertes el")
    print("     orden (--order com,pies,base,postura) pasa lo contrario.")

    # --- datos para el grafico ---
    FIGS.mkdir(exist_ok=True)
    t, com_qp, zmp_qp, feet_qp = curves(p_qp)
    _t, com_hq, zmp_hq, feet_hq = curves(p_hq)
    np.savez(
        FIGS / "qp_vs_hqp.npz",
        t=t, s=int(args.T / DT),
        feet_qp=feet_qp, feet_hq=feet_hq,
        com_qp=com_qp, com_hq=com_hq,
        zmp_qp=zmp_qp, zmp_hq=zmp_hq,
        leak_qp=np.array(probe_qp.leak_pos) * 1000.0,
        leak_hq=np.array(probe_hq.leak_pos) * 1000.0,
        bar=np.array([[m_qp["pies"], m_qp["com"], m_qp["zmp_med"]],
                      [m_hq["pies"], m_hq["com"], m_hq["zmp_med"]]]),
        inside=np.array([m_qp["dentro"], m_hq["dentro"]]),
        texto=np.array(tabla(m_qp, m_hq)),
    )
    print(f"\nDatos guardados en figs/qp_vs_hqp.npz")

    if not args.no_plot:
        script = HERE / "plot_qp_vs_hqp.py"
        print(f"Generando grafico (proceso aparte): {script.name}")
        # En otro proceso: matplotlib falla al guardar si PyBullet está cargado.
        subprocess.run([sys.executable, str(script)], cwd=HERE, check=False)


if __name__ == "__main__":
    main()
