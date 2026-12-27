"""Gestos con los pies fijos: saludar, mirar a los lados y levantar los brazos.

Uso:
    python sim_gestures.py              # con ventana
    python sim_gestures.py --headless   # solo el error de seguimiento
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pybullet as p

import pi_plus_gestures as pg
import pi_plus_pin as ppin
import pi_plus_robot as ppr
import pi_plus_wbc as pwbc

DT = 1.0 / 240.0


def main() -> None:
    ap = argparse.ArgumentParser(description="Gestos del PI Plus")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--loops", type=float, default=1.0)
    args = ap.parse_args()

    model, data = ppin.build_model()
    ids = ppin.joint_ids(model)
    names = ppin.joint_names(model)
    wbc = pwbc.WholeBodyController(model, data, dt=DT)

    cid = ppr.connect(gui=not args.headless)
    p.setGravity(0, 0, 0)
    ppr.setup_world(gravity=0.0)
    robot = ppr.load_robot(base_pos=(0, 0, ppr.START_HEIGHT), fixed_base=False)
    pb_index = {p.getJointInfo(robot, i)[1].decode(): i
                for i in range(p.getNumJoints(robot))}

    qj = np.array([ppr.DEFAULT_ANGLES.get(n, 0.0) for n in names])
    base_pos = np.array([0.0, 0.0, ppr.START_HEIGHT])
    base_quat = np.array([0.0, 0.0, 0.0, 1.0])

    # Pose fija de pies y base (el robot no se desplaza: solo hace gestos).
    q = ppin.q_from_state(model, base_pos, base_quat, qj, ids)
    ppin.update_kinematics(model, data, q)
    pL, R_L = ppin.frame_pose(data, wbc.fL)
    pR, R_R = ppin.frame_pose(data, wbc.fR)

    gestures = pg.Gestures(names)
    print(f"Secuencia: {', '.join(n for n, _, _ in gestures.segments)}  "
          f"(total {gestures.total:.1f}s)")

    def apply(t):
        """Un paso de control en el tiempo t. Devuelve error max de joints gestuales (rad)."""
        q_tgt, mask, w_post = gestures.pose(t)
        q = ppin.q_from_state(model, base_pos, base_quat, qj, ids)
        v = wbc.solve(q, (pL, pR), (R_L, R_R), base_pos, np.eye(3),
                      posture=(q_tgt, mask, w_post))
        base_pos_n, base_quat_n, qj_n = ppin.integrate(model, base_pos, base_quat, qj, v, DT)

        p.resetBasePositionAndOrientation(robot, base_pos_n, base_quat_n)
        for nm, theta in zip(names, qj_n):
            p.resetJointState(robot, pb_index[nm], float(theta))
        return base_pos_n, base_quat_n, qj_n, q_tgt, mask

    n = int(args.loops * gestures.total / DT)

    if args.headless:
        # Medimos el error en regimen (ultimo 45% de cada gesto), no en el arranque.
        worst = 0.0
        for k in range(n):
            t = k * DT
            base_pos, base_quat, qj, q_tgt, mask = apply(t)
            tt = t % gestures.total
            for _, start, dur in gestures.segment_bounds():
                if start <= tt < start + dur and (tt - start) > 0.55 * dur:
                    worst = max(worst, float(np.abs((qj - q_tgt)[mask]).max()))
        print(f"Headless OK ({args.loops} bucle(s), {n} pasos).")
        print(f"  Error max de joints gestuales (en regimen): {worst * 1000:.0f} mrad")
        p.disconnect()
        return

    p.resetDebugVisualizerCamera(1.3, 55, -12, [0.05, 0, 0.35])
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
    print("Haciendo gestos... Ctrl+C para salir.\n")
    last = None
    try:
        k = 0
        while p.isConnected(cid):
            base_pos, base_quat, qj, q_tgt, mask = apply(k * DT)
            lbl = gestures.label(k * DT)
            if lbl != last:
                print(f"  t={k * DT:5.2f}s  -> {lbl}")
                last = lbl
            k += 1
            time.sleep(DT)
    except KeyboardInterrupt:
        pass
    finally:
        if p.isConnected(cid):
            p.disconnect()


if __name__ == "__main__":
    main()
