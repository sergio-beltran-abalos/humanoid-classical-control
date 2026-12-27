"""Primera prueba de cuerpo completo: el robot sube y baja la base con los pies fijos.

Es una simulación cinemática (sin gravedad). Un QP calcula las velocidades de la base
y de las 24 articulaciones para mantener los pies, mover el torso y respetar los
límites articulares.

Uso:
    python sim_wbc.py
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np
import pybullet as p
import proxsuite

import pi_plus_pin as ppin
import pi_plus_robot as ppr

DT = 1.0 / 240.0
K_FEET, K_TORSO, K_POST = 20.0, 8.0, 4.0     # ganancias de cada tarea
W_FEET, W_TORSO, W_POST = 1000.0, 10.0, 0.0  # pesos del QP (postura apagada:
                                             # penalizaba el movimiento de las piernas)
DQ_MAX = 4.0                                   # limite de velocidad articular [rad/s]
BIG = 1e6
EPS = 1e-8


def main() -> None:
    ap = argparse.ArgumentParser(description="Control de cuerpo completo del PI Plus")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--amp", type=float, default=0.05, help="amplitud vertical de la base (m)")
    args = ap.parse_args()

    # --- Modelo Pinocchio ---------------------------------------------------
    model, data = ppin.build_model()
    ids = ppin.joint_ids(model)
    names = ppin.joint_names(model)
    q_min, q_max = ppin.joint_limits(model, ids)
    feet_L = model.getFrameId("l_ankle_roll_link")
    feet_R = model.getFrameId("r_ankle_roll_link")
    base_f = model.getFrameId("base_link")

    # --- PyBullet (solo visualizacion, sin gravedad) ------------------------
    cid = ppr.connect(gui=not args.headless)
    p.setGravity(0, 0, 0)
    ppr.setup_world(gravity=0.0)
    robot = ppr.load_robot(base_pos=(0, 0, ppr.START_HEIGHT), fixed_base=False)
    pb_index = {p.getJointInfo(robot, i)[1].decode(): i
                for i in range(p.getNumJoints(robot))}

    # --- Estado inicial (pose "de pie" del fabricante) ----------------------
    qj = np.array([ppr.DEFAULT_ANGLES.get(n, 0.0) for n in names])
    base_pos = np.array([0.0, 0.0, ppr.START_HEIGHT])
    base_quat = np.array([0.0, 0.0, 0.0, 1.0])

    q = ppin.q_from_state(model, base_pos, base_quat, qj, ids)
    ppin.update_kinematics(model, data, q)
    p_L, R_L = ppin.frame_pose(data, feet_L)
    p_R, R_R = ppin.frame_pose(data, feet_R)
    print(f"Pies (objetivo): L={p_L.round(3)}  R={p_R.round(3)}")
    print(f"nv={model.nv}  joints={len(ids)}  base_ini z={base_pos[2]:.3f}")

    # QP de caja (nv variables, sin igualdades)
    qp = proxsuite.proxqp.dense.QP(model.nv, 0, 0, True)
    qp.settings.eps_abs = 1e-9
    qp.settings.eps_rel = 0.0
    qp.settings.verbose = False

    p_des0 = base_pos.copy()
    worst_feet = 0.0
    n = args.steps

    def solve_and_step(k: int):
        """Un paso: QP -> integra -> dibuja. Devuelve el error maximo de pies (m)."""
        nonlocal base_pos, base_quat, qj, worst_feet

        q = ppin.q_from_state(model, base_pos, base_quat, qj, ids)
        ppin.update_kinematics(model, data, q)

        # T1: pies fijos (posicion + orientacion)
        cur_L_p, cur_L_R = ppin.frame_pose(data, feet_L)
        cur_R_p, cur_R_R = ppin.frame_pose(data, feet_R)
        JL, JR = ppin.frame_jacobian(model, data, feet_L), ppin.frame_jacobian(model, data, feet_R)
        Jc = np.vstack([JL, JR])
        e_feet = np.r_[p_L - cur_L_p, ppin.orientation_error(R_L, cur_L_R),
                       p_R - cur_R_p, ppin.orientation_error(R_R, cur_R_R)]
        v_feet = K_FEET * e_feet
        worst_feet = max(worst_feet, float(np.linalg.norm(e_feet[:3])),
                         float(np.linalg.norm(e_feet[6:9])))

        # T2: base/torso a la pose deseada (jacobiano del frame base = [I6 | 0])
        cur_bp, cur_bR = ppin.frame_pose(data, base_f)
        target = p_des0 + np.array([0.0, 0.0, -args.amp * (0.5 - 0.5 * math.cos(2 * math.pi * k / n))])
        JB = ppin.frame_jacobian(model, data, base_f)
        e_torso = np.r_[target - cur_bp, ppin.orientation_error(np.eye(3), cur_bR)]
        v_torso = K_TORSO * e_torso

        # T3: postura (opcional; apagada por defecto)
        Jpost = np.hstack([np.zeros((len(ids), 6)), np.eye(len(ids))])
        v_post = K_POST * (np.array([ppr.DEFAULT_ANGLES.get(nm, 0.0) for nm in names]) - qj)

        # ------- QP ponderado -------
        stack_J = [math.sqrt(W_FEET) * Jc, math.sqrt(W_TORSO) * JB]
        stack_v = [math.sqrt(W_FEET) * v_feet, math.sqrt(W_TORSO) * v_torso]
        if W_POST > 0:
            stack_J.append(math.sqrt(W_POST) * Jpost)
            stack_v.append(math.sqrt(W_POST) * v_post)
        Jw = np.vstack(stack_J)
        vw = np.r_[*stack_v]
        H = Jw.T @ Jw + EPS * np.eye(model.nv)
        g = -Jw.T @ vw

        # limites: caja sobre las velocidades articulares (+ limites de posicion)
        dq_lo = np.maximum(-DQ_MAX, (q_min - qj) / DT)
        dq_hi = np.minimum(DQ_MAX, (q_max - qj) / DT)
        l_box = np.r_[np.full(6, -BIG), dq_lo]
        u_box = np.r_[np.full(6, BIG), dq_hi]

        qp.init(H, g, None, None, None, None, None, l_box, u_box)
        qp.solve()
        v = np.asarray(qp.results.x)

        # integra y aplica a PyBullet
        base_pos, base_quat, qj = ppin.integrate(model, base_pos, base_quat, qj, v, DT)
        p.resetBasePositionAndOrientation(robot, base_pos, base_quat)
        for nm, theta in zip(names, qj):
            p.resetJointState(robot, pb_index[nm], float(theta))
        return float(np.linalg.norm(e_feet[:3]))

    if args.headless:
        zs = []
        for k in range(n):
            solve_and_step(k)
            zs.append(base_pos[2])
        print(f"Headless OK ({n} pasos). Error maximo de pies: {worst_feet * 1000:.1f} mm")
        print(f"Base z: {min(zs):.3f} .. {max(zs):.3f}  "
              f"(amplitud {(max(zs) - min(zs)) * 1000:.0f} mm)")
        p.disconnect()
        return

    p.resetDebugVisualizerCamera(1.2, 45, -15, [0, 0, 0.3])
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
    print("Moviendo la base (sentadilla) con los pies fijos. Ctrl+C para salir.\n")
    try:
        for k in range(n * 10):
            solve_and_step(k % n)
            if k % 240 == 0:
                print(f"  error pies: {worst_feet * 1000:5.1f} mm   base z={base_pos[2]:.3f}")
            time.sleep(DT)
    except KeyboardInterrupt:
        pass
    finally:
        if p.isConnected(cid):
            p.disconnect()


if __name__ == "__main__":
    main()
