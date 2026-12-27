"""
Phase 1: Pinocchio model of the humanoid, checked against PyBullet.

Based on class 05 (floating-base robots) and notebook 06b-1.

Tests:
  1. Model: nq, nv, total mass and joint mapping.
  2. Forward kinematics: CoM and sole poses in random configurations.
  3. Jacobians: J_com * dq and J_foot * dq against the PyBullet velocities.
  4. Dynamic simulation: the robot stands in the nominal posture, with the CoM
     projection and the support polygon drawn.

Usage (conda environment "pibot"):
  python 02_modelo_pinocchio.py            # with window
  python 02_modelo_pinocchio.py --sin-gui  # numerical tests only
"""
import argparse
import time

import numpy as np
import pybullet as p

from humanoide import Robot, Pin, postura_nominal
from humanoide.config import SOLE_FRAMES
from humanoide.modelo import margen_en_poligono

np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(0)


def pose_aleatoria(robot):
    """Random base position/orientation and joints within their limits."""
    xb = rng.uniform([-0.5, -0.5, 0.6], [0.5, 0.5, 1.2])
    rpy = rng.uniform(-0.6, 0.6, 3)
    quat = np.asarray(p.getQuaternionFromEuler(rpy.tolist()))
    qa = rng.uniform(robot.q_min, robot.q_max)
    return xb, quat, qa


def prueba_modelo(robot, modelo):
    print("=" * 70)
    print("1. MODEL")
    print(f"   Pinocchio: nq = {modelo.nq}, nv = {modelo.nv}")
    print(f"   Actuated joints: {len(robot.motor_names)}")
    print(f"   Total mass Pinocchio: {modelo.mass:.3f} kg")
    m_pb = sum(p.getDynamicsInfo(robot.body_id, j, physicsClientId=robot.client)[0]
               for j in range(-1, p.getNumJoints(robot.body_id, physicsClientId=robot.client)))
    print(f"   Total mass PyBullet:  {m_pb:.3f} kg")
    print(f"   Velocity indices in Pinocchio: {modelo.pin_v_indices}")


def prueba_cinematica(robot, modelo, n=20):
    print("=" * 70)
    print(f"2. FORWARD KINEMATICS ({n} random configurations)")
    err_com, err_pos, err_rot = [], [], []
    for _ in range(n):
        xb, quat, qa = pose_aleatoria(robot)
        robot.set_initial(xb, quat, qa)
        st = robot.get_state()
        modelo.update(st["xb"], st["quat_b"], st["qa"])

        err_com.append(np.linalg.norm(modelo.com()[0] - robot.com()))
        for pie, frame in SOLE_FRAMES.items():
            pos_pin, R_pin = modelo.pose(frame)
            pos_pb, quat_pb = robot.sole_pose(pie)
            R_pb = np.reshape(p.getMatrixFromQuaternion(quat_pb), (3, 3))
            err_pos.append(np.linalg.norm(pos_pin - pos_pb))
            err_rot.append(np.linalg.norm(R_pin - R_pb))
    print(f"   Max CoM error:               {max(err_com):.2e} m")
    print(f"   Max sole position error: {max(err_pos):.2e} m")
    print(f"   Max sole rotation error: {max(err_rot):.2e}")
    return max(err_com + err_pos + err_rot)


def prueba_jacobianos(robot, modelo, n=20):
    """
    Random velocities are set in PyBullet and compared with J * dq:
      - CoM: velocity of the total center of mass (mass-weighted average of the links)
      - feet: angular velocity of the ankle link and linear velocity of its center of mass
    """
    print("=" * 70)
    print(f"3. JACOBIANS ({n} random configurations and velocities)")
    c = robot.client
    n_links = p.getNumJoints(robot.body_id, physicsClientId=c)
    masas = np.array([p.getDynamicsInfo(robot.body_id, j, physicsClientId=c)[0]
                      for j in range(-1, n_links)])
    err_com, err_w, err_v = [], [], []
    for _ in range(n):
        xb, quat, qa = pose_aleatoria(robot)
        robot.set_initial(xb, quat, qa)
        vb, wb = rng.normal(size=3), rng.normal(size=3)
        dqa = rng.normal(size=len(qa))
        robot.set_velocity(vb, wb, dqa)

        st = robot.get_state()
        modelo.update(st["xb"], st["quat_b"], st["qa"])
        dq = np.r_[st["vb"], st["wb"], st["dqa"]]

        # CoM velocity in PyBullet
        v_links = [np.asarray(p.getBaseVelocity(robot.body_id, physicsClientId=c)[0])]
        for j in range(n_links):
            v_links.append(np.asarray(p.getLinkState(robot.body_id, j, computeLinkVelocity=1,
                                                     physicsClientId=c)[6]))
        v_com_pb = (masas[:, None] * np.array(v_links)).sum(0) / masas.sum()
        err_com.append(np.linalg.norm(modelo.com()[1] @ dq - v_com_pb))

        # Feet: velocity of the center of mass of the ankle link
        for pie, frame in SOLE_FRAMES.items():
            ls = p.getLinkState(robot.body_id, robot.foot_link_ids[pie],
                                computeLinkVelocity=1, physicsClientId=c)
            v_pb, w_pb, p_cm = np.asarray(ls[6]), np.asarray(ls[7]), np.asarray(ls[0])
            J = modelo.jacobian(frame)
            v_sole, w = J[:3] @ dq, J[3:] @ dq
            v_cm = v_sole + np.cross(w, p_cm - modelo.pose(frame)[0])
            err_w.append(np.linalg.norm(w - w_pb))
            err_v.append(np.linalg.norm(v_cm - v_pb))
    print(f"   Max error J_com dq:           {max(err_com):.2e} m/s")
    print(f"   Max foot angular vel. error: {max(err_w):.2e} rad/s")
    print(f"   Max foot linear vel. error:   {max(err_v):.2e} m/s")
    return max(err_com + err_w + err_v)


def prueba_de_pie(robot, modelo, segundos=4.0, gui=True):
    print("=" * 70)
    print("4. DYNAMIC SIMULATION: robot standing in the nominal posture")
    qa0 = postura_nominal(robot.motor_names)
    # Base height that leaves the soles at ground level in this posture
    modelo.update([0, 0, 0], [0, 0, 0, 1], qa0)
    z_planta = min(modelo.pose(f)[0][2] for f in SOLE_FRAMES.values())
    robot.set_initial([0, 0, -z_planta + 0.002], [0, 0, 0, 1], qa0)

    for k in range(int(segundos / robot.sim_dt)):
        robot.set_joints(qa0)
        robot.step()
        if k % 10 == 0:
            st = robot.get_state()
            modelo.update(st["xb"], st["quat_b"], st["qa"])
            robot.dibujar_soporte(modelo.support_polygon(), modelo.com()[0])
        if gui:
            time.sleep(robot.sim_dt)

    st = robot.get_state()
    modelo.update(st["xb"], st["quat_b"], st["qa"])
    com = modelo.com()[0]
    poligono = modelo.support_polygon()
    rpy = p.getEulerFromQuaternion(st["quat_b"].tolist())
    print(f"   Base: z = {st['xb'][2]:.3f} m, rpy = {np.round(rpy, 3)}")
    print(f"   CoM: {com}  (height {com[2]:.3f} m)")
    print(f"   Foot contact: L = {robot.in_contact('L')}, R = {robot.in_contact('R')}")
    for pie, (pos, _) in modelo.feet().items():
        print(f"   Sole {pie}: {pos}")
    margen = margen_en_poligono(com[:2], poligono)
    print(f"   CoM margin inside the support polygon: {100*margen:.1f} cm")
    return margen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-gui", action="store_true")
    args = ap.parse_args()

    # Numerical tests in a simulator with no window and no gravity
    robot = Robot(gui=False)
    p.setGravity(0, 0, 0, physicsClientId=robot.client)
    modelo = Pin(robot.motor_names)
    prueba_modelo(robot, modelo)
    e1 = prueba_cinematica(robot, modelo)
    e2 = prueba_jacobianos(robot, modelo)
    robot.close()

    # Dynamic simulation (with a window if requested)
    robot = Robot(gui=not args.sin_gui)
    margen = prueba_de_pie(robot, modelo, gui=not args.sin_gui)

    print("=" * 70)
    # PyBullet computes part of the kinematics in single precision (float32), so
    # errors are around 1e-5 instead of 1e-12.
    ok = e1 < 1e-4 and e2 < 1e-4 and margen > 0
    print("RESULT:", "ALL CORRECT" if ok else "CHECK")
    if not args.sin_gui:
        print("Close the PyBullet window to finish.")
        try:
            while p.isConnected(robot.client):
                robot.set_joints(postura_nominal(robot.motor_names))
                robot.step()
                time.sleep(robot.sim_dt)
        except p.error:
            pass
    robot.close()


if __name__ == "__main__":
    main()
