"""
Fase 1 (H1-2): modelo del Unitree H1-2 en Pinocchio y verificación contra PyBullet.

Misma prueba que se hizo con el Atom01 (clases 05, notebook 06b-1). Como la tarea
del proyecto es manipular cajas, además de los pies se verifican las manos
(eslabón final de cada muñeca), que serán los efectores de las tareas de agarre.

Pruebas:
  1. Modelo: nq, nv, masa total y correspondencia de articulaciones.
  2. Cinemática directa: CoM y pose de plantas y manos en configuraciones aleatorias.
  3. Jacobianos: J_com dq, J_pie dq y J_mano dq comparados con PyBullet.
  4. Simulación dinámica: el robot se para en la postura nominal y se dibuja
     la proyección del CoM y el polígono de soporte.

Uso (entorno conda "pibot"):
  python 02_modelo_pinocchio.py            # con ventana
  python 02_modelo_pinocchio.py --sin-gui  # solo las pruebas numéricas
"""
import argparse
import time

import numpy as np
import pybullet as p

from humanoide import Robot, Pin, postura_nominal
from humanoide.config import SOLE_FRAMES, HAND_LINKS, SOLE_OFFSET
from humanoide.modelo import margen_en_poligono

np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(0)


def id_eslabon(robot, nombre):
    """Índice de PyBullet del eslabón con ese nombre."""
    for j in range(p.getNumJoints(robot.body_id, physicsClientId=robot.client)):
        info = p.getJointInfo(robot.body_id, j, physicsClientId=robot.client)
        if info[12].decode() == nombre:
            return j
    raise KeyError(nombre)


def pose_aleatoria(robot):
    """Base en posición/orientación aleatoria y articulaciones dentro de sus límites."""
    xb = rng.uniform([-0.5, -0.5, 0.8], [0.5, 0.5, 1.5])
    rpy = rng.uniform(-0.6, 0.6, 3)
    quat = np.asarray(p.getQuaternionFromEuler(rpy.tolist()))
    qa = rng.uniform(robot.q_min, robot.q_max)
    return xb, quat, qa


def prueba_modelo(robot, modelo):
    print("=" * 70)
    print("1. MODELO")
    print(f"   Pinocchio: nq = {modelo.nq}, nv = {modelo.nv}")
    print(f"   Articulaciones actuadas: {len(robot.motor_names)}")
    print(f"   Masa total Pinocchio: {modelo.mass:.3f} kg")
    m_pb = sum(p.getDynamicsInfo(robot.body_id, j, physicsClientId=robot.client)[0]
               for j in range(-1, p.getNumJoints(robot.body_id, physicsClientId=robot.client)))
    print(f"   Masa total PyBullet:  {m_pb:.3f} kg")
    print(f"   Índices de velocidad en Pinocchio: {modelo.pin_v_indices}")


def prueba_cinematica(robot, modelo, n=20):
    print("=" * 70)
    print(f"2. CINEMÁTICA DIRECTA ({n} configuraciones aleatorias)")
    err_com = []
    err_pos = {"plantas": [], "manos": []}
    err_rot = {"plantas": [], "manos": []}
    for _ in range(n):
        xb, quat, qa = pose_aleatoria(robot)
        robot.set_initial(xb, quat, qa)
        st = robot.get_state()
        modelo.update(st["xb"], st["quat_b"], st["qa"])

        err_com.append(np.linalg.norm(modelo.com()[0] - robot.com()))
        for grupo, frame, link_id, offset in efectores(robot):
            pos_pin, R_pin = modelo.pose(frame)
            pos_pb, quat_pb = pose_pybullet(robot, link_id, offset)
            R_pb = np.reshape(p.getMatrixFromQuaternion(quat_pb), (3, 3))
            err_pos[grupo].append(np.linalg.norm(pos_pin - np.asarray(pos_pb)))
            err_rot[grupo].append(np.linalg.norm(R_pin - R_pb))
    print(f"   Error máx. CoM:              {max(err_com):.2e} m")
    for g in ("plantas", "manos"):
        print(f"   Error máx. posición {g:8s}{max(err_pos[g]):.2e} m")
        print(f"   Error máx. rotación {g:8s}{max(err_rot[g]):.2e}")
    return max(err_com + sum(err_pos.values(), []) + sum(err_rot.values(), []))


def efectores(robot):
    """(grupo, marco de Pinocchio, eslabón de PyBullet, offset en el eslabón) a comparar."""
    lista = [("plantas", SOLE_FRAMES[pie], robot.foot_link_ids[pie], SOLE_OFFSET)
             for pie in SOLE_FRAMES]
    lista += [("manos", HAND_LINKS[lado], id_eslabon(robot, HAND_LINKS[lado]), np.zeros(3))
              for lado in HAND_LINKS]
    return lista


def pose_pybullet(robot, link_id, offset):
    """Pose medida en PyBullet de un punto fijo al eslabón (marco del URDF + offset)."""
    ls = p.getLinkState(robot.body_id, link_id, physicsClientId=robot.client)
    return p.multiplyTransforms(ls[4], ls[5], np.asarray(offset).tolist(), [0, 0, 0, 1])


def prueba_jacobianos(robot, modelo, n=20):
    """
    Se imponen velocidades aleatorias en PyBullet y se comparan con J * dq:
      - CoM: velocidad del centro de masa total (promedio ponderado de los eslabones)
      - pies y manos: velocidad angular del eslabón y lineal de su centro de masa
    """
    print("=" * 70)
    print(f"3. JACOBIANOS ({n} configuraciones y velocidades aleatorias)")
    c = robot.client
    n_links = p.getNumJoints(robot.body_id, physicsClientId=c)
    masas = np.array([p.getDynamicsInfo(robot.body_id, j, physicsClientId=c)[0]
                      for j in range(-1, n_links)])
    err_com = []
    err_w = {"plantas": [], "manos": []}
    err_v = {"plantas": [], "manos": []}
    for _ in range(n):
        xb, quat, qa = pose_aleatoria(robot)
        robot.set_initial(xb, quat, qa)
        vb, wb = rng.normal(size=3), rng.normal(size=3)
        dqa = rng.normal(size=len(qa))
        robot.set_velocity(vb, wb, dqa)

        st = robot.get_state()
        modelo.update(st["xb"], st["quat_b"], st["qa"])
        dq = np.r_[st["vb"], st["wb"], st["dqa"]]

        # Velocidad del CoM en PyBullet
        v_links = [np.asarray(p.getBaseVelocity(robot.body_id, physicsClientId=c)[0])]
        for j in range(n_links):
            v_links.append(np.asarray(p.getLinkState(robot.body_id, j, computeLinkVelocity=1,
                                                     physicsClientId=c)[6]))
        v_com_pb = (masas[:, None] * np.array(v_links)).sum(0) / masas.sum()
        err_com.append(np.linalg.norm(modelo.com()[1] @ dq - v_com_pb))

        # Pies y manos: velocidad del centro de masa del eslabón
        for grupo, frame, link_id, _ in efectores(robot):
            ls = p.getLinkState(robot.body_id, link_id, computeLinkVelocity=1,
                                physicsClientId=c)
            v_pb, w_pb, p_cm = np.asarray(ls[6]), np.asarray(ls[7]), np.asarray(ls[0])
            J = modelo.jacobian(frame)
            v_frame, w = J[:3] @ dq, J[3:] @ dq
            v_cm = v_frame + np.cross(w, p_cm - modelo.pose(frame)[0])
            err_w[grupo].append(np.linalg.norm(w - w_pb))
            err_v[grupo].append(np.linalg.norm(v_cm - v_pb))
    print(f"   Error máx. J_com dq:             {max(err_com):.2e} m/s")
    for g in ("plantas", "manos"):
        print(f"   Error máx. vel. angular {g:8s} {max(err_w[g]):.2e} rad/s")
        print(f"   Error máx. vel. lineal  {g:8s} {max(err_v[g]):.2e} m/s")
    return max(err_com + sum(err_w.values(), []) + sum(err_v.values(), []))


def prueba_de_pie(robot, modelo, segundos=4.0, gui=True):
    print("=" * 70)
    print("4. SIMULACIÓN DINÁMICA: robot de pie en la postura nominal")
    qa0 = postura_nominal(robot.motor_names)
    # Altura de la base para que las plantas queden a ras del suelo con esta postura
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
    print(f"   CoM: {com}  (altura {com[2]:.3f} m)")
    print(f"   Contacto pies: L = {robot.in_contact('L')}, R = {robot.in_contact('R')}")
    for pie, (pos, _) in modelo.feet().items():
        print(f"   Planta {pie}: {pos}")
    for lado, frame in HAND_LINKS.items():
        print(f"   Mano {lado}:   {modelo.pose(frame)[0]}")
    cop, fz, f_pie = robot.step_medir(100)
    print(f"   Fuerza normal: {fz:.1f} N (peso m g = {modelo.mass * 9.81:.1f} N), "
          f"L {100 * f_pie['L'] / fz:.0f} % / R {100 * f_pie['R'] / fz:.0f} %")
    print(f"   CoP medido: {cop}   CoM xy: {com[:2]}")
    margen = margen_en_poligono(com[:2], poligono)
    print(f"   Margen del CoM dentro del polígono de soporte: {100*margen:.1f} cm")
    erguido = max(abs(rpy[0]), abs(rpy[1])) < 0.05
    return margen if erguido else -1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-gui", action="store_true")
    args = ap.parse_args()

    # Pruebas numéricas en un simulador sin ventana y sin gravedad
    robot = Robot(gui=False)
    p.setGravity(0, 0, 0, physicsClientId=robot.client)
    modelo = Pin(robot.motor_names)
    prueba_modelo(robot, modelo)
    e1 = prueba_cinematica(robot, modelo)
    e2 = prueba_jacobianos(robot, modelo)
    robot.close()

    # Simulación dinámica (con ventana si se pide)
    robot = Robot(gui=not args.sin_gui)
    margen = prueba_de_pie(robot, modelo, gui=not args.sin_gui)

    print("=" * 70)
    # PyBullet calcula parte de la cinemática en precisión simple (float32), por eso
    # los errores son del orden de 1e-5 y no de 1e-12.
    ok = e1 < 1e-4 and e2 < 1e-4 and margen > 0
    print("RESULTADO:", "TODO CORRECTO" if ok else "REVISAR")
    if not args.sin_gui:
        print("Cierra la ventana de PyBullet para terminar.")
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
