"""Compara dónde ubican la base Pinocchio y PyBullet.

Pinocchio usa el origen del link raíz; PyBullet usa su centro de masa, que en este
robot está 56.45 mm más arriba. Si no se convierte entre los dos, el plan de marcha
queda 56 mm por encima del robot simulado.

    PyBullet -> Pinocchio :  frame = com - R @ base_com_lever

El script mide la diferencia con y sin la conversión.

Uso:
    python check_convencion.py
"""

from __future__ import annotations

import numpy as np

try:  # antes de usar numpy (ver pi_plus_pin)
    import proxsuite  # noqa: F401
except Exception:  # pragma: no cover
    pass

import pybullet as pbuf
import pybullet_data

import pi_plus_dyn as pdyn
import pi_plus_pin as ppin
import pi_plus_robot as ppr

PIES = ("l_ankle_roll_link", "r_ankle_roll_link")


def main() -> int:
    model, data = ppin.build_model()
    ids = ppin.joint_ids(model)
    names = ppin.joint_names(model)
    lever = ppin.base_com_lever(model)
    print(f"START_HEIGHT      = {ppr.START_HEIGHT:.6f} m  (centro de masa del link raiz)")
    print(f"base_com_lever    = {np.round(1000 * lever, 4)} mm  "
          f"(CoM menos FRAME, en el frame del link raiz)")
    print(f"  -> el FRAME esta {1000 * lever[2]:.4f} mm por DEBAJO del CoM\n")

    pbuf.connect(pbuf.DIRECT)
    pbuf.setAdditionalSearchPath(pybullet_data.getDataPath())
    pbuf.setGravity(0, 0, 0)
    plane = pbuf.loadURDF("plane.urdf")
    robot = pbuf.loadURDF(ppr.build_pybullet_urdf(), [0, 0, ppr.START_HEIGHT],
                          useFixedBase=False,
                          flags=pbuf.URDF_USE_INERTIA_FROM_FILE)
    jmap = ppr.joint_map(robot)
    lmap = ppr.link_map(robot)
    for nm, ang in ppr.DEFAULT_ANGLES.items():
        if nm in jmap:
            pbuf.resetJointState(robot, jmap[nm], ang)
    pbuf.resetBasePositionAndOrientation(robot, [0, 0, ppr.START_HEIGHT],
                                         [0, 0, 0, 1])
    pbuf.resetBaseVelocity(robot, [0, 0, 0], [0, 0, 0])
    pbuf.stepSimulation()

    pos, quat = pbuf.getBasePositionAndOrientation(robot)
    R = np.array(pbuf.getMatrixFromQuaternion(quat)).reshape(3, 3)
    qj = np.array([pbuf.getJointState(robot, jmap[nm])[0] for nm in names], float)
    d0 = min(c[8] for c in pbuf.getClosestPoints(robot, plane, 1.0))

    print("[PyBullet]")
    print(f"  getBasePositionAndOrientation().z = {pos[2]:.6f} m  (el robot entero "
          f"esta colocado con su CoM ahi)")
    for nm in PIES:
        print(f"  getLinkState({nm})[4] (FRAME) z = "
              f"{pbuf.getLinkState(robot, lmap[nm])[4][2]:.6f} m")
    print(f"  suela: min(contactDistance) = {1000 * d0:+.3f} mm  "
          f"(sobre el piso, como debe estar)\n")

    peor = {}
    for etiqueta, base_pos in (("sin conversion",
                                np.asarray(pos, float)),
                               ("con conversion",
                                pdyn.base_frame_from_com(model, pos, R))):
        q = ppin.q_from_state(model, base_pos, quat, qj, ids)
        ppin.update_kinematics(model, data, q)
        print(f"[Pinocchio, {etiqueta}]")
        print(f"  base_pos.z = {base_pos[2]:.6f} m")
        difs = []
        for nm in PIES:
            fid = model.getFrameId(nm)
            p_pin, _ = ppin.frame_pose(data, fid)
            p_pb = np.array(pbuf.getLinkState(robot, lmap[nm])[4], float)
            # Lo que decide la convencion es z (la base esta ahi).  En x,y se
            # suma ademas una diferencia de ~1 mm entre el importador de URDF de
            # Pinocchio y el de PyBullet (ver la nota al final).
            difs.append(abs(p_pin[2] - p_pb[2]))
            print(f"  frame {nm:20s} Pinocchio = "
                  f"{np.round(1000 * p_pin, 3)}")
            print(f"  {'':20s} PyBullet  = {np.round(1000 * p_pb, 3)}   "
                  f"dif (mm) = {np.round(1000 * (p_pin - p_pb), 3)}")
        peor[etiqueta] = max(difs)
        print(f"  -> discrepancia maxima en z: {1000 * peor[etiqueta]:.3f} mm\n")

    pbuf.disconnect()

    mal = 1000 * peor["sin conversion"]
    bien = 1000 * peor["con conversion"]
    print("=" * 72)
    print(f"  Sin convertir: {mal:7.3f} mm")
    print(f"  Convirtiendo : {bien:7.3f} mm")
    ok = bien < 0.5 and mal > 50.0
    print(f"  {'La conversion es correcta.' if ok else 'REVISAR la conversion.'}")
    print("=" * 72)
    print()
    print("  En x, y quedan ~1-2 mm en los tobillos: PyBullet y Pinocchio leen el URDF")
    print("  con una pequena diferencia que se acumula en la cadena de la pierna.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
