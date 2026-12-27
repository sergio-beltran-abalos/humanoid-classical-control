"""Compare where Pinocchio and PyBullet place the base.

Pinocchio uses the origin of the root link; PyBullet uses its center of mass, which in this
robot is 56.45 mm higher. Without converting between them, the walking plan is 56 mm above
the simulated robot.

    PyBullet -> Pinocchio :  frame = com - R @ base_com_lever

The script measures the difference with and without the conversion.

Usage:
    python check_convencion.py
"""

from __future__ import annotations

import numpy as np

try:  # before using numpy (see pi_plus_pin)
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
    print(f"START_HEIGHT      = {ppr.START_HEIGHT:.6f} m  (center of mass of the root link)")
    print(f"base_com_lever    = {np.round(1000 * lever, 4)} mm  "
          f"(CoM minus FRAME, in the root link frame)")
    print(f"  -> the FRAME is {1000 * lever[2]:.4f} mm BELOW the CoM\n")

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
    print(f"  getBasePositionAndOrientation().z = {pos[2]:.6f} m  (the whole robot "
          f"is placed with its CoM there)")
    for nm in PIES:
        print(f"  getLinkState({nm})[4] (FRAME) z = "
              f"{pbuf.getLinkState(robot, lmap[nm])[4][2]:.6f} m")
    print(f"  sole: min(contactDistance) = {1000 * d0:+.3f} mm  "
          f"(on the ground, as it should be)\n")

    peor = {}
    for etiqueta, base_pos in (("without conversion",
                                np.asarray(pos, float)),
                               ("with conversion",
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
            # What decides the convention is z (the base is there).  In x,y there is
            # also a difference of ~1 mm between the URDF importers of Pinocchio and
            # PyBullet (see the note at the end).
            difs.append(abs(p_pin[2] - p_pb[2]))
            print(f"  frame {nm:20s} Pinocchio = "
                  f"{np.round(1000 * p_pin, 3)}")
            print(f"  {'':20s} PyBullet  = {np.round(1000 * p_pb, 3)}   "
                  f"dif (mm) = {np.round(1000 * (p_pin - p_pb), 3)}")
        peor[etiqueta] = max(difs)
        print(f"  -> maximum difference in z: {1000 * peor[etiqueta]:.3f} mm\n")

    pbuf.disconnect()

    mal = 1000 * peor["without conversion"]
    bien = 1000 * peor["with conversion"]
    print("=" * 72)
    print(f"  Without converting: {mal:7.3f} mm")
    print(f"  Converting        : {bien:7.3f} mm")
    ok = bien < 0.5 and mal > 50.0
    print(f"  {'The conversion is correct.' if ok else 'CHECK the conversion.'}")
    print("=" * 72)
    print()
    print("  In x, y there are ~1-2 mm at the ankles: PyBullet and Pinocchio read the URDF")
    print("  with a small difference that accumulates along the leg chain.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
