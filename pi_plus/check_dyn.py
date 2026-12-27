"""
Check the dynamic model: Pinocchio against PyBullet, in 20 random postures.

It compares the joint order, the mass, the gravity vector g(q) and the inertia matrix M(q).
The base is fixed because PyBullet reads the q vector in another way when it is floating;
the joint blocks of g and M are the same in both cases. The dynamics with a free base is
checked in sim_torque_stand.py --check.

PyBullet numbers the joints in URDF order and Pinocchio in tree order, so they are matched
by name. PyBullet also recomputes the inertias from the meshes unless
URDF_USE_INERTIA_FROM_FILE is used: both cases are shown.

Usage:
    python check_dyn.py
"""

import sys

try:  # before using numpy (see pi_plus_pin)
    import proxsuite  # noqa: F401
except Exception:
    pass

import numpy as np
import pybullet as pb

import pi_plus_dyn as pdyn
import pi_plus_pin as ppin
import pi_plus_robot as ppr

N_POSTURAS = 20


def comparar(flags):
    """Return (mass diff. [kg], max diff. of g [N m], max diff. of M [kg m2])."""
    model, data = ppin.build_model()
    ids = ppin.joint_ids(model)
    robot = pb.loadURDF(ppr.build_pybullet_urdf(), useFixedBase=True, flags=flags)
    orden = ppr.revolute_joint_ids(robot)
    nombres = [pb.getJointInfo(robot, i)[1].decode() for i in orden]
    perm = [nombres.index(n) for n in ppin.joint_names(model)]     # PyBullet -> Pinocchio

    # without the base: PyBullet gives it zero mass when it is fixed
    masa_pb = sum(pb.getDynamicsInfo(robot, i)[0] for i in range(pb.getNumJoints(robot)))
    masa_pin = ppin.total_mass(model) - model.inertias[1].mass
    rng = np.random.default_rng(0)
    cero = [0.0] * len(orden)
    dif_g = dif_m = 0.0
    for _ in range(N_POSTURAS):
        qj = rng.uniform(-0.8, 0.8, len(orden))
        q = ppin.q_from_state(model, np.zeros(3), [0, 0, 0, 1], qj[perm], ids)
        ppin.update_kinematics(model, data, q)
        g_pb = np.array(pb.calculateInverseDynamics(robot, qj.tolist(), cero, cero))[perm]
        m_pb = np.array(pb.calculateMassMatrix(robot, qj.tolist()))[np.ix_(perm, perm)]
        dif_g = max(dif_g, np.abs(g_pb - pdyn.gravity(model, data, q)[6:]).max())
        dif_m = max(dif_m, np.abs(m_pb - pdyn.mass_matrix(model, data, q)[6:, 6:]).max())
    pb.removeBody(robot)
    return abs(masa_pb - masa_pin), dif_g, dif_m


def main():
    pb.connect(pb.DIRECT)
    pb.setGravity(0, 0, -9.81)
    print(f"{'inertias':<16}{'diff. mass [kg]':>16}{'diff. g(q) [N m]':>18}{'diff. M(q) [kg m2]':>20}")
    for nombre, flags in (("from the meshes", 0), ("from the URDF", pb.URDF_USE_INERTIA_FROM_FILE)):
        masa, dif_g, dif_m = comparar(flags)
        print(f"{nombre:<16}{masa:>16.1e}{dif_g:>18.1e}{dif_m:>20.1e}")
    pb.disconnect()
    ok = max(masa, dif_g, dif_m) < 1e-6
    print("Both models match." if ok else "CHECK: the models do not match.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
