"""
Verifica el modelo dinámico: Pinocchio contra PyBullet, en 20 posturas al azar.

Se comparan el orden de las articulaciones, la masa, el vector de gravedad g(q) y
la matriz de inercia M(q). La base va fija porque PyBullet lee el vector q de otra forma
cuando es flotante; los bloques articulares de g y M son los mismos en los dos casos.
La dinámica con la base libre se comprueba en sim_torque_stand.py --check.

PyBullet numera las articulaciones en el orden del URDF y Pinocchio en el del árbol, por
eso se emparejan por nombre. Además recalcula las inercias con las mallas si no se usa
URDF_USE_INERTIA_FROM_FILE: se muestran los dos casos.

Uso:
    python check_dyn.py
"""

import sys

try:  # antes de usar numpy (ver pi_plus_pin)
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
    """Devuelve (dif. de masa [kg], dif. máx. de g [N m], dif. máx. de M [kg m2])."""
    model, data = ppin.build_model()
    ids = ppin.joint_ids(model)
    robot = pb.loadURDF(ppr.build_pybullet_urdf(), useFixedBase=True, flags=flags)
    orden = ppr.revolute_joint_ids(robot)
    nombres = [pb.getJointInfo(robot, i)[1].decode() for i in orden]
    perm = [nombres.index(n) for n in ppin.joint_names(model)]     # PyBullet -> Pinocchio

    # sin contar la base: PyBullet le pone masa 0 cuando está fija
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
    print(f"{'inercias':<16}{'dif. masa [kg]':>16}{'dif. g(q) [N m]':>18}{'dif. M(q) [kg m2]':>20}")
    for nombre, flags in (("de las mallas", 0), ("del URDF", pb.URDF_USE_INERTIA_FROM_FILE)):
        masa, dif_g, dif_m = comparar(flags)
        print(f"{nombre:<16}{masa:>16.1e}{dif_g:>18.1e}{dif_m:>20.1e}")
    pb.disconnect()
    ok = max(masa, dif_g, dif_m) < 1e-6
    print("Los dos modelos coinciden." if ok else "REVISAR: los modelos no coinciden.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
