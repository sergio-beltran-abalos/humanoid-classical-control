"""Cinemática del PI Plus con Pinocchio.

    q = [posición base (3), cuaternión base (4), articulaciones (24)]
    v = [velocidad lineal base (3), angular base (3), articulaciones (24)]

Las velocidades de la base van en el marco del mundo. Pinocchio las usa en el marco
de la base, por eso los jacobianos se multiplican por S (ver _to_world_base).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pinocchio as pin

# En Windows, con este numpy, el primer producto matricial cierra el proceso si antes no
# se cargó proxsuite. Por eso se importa primero.
try:  # pragma: no cover
    import proxsuite  # noqa: F401
except Exception:  # pragma: no cover
    pass

PROJECT_DIR = Path(__file__).resolve().parent
URDF = PROJECT_DIR / "robot_urdf" / "pi_plus_24dof" / "urdf" / "pi_plus_24dof.urdf"


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------
def build_model(urdf: Path | str = URDF):
    """Carga el modelo con base flotante y devuelve (model, data)."""
    model = pin.buildModelFromUrdf(str(urdf), pin.JointModelFreeFlyer())
    data = model.createData()
    return model, data


def joint_names(model) -> list[str]:
    """Nombres de los joints actuados, en el orden de Pinocchio (sin root)."""
    return [model.names[j] for j in joint_ids(model)]


def joint_ids(model) -> list[int]:
    """Ids de joint de Pinocchio de los joints actuados (excluye el root/free-flyer)."""
    return [j for j in range(1, model.njoints) if model.joints[j].nv == 1]


def joint_limits(model, ids) -> tuple[np.ndarray, np.ndarray]:
    """(q_min, q_max) de los joints actuados."""
    lo = np.array([model.lowerPositionLimit[model.idx_qs[j]] for j in ids])
    hi = np.array([model.upperPositionLimit[model.idx_qs[j]] for j in ids])
    return lo, hi


# ---------------------------------------------------------------------------
# Cuaterniones (portados de la clase)
# ---------------------------------------------------------------------------
def quat_multiply(q1, q2):
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ])


def quat_from_rotvec(r):
    """Cuaternion [x,y,z,w] a partir de un vector-velocidad angular."""
    a = np.linalg.norm(r)
    if a < 1e-14:
        return np.array([0.0, 0.0, 0.0, 1.0])
    u = r / a
    return np.r_[u * np.sin(a / 2), np.cos(a / 2)]


def perturb_quat_world(q, delta):
    """Incrementa un cuaternion con un vector-rotacion expresado en mundo."""
    qn = quat_multiply(quat_from_rotvec(delta), q)
    return qn / np.linalg.norm(qn)


def orientation_error(R_des, R_now):
    """Error de orientacion (vector-rotacion en mundo)."""
    return pin.log3(R_des @ R_now.T)


# ---------------------------------------------------------------------------
# Estado <-> configuracion de Pinocchio
# ---------------------------------------------------------------------------
def q_from_state(model, base_pos, base_quat, qj, ids):
    """Configuracion q de Pinocchio desde el estado (base + joints)."""
    q = pin.neutral(model)
    q[:3] = base_pos
    q[3:7] = np.asarray(base_quat) / np.linalg.norm(base_quat)
    for theta, jid in zip(qj, ids):
        q[model.idx_qs[jid]] = theta
    return q


def qj_from_q(model, q, ids) -> np.ndarray:
    """Vector de posiciones de los joints actuados, extraido de una config q."""
    return np.array([q[model.idx_qs[j]] for j in ids])


def base_com_lever(model) -> np.ndarray:
    """Centro de masa del link raíz en su propio marco [m]: 56.45 mm sobre el origen.

    Pinocchio ubica la base por el origen del link y PyBullet por su centro de masa. Para
    pasar de uno a otro: com = frame + R @ base_com_lever. START_HEIGHT (pi_plus_robot)
    está medida en PyBullet, así que es la altura del centro de masa.
    """
    return np.array(model.inertias[1].lever, dtype=float)


def update_kinematics(model, data, q):
    """Forward kinematics + jacobianos de joints + placements de frames."""
    pin.forwardKinematics(model, data, q)
    pin.computeJointJacobians(model, data, q)
    pin.updateFramePlacements(model, data)


def _to_world_base(J, model, data):
    """Pasa un jacobiano a la convención con las velocidades de la base en el mundo.

    J_mundo = J_nativo @ S,   S = blkdiag(R^T, R^T, I)

    Con la base recta S = I. Con la base inclinada 0.4 rad, sin S el error contra
    diferencias finitas es 0.39 y con S es 2.7e-11.
    """
    R_WB = data.oMi[1].rotation          # frame del joint raiz (base flotante)
    J = np.array(J, dtype=float)
    J[:, :3] = J[:, :3] @ R_WB.T
    J[:, 3:6] = J[:, 3:6] @ R_WB.T
    return J


def frame_jacobian(model, data, frame_id):
    """Jacobiano (6 x nv) de un frame, con la base expresada en mundo."""
    J = pin.getFrameJacobian(
        model, data, frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
    ).copy()
    return _to_world_base(J, model, data)


def frame_pose(data, frame_id):
    """(posicion, matriz de rotacion) de un frame en mundo."""
    oMf = data.oMf[frame_id]
    return oMf.translation.copy(), oMf.rotation.copy()


# ---------------------------------------------------------------------------
# Centro de masa (para el balance LIPM/ZMP)
# ---------------------------------------------------------------------------
def total_mass(model) -> float:
    """Masa total del robot."""
    return float(pin.computeTotalMass(model))


def com_position(model, data, q) -> np.ndarray:
    """Posicion (x, y, z) del centro de masa, en mundo."""
    pin.centerOfMass(model, data, q)
    return data.com[0].copy()


def com_jacobian(model, data, q, mass=None) -> np.ndarray:
    """Jacobiano (3 x nv) del centro de masa, con la base en el mundo."""
    if mass is None:
        mass = total_mass(model)
    pin.computeCentroidalMap(model, data, q)
    J = data.Ag[:3, :].copy() / mass
    return _to_world_base(J, model, data)


def integrate(model, base_pos, base_quat, qj, v, dt):
    """Integra el estado con una velocidad v (nv,) durante dt."""
    base_pos = base_pos + dt * v[:3]
    base_quat = perturb_quat_world(base_quat, dt * v[3:6])
    qj = qj + dt * v[6:]
    return base_pos, base_quat, qj
