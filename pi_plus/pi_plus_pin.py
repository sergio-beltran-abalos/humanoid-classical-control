"""Kinematics of the PI Plus with Pinocchio.

    q = [base position (3), base quaternion (4), joints (24)]
    v = [base linear velocity (3), base angular velocity (3), joints (24)]

The base velocities are in the world frame. Pinocchio uses them in the base frame, so the
Jacobians are multiplied by S (see _to_world_base).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pinocchio as pin

# On Windows, with this numpy, the first matrix product closes the process if proxsuite was
# not loaded before. That is why it is imported first.
try:  # pragma: no cover
    import proxsuite  # noqa: F401
except Exception:  # pragma: no cover
    pass

PROJECT_DIR = Path(__file__).resolve().parent
URDF = PROJECT_DIR / "robot_urdf" / "pi_plus_24dof" / "urdf" / "pi_plus_24dof.urdf"


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_model(urdf: Path | str = URDF):
    """Load the model with a floating base and return (model, data)."""
    model = pin.buildModelFromUrdf(str(urdf), pin.JointModelFreeFlyer())
    data = model.createData()
    return model, data


def joint_names(model) -> list[str]:
    """Names of the actuated joints, in Pinocchio order (without root)."""
    return [model.names[j] for j in joint_ids(model)]


def joint_ids(model) -> list[int]:
    """Pinocchio joint ids of the actuated joints (without the root/free-flyer)."""
    return [j for j in range(1, model.njoints) if model.joints[j].nv == 1]


def joint_limits(model, ids) -> tuple[np.ndarray, np.ndarray]:
    """(q_min, q_max) of the actuated joints."""
    lo = np.array([model.lowerPositionLimit[model.idx_qs[j]] for j in ids])
    hi = np.array([model.upperPositionLimit[model.idx_qs[j]] for j in ids])
    return lo, hi


# ---------------------------------------------------------------------------
# Quaternions (ported from class)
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
    """Quaternion [x,y,z,w] from an angular velocity vector."""
    a = np.linalg.norm(r)
    if a < 1e-14:
        return np.array([0.0, 0.0, 0.0, 1.0])
    u = r / a
    return np.r_[u * np.sin(a / 2), np.cos(a / 2)]


def perturb_quat_world(q, delta):
    """Increment a quaternion with a rotation vector expressed in the world."""
    qn = quat_multiply(quat_from_rotvec(delta), q)
    return qn / np.linalg.norm(qn)


def orientation_error(R_des, R_now):
    """Orientation error (rotation vector in the world)."""
    return pin.log3(R_des @ R_now.T)


# ---------------------------------------------------------------------------
# State <-> Pinocchio configuration
# ---------------------------------------------------------------------------
def q_from_state(model, base_pos, base_quat, qj, ids):
    """Pinocchio configuration q from the state (base + joints)."""
    q = pin.neutral(model)
    q[:3] = base_pos
    q[3:7] = np.asarray(base_quat) / np.linalg.norm(base_quat)
    for theta, jid in zip(qj, ids):
        q[model.idx_qs[jid]] = theta
    return q


def qj_from_q(model, q, ids) -> np.ndarray:
    """Position vector of the actuated joints, taken from a configuration q."""
    return np.array([q[model.idx_qs[j]] for j in ids])


def base_com_lever(model) -> np.ndarray:
    """Center of mass of the root link in its own frame [m]: 56.45 mm above the origin.

    Pinocchio places the base at the link origin and PyBullet at its center of mass. To convert:
    com = frame + R @ base_com_lever. START_HEIGHT (pi_plus_robot) is measured in PyBullet, so
    it is the height of the center of mass.
    """
    return np.array(model.inertias[1].lever, dtype=float)


def update_kinematics(model, data, q):
    """Forward kinematics + joint Jacobians + frame placements."""
    pin.forwardKinematics(model, data, q)
    pin.computeJointJacobians(model, data, q)
    pin.updateFramePlacements(model, data)


def _to_world_base(J, model, data):
    """Convert a Jacobian to the convention with the base velocities in the world.

    J_world = J_native @ S,   S = blkdiag(R^T, R^T, I)

    With an upright base S = I. With the base tilted 0.4 rad, without S the error against finite
    differences is 0.39 and with S it is 2.7e-11.
    """
    R_WB = data.oMi[1].rotation          # frame of the root joint (floating base)
    J = np.array(J, dtype=float)
    J[:, :3] = J[:, :3] @ R_WB.T
    J[:, 3:6] = J[:, 3:6] @ R_WB.T
    return J


def frame_jacobian(model, data, frame_id):
    """Jacobian (6 x nv) of a frame, with the base expressed in the world."""
    J = pin.getFrameJacobian(
        model, data, frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
    ).copy()
    return _to_world_base(J, model, data)


def frame_pose(data, frame_id):
    """(position, rotation matrix) of a frame in the world."""
    oMf = data.oMf[frame_id]
    return oMf.translation.copy(), oMf.rotation.copy()


# ---------------------------------------------------------------------------
# Center of mass (for the LIPM/ZMP balance)
# ---------------------------------------------------------------------------
def total_mass(model) -> float:
    """Total mass of the robot."""
    return float(pin.computeTotalMass(model))


def com_position(model, data, q) -> np.ndarray:
    """Position (x, y, z) of the center of mass, in the world."""
    pin.centerOfMass(model, data, q)
    return data.com[0].copy()


def com_jacobian(model, data, q, mass=None) -> np.ndarray:
    """Jacobian (3 x nv) of the center of mass, with the base in the world."""
    if mass is None:
        mass = total_mass(model)
    pin.computeCentroidalMap(model, data, q)
    J = data.Ag[:3, :].copy() / mass
    return _to_world_base(J, model, data)


def integrate(model, base_pos, base_quat, qj, v, dt):
    """Integrate the state with a velocity v (nv,) during dt."""
    base_pos = base_pos + dt * v[:3]
    base_quat = perturb_quat_world(base_quat, dt * v[3:6])
    qj = qj + dt * v[6:]
    return base_pos, base_quat, qj
