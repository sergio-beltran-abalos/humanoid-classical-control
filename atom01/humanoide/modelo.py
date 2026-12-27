"""
Pin class: kinematics of the floating-base humanoid with Pinocchio.

Based on the Pin class of notebook 06b-5 (Laikago). Differences:
- The frames of both soles are added ("left_sole", "right_sole").
- All humanoid joints are revolute (nq = nv = 1 each), so q has 7 + 23 = 30 coordinates
  and the velocity 6 + 23 = 29.

Velocity convention (same as in class):
    dq = [v_b (3, world); w_b (3, world); dqa (23, PyBullet order)]
where v_b is the velocity of the base_link origin. Pinocchio uses the base velocities in the
local frame, so the Jacobians are multiplied by the matrix S (nv x nv).
"""
import numpy as np
import pinocchio as pin

from .config import (URDF_PATH, BASE_FRAME, FOOT_LINKS, SOLE_FRAMES, SOLE_OFFSET,
                     FOOT_X, FOOT_Y)


class Pin:
    def __init__(self, motor_names, urdf_path=URDF_PATH):
        self.model = pin.buildModelFromUrdf(urdf_path, pin.JointModelFreeFlyer())

        # Frames of the soles (fixed to the ankle link)
        for pie, link in FOOT_LINKS.items():
            fid = self.model.getFrameId(link)
            parent_joint = self.model.frames[fid].parentJoint
            placement = self.model.frames[fid].placement * pin.SE3(np.eye(3), SOLE_OFFSET)
            self.model.addFrame(pin.Frame(SOLE_FRAMES[pie], parent_joint, fid,
                                          placement, pin.FrameType.OP_FRAME))

        self.data = self.model.createData()
        self.nq, self.nv = self.model.nq, self.model.nv
        self.motor_names = list(motor_names)
        self.mass = pin.computeTotalMass(self.model)

        # Mapping from PyBullet motors to Pinocchio indices
        jids = [self.model.getJointId(n) for n in self.motor_names]
        if any(j >= self.model.njoints for j in jids):
            raise ValueError("Some PyBullet joints do not exist in Pinocchio")
        self.pin_q_indices = np.array([self.model.idx_qs[j] for j in jids], dtype=int)
        self.pin_v_indices = np.array([self.model.idx_vs[j] for j in jids], dtype=int)
        self.base_frame_id = self.model.getFrameId(BASE_FRAME)

        self.q = pin.neutral(self.model)
        self.qa = np.zeros(len(self.motor_names))
        self.S = np.eye(self.nv)

    # ------------------------------------------------------------------
    def q_pin(self, xb, quat_b, qa):
        """Pinocchio configuration from the base (pos, quat xyzw) and qa."""
        q = pin.neutral(self.model)
        q[:3] = xb
        q[3:7] = np.asarray(quat_b) / np.linalg.norm(quat_b)
        q[self.pin_q_indices] = qa
        return q

    def v_pin(self, vb, wb, dqa):
        """Pinocchio velocity from the class dq convention."""
        return self.S @ np.r_[vb, wb, dqa]

    def update(self, xb, quat_b, qa):
        """Update kinematics, Jacobians and CoM for the measured configuration."""
        self.qa = np.asarray(qa, dtype=float).copy()
        self.q = self.q_pin(xb, quat_b, qa)
        pin.forwardKinematics(self.model, self.data, self.q)
        pin.computeJointJacobians(self.model, self.data, self.q)
        pin.updateFramePlacements(self.model, self.data)
        self.x_com = pin.centerOfMass(self.model, self.data, self.q).copy()
        J_com_nativo = pin.jacobianCenterOfMass(self.model, self.data, self.q).copy()

        # S: class dq -> Pinocchio v  (v_local = R^T v_world at the base)
        R_wb = self.data.oMf[self.base_frame_id].rotation
        self.S = np.zeros((self.nv, self.nv))
        self.S[:3, :3] = R_wb.T
        self.S[3:6, 3:6] = R_wb.T
        self.S[self.pin_v_indices, 6 + np.arange(len(self.motor_names))] = 1.0
        self.J_com = J_com_nativo @ self.S

    def integrate(self, dq, dt):
        """
        Integrate the full configuration (base + joints) with dq (class convention) during
        dt, as in the kinematic simulation of notebook 06b-2.
        """
        q = pin.integrate(self.model, self.q, self.S @ np.asarray(dq) * dt)
        self.update(q[:3], q[3:7], q[self.pin_q_indices])

    # ------------------------------------------------------------------
    def pose(self, frame):
        """(position, 3x3 rotation) of the frame with respect to the world."""
        M = self.data.oMf[self.model.getFrameId(frame)]
        return M.translation.copy(), M.rotation.copy()

    def jacobian(self, frame):
        """Geometric Jacobian 6 x nv [linear; angular] in world axes (dq convention)."""
        J = pin.getFrameJacobian(self.model, self.data, self.model.getFrameId(frame),
                                 pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        return J @ self.S

    def com(self):
        """(x_com (3,), J_com (3 x nv))."""
        return self.x_com.copy(), self.J_com.copy()

    def feet(self):
        """Sole poses: {"L": (pos, R), "R": (pos, R)}."""
        return {pie: self.pose(f) for pie, f in SOLE_FRAMES.items()}

    def support_polygon(self, pies=("L", "R")):
        """Support polygon (convex hull in xy) of the given feet."""
        pts = np.vstack([rectangulo_pie(*self.pose(SOLE_FRAMES[pie])) for pie in pies])
        return envolvente_convexa(pts)


# ----------------------------------------------------------------------
def rectangulo_pie(pos, R):
    """Corners (4x2) of the sole in the world xy plane."""
    esquinas = np.array([[FOOT_X[0], FOOT_Y[0], 0], [FOOT_X[1], FOOT_Y[0], 0],
                         [FOOT_X[1], FOOT_Y[1], 0], [FOOT_X[0], FOOT_Y[1], 0]])
    return (np.asarray(pos) + esquinas @ np.asarray(R).T)[:, :2]


def envolvente_convexa(pts):
    """2D convex hull (monotone chain), counterclockwise vertices."""
    pts = sorted(map(tuple, np.asarray(pts)))
    def cruz(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    inf, sup = [], []
    for pt in pts:
        while len(inf) >= 2 and cruz(inf[-2], inf[-1], pt) <= 0:
            inf.pop()
        inf.append(pt)
    for pt in reversed(pts):
        while len(sup) >= 2 and cruz(sup[-2], sup[-1], pt) <= 0:
            sup.pop()
        sup.append(pt)
    return np.array(inf[:-1] + sup[:-1])


def margen_en_poligono(punto_xy, poligono):
    """
    Signed distance from the point to the edge of the convex polygon (counterclockwise):
    positive = inside (static stability margin), negative = outside.
    """
    d = np.inf
    for i in range(len(poligono)):
        a, b = poligono[i], poligono[(i + 1) % len(poligono)]
        borde = b - a
        normal_in = np.array([-borde[1], borde[0]]) / np.linalg.norm(borde)
        d = min(d, float(normal_in @ (np.asarray(punto_xy) - a)))
    return d
