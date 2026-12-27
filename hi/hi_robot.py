"""
Model of the Hi humanoid (HighTorque, 25 DoF) with Pinocchio (kinematics and dynamics)
and PyBullet (simulation / display).

Conventions (same as in the class code):
* PyBullet configuration / "state": base_pos (3), base_quat [x,y,z,w] (4), qj (25)
* Pinocchio configuration: q = [p_B, quat_B, qj] in R^32
* Generalized velocity used in control:
      nu = [ ^W v_B, ^W w_B, dq_a ] in R^31
  where the linear and angular velocities of the base are expressed in the world.
  (Pinocchio uses the base velocities in the local frame B).
"""
import os
import re
import sys

# On Windows, if the conda environment is not activated (e.g. kernel chosen in VS Code), the PATH
# does not include the MKL DLLs that numpy loads in the first matrix product and the kernel dies
# without a message. The Library\bin folder of the environment is added to the PATH.
_LIB_BIN = os.path.join(sys.prefix, "Library", "bin")
if os.name == "nt" and os.path.isdir(_LIB_BIN) and \
        _LIB_BIN.lower() not in os.environ.get("PATH", "").lower().split(os.pathsep):
    os.environ["PATH"] = _LIB_BIN + os.pathsep + os.environ.get("PATH", "")

import numpy as np
import pybullet as p
import pybullet_data
import pinocchio as pin


# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
_DIR = os.path.dirname(os.path.abspath(__file__))
URDF_ORIGINAL = os.path.normpath(os.path.join(_DIR, "robot_urdf", "hi_25dof", "urdf", "hi_25dof.urdf"))
URDF_PATH = os.path.join(_DIR, "modelo", "hi_25dof_pb.urdf")


def preparar_urdf(origen=URDF_ORIGINAL, destino=URDF_PATH):
    """
    Create a copy of the URDF that works in PyBullet and Pinocchio:
    * Removes the "world" link and the "floating" joint (the floating base is added in Pinocchio
      with JointModelFreeFlyer, and PyBullet handles it by default).
    * Changes the "package://hi_25dof/..." paths into relative paths.
    """
    with open(origen, encoding="utf-8") as f:
        txt = f.read()
    txt = re.sub(r'<link name="world">\s*</link>', "", txt)
    txt = re.sub(r'<joint name="floating_base_joint" type="floating">.*?</joint>', "", txt, flags=re.S)
    rel = os.path.relpath(os.path.dirname(os.path.dirname(origen)), os.path.dirname(destino))
    txt = txt.replace("package://hi_25dof", rel.replace("\\", "/"))
    os.makedirs(os.path.dirname(destino), exist_ok=True)
    with open(destino, "w", encoding="utf-8") as f:
        f.write(txt)
    return destino


# ----------------------------------------------------------------------------
# Robot geometry
# ----------------------------------------------------------------------------
# Names of the 25 actuated joints (PyBullet order = URDF order)
PIERNA_IZQ = ["l_hip_pitch_joint", "l_hip_roll_joint", "l_hip_thigh_joint",
              "l_hip_calf_joint", "l_ankle_pitch_joint", "l_ankle_roll_joint"]
PIERNA_DER = [n.replace("l_", "r_", 1) for n in PIERNA_IZQ]
CINTURA = ["waist_yaw_joint"]
BRAZO_IZQ = ["l_shoulder_pitch_joint", "l_shoulder_roll_joint", "l_upper_arm_joint",
             "l_elbow_joint", "l_wrist_joint"]
BRAZO_DER = [n.replace("l_", "r_", 1) for n in BRAZO_IZQ]
CABEZA = ["head_yaw_joint", "head_pitch_joint"]

# Sole relative to the link {ankle_roll} (from the collision mesh ankle_roll_simplify.STL):
# x in [-0.067, 0.1105], y in [-0.032, 0.033], z = -0.044
SOLE_OFFSET = np.array([0.0218, 0.0, -0.044])
PIE_LARGO, PIE_ANCHO = 0.177, 0.065
# Corners of the sole (in the sole frame), used for the support polygon
SOLE_CORNERS = np.array([[ 0.085,  0.030, 0.0],
                         [ 0.085, -0.030, 0.0],
                         [-0.085,  0.030, 0.0],
                         [-0.085, -0.030, 0.0]])
# Hand point relative to the link {wrist}
HAND_OFFSET = np.array([0.0, 0.0, -0.055])

# Operational frames added to the Pinocchio model
FRAMES_EXTRA = {
    "l_sole": ("l_ankle_roll_link", SOLE_OFFSET),
    "r_sole": ("r_ankle_roll_link", SOLE_OFFSET),
    "l_hand": ("l_wrist_link", HAND_OFFSET),
    "r_hand": ("r_wrist_link", HAND_OFFSET),
}
BASE_FRAME = "base_link"
TORSO_FRAME = "waist_yaw_link"

# Nominal posture (bent knees, similar to the one suggested by the manufacturer)
POSTURA_NOMINAL = {
    "l_hip_pitch_joint": -0.25, "l_hip_calf_joint": 0.65, "l_ankle_pitch_joint": -0.40,
    "r_hip_pitch_joint": -0.25, "r_hip_calf_joint": 0.65, "r_ankle_pitch_joint": -0.40,
    "l_shoulder_roll_joint": 0.15, "r_shoulder_roll_joint": -0.15,
    "l_elbow_joint": -0.3, "r_elbow_joint": -0.3,
}


# ----------------------------------------------------------------------------
# Helper functions (quaternions / rotations) - format [x, y, z, w]
# ----------------------------------------------------------------------------
def quat_multiply(q1, q2):
    """
    Quaternion product
    """
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2,
                     w1*z2 + x1*y2 - y1*x2 + z1*w2,
                     w1*w2 - x1*x2 - y1*y2 - z1*z2])


def quat_from_rotvec(r):
    """
    Quaternion from a rotation vector
    """
    a = np.linalg.norm(r)
    if a < 1e-14:
        return np.array([0., 0., 0., 1.])
    u = r/a
    return np.r_[u*np.sin(a/2), np.cos(a/2)]


def perturb_quat_world(q, delta):
    """
    Product of a quaternion and an increment given as a rotation vector (in the world)
    """
    qn = quat_multiply(quat_from_rotvec(delta), q)
    return qn/np.linalg.norm(qn)


def R_from_quat(q):
    """
    Rotation matrix from a quaternion
    """
    return pin.Quaternion(q[3], q[0], q[1], q[2]).normalized().toRotationMatrix()


def orientation_error(Rdes, Rnow):
    """
    Error between two rotation matrices (expressed in the world)
    """
    return pin.log3(Rdes @ Rnow.T)


# ----------------------------------------------------------------------------
# Main class
# ----------------------------------------------------------------------------
class HiRobot:
    def __init__(self, use_gui=False, gravedad=0.0, cargar_pybullet=True, dt_sim=1/240):
        """
        Load the robot in Pinocchio and (optionally) in PyBullet.
        - gravedad = 0 -> PyBullet only as a viewer (as in class)
        - gravedad = -9.81 -> dynamic simulation
        """
        if not os.path.exists(URDF_PATH):
            preparar_urdf()

        # ----------- Pinocchio: initialization ------------------
        self.model = pin.buildModelFromUrdf(URDF_PATH, pin.JointModelFreeFlyer())
        for name, (parent_link, offset) in FRAMES_EXTRA.items():
            parent_fid = self.model.getFrameId(parent_link)
            parent_frame = self.model.frames[parent_fid]
            placement = parent_frame.placement * pin.SE3(np.eye(3), offset)
            self.model.addFrame(pin.Frame(name, parent_frame.parentJoint, parent_fid,
                                          placement, pin.FrameType.OP_FRAME))
        self.data = self.model.createData()
        self.nv = self.model.nv          # 31
        self.nq = self.model.nq          # 32
        self.na = self.nv - 6            # 25
        self.mass = pin.computeTotalMass(self.model)

        self.base_fid = self.model.getFrameId(BASE_FRAME)
        self.fid = {name: self.model.getFrameId(name) for name in
                    list(FRAMES_EXTRA) + [BASE_FRAME, TORSO_FRAME, "head_pitch_link"]}

        # Names of the actuated joints in URDF order
        self.joint_names = PIERNA_IZQ + PIERNA_DER + CINTURA + BRAZO_IZQ + BRAZO_DER + CABEZA
        self.pin_joint_ids = [self.model.getJointId(n) for n in self.joint_names]
        self.pin_q_indices = np.array([self.model.idx_qs[j] for j in self.pin_joint_ids])
        self.pin_v_indices = np.array([self.model.idx_vs[j] for j in self.pin_joint_ids])
        self.q_min = self.model.lowerPositionLimit[self.pin_q_indices].copy()
        self.q_max = self.model.upperPositionLimit[self.pin_q_indices].copy()
        self.dq_max = self.model.velocityLimit[self.pin_v_indices].copy()
        self.tau_max = self.model.effortLimit[self.pin_v_indices].copy()
        self.idx = {n: i for i, n in enumerate(self.joint_names)}

        # ----------- PyBullet: initialization ------------------
        self.robot_id = None
        if cargar_pybullet:
            self.client = p.connect(p.GUI if use_gui else p.DIRECT)
            p.setAdditionalSearchPath(pybullet_data.getDataPath())
            p.setGravity(0, 0, gravedad)
            p.setTimeStep(dt_sim)
            self.plane_id = p.loadURDF("plane.urdf")
            self.robot_id = p.loadURDF(URDF_PATH, basePosition=[0, 0, 0.6],
                                       useFixedBase=False,
                                       flags=p.URDF_USE_INERTIA_FROM_FILE)
            pb_names = {}
            for j in range(p.getNumJoints(self.robot_id)):
                info = p.getJointInfo(self.robot_id, j)
                if info[2] in (p.JOINT_REVOLUTE, p.JOINT_PRISMATIC):
                    pb_names[info[1].decode()] = j
            self.motor_ids = [pb_names[n] for n in self.joint_names]
            self.link_ids = {p.getJointInfo(self.robot_id, j)[12].decode(): j
                             for j in range(p.getNumJoints(self.robot_id))}
            # Local inertial frame of the base (PyBullet diagonalizes the inertia)
            dyn = p.getDynamicsInfo(self.robot_id, -1)
            self.base_inertial = (dyn[3], dyn[4])
            self.base_inertial_inv = p.invertTransform(dyn[3], dyn[4])
            if use_gui:
                p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
                p.resetDebugVisualizerCamera(cameraDistance=1.4, cameraYaw=140,
                                             cameraPitch=-15, cameraTargetPosition=[0, 0, 0.4])

    # ------------------------------------------------------------------
    # Configurations
    # ------------------------------------------------------------------
    def postura_nominal(self):
        """
        Vector qj (25) of the nominal posture
        """
        qj = np.zeros(self.na)
        for n, v in POSTURA_NOMINAL.items():
            qj[self.idx[n]] = v
        return qj

    def pin_q_from_state(self, base_pos, base_quat, qj):
        """
        Convert (base_pos, base_quat [x,y,z,w], qj) into the Pinocchio vector q
        (all the Hi joints are revolute with limits: nq = 1)
        """
        q = pin.neutral(self.model)
        q[:3] = base_pos
        q[3:7] = np.asarray(base_quat)/np.linalg.norm(base_quat)
        q[self.pin_q_indices] = qj
        return q

    def state_from_pin_q(self, q):
        return q[:3].copy(), q[3:7].copy(), q[self.pin_q_indices].copy()

    def base_sobre_piso(self, qj, base_quat=(0, 0, 0, 1), xy=(0.0, 0.0)):
        """
        Base position such that the sole of the lowest foot is at z = 0
        """
        q = self.pin_q_from_state([xy[0], xy[1], 0.0], base_quat, qj)
        self.update(q)
        z_min = min(self.data.oMf[self.fid[s]].translation[2] for s in ("l_sole", "r_sole"))
        return np.array([xy[0], xy[1], -z_min])

    # ------------------------------------------------------------------
    # Kinematics (Pinocchio)
    # ------------------------------------------------------------------
    def update(self, q):
        """
        Update forward kinematics, Jacobians and frames
        """
        pin.forwardKinematics(self.model, self.data, q)
        pin.computeJointJacobians(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)

    def pose(self, frame):
        """
        Pose (SE3) of a frame in the world (call update first)
        """
        fid = self.fid[frame] if isinstance(frame, str) else frame
        return self.data.oMf[fid]

    def S_world(self, q):
        """
        Matrix S such that v_pin = S nu, with nu = [^W v_B, ^W w_B, dq_a] (class convention)
        """
        R_WB = R_from_quat(q[3:7])
        S = np.zeros((self.nv, self.nv))
        S[:3, :3] = R_WB.T
        S[3:6, 3:6] = R_WB.T
        for k, idx_v in enumerate(self.pin_v_indices):
            S[idx_v, 6 + k] = 1.0
        return S

    def jacobian(self, frame, q, ref=pin.ReferenceFrame.LOCAL_WORLD_ALIGNED, S=None):
        """
        Jacobian (6 x 31) of a frame for nu = [^W v_B, ^W w_B, dq_a].
        By default: linear velocity of the frame origin and angular velocity, in world axes.
        update(q) must be called first.
        """
        fid = self.fid[frame] if isinstance(frame, str) else frame
        Jnative = pin.getFrameJacobian(self.model, self.data, fid, ref)
        if S is None:
            S = self.S_world(q)
        return Jnative @ S

    def com(self, q, S=None):
        """
        Position of the center of mass and its Jacobian (3 x 31) for nu
        """
        c = pin.centerOfMass(self.model, self.data, q).copy()
        Jc = pin.jacobianCenterOfMass(self.model, self.data, q)
        if S is None:
            S = self.S_world(q)
        return c, Jc @ S

    @staticmethod
    def integrate_state(base_pos, base_quat, qj, nu, dt):
        """
        Integration of the floating base and the joint values (nu with the base in the world)
        """
        base_pos = base_pos + dt*nu[:3]
        base_quat = perturb_quat_world(base_quat, dt*nu[3:6])
        qj = qj + dt*nu[6:]
        return base_pos, base_quat, qj

    # ------------------------------------------------------------------
    # Dynamics (Pinocchio, in native coordinates v)
    # ------------------------------------------------------------------
    def dinamica(self, q, v):
        """
        Return M(q) and h(q, v) = C(q, v) v + g(q) such that  M dv + h = S^T tau + J^T f
        """
        M = pin.crba(self.model, self.data, q)
        M = np.triu(M) + np.triu(M, 1).T
        h = pin.nonLinearEffects(self.model, self.data, q, v)
        return M, h

    # ------------------------------------------------------------------
    # PyBullet
    # ------------------------------------------------------------------
    def set_pybullet_state(self, base_pos, base_quat, qj, nu=None):
        """
        Set the state of the PyBullet robot (kinematically).
        PyBullet places the base at the inertial frame of base_link (center of mass and principal
        axes of inertia), not at the link origin, so this is compensated.
        """
        pos_I, quat_I = p.multiplyTransforms(base_pos, base_quat, *self.base_inertial)
        r_com = np.asarray(pos_I) - np.asarray(base_pos)
        p.resetBasePositionAndOrientation(self.robot_id, pos_I, quat_I)
        if nu is None:
            for jid, th in zip(self.motor_ids, qj):
                p.resetJointState(self.robot_id, jid, float(th))
        else:
            p.resetBaseVelocity(self.robot_id, nu[:3] + np.cross(nu[3:6], r_com), nu[3:6])
            for jid, th, dth in zip(self.motor_ids, qj, nu[6:]):
                p.resetJointState(self.robot_id, jid, float(th), float(dth))

    def get_pybullet_state(self):
        """
        Read the PyBullet state: base_pos, base_quat, qj, nu (base in the world)
        """
        pos_I, quat_I = p.getBasePositionAndOrientation(self.robot_id)
        vlin, vang = p.getBaseVelocity(self.robot_id)
        base_pos, base_quat = p.multiplyTransforms(pos_I, quat_I, *self.base_inertial_inv)
        r_com = np.asarray(pos_I) - np.asarray(base_pos)
        js = p.getJointStates(self.robot_id, self.motor_ids)
        qj = np.array([s[0] for s in js])
        dqj = np.array([s[1] for s in js])
        vbase = np.array(vlin) - np.cross(vang, r_com)
        return np.array(base_pos), np.array(base_quat), qj, np.r_[vbase, vang, dqj]

    def desactivar_motores(self):
        """
        Turn off the default PyBullet velocity motors (needed for torque control)
        """
        p.setJointMotorControlArray(self.robot_id, self.motor_ids, p.VELOCITY_CONTROL,
                                    forces=[0.0]*self.na)

    def desconectar(self):
        if self.robot_id is not None and p.isConnected():
            p.disconnect()
