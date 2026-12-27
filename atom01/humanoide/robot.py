"""
Robot class: dynamic simulation of the humanoid in PyBullet.

Based on the Robot class of notebook 06b-5 (Laikago), with two changes that matter for this
humanoid:

1. Base frame. With URDF_USE_INERTIA_FROM_FILE, PyBullet uses the inertial frame in
   principal axes as the "base", which here is rotated ~37° from base_link (the URDF
   inertia has ixz != 0). get_state() converts everything to base_link, the frame used by
   Pinocchio.
2. Base velocity. PyBullet gives the linear velocity of the center of mass of the base
   link; get_state() converts it to the velocity of the base_link origin.
"""
import numpy as np
import pybullet as p
import pybullet_data

from .config import URDF_PATH, FOOT_LINKS, SOLE_OFFSET, ALTURA_BASE_Q0


class Robot:
    def __init__(self, gui=True, sim_dt=1/500, fixed_base=False, urdf_path=URDF_PATH,
                 paneles=False, ancho=1280, alto=800, kp_tobillo=0.1):
        self.gui = gui
        self.sim_dt = sim_dt
        opciones = f"--width={ancho} --height={alto}" if gui else ""
        self.client = p.connect(p.GUI if gui else p.DIRECT, options=opciones)
        if self.client < 0:
            raise RuntimeError("Could not open PyBullet")
        c = self.client

        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=c)
        p.setRealTimeSimulation(0, physicsClientId=c)
        p.setGravity(0, 0, -9.81, physicsClientId=c)
        p.setTimeStep(sim_dt, physicsClientId=c)
        p.setPhysicsEngineParameter(numSolverIterations=100, physicsClientId=c)

        self.plane_id = p.loadURDF("plane.urdf", physicsClientId=c)
        p.changeDynamics(self.plane_id, -1, lateralFriction=1.0, physicsClientId=c)
        self.body_id = p.loadURDF(urdf_path, [0, 0, ALTURA_BASE_Q0], [0, 0, 0, 1],
                                  useFixedBase=fixed_base,
                                  flags=p.URDF_USE_INERTIA_FROM_FILE,
                                  physicsClientId=c)

        # Actuated joints (PyBullet order), limits and maximum torques
        self.motor_ids, self.motor_names = [], []
        self.q_min, self.q_max, self.tau_max = [], [], []
        link_name_to_id = {}
        for j in range(p.getNumJoints(self.body_id, physicsClientId=c)):
            info = p.getJointInfo(self.body_id, j, physicsClientId=c)
            link_name_to_id[info[12].decode()] = j
            if info[2] in (p.JOINT_REVOLUTE, p.JOINT_PRISMATIC):
                self.motor_ids.append(j)
                self.motor_names.append(info[1].decode())
                self.q_min.append(info[8])
                self.q_max.append(info[9])
                self.tau_max.append(info[10])
        self.q_min = np.array(self.q_min)
        self.q_max = np.array(self.q_max)
        self.tau_max = np.array(self.tau_max)
        self.foot_link_ids = {pie: link_name_to_id[n] for pie, n in FOOT_LINKS.items()}
        # frictionAnchor keeps the feet from creeping on the ground (without it PyBullet lets
        # them slide ~3 cm when squatting with friction 1.0).
        # "Rubber" sole: slightly flexible contact (k = 3e6 N/m, ~0.1 mm of deformation under
        # the robot weight) and spinning friction. With the default rigid contact, in single
        # support the foot (5.8 cm wide) rocks and the CoP jumps from edge to edge; without
        # spinning friction the stance foot pivots in yaw when the swing leg moves.
        for pie_id in self.foot_link_ids.values():
            p.changeDynamics(self.body_id, pie_id, lateralFriction=1.0, frictionAnchor=1,
                             spinningFriction=0.05, contactStiffness=3e6, contactDamping=3e4,
                             physicsClientId=c)

        # Inertial frame of the base relative to base_link (for the conversions)
        self._base_inertial = p.getDynamicsInfo(self.body_id, -1, physicsClientId=c)[3:5]

        # Gains of the PyBullet position servo (one per motor).
        # Softer (compliant) ankles: with the ankle as stiff as the rest, any 0.1° difference
        # between model and robot becomes a large ankle torque, the CoP jumps to the edge of
        # the foot (5.8 cm wide) and in single support the robot rotates about that edge. With
        # kp_tobillo in [0.07, 0.15] the static walk passes all the tests; 0.03 is too soft.
        # Dynamic walking (Phase 4) is the opposite: the ankle must produce the torque that
        # takes the CoP to the planned ZMP, so kp_tobillo = 0.25 (works from 0.15 to 0.6).
        self.kp = np.full(len(self.motor_ids), 0.3)
        self.kd = np.full(len(self.motor_ids), 1.0)
        self.kp[["ankle" in n for n in self.motor_names]] = kp_tobillo

        # Markers: CoM projection (red sphere) and support polygon
        self.marker_z = 0.005
        vis = p.createVisualShape(p.GEOM_SPHERE, radius=0.015,
                                  rgbaColor=[0.95, 0.12, 0.12, 1], physicsClientId=c)
        self.com_marker_id = p.createMultiBody(0, -1, vis, [0, 0, self.marker_z],
                                               physicsClientId=c)
        self.polygon_lines = []

        if gui:
            # paneles=False: hides the side panels so that the scene uses the whole window
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, int(paneles), physicsClientId=c)
            p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0, physicsClientId=c)
            p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0, physicsClientId=c)
            p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0,
                                       physicsClientId=c)
            p.resetDebugVisualizerCamera(cameraDistance=1.8, cameraYaw=45, cameraPitch=-20,
                                         cameraTargetPosition=[0, 0, 0.5], physicsClientId=c)

    # ------------------------------------------------------------------ base
    def _base_link_from_inertial(self, pos_com, orn_com):
        inv_pos, inv_orn = p.invertTransform(*self._base_inertial)
        return p.multiplyTransforms(pos_com, orn_com, inv_pos, inv_orn)

    def _inertial_from_base_link(self, pos, orn):
        return p.multiplyTransforms(pos, orn, *self._base_inertial)

    # ------------------------------------------------------------ interface
    def set_initial(self, xb, quat_b, qa):
        """Set the base_link pose and the joint angles (only to initialize)."""
        pos_com, orn_com = self._inertial_from_base_link(list(xb), list(quat_b))
        p.resetBasePositionAndOrientation(self.body_id, pos_com, orn_com,
                                          physicsClientId=self.client)
        p.resetBaseVelocity(self.body_id, [0, 0, 0], [0, 0, 0], physicsClientId=self.client)
        for jid, qi in zip(self.motor_ids, qa):
            p.resetJointState(self.body_id, jid, float(qi), 0.0, physicsClientId=self.client)
        self.set_joints(qa)

    def set_joints(self, qa_cmd, dqa_cmd=None):
        """
        Send position (and optionally velocity) references to the servos.
        The PyBullet servo minimizes kp*(q_d - q) + kd*(dq_d - dq): if dq_d = 0 while the
        robot moves, the kd term brakes the motion. When tracking trajectories it is better
        to send the desired velocity dqa_cmd.
        """
        n = len(self.motor_ids)
        dqa_cmd = np.zeros(n) if dqa_cmd is None else np.asarray(dqa_cmd, dtype=float)
        p.setJointMotorControlArray(
            self.body_id, self.motor_ids, p.POSITION_CONTROL,
            targetPositions=np.asarray(qa_cmd, dtype=float).tolist(),
            targetVelocities=dqa_cmd.tolist(),
            forces=self.tau_max.tolist(),
            positionGains=np.broadcast_to(self.kp, n).tolist(),   # scalar or one per motor
            velocityGains=np.broadcast_to(self.kd, n).tolist(),
            physicsClientId=self.client)

    def set_joints_parcial(self, idx, qa_cmd, dqa_cmd=None):
        """Position servo only for the motors idx (indices in motor_names)."""
        idx = np.asarray(idx, int)
        dqa_cmd = np.zeros(len(idx)) if dqa_cmd is None else np.asarray(dqa_cmd, float)
        p.setJointMotorControlArray(
            self.body_id, [self.motor_ids[i] for i in idx], p.POSITION_CONTROL,
            targetPositions=np.asarray(qa_cmd, float).tolist(),
            targetVelocities=dqa_cmd.tolist(), forces=self.tau_max[idx].tolist(),
            positionGains=np.broadcast_to(self.kp, len(self.motor_ids))[idx].tolist(),
            velocityGains=np.broadcast_to(self.kd, len(self.motor_ids))[idx].tolist(),
            physicsClientId=self.client)

    def modo_torque(self, idx):
        """
        Torque control of the motors idx: the default PyBullet velocity motor is turned off
        (otherwise it brakes the joint) and from then on set_torques() is used.
        """
        idx = np.asarray(idx, int)
        p.setJointMotorControlArray(self.body_id, [self.motor_ids[i] for i in idx],
                                    p.VELOCITY_CONTROL, targetVelocities=[0.0] * len(idx),
                                    forces=[0.0] * len(idx), physicsClientId=self.client)

    def set_torques(self, idx, tau):
        """Torques of the motors idx for the next simulation step (saturated)."""
        idx = np.asarray(idx, int)
        tau = np.clip(np.asarray(tau, float), -self.tau_max[idx], self.tau_max[idx])
        p.setJointMotorControlArray(self.body_id, [self.motor_ids[i] for i in idx],
                                    p.TORQUE_CONTROL, forces=tau.tolist(),
                                    physicsClientId=self.client)
        return tau

    def get_joints(self):
        states = p.getJointStates(self.body_id, self.motor_ids, physicsClientId=self.client)
        return np.array([s[0] for s in states])

    def get_state(self):
        """
        Measured state, expressed for base_link:
          xb, quat_b : position and quaternion (x, y, z, w) of base_link in the world
          vb, wb     : linear velocity of the base_link origin and angular velocity (world)
          qa, dqa    : joint angles and velocities (motor_names order)
          tau        : torque applied by the motors in the last step [Nm]
        """
        c = self.client
        pos_com, orn_com = p.getBasePositionAndOrientation(self.body_id, physicsClientId=c)
        v_com, wb = p.getBaseVelocity(self.body_id, physicsClientId=c)
        xb, quat_b = self._base_link_from_inertial(pos_com, orn_com)
        xb, wb = np.asarray(xb), np.asarray(wb)
        # v_origin = v_com + w x (p_origin - p_com)
        vb = np.asarray(v_com) + np.cross(wb, xb - np.asarray(pos_com))
        states = p.getJointStates(self.body_id, self.motor_ids, physicsClientId=c)
        return {"xb": xb, "quat_b": np.asarray(quat_b), "vb": vb, "wb": wb,
                "qa": np.array([s[0] for s in states]),
                "dqa": np.array([s[1] for s in states]),
                "tau": np.array([s[3] for s in states])}   # torque applied by each motor

    def set_velocity(self, vb, wb, dqa):
        """Set velocities (vb = velocity of the base_link origin). For tests."""
        c = self.client
        pos_com, _ = p.getBasePositionAndOrientation(self.body_id, physicsClientId=c)
        xb = self.get_state()["xb"]
        v_com = np.asarray(vb) + np.cross(wb, np.asarray(pos_com) - xb)
        p.resetBaseVelocity(self.body_id, v_com.tolist(), list(wb), physicsClientId=c)
        for jid, qi, dqi in zip(self.motor_ids, self.get_joints(), dqa):
            p.resetJointState(self.body_id, jid, float(qi), float(dqi), physicsClientId=c)

    def sole_pose(self, pie):
        """Sole pose measured in PyBullet: (position, quaternion)."""
        ls = p.getLinkState(self.body_id, self.foot_link_ids[pie], physicsClientId=self.client)
        return p.multiplyTransforms(ls[4], ls[5], SOLE_OFFSET.tolist(), [0, 0, 0, 1])

    def com(self):
        """Total center of mass computed with PyBullet data (for checking)."""
        c = self.client
        m_base = p.getDynamicsInfo(self.body_id, -1, physicsClientId=c)[0]
        x = m_base * np.asarray(p.getBasePositionAndOrientation(self.body_id,
                                                                physicsClientId=c)[0])
        m_tot = m_base
        for j in range(p.getNumJoints(self.body_id, physicsClientId=c)):
            m = p.getDynamicsInfo(self.body_id, j, physicsClientId=c)[0]
            x += m * np.asarray(p.getLinkState(self.body_id, j, physicsClientId=c)[0])
            m_tot += m
        return x / m_tot

    def in_contact(self, pie):
        pts = p.getContactPoints(bodyA=self.body_id, bodyB=self.plane_id,
                                 linkIndexA=self.foot_link_ids[pie],
                                 physicsClientId=self.client)
        return len(pts) > 0

    # --------------------------------------------------------- pushes (Phase 5)
    def empujar(self, fuerza, duracion):
        """
        External push: constant force [N] (xyz vector in the world) applied at the center of mass
        of the pelvis during `duracion` seconds. Impulse = force * duration.
        """
        self._empuje = [np.asarray(fuerza, float), int(round(duracion / self.sim_dt))]

    def empujando(self):
        e = getattr(self, "_empuje", None)
        return e is not None and e[1] > 0

    def _paso_fisico(self):
        e = getattr(self, "_empuje", None)
        if e is not None and e[1] > 0:
            pos = p.getBasePositionAndOrientation(self.body_id, physicsClientId=self.client)[0]
            p.applyExternalForce(self.body_id, -1, e[0].tolist(), list(pos), p.WORLD_FRAME,
                                 physicsClientId=self.client)
            e[1] -= 1
        p.stepSimulation(physicsClientId=self.client)

    def step(self, n=1):
        for _ in range(n):
            self._paso_fisico()

    def cop(self):
        """
        Center of pressure (CoP) measured with the robot-ground contact forces
        (class 07, section 2.1):  p_cop = sum(f_i * p_i) / sum(f_i).
        Returns (cop_xy, total normal force [N]); cop_xy = None without contact.
        """
        pts = p.getContactPoints(bodyA=self.body_id, bodyB=self.plane_id,
                                 physicsClientId=self.client)
        f = np.array([c[9] for c in pts])
        if len(pts) == 0 or f.sum() < 1e-6:
            return None, 0.0
        pos = np.array([c[5][:2] for c in pts])
        return (f[:, None] * pos).sum(0) / f.sum(), float(f.sum())

    def step_con_cop(self, n=1):
        """Advance n steps and return the CoP averaged over them (weighted by force)."""
        acc, f_acc = np.zeros(2), 0.0
        for _ in range(n):
            p.stepSimulation(physicsClientId=self.client)
            cop, f = self.cop()
            if cop is not None:
                acc += f * cop
                f_acc += f
        return (acc / f_acc if f_acc > 0 else None), f_acc / n

    def step_medir(self, n=1):
        """
        Advance n steps and return averages over them:
          cop_xy (weighted by force; None without contact), total normal force [N] and
          normal force on each foot {"L": fz, "R": fz} (load sharing between the feet).
        """
        ids = {lid: pie for pie, lid in self.foot_link_ids.items()}
        acc, f_acc = np.zeros(2), 0.0
        f_pie = {pie: 0.0 for pie in self.foot_link_ids}
        for _ in range(n):
            self._paso_fisico()
            for c in p.getContactPoints(bodyA=self.body_id, bodyB=self.plane_id,
                                        physicsClientId=self.client):
                acc += c[9] * np.asarray(c[5][:2])
                f_acc += c[9]
                if c[3] in ids:
                    f_pie[ids[c[3]]] += c[9]
        cop = acc / f_acc if f_acc > 1e-6 else None
        return cop, f_acc / n, {pie: v / n for pie, v in f_pie.items()}

    # --------------------------------------------------------- drawing
    def dibujar_soporte(self, poligono_xy, com):
        """Red sphere at the CoM projection and the support polygon on the ground."""
        p.resetBasePositionAndOrientation(self.com_marker_id,
                                          [float(com[0]), float(com[1]), self.marker_z],
                                          [0, 0, 0, 1], physicsClientId=self.client)
        if not self.gui:
            return
        # Redrawing lines in the PyBullet window is slow: it is done every 10 calls,
        # reusing the existing lines (replaceItemUniqueId).
        self._n_dibujos = getattr(self, "_n_dibujos", 0) + 1
        if self._n_dibujos % 10 != 1:
            return
        pts = np.asarray(poligono_xy)
        if len(pts) != len(self.polygon_lines):
            for item in self.polygon_lines:
                p.removeUserDebugItem(item, physicsClientId=self.client)
            self.polygon_lines = [-1] * len(pts)
        for i in range(len(pts)):
            a, b = pts[i], pts[(i + 1) % len(pts)]
            self.polygon_lines[i] = p.addUserDebugLine(
                [a[0], a[1], 0.004], [b[0], b[1], 0.004], [0.1, 0.6, 0.9], lineWidth=3,
                replaceItemUniqueId=self.polygon_lines[i], physicsClientId=self.client)

    def close(self):
        if p.isConnected(self.client):
            p.disconnect(physicsClientId=self.client)
