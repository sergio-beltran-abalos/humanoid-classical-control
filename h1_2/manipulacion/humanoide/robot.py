"""
Robot class: dynamic simulation of the Unitree H1-2 in PyBullet.

Copy of the Robot class used with the Atom01 (based on notebook 06b-5, Laikago). The
floating base of the H1-2 is the "pelvis" link; the code still calls it base_link (xb,
quat_b). Two PyBullet details remain:

1. Base frame. With URDF_USE_INERTIA_FROM_FILE, PyBullet uses the inertial frame in
   principal axes as the "base". In the H1-2 it is 4.7 cm below the pelvis origin and
   rotated only 0.7° (~37° in the Atom01). get_state() converts everything to the pelvis
   frame, the one used by Pinocchio.
2. Base velocity. PyBullet gives the linear velocity of the center of mass of the base
   link; get_state() converts it to the velocity of the pelvis origin.

"""

import numpy as np
import pybullet as p
import pybullet_data

from .config import URDF_PATH, FOOT_LINKS, SOLE_OFFSET, ALTURA_BASE_Q0
from .contactos import DetectorContactos
from .metricas import RegistroFisico


class Robot:
    def __init__(
        self,
        gui=True,
        sim_dt=1 / 500,
        fixed_base=False,
        urdf_path=URDF_PATH,
        paneles=False,
        ancho=1280,
        alto=800,
        kp_tobillo=0.3,
    ):
        self.gui = gui
        self.sim_dt = sim_dt
        opciones = f"--width={ancho} --height={alto}" if gui else ""
        self.client = p.connect(p.GUI if gui else p.DIRECT, options=opciones)
        Robot.ultimo = self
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
        self.body_id = p.loadURDF(
            urdf_path,
            [0, 0, ALTURA_BASE_Q0],
            [0, 0, 0, 1],
            useFixedBase=fixed_base,
            flags=p.URDF_USE_INERTIA_FROM_FILE,
            physicsClientId=c,
        )

        # Actuated joints (PyBullet order), limits and maximum torques
        self.motor_ids, self.motor_names = [], []
        self.q_min, self.q_max, self.tau_max, self.dq_max = [], [], [], []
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
                self.dq_max.append(info[11])
        self.q_min = np.array(self.q_min)
        self.q_max = np.array(self.q_max)
        self.tau_max = np.array(self.tau_max)
        self.dq_max = np.array(self.dq_max)
        self._modo_torque = np.zeros(len(self.motor_ids), bool)
        self._tau_solicitado = np.full(len(self.motor_ids), np.nan)
        self._tau_aplicado = np.zeros(len(self.motor_ids))
        self._qa_ref = np.zeros(len(self.motor_ids))
        self._dqa_ref = np.zeros(len(self.motor_ids))
        self._interpolacion_posicion = None
        self.t_fisico = 0.0
        self.pasos_fisicos = 0
        self.t_inicio_tarea = 0.0
        self.objeto_observado = None
        self.t_agarre = self.t_suelta = None
        self.registro = RegistroFisico(sim_dt)
        peso = 9.81 * sum(
            p.getDynamicsInfo(self.body_id, j, physicsClientId=c)[0]
            for j in range(-1, p.getNumJoints(self.body_id, physicsClientId=c))
        )
        self.detector_contactos = DetectorContactos(peso, sim_dt)
        self.fz_pies = {f: 0.0 for f in 'LR'}
        self.contactos = []
        self.foot_link_ids = {pie: link_name_to_id[n] for pie, n in FOOT_LINKS.items()}
        self.link_ids = link_name_to_id  # link name -> PyBullet index
        # frictionAnchor keeps the feet from creeping on the ground (without it PyBullet lets
        # them slide ~3 cm when squatting with friction 1.0).
        # "Rubber" sole: slightly flexible contact and spinning friction (as in the Atom01).
        # H1-2 (Phase 2, sweep of 15 variants): with k = 3e6 N/m (value of the Atom01, 34 kg)
        # the unloaded foot turns/slides 8 mm when the weight moves to the other foot; with
        # k = 2e7-3e7 N/m and ankle kp 0.3 it slides < 1 mm. No variant fell.
        for pie_id in self.foot_link_ids.values():
            p.changeDynamics(
                self.body_id,
                pie_id,
                lateralFriction=1.0,
                frictionAnchor=1,
                spinningFriction=0.05,
                contactStiffness=2e7,
                contactDamping=2e5,
                physicsClientId=c,
            )

        # Inertial frame of the base relative to base_link (for the conversions)
        self._base_inertial = p.getDynamicsInfo(self.body_id, -1, physicsClientId=c)[3:5]

        # Gains of the PyBullet position servo (one per motor).
        # kp_tobillo is separate from the rest. In the Atom01 (5.8 cm foot) the ankle had to be
        # soft (0.1) in the static walk and 0.25 in the dynamic one. In the H1-2 (8.5 cm foot)
        # Phase 2 works best with 0.3 (0.2 and 0.5 slide 3-7 mm).
        self.kp = np.full(len(self.motor_ids), 0.3)
        self.kd = np.full(len(self.motor_ids), 1.0)
        self.kp[["ankle" in n for n in self.motor_names]] = kp_tobillo

        # Markers: CoM projection (red sphere) and support polygon
        self.marker_z = 0.005
        vis = p.createVisualShape(
            p.GEOM_SPHERE, radius=0.015, rgbaColor=[0.95, 0.12, 0.12, 1], physicsClientId=c
        )
        self.com_marker_id = p.createMultiBody(0, -1, vis, [0, 0, self.marker_z], physicsClientId=c)
        self.polygon_lines = []

        if gui:
            # paneles=False: hides the side panels so that the scene uses the whole window
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, int(paneles), physicsClientId=c)
            p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0, physicsClientId=c)
            p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0, physicsClientId=c)
            p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0, physicsClientId=c)
            p.resetDebugVisualizerCamera(
                cameraDistance=2.6,
                cameraYaw=45,
                cameraPitch=-20,
                cameraTargetPosition=[0, 0, 0.8],
                physicsClientId=c,
            )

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
        p.resetBasePositionAndOrientation(
            self.body_id, pos_com, orn_com, physicsClientId=self.client
        )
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
        self.set_joints_parcial(np.arange(len(self.motor_ids)), qa_cmd, dqa_cmd)

    def set_joints_parcial(self, idx, qa_cmd, dqa_cmd=None):
        """Position servo only for the motors idx (indices in motor_names)."""
        idx = np.asarray(idx, int)
        dqa_cmd = np.zeros(len(idx)) if dqa_cmd is None else np.asarray(dqa_cmd, float)
        if self._interpolacion_posicion is not None:
            self._programar_posicion(idx, qa_cmd, dqa_cmd)
            return
        self._enviar_posicion(idx, qa_cmd, dqa_cmd)

    def _enviar_posicion(self, idx, qa_cmd, dqa_cmd):
        self._referencia_posicion(idx, qa_cmd, dqa_cmd)
        p.setJointMotorControlArray(
            self.body_id,
            [self.motor_ids[i] for i in idx],
            p.POSITION_CONTROL,
            targetPositions=np.asarray(qa_cmd, float).tolist(),
            targetVelocities=dqa_cmd.tolist(),
            forces=self.tau_max[idx].tolist(),
            positionGains=np.broadcast_to(self.kp, len(self.motor_ids))[idx].tolist(),
            velocityGains=np.broadcast_to(self.kd, len(self.motor_ids))[idx].tolist(),
            physicsClientId=self.client,
        )

    def activar_interpolacion_posicion(self, periodo_control):
        """Interpolate the HQP reference between two control steps.

        The controller runs at 100 Hz and the simulation at 500 Hz, so the servo does not receive
        the whole change at once.
        """
        if not np.isfinite(periodo_control) or periodo_control < self.sim_dt:
            raise ValueError('Invalid interpolation period')
        n = int(round(periodo_control / self.sim_dt))
        if not np.isclose(n * self.sim_dt, periodo_control, rtol=0, atol=1e-10):
            raise ValueError('The control period must be a multiple of the physics step')
        self._interpolacion_posicion = dict(
            n=n,
            T=n * self.sim_dt,
            q0=self._qa_ref.copy(),
            q1=self._qa_ref.copy(),
            v=np.zeros(len(self.motor_ids)),
            k=np.full(len(self.motor_ids), n, dtype=int),
        )

    def _programar_posicion(self, idx, qa_cmd, dqa_cmd):
        qa_cmd, dqa_cmd = self._validar_referencia(idx, qa_cmd, dqa_cmd)
        c = self._interpolacion_posicion
        inicio = c['q1'][idx].copy()
        # When changing from torque, do not start from an old position node.
        en_torque = self._modo_torque[idx]
        if np.any(en_torque):
            inicio[en_torque] = self.get_joints()[idx[en_torque]]
        v = (qa_cmd - inicio) / c['T']
        if np.any(np.abs(v) > self.dq_max[idx] + 1e-6):
            raise ValueError('Interpolated segment above the URDF velocity')
        c['q0'][idx], c['q1'][idx], c['v'][idx], c['k'][idx] = inicio, qa_cmd, v, 0
        self._modo_torque[idx] = False
        self._tau_solicitado[idx] = np.nan

    def _aplicar_interpolacion_posicion(self):
        c = self._interpolacion_posicion
        if c is None:
            return
        idx = np.flatnonzero(~self._modo_torque)
        if not len(idx):
            return
        h = np.minimum(c['k'][idx] / c['n'], 1.0)
        q = c['q0'][idx] + h * (c['q1'][idx] - c['q0'][idx])
        v = np.where(c['k'][idx] < c['n'], c['v'][idx], 0.0)
        self._enviar_posicion(idx, q, v)
        c['k'][idx] += 1

    def modo_torque(self, idx):
        """
        Torque control of the motors idx: the default PyBullet velocity motor is turned off
        (otherwise it brakes the joint) and from then on set_torques() is used.
        """
        idx = np.asarray(idx, int)
        self._modo_torque[idx] = True
        self._tau_solicitado[idx] = 0.0
        p.setJointMotorControlArray(
            self.body_id,
            [self.motor_ids[i] for i in idx],
            p.VELOCITY_CONTROL,
            targetVelocities=[0.0] * len(idx),
            forces=[0.0] * len(idx),
            physicsClientId=self.client,
        )

    def set_torques(self, idx, tau):
        """Torques of the motors idx for the next simulation step (saturated)."""
        idx = np.asarray(idx, int)
        tau = np.asarray(tau, float)
        if tau.shape != idx.shape or not np.all(np.isfinite(tau)):
            raise ValueError('Invalid torque command')
        self._tau_solicitado[idx] = tau
        tau = np.clip(tau, -self.tau_max[idx], self.tau_max[idx])
        self._tau_aplicado[idx] = tau
        p.setJointMotorControlArray(
            self.body_id,
            [self.motor_ids[i] for i in idx],
            p.TORQUE_CONTROL,
            forces=tau.tolist(),
            physicsClientId=self.client,
        )
        return tau

    def _validar_referencia(self, idx, qa, dqa):
        qa, dqa = np.asarray(qa, float), np.asarray(dqa, float)
        if qa.shape != np.asarray(idx).shape or dqa.shape != qa.shape:
            raise ValueError('Wrong reference size')
        if not np.all(np.isfinite(qa)) or not np.all(np.isfinite(dqa)):
            raise ValueError('Non-finite reference')
        if np.any(qa < self.q_min[idx] - 1e-6) or np.any(qa > self.q_max[idx] + 1e-6):
            raise ValueError('Reference outside the joint limits')
        if np.any(np.abs(dqa) > self.dq_max[idx] + 1e-6):
            raise ValueError('Reference above the URDF velocity limits')
        return qa, dqa

    def _referencia_posicion(self, idx, qa, dqa):
        qa, dqa = self._validar_referencia(idx, qa, dqa)
        self._qa_ref[idx], self._dqa_ref[idx] = qa, dqa
        self._modo_torque[idx] = False
        self._tau_solicitado[idx] = np.nan

    def referencia_torque(self, idx, qa, dqa):
        qa, dqa = self._validar_referencia(idx, qa, dqa)
        self._qa_ref[idx], self._dqa_ref[idx] = qa, dqa

    def marcar_inicio_tarea(self):
        """Mark where the task starts; what comes before is not part of the metrics."""
        self.t_inicio_tarea = self.t_fisico

    def observar_objeto(self, caja, ids_mano, marcos_mano=None):
        self.objeto_observado = int(caja)
        self.ids_mano_observada = ids_mano
        self.marcos_mano_observada = marcos_mano

    def medicion_objeto(self):
        """Grip forces and box pose relative to the hands."""
        if self.objeto_observado is None:
            return dict(
                grip_fn=np.full(2, np.nan),
                grip_ft=np.full((2, 3), np.nan),
                caja_xyz=np.full(3, np.nan),
                caja_quat=np.full(4, np.nan),
                caja_rel_xyz=np.full(3, np.nan),
                caja_rel_R=np.full(9, np.nan),
            )
        caja = self.objeto_observado
        pos, quat = p.getBasePositionAndOrientation(caja, physicsClientId=self.client)
        pts = p.getContactPoints(bodyA=self.body_id, bodyB=caja, physicsClientId=self.client)
        fn, ft = [], []
        for lado in 'LR':
            mano = [ct for ct in pts if ct[3] in self.ids_mano_observada[lado]]
            fn.append(sum(ct[9] for ct in mano))
            ft.append(
                sum(
                    (ct[10] * np.array(ct[11]) + ct[12] * np.array(ct[13]) for ct in mano),
                    np.zeros(3),
                )
            )
        marcos = self.marcos_mano_observada or {
            k: (self.link_ids[s + '_wrist_roll_link'], np.zeros(3))
            for k, s in [('L', 'left'), ('R', 'right')]
        }
        links = [
            p.getLinkState(
                self.body_id,
                marcos[lado][0],
                computeForwardKinematics=True,
                physicsClientId=self.client,
            )
            for lado in 'LR'
        ]
        R = np.reshape(p.getMatrixFromQuaternion(links[0][5]), (3, 3))
        centros = [
            np.array(ls[4]) + np.reshape(p.getMatrixFromQuaternion(ls[5]), (3, 3)) @ marcos[lado][1]
            for lado, ls in zip('LR', links)
        ]
        centro = (centros[0] + centros[1]) / 2
        Rc = np.reshape(p.getMatrixFromQuaternion(quat), (3, 3))
        return dict(
            grip_fn=np.array(fn),
            grip_ft=np.array(ft),
            caja_xyz=np.array(pos),
            caja_quat=np.array(quat),
            caja_rel_xyz=R.T @ (np.array(pos) - centro),
            caja_rel_R=(R.T @ Rc).ravel(),
        )

    def get_joints_vel(self, idx):
        """(angles, velocities) of the motors idx."""
        states = p.getJointStates(
            self.body_id, [self.motor_ids[i] for i in idx], physicsClientId=self.client
        )
        return np.array([s[0] for s in states]), np.array([s[1] for s in states])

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
        tau = np.array([s[3] for s in states])
        tau[self._modo_torque] = self._tau_aplicado[self._modo_torque]
        return {
            "xb": xb,
            "quat_b": np.asarray(quat_b),
            "vb": vb,
            "wb": wb,
            "qa": np.array([s[0] for s in states]),
            "dqa": np.array([s[1] for s in states]),
            "tau": tau,
            "tau_solicitado": self._tau_solicitado.copy(),
        }

    def sole_pose(self, pie):
        """Sole pose measured in PyBullet: (position, quaternion)."""
        ls = p.getLinkState(self.body_id, self.foot_link_ids[pie], physicsClientId=self.client)
        return p.multiplyTransforms(ls[4], ls[5], SOLE_OFFSET.tolist(), [0, 0, 0, 1])

    def com(self):
        """Total center of mass computed with PyBullet data (for checking)."""
        c = self.client
        m_base = p.getDynamicsInfo(self.body_id, -1, physicsClientId=c)[0]
        x = m_base * np.asarray(p.getBasePositionAndOrientation(self.body_id, physicsClientId=c)[0])
        m_tot = m_base
        for j in range(p.getNumJoints(self.body_id, physicsClientId=c)):
            m = p.getDynamicsInfo(self.body_id, j, physicsClientId=c)[0]
            x += m * np.asarray(p.getLinkState(self.body_id, j, physicsClientId=c)[0])
            m_tot += m
        return x / m_tot

    # --------------------------------------------------------- pushes (Phase 5)
    def _paso_fisico(self):
        self._aplicar_interpolacion_posicion()
        # Measured at the start of the interval, when the reference is applied.
        estado_inicio = self.get_joints_vel(range(len(self.motor_ids)))
        tiempo_inicio = self.t_fisico
        e = getattr(self, "_empuje", None)
        if e is not None and e[1] > 0:
            pos = p.getBasePositionAndOrientation(self.body_id, physicsClientId=self.client)[0]
            p.applyExternalForce(
                self.body_id,
                -1,
                e[0].tolist(),
                list(pos),
                p.WORLD_FRAME,
                physicsClientId=self.client,
            )
            e[1] -= 1
        p.stepSimulation(physicsClientId=self.client)
        self.pasos_fisicos += 1
        self.t_fisico += self.sim_dt
        self.fz_pies = {
            f: sum(
                max(ct[9], 0.0)
                for ct in p.getContactPoints(
                    bodyA=self.body_id,
                    bodyB=self.plane_id,
                    linkIndexA=lid,
                    physicsClientId=self.client,
                )
            )
            for f, lid in self.foot_link_ids.items()
        }
        self.contactos = self.detector_contactos.actualizar(self.fz_pies)
        self.registro.agregar(self, estado_inicio, tiempo_inicio)

    def step(self, n=1):
        for _ in range(n):
            self._paso_fisico()

    def cop(self):
        """
        Center of pressure (CoP) measured with the robot-ground contact forces
        (class 07, section 2.1):  p_cop = sum(f_i * p_i) / sum(f_i).
        Returns (cop_xy, total normal force [N]); cop_xy = None without contact.
        """
        pts = p.getContactPoints(
            bodyA=self.body_id, bodyB=self.plane_id, physicsClientId=self.client
        )
        f = np.array([c[9] for c in pts])
        if len(pts) == 0 or f.sum() < 1e-6:
            return None, 0.0
        pos = np.array([c[5][:2] for c in pts])
        return (f[:, None] * pos).sum(0) / f.sum(), float(f.sum())

    def step_con_cop(self, n=1):
        """Advance n steps and return the CoP averaged over them (weighted by force)."""
        acc, f_acc = np.zeros(2), 0.0
        for _ in range(n):
            self._paso_fisico()
            cop, f = self.cop()
            if cop is not None:
                acc += f * cop
                f_acc += f
        return (acc / f_acc if f_acc > 0 else None), f_acc / n

    # --------------------------------------------------------- drawing
    def dibujar_soporte(self, poligono_xy, com):
        """Red sphere at the CoM projection and the support polygon on the ground."""
        p.resetBasePositionAndOrientation(
            self.com_marker_id,
            [float(com[0]), float(com[1]), self.marker_z],
            [0, 0, 0, 1],
            physicsClientId=self.client,
        )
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
                [a[0], a[1], 0.004],
                [b[0], b[1], 0.004],
                [0.1, 0.6, 0.9],
                lineWidth=3,
                replaceItemUniqueId=self.polygon_lines[i],
                physicsClientId=self.client,
            )

    def close(self):
        if p.isConnected(self.client):
            p.disconnect(physicsClientId=self.client)
