"""
Clase Robot: simulación dinámica del humanoide en PyBullet.

Basada en la clase Robot del notebook 06b-5 (Laikago), con dos cambios importantes
para este humanoide:

1. Marco de la base. Con URDF_USE_INERTIA_FROM_FILE, PyBullet usa como "base" el
   marco inercial en ejes principales, que aquí está rotado ~37° respecto de
   base_link (la inercia del URDF tiene ixz != 0). get_state() convierte todo a
   base_link, que es el marco que usa Pinocchio.
2. Velocidad de la base. PyBullet da la velocidad lineal del centro de masa del
   eslabón base; get_state() la convierte a la velocidad del origen de base_link.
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
            raise RuntimeError("No se pudo abrir PyBullet")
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

        # Articulaciones actuadas (orden de PyBullet), límites y torques máximos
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
        # frictionAnchor evita que los pies "se arrastren" lentamente sobre el piso
        # (sin esto PyBullet deja deslizar ~3 cm al agacharse con fricción 1.0).
        # Suela "de goma": contacto algo flexible (k = 3e6 N/m, ~0.1 mm de deformación con
        # el peso del robot) y fricción de giro. Con el contacto rígido por defecto, en
        # apoyo simple el pie (5.8 cm de ancho) se mece y el CoP salta de borde a borde;
        # sin fricción de giro el pie de apoyo pivota en yaw al mover la pierna libre.
        for pie_id in self.foot_link_ids.values():
            p.changeDynamics(self.body_id, pie_id, lateralFriction=1.0, frictionAnchor=1,
                             spinningFriction=0.05, contactStiffness=3e6, contactDamping=3e4,
                             physicsClientId=c)

        # Marco inercial de la base respecto de base_link (para las conversiones)
        self._base_inertial = p.getDynamicsInfo(self.body_id, -1, physicsClientId=c)[3:5]

        # Ganancias del servo de posición de PyBullet (una por motor).
        # Tobillos más blandos (complacientes): con el tobillo tan rígido como el resto,
        # cualquier diferencia de 0.1° entre el modelo y el robot real se vuelve un torque
        # grande en el tobillo, el CoP salta al borde del pie (5.8 cm de ancho) y en apoyo
        # simple el robot rota sobre ese borde. Con kp_tobillo en [0.07, 0.15] la
        # caminata estática pasa todas las pruebas; 0.03 es demasiado blando.
        # En la caminata dinámica (Fase 4) es al revés: el tobillo debe hacer el torque que
        # lleva el CoP al ZMP planificado, y se usa kp_tobillo = 0.25 (funciona de 0.15 a 0.6).
        self.kp = np.full(len(self.motor_ids), 0.3)
        self.kd = np.full(len(self.motor_ids), 1.0)
        self.kp[["ankle" in n for n in self.motor_names]] = kp_tobillo

        # Marcadores: proyección del CoM (esfera roja) y polígono de soporte
        self.marker_z = 0.005
        vis = p.createVisualShape(p.GEOM_SPHERE, radius=0.015,
                                  rgbaColor=[0.95, 0.12, 0.12, 1], physicsClientId=c)
        self.com_marker_id = p.createMultiBody(0, -1, vis, [0, 0, self.marker_z],
                                               physicsClientId=c)
        self.polygon_lines = []

        if gui:
            # paneles=False: oculta los paneles laterales para que la escena use toda la ventana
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

    # ------------------------------------------------------------ interfaz
    def set_initial(self, xb, quat_b, qa):
        """Impone la pose de base_link y los ángulos articulares (solo para inicializar)."""
        pos_com, orn_com = self._inertial_from_base_link(list(xb), list(quat_b))
        p.resetBasePositionAndOrientation(self.body_id, pos_com, orn_com,
                                          physicsClientId=self.client)
        p.resetBaseVelocity(self.body_id, [0, 0, 0], [0, 0, 0], physicsClientId=self.client)
        for jid, qi in zip(self.motor_ids, qa):
            p.resetJointState(self.body_id, jid, float(qi), 0.0, physicsClientId=self.client)
        self.set_joints(qa)

    def set_joints(self, qa_cmd, dqa_cmd=None):
        """
        Envía referencias de posición (y opcionalmente de velocidad) a los servos.
        El servo de PyBullet minimiza kp*(q_d - q) + kd*(dq_d - dq): si dq_d = 0
        mientras el robot se mueve, el término kd frena el movimiento. Por eso, al
        seguir trayectorias, conviene enviar la velocidad deseada dqa_cmd.
        """
        n = len(self.motor_ids)
        dqa_cmd = np.zeros(n) if dqa_cmd is None else np.asarray(dqa_cmd, dtype=float)
        p.setJointMotorControlArray(
            self.body_id, self.motor_ids, p.POSITION_CONTROL,
            targetPositions=np.asarray(qa_cmd, dtype=float).tolist(),
            targetVelocities=dqa_cmd.tolist(),
            forces=self.tau_max.tolist(),
            positionGains=np.broadcast_to(self.kp, n).tolist(),   # escalar o uno por motor
            velocityGains=np.broadcast_to(self.kd, n).tolist(),
            physicsClientId=self.client)

    def set_joints_parcial(self, idx, qa_cmd, dqa_cmd=None):
        """Servo de posición solo para los motores idx (índices en motor_names)."""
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
        Control por torque en los motores idx: se apaga el motor de velocidad que PyBullet
        trae por defecto (si no, frena la articulación) y desde ahí se usa set_torques().
        """
        idx = np.asarray(idx, int)
        p.setJointMotorControlArray(self.body_id, [self.motor_ids[i] for i in idx],
                                    p.VELOCITY_CONTROL, targetVelocities=[0.0] * len(idx),
                                    forces=[0.0] * len(idx), physicsClientId=self.client)

    def set_torques(self, idx, tau):
        """Torques de los motores idx para el próximo paso de simulación (saturados)."""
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
        Estado medido, expresado para base_link:
          xb, quat_b : posición y cuaternión (x, y, z, w) de base_link en el mundo
          vb, wb     : velocidad lineal del origen de base_link y velocidad angular (mundo)
          qa, dqa    : ángulos y velocidades articulares (orden motor_names)
          tau        : torque aplicado por los motores en el último paso [Nm]
        """
        c = self.client
        pos_com, orn_com = p.getBasePositionAndOrientation(self.body_id, physicsClientId=c)
        v_com, wb = p.getBaseVelocity(self.body_id, physicsClientId=c)
        xb, quat_b = self._base_link_from_inertial(pos_com, orn_com)
        xb, wb = np.asarray(xb), np.asarray(wb)
        # v_origen = v_com + w x (p_origen - p_com)
        vb = np.asarray(v_com) + np.cross(wb, xb - np.asarray(pos_com))
        states = p.getJointStates(self.body_id, self.motor_ids, physicsClientId=c)
        return {"xb": xb, "quat_b": np.asarray(quat_b), "vb": vb, "wb": wb,
                "qa": np.array([s[0] for s in states]),
                "dqa": np.array([s[1] for s in states]),
                "tau": np.array([s[3] for s in states])}   # torque aplicado por cada motor

    def set_velocity(self, vb, wb, dqa):
        """Impone velocidades (vb = velocidad del origen de base_link). Para pruebas."""
        c = self.client
        pos_com, _ = p.getBasePositionAndOrientation(self.body_id, physicsClientId=c)
        xb = self.get_state()["xb"]
        v_com = np.asarray(vb) + np.cross(wb, np.asarray(pos_com) - xb)
        p.resetBaseVelocity(self.body_id, v_com.tolist(), list(wb), physicsClientId=c)
        for jid, qi, dqi in zip(self.motor_ids, self.get_joints(), dqa):
            p.resetJointState(self.body_id, jid, float(qi), float(dqi), physicsClientId=c)

    def sole_pose(self, pie):
        """Pose de la planta del pie medida en PyBullet: (posición, cuaternión)."""
        ls = p.getLinkState(self.body_id, self.foot_link_ids[pie], physicsClientId=self.client)
        return p.multiplyTransforms(ls[4], ls[5], SOLE_OFFSET.tolist(), [0, 0, 0, 1])

    def com(self):
        """Centro de masa total calculado con los datos de PyBullet (para verificar)."""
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

    # --------------------------------------------------------- empujones (Fase 5)
    def empujar(self, fuerza, duracion):
        """
        Empujón externo: fuerza constante [N] (vector xyz del mundo) aplicada en el centro
        de masa de la pelvis durante `duracion` segundos. Impulso = fuerza * duracion.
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
        Centro de presión (CoP) medido con las fuerzas de contacto robot-piso
        (clase 07, sección 2.1):  p_cop = sum(f_i * p_i) / sum(f_i).
        Devuelve (cop_xy, fuerza normal total [N]); cop_xy = None si no hay contacto.
        """
        pts = p.getContactPoints(bodyA=self.body_id, bodyB=self.plane_id,
                                 physicsClientId=self.client)
        f = np.array([c[9] for c in pts])
        if len(pts) == 0 or f.sum() < 1e-6:
            return None, 0.0
        pos = np.array([c[5][:2] for c in pts])
        return (f[:, None] * pos).sum(0) / f.sum(), float(f.sum())

    def step_con_cop(self, n=1):
        """Avanza n pasos y devuelve el CoP promediado (ponderado por fuerza) en ellos."""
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
        Avanza n pasos y devuelve promedios en esos pasos:
          cop_xy (ponderado por fuerza; None sin contacto), fuerza normal total [N] y
          fuerza normal en cada pie {"L": fz, "R": fz} (reparto del peso entre los pies).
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

    # --------------------------------------------------------- dibujo
    def dibujar_soporte(self, poligono_xy, com):
        """Esfera roja en la proyección del CoM y el polígono de soporte en el piso."""
        p.resetBasePositionAndOrientation(self.com_marker_id,
                                          [float(com[0]), float(com[1]), self.marker_z],
                                          [0, 0, 0, 1], physicsClientId=self.client)
        if not self.gui:
            return
        # Redibujar líneas en la ventana de PyBullet es lento: se hace cada 10
        # llamadas y reutilizando las líneas existentes (replaceItemUniqueId).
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
