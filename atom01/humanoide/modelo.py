"""
Clase Pin: cinemática del humanoide con base flotante usando Pinocchio.

Basada en la clase Pin del notebook 06b-5 (Laikago). Diferencias:
- Se añaden los marcos de la planta de cada pie ("left_sole", "right_sole").
- Las articulaciones del humanoide son revolute (nq = nv = 1 cada una), así que
  q tiene 7 + 23 = 30 coordenadas y la velocidad 6 + 23 = 29.

Convención de velocidades (igual que en clase):
    dq = [v_b (3, mundo); w_b (3, mundo); dqa (23, orden de PyBullet)]
donde v_b es la velocidad del origen de base_link. Pinocchio usa internamente las
velocidades de la base en el marco local, por eso los jacobianos se multiplican
por la matriz S (nv x nv).
"""
import numpy as np
import pinocchio as pin

from .config import (URDF_PATH, BASE_FRAME, FOOT_LINKS, SOLE_FRAMES, SOLE_OFFSET,
                     FOOT_X, FOOT_Y)


class Pin:
    def __init__(self, motor_names, urdf_path=URDF_PATH):
        self.model = pin.buildModelFromUrdf(urdf_path, pin.JointModelFreeFlyer())

        # Marcos de la planta de los pies (fijos al eslabón del tobillo)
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

        # Correspondencia motores de PyBullet -> índices de Pinocchio
        jids = [self.model.getJointId(n) for n in self.motor_names]
        if any(j >= self.model.njoints for j in jids):
            raise ValueError("Hay articulaciones de PyBullet que no existen en Pinocchio")
        self.pin_q_indices = np.array([self.model.idx_qs[j] for j in jids], dtype=int)
        self.pin_v_indices = np.array([self.model.idx_vs[j] for j in jids], dtype=int)
        self.base_frame_id = self.model.getFrameId(BASE_FRAME)

        self.q = pin.neutral(self.model)
        self.qa = np.zeros(len(self.motor_names))
        self.S = np.eye(self.nv)

    # ------------------------------------------------------------------
    def q_pin(self, xb, quat_b, qa):
        """Configuración de Pinocchio a partir de la base (pos, quat xyzw) y qa."""
        q = pin.neutral(self.model)
        q[:3] = xb
        q[3:7] = np.asarray(quat_b) / np.linalg.norm(quat_b)
        q[self.pin_q_indices] = qa
        return q

    def v_pin(self, vb, wb, dqa):
        """Velocidad de Pinocchio a partir de la convención dq de clase."""
        return self.S @ np.r_[vb, wb, dqa]

    def update(self, xb, quat_b, qa):
        """Actualiza cinemática, jacobianos y CoM para la configuración medida."""
        self.qa = np.asarray(qa, dtype=float).copy()
        self.q = self.q_pin(xb, quat_b, qa)
        pin.forwardKinematics(self.model, self.data, self.q)
        pin.computeJointJacobians(self.model, self.data, self.q)
        pin.updateFramePlacements(self.model, self.data)
        self.x_com = pin.centerOfMass(self.model, self.data, self.q).copy()
        J_com_nativo = pin.jacobianCenterOfMass(self.model, self.data, self.q).copy()

        # S: dq de clase -> v de Pinocchio  (v_local = R^T v_mundo en la base)
        R_wb = self.data.oMf[self.base_frame_id].rotation
        self.S = np.zeros((self.nv, self.nv))
        self.S[:3, :3] = R_wb.T
        self.S[3:6, 3:6] = R_wb.T
        self.S[self.pin_v_indices, 6 + np.arange(len(self.motor_names))] = 1.0
        self.J_com = J_com_nativo @ self.S

    def integrate(self, dq, dt):
        """
        Integra la configuración completa (base + articulaciones) con dq (convención
        de clase) durante dt, como en la simulación cinemática del notebook 06b-2.
        """
        q = pin.integrate(self.model, self.q, self.S @ np.asarray(dq) * dt)
        self.update(q[:3], q[3:7], q[self.pin_q_indices])

    # ------------------------------------------------------------------
    def pose(self, frame):
        """(posición, rotación 3x3) del marco respecto del mundo."""
        M = self.data.oMf[self.model.getFrameId(frame)]
        return M.translation.copy(), M.rotation.copy()

    def jacobian(self, frame):
        """Jacobiano geométrico 6 x nv [lineal; angular] en ejes del mundo (convención dq)."""
        J = pin.getFrameJacobian(self.model, self.data, self.model.getFrameId(frame),
                                 pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        return J @ self.S

    def com(self):
        """(x_com (3,), J_com (3 x nv))."""
        return self.x_com.copy(), self.J_com.copy()

    def feet(self):
        """Poses de las plantas: {"L": (pos, R), "R": (pos, R)}."""
        return {pie: self.pose(f) for pie, f in SOLE_FRAMES.items()}

    def support_polygon(self, pies=("L", "R")):
        """Polígono de soporte (envolvente convexa xy) de los pies indicados."""
        pts = np.vstack([rectangulo_pie(*self.pose(SOLE_FRAMES[pie])) for pie in pies])
        return envolvente_convexa(pts)


# ----------------------------------------------------------------------
def rectangulo_pie(pos, R):
    """Esquinas (4x2) de la planta en el plano xy del mundo."""
    esquinas = np.array([[FOOT_X[0], FOOT_Y[0], 0], [FOOT_X[1], FOOT_Y[0], 0],
                         [FOOT_X[1], FOOT_Y[1], 0], [FOOT_X[0], FOOT_Y[1], 0]])
    return (np.asarray(pos) + esquinas @ np.asarray(R).T)[:, :2]


def envolvente_convexa(pts):
    """Envolvente convexa 2D (cadena monótona), vértices en sentido antihorario."""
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
    Distancia con signo del punto al borde del polígono convexo (antihorario):
    positiva = dentro (margen de estabilidad estática), negativa = fuera.
    """
    d = np.inf
    for i in range(len(poligono)):
        a, b = poligono[i], poligono[(i + 1) % len(poligono)]
        borde = b - a
        normal_in = np.array([-borde[1], borde[0]]) / np.linalg.norm(borde)
        d = min(d, float(normal_in @ (np.asarray(punto_xy) - a)))
    return d
