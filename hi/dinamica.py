"""
Whole-body dynamic control: redundancy at the dynamic level (notes 06, section 5) with
contacts (notes 07, sections 1.3 and 2.1). The motors receive torques.

QP variables (Pinocchio coordinates: base velocity in its local frame):
    x = [dv (31), tau (25), w_l (6), w_r (6), f_hand (0 or 1)]
  dv: generalized acceleration;  tau: motor torques
  w_s = [f; m]: force and moment of the ground on the sole of foot s (world axes)
  f_hand: normal force of a wall on the hand (only in hybrid control)

Hard constraints (always satisfied; notes 06, physical constraints):
  dynamics        M dv + h = S^T tau + sum J_s^T w_s + J_m^T n f_hand + J_e^T F_e
                  (F_e: known external force on the hand; a load of mass m on a frame adds
                   F = m (g - a_frame), with a_frame = J dv + dJ v)
  fixed feet      J_s dv + dJ_s v = -K_foot v_s    (zero acceleration; K_foot avoids drift)
  contact         f_z >= 0, |f_x|, |f_y| <= mu f_z      (friction pyramid, notes 07 1.3)
                  |m_x| <= (width/2) f_z, |m_y| <= (length/2) f_z   (CoP inside the foot, 2.1)
  motors          |tau| <= tau_max;  joint position and velocity limits as bounds on dv
Tasks (desired acceleration with a PD:  a* = a_d + Kd (v_d - v) + Kp (x_d - x)):
  J dv = a* - dJ v,  with priorities given by weights (weighted QP, notes 06, section 5.1).
"""
import numpy as np
import pinocchio as pin
import proxsuite
import pybullet as p

from hi_robot import PIE_LARGO, PIE_ANCHO, orientation_error

LWA = pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
MU = 0.7                # friction coefficient of the model (PyBullet uses 1.0: margin)
MARGEN_PIE = 0.8        # the CoP must stay in the central 80 % of the sole
PESO_REG = 1e-3        # weight of the regularization of dv and tau
MU_GIRO = 0.02          # spinning friction (maximum vertical moment / normal force) [m]
DQ_MAX = 4.0           # maximum joint velocity [rad/s] (the Hi allows ~5.5)
K_PIE = 20.0            # damping of the velocity of the stance feet [1/s]


# ----------------------------------------------------------------------------
# Weighted QP
# ----------------------------------------------------------------------------
def resolver_qp_ponderado(tareas, A_eq, b_eq, C, l, u, eps=1e-6):
    """
    Weighted QP (notes 06, section 5.1):
        min  sum_k  p_k ||A_k x - b_k||^2  +  eps ||x||^2
        s.t. A_eq x = b_eq,   l <= C x <= u        (physical constraints)
    tareas = [(A, b, p), ...]; the priority of each task is its weight p (weights that differ by
    orders of magnitude imitate a hierarchy, without solving one QP per level).
    """
    n = A_eq.shape[1]
    H, g = eps*np.eye(n), np.zeros(n)
    for A, b, peso in tareas:
        H += peso*A.T @ A
        g -= peso*A.T @ b
    qp = proxsuite.proxqp.dense.QP(n, A_eq.shape[0], C.shape[0], False)
    qp.settings.eps_abs = 1e-6
    qp.settings.verbose = False
    qp.init(H, g, A_eq, b_eq, C, l, u)
    qp.solve()
    return np.asarray(qp.results.x).copy(), qp.results.info.status == proxsuite.proxqp.QPSolverOutput.PROXQP_SOLVED


# ----------------------------------------------------------------------------
# Controller
# ----------------------------------------------------------------------------
class ControlDinamico:
    def __init__(self, robot, dt_lim=0.05):
        """ dt_lim: horizon used to turn the joint limits into bounds on dv """
        self.r = robot
        self.nv, self.na = robot.nv, robot.na
        self.S = np.zeros((self.na, self.nv))                 # dq_a = S v
        self.S[np.arange(self.na), robot.pin_v_indices] = 1.0
        self.dt_lim = dt_lim
        self.pies = ["l_sole", "r_sole"]
        self.mano = None                                      # (frame, normal) in contact with a wall
        self.F_ext = {}                                       # {frame: known force in the world}
        self.limitar_cdp = True                               # False: without the CoP constraint (comparison)
        self.carga = {}                                       # {frame: mass} point load carried by a frame
        self.dq_max = DQ_MAX                                  # maximum allowed joint velocity [rad/s]

    # ------------------------------------------------------------ state and model
    def actualizar(self, q, v):
        """ M, h, Jacobians and dJ v terms for the measured state (Pinocchio q, v) """
        m, d = self.r.model, self.r.data
        self.q, self.v = q, v
        M = pin.crba(m, d, q)
        self.M = np.triu(M) + np.triu(M, 1).T
        self.h = pin.nonLinearEffects(m, d, q, v).copy()
        pin.computeJointJacobians(m, d, q)
        self.Jc = pin.jacobianCenterOfMass(m, d, q).copy()
        pin.forwardKinematics(m, d, q, v, np.zeros(self.nv))   # zero acceleration -> dJ v
        pin.updateFramePlacements(m, d)
        pin.centerOfMass(m, d, q, v, np.zeros(self.nv))
        self.c, self.dc, self.dJc_v = d.com[0].copy(), d.vcom[0].copy(), d.acom[0].copy()
        self.qj, self.dqj = q[self.r.pin_q_indices], v[self.r.pin_v_indices]

    def marco(self, nombre):
        """ Pose, Jacobian (6 x nv), velocity [v; w] and dJ v [a; dw] of a frame (world axes) """
        m, d = self.r.model, self.r.data
        fid = self.r.fid[nombre]
        return (d.oMf[fid], pin.getFrameJacobian(m, d, fid, LWA),
                pin.getFrameVelocity(m, d, fid, LWA).vector, pin.getFrameClassicalAcceleration(m, d, fid, LWA).vector)

    @property
    def nx(self):
        return self.nv + self.na + 6*len(self.pies) + (1 if self.mano else 0)

    def _ext(self, A):
        """ Fill with zeros a matrix defined only on dv """
        return np.hstack([A, np.zeros((A.shape[0], self.nx - self.nv))])

    # ------------------------------------------------------------ tasks (A x = b, with their weight)
    def tarea_com(self, c_d, dc_d, ddc_d, Kp, Kd, peso, ejes=(0, 1, 2)):
        ejes = list(ejes)
        a = ddc_d + Kd*(dc_d - self.dc) + Kp*(c_d - self.c) - self.dJc_v
        return self._ext(self.Jc[ejes]), a[ejes], peso

    def tarea_posicion(self, nombre, p_d, v_d, a_d, Kp, Kd, peso, ejes=(0, 1, 2)):
        ejes = list(ejes)
        M, J, vel, dJv = self.marco(nombre)
        a = a_d + Kd*(v_d - vel[:3]) + Kp*(p_d - M.translation) - dJv[:3]
        return self._ext(J[:3][ejes]), a[ejes], peso

    def tarea_orientacion(self, nombre, R_d, Kp, Kd, peso, ejes=(0, 1, 2)):
        ejes = list(ejes)
        M, J, vel, dJv = self.marco(nombre)
        a = Kp*orientation_error(R_d, M.rotation) - Kd*vel[3:] - dJv[3:]
        return self._ext(J[3:][ejes]), a[ejes], peso

    def tarea_postura(self, qj_d, Kp, Kd, peso):
        return self._ext(self.S), Kp*(qj_d - self.qj) - Kd*self.dqj, peso

    def tarea_articulaciones(self, indices, ddq_d, peso):
        """ Requested acceleration for some joints (e.g. that of an optimized trajectory) """
        return self._ext(self.S[list(indices)]), np.asarray(ddq_d, float), peso

    def tarea_fuerza_pies(self, f_d, peso):
        """ Total ground force (sum of the stance feet) = f_d (3), e.g. that of a centroidal plan """
        A = np.zeros((3, self.nx))
        iw = self.nv + self.na
        for k in range(len(self.pies)):
            A[:, iw + 6*k:iw + 6*k + 3] = np.eye(3)
        return A, np.asarray(f_d, float), peso

    def tarea_fuerza_mano(self, f_d, peso):
        """ Normal force of the hand against the wall (hybrid control) """
        A = np.zeros((1, self.nx))
        A[0, -1] = 1.0
        return A, np.array([f_d]), peso

    # ------------------------------------------------------------ constraints
    def _restricciones(self):
        nv, na, nx = self.nv, self.na, self.nx
        iw = nv + na                                          # start of the contact forces
        # equalities: dynamics and contacts
        A_dyn = np.zeros((nv, nx))
        A_dyn[:, :nv] = self.M
        A_dyn[:, nv:iw] = -self.S.T
        b_dyn = -self.h.copy()
        A_c, b_c = [], []
        for k, s in enumerate(self.pies):
            _, J, vel, dJv = self.marco(s)
            A_dyn[:, iw + 6*k:iw + 6*k + 6] = -J.T
            A_c.append(self._ext(J))
            b_c.append(-dJv - K_PIE*vel)
        if self.mano:
            nombre, n = self.mano
            _, J, vel, dJv = self.marco(nombre)
            A_dyn[:, -1] = -J[:3].T @ n
            A_c.append(self._ext((n @ J[:3])[None]))
            b_c.append(np.array([-n @ dJv[:3] - K_PIE*(n @ vel[:3])]))
        for nombre, F in self.F_ext.items():
            _, J, _, _ = self.marco(nombre)
            b_dyn += J[:3].T @ F
        for nombre, m in self.carga.items():                  # the load pushes with F = m (g - a_frame)
            _, J, _, dJv = self.marco(nombre)
            A_dyn[:, :nv] += m*J[:3].T @ J[:3]
            b_dyn += m*J[:3].T @ (np.array([0, 0, -9.81]) - dJv[:3])
        A_eq = np.vstack([A_dyn] + A_c)
        b_eq = np.concatenate([b_dyn] + b_c)

        # inequalities: contact, torques and joint limits
        filas, lo, hi = [], [], []
        L, W = MARGEN_PIE*PIE_LARGO/2, MARGEN_PIE*PIE_ANCHO/2
        for k, s in enumerate(self.pies):
            R = self.r.data.oMf[self.r.fid[s]].rotation
            # in foot axes: [fx fy fz mx my mz] = blkdiag(R^T, R^T) w
            T = np.zeros((6, nx))
            T[:3, iw + 6*k:iw + 6*k + 3] = R.T
            T[3:, iw + 6*k + 3:iw + 6*k + 6] = R.T
            fx, fy, fz, mx, my, mz = T
            pie = [fx - MU*fz, -fx - MU*fz, fy - MU*fz, -fy - MU*fz, mz - MU_GIRO*fz, -mz - MU_GIRO*fz, -fz]
            if self.limitar_cdp:
                pie += [mx - W*fz, -mx - W*fz, my - L*fz, -my - L*fz]
            for fila in pie:
                filas.append(fila); lo.append(-np.inf); hi.append(0.0)
        if self.mano:
            fila = np.zeros(nx); fila[-1] = 1.0
            filas.append(fila); lo.append(0.0); hi.append(np.inf)          # the wall only pushes
        C = np.vstack(filas + [np.hstack([np.zeros((na, nv)), np.eye(na), np.zeros((na, nx - iw))]),
                               self._ext(self.S)])
        # position limits  q + T dq + T^2/2 dv  and velocity limits  dq + Tv dv  (notes 06, 5.3)
        T, Tv = self.dt_lim, 0.01
        lo_q = np.maximum((self.r.q_min - self.qj - T*self.dqj)/(T**2/2), (-self.dq_max - self.dqj)/Tv)
        hi_q = np.minimum((self.r.q_max - self.qj - T*self.dqj)/(T**2/2), (self.dq_max - self.dqj)/Tv)
        l = np.r_[lo, -self.r.tau_max, np.minimum(lo_q, 0.0)]
        u = np.r_[hi, self.r.tau_max, np.maximum(hi_q, 0.0)]
        return A_eq, b_eq, C, np.nan_to_num(l, neginf=-1e9), np.nan_to_num(u, posinf=1e9)

    def _regularizacion(self):
        """ Penalize large accelerations and torques (keeps the QP from shaking the light links) """
        A = np.zeros((self.nv + self.na, self.nx))
        A[:, :self.nv + self.na] = np.eye(self.nv + self.na)
        return [(A, np.zeros(self.nv + self.na), PESO_REG)]

    def resolver(self, tareas):
        """ Return the torques (robot.joint_names order) and the full vector x """
        A_eq, b_eq, C, l, u = self._restricciones()
        x, ok = resolver_qp_ponderado(tareas + self._regularizacion(), A_eq, b_eq, C, l, u)
        self.ok = ok
        if ok or not hasattr(self, "x"):
            self.x = x                          # if the QP does not converge the last torque is repeated
        tau = np.clip(self.x[self.nv:self.nv + self.na], -self.r.tau_max, self.r.tau_max)
        return tau, self.x

# ----------------------------------------------------------------------------
# PyBullet: torque control
# ----------------------------------------------------------------------------
def preparar_torque(robot):
    """ Turn off the PyBullet velocity motors and the link damping """
    robot.desactivar_motores()
    for j in range(-1, p.getNumJoints(robot.robot_id)):
        p.changeDynamics(robot.robot_id, j, linearDamping=0.0, angularDamping=0.0, jointDamping=0.0)


def enviar_torques(robot, tau):
    p.setJointMotorControlArray(robot.robot_id, robot.motor_ids, p.TORQUE_CONTROL, forces=list(tau))


def estado_medido(robot):
    """ Pinocchio q and v from the PyBullet state """
    bp, bq, qj, nu = robot.get_pybullet_state()
    q = robot.pin_q_from_state(bp, bq, qj)
    return q, robot.S_world(q) @ nu


def minimo_jerk_pva(p0, p1, t, T):
    """ Minimum jerk from p0 to p1 in T seconds: position, velocity and acceleration """
    s = np.clip(t/T, 0.0, 1.0)
    d = np.asarray(p1, float) - np.asarray(p0, float)
    pos = p0 + d*(10*s**3 - 15*s**4 + 6*s**5)
    vel = d*(30*s**2 - 60*s**3 + 30*s**4)/T if 0 < t < T else 0*d
    acc = d*(60*s - 180*s**2 + 120*s**3)/T**2 if 0 < t < T else 0*d
    return pos, vel, acc
