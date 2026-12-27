"""
Whole-body kinematic control (class 06): tasks (J, v) and HQP with ProxQP.

Each task is a pair (J, v): J is its Jacobian with respect to nu = [^W v_B, ^W w_B, dq]
(31 columns) and v the desired task velocity:
    v = dx_d + K (x_d - x)        (feedforward + proportional correction)
The HQP finds nu that meets the tasks in priority order, inside the joint limits.
"""
import numpy as np
import proxsuite
import pybullet as p

from hi_robot import orientation_error

BIG = 1e6       # "no limit" for the 6 components of the floating base


# ----------------------------------------------------------------------------
# HQP
# ----------------------------------------------------------------------------
def base_nula(A, tol=1e-4):
    """
    Orthonormal basis Z of the null space of A (A Z = 0), with SVD.
    Directions with a singular value below tol*s_max count as free, so the rank does not "jump"
    between steps near a singularity (which makes the robot shake).
    """
    _, s, Vt = np.linalg.svd(A)
    rango = int(np.sum(s > tol*max(1.0, s[0]))) if s.size else 0
    return Vt[rango:].T


def resolver_hqp(tareas, lb, ub, eps=3e-3, tol=1e-9):
    """
    tareas = [(J1, v1), (J2, v2), ...] from highest to lowest priority.
    Each level k solves the QP
        min 1/2 ||J_k nu - v_k||^2 + eps/2 ||nu||^2   s.t.  lb <= nu <= ub
    without making the previous levels worse. For that, nu is written as
        nu = nu*_{k-1} + Z z,    Z = basis of the null space of [J_1; ...; J_{k-1}]
    (what was already achieved does not change, for any z). eps (damping) avoids huge velocities
    near singularities (straight arm).
    """
    nv = tareas[0][0].shape[1]
    nu, Z, A = np.zeros(nv), np.eye(nv), np.zeros((0, nv))
    for J, v in tareas:
        nz = Z.shape[1]
        if nz == 0:
            break
        JZ = J @ Z
        H = JZ.T @ JZ + eps*np.eye(nz)
        g = -JZ.T @ (v - J @ nu) + eps*(Z.T @ nu)
        qp = proxsuite.proxqp.dense.QP(nz, 0, nv, False)
        qp.settings.eps_abs = tol
        qp.settings.eps_rel = 0.0
        qp.settings.verbose = False
        # lb <= nu + Z z <= ub  (slightly relaxed if nu is already outside because of rounding)
        qp.init(H, g, None, None, Z, np.minimum(lb - nu, 0.0), np.maximum(ub - nu, 0.0))
        qp.solve()
        nu = nu + Z @ np.asarray(qp.results.x)
        A = np.vstack([A, J])
        Z = base_nula(A)
    return nu


def limites(qj, q_min, q_max, dq_max, k_lim=5.0):
    """
    Bounds on nu (notes 06, section 4.1):
      max(-dq_max, k_lim (q_min - q)) <= dq <= min(dq_max, k_lim (q_max - q))
    With (q_lim - q)/dt the joint could stop suddenly in a single step at the limit; with k_lim
    the allowed velocity goes down gradually when it gets close (time constant 1/k_lim). The
    floating base has no limits.
    """
    lb = np.r_[np.full(6, -BIG), np.maximum(-dq_max, k_lim*(q_min - qj))]
    ub = np.r_[np.full(6, BIG), np.minimum(dq_max, k_lim*(q_max - qj))]
    return lb, ub


# ----------------------------------------------------------------------------
# Tasks (call robot.update(q) first and compute S = robot.S_world(q))
# ----------------------------------------------------------------------------
def tarea_pie(robot, frame, q, S, M_des, K, v_ff=None):
    """ 6D pose of a foot (position + orientation), 6 rows """
    M = robot.pose(frame)
    e = np.r_[M_des.translation - M.translation, orientation_error(M_des.rotation, M.rotation)]
    v = K*e if v_ff is None else v_ff + K*e
    return robot.jacobian(frame, q, S=S), v


def tarea_posicion(robot, frame, q, S, p_des, dp_des, K):
    """ 3D position of a point (hand), 3 rows """
    return robot.jacobian(frame, q, S=S)[:3], dp_des + K*(p_des - robot.pose(frame).translation)


def tarea_com(robot, q, S, c_des, dc_des, K, ejes=(0, 1, 2)):
    """ Center of mass (the components in 'ejes') """
    c, Jc = robot.com(q, S=S)
    ejes = list(ejes)
    return Jc[ejes], (dc_des + K*(c_des - c))[ejes]


def tarea_orientacion(robot, frame, q, S, R_des, K, ejes=(0, 1, 2)):
    """ Orientation of a link (rotations about the world axes in 'ejes') """
    ejes = list(ejes)
    e = orientation_error(R_des, robot.pose(frame).rotation)
    return robot.jacobian(frame, q, S=S)[3:][ejes], K*e[ejes]


def tarea_altura(robot, frame, q, S, z_des, dz_des, K):
    """ Height (z) of a link, 1 row """
    return robot.jacobian(frame, q, S=S)[2:3], np.array([dz_des + K*(z_des - robot.pose(frame).translation[2])])


def tarea_mirar(robot, frame, q, S, punto, K):
    """
    The head "looks at" a point: the x axis of the link must point to it.
    Desired angular velocity w = K (x_head × d), with d the direction to the point.
    Only the horizontal rotations are used (yaw and pitch), 2 rows.
    """
    M = robot.pose(frame)
    d = punto - M.translation
    d = d/np.linalg.norm(d)
    w = K*np.cross(M.rotation[:, 0], d)
    J = robot.jacobian(frame, q, S=S)[3:]
    # Components in the head frame: y (pitch) and z (yaw)
    R = M.rotation
    return R[:, 1:].T @ J, R[:, 1:].T @ w


def tarea_postura(robot, qj, qj_des, K):
    """ Joint posture J = [0 I] (25 rows): uses the remaining DoF """
    return np.hstack([np.zeros((robot.na, 6)), np.eye(robot.na)]), K*(qj_des - qj)


# ----------------------------------------------------------------------------
# Trajectories
# ----------------------------------------------------------------------------
def minimo_jerk(p0, p1, t, T):
    """
    Minimum-jerk interpolation from p0 to p1 in T seconds: position and velocity
    (zero velocity and acceleration at the start and at the end)
    """
    s = np.clip(t/T, 0.0, 1.0)
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    pos = p0 + (10*s**3 - 15*s**4 + 6*s**5)*(p1 - p0)
    vel = (30*s**2 - 60*s**3 + 30*s**4)/T*(p1 - p0) if 0 < t < T else 0*p0
    return pos, vel


def arco_mano(p0, p1, hombro, t, T):
    """
    Hand trajectory along an arc around the shoulder: the distance to the shoulder and the
    direction (slerp) are interpolated with minimum jerk. A straight line between two points can
    pass very close to the shoulder and force the elbow to its limit; the arc does not.
    Returns position and velocity.
    """
    def punto(tt):
        s = (10*(tt/T)**3 - 15*(tt/T)**4 + 6*(tt/T)**5) if tt < T else 1.0
        a, b = np.asarray(p0) - hombro, np.asarray(p1) - hombro
        ra, rb = np.linalg.norm(a), np.linalg.norm(b)
        ua, ub = a/ra, b/rb
        ang = np.arccos(np.clip(ua @ ub, -1.0, 1.0))
        u = ua if ang < 1e-6 else (np.sin((1 - s)*ang)*ua + np.sin(s*ang)*ub)/np.sin(ang)
        return hombro + ((1 - s)*ra + s*rb)*u
    t = min(max(t, 0.0), T)
    pos = punto(t)
    vel = (punto(min(t + 1e-3, T)) - pos)/1e-3 if t < T else 0*pos
    return pos, vel


# ----------------------------------------------------------------------------
# PyBullet: motors and measurements
# ----------------------------------------------------------------------------
def enviar_a_motores(robot, qj, dqj, kp, kd=1.0):
    """ PyBullet position PD with the maximum torque of each motor """
    p.setJointMotorControlArray(robot.robot_id, robot.motor_ids, p.POSITION_CONTROL,
                                targetPositions=qj, targetVelocities=dqj, forces=robot.tau_max,
                                positionGains=np.broadcast_to(kp, robot.na).tolist(), velocityGains=[kd]*robot.na)


def colocar_de_pie(robot, base_pos, base_quat, qj, kp, pasos=200):
    """ Place the robot in the given posture and let it settle on the ground """
    robot.set_pybullet_state(base_pos, base_quat, qj)
    for _ in range(pasos):
        enviar_a_motores(robot, qj, np.zeros(robot.na), kp)
        p.stepSimulation()


def zmp_medido(robot, otros=()):
    """
    ZMP measured with the contact points with the ground (and with the bodies 'otros', e.g. steps):
        p = sum(f_z,i r_i) / sum(f_z,i)
    Returns (p_xy, total normal force); p_xy = None if the robot does not touch the ground.
    """
    cps = [c for b in (robot.plane_id, *otros) for c in p.getContactPoints(robot.robot_id, b)]
    fz = sum(c[9] for c in cps)
    if fz < 1.0:
        return None, fz
    return sum(np.array(c[6][:2])*c[9] for c in cps)/fz, fz
