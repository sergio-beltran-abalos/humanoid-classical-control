"""
Control cinemático de cuerpo completo (clase 06): tareas (J, v) y HQP con ProxQP.

Cada tarea es un par (J, v): J es su Jacobiano respecto de nu = [^W v_B, ^W w_B, dq]
(31 columnas) y v la velocidad deseada de la tarea:
    v = dx_d + K (x_d - x)        (feedforward + corrección proporcional)
El HQP busca nu que cumpla las tareas en orden de prioridad, sin salirse de los
límites articulares.
"""
import numpy as np
import proxsuite
import pybullet as p

from hi_robot import orientation_error

BIG = 1e6       # "sin límite" para las 6 componentes de la base flotante


# ----------------------------------------------------------------------------
# HQP
# ----------------------------------------------------------------------------
def base_nula(A, tol=1e-4):
    """
    Base ortonormal Z del espacio nulo de A (A Z = 0), con SVD.
    Las direcciones con valor singular menor que tol*s_max se consideran libres: así el
    rango no "salta" de un paso a otro cerca de una singularidad (eso hace temblar al robot).
    """
    _, s, Vt = np.linalg.svd(A)
    rango = int(np.sum(s > tol*max(1.0, s[0]))) if s.size else 0
    return Vt[rango:].T


def resolver_hqp(tareas, lb, ub, eps=3e-3, tol=1e-9):
    """
    tareas = [(J1, v1), (J2, v2), ...] de mayor a menor prioridad.
    En cada nivel k se resuelve el QP
        min 1/2 ||J_k nu - v_k||^2 + eps/2 ||nu||^2   s.a.  lb <= nu <= ub
    sin empeorar los niveles anteriores. Para eso nu se escribe como
        nu = nu*_{k-1} + Z z,    Z = base del espacio nulo de [J_1; ...; J_{k-1}]
    (lo que ya se logró no cambia, para cualquier z). eps (amortiguamiento) evita
    velocidades enormes cerca de singularidades (brazo estirado).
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
        # lb <= nu + Z z <= ub  (se relaja un poco si nu ya está fuera por redondeo)
        qp.init(H, g, None, None, Z, np.minimum(lb - nu, 0.0), np.maximum(ub - nu, 0.0))
        qp.solve()
        nu = nu + Z @ np.asarray(qp.results.x)
        A = np.vstack([A, J])
        Z = base_nula(A)
    return nu


def limites(qj, q_min, q_max, dq_max, k_lim=5.0):
    """
    Cotas de nu (notas 06, sección 4.1):
      max(-dq_max, k_lim (q_min - q)) <= dq <= min(dq_max, k_lim (q_max - q))
    Con (q_lim - q)/dt la articulación podría frenar de golpe en un solo paso al llegar
    al límite; con k_lim la velocidad permitida baja de forma gradual al acercarse
    (constante de tiempo 1/k_lim). La base flotante no tiene límites.
    """
    lb = np.r_[np.full(6, -BIG), np.maximum(-dq_max, k_lim*(q_min - qj))]
    ub = np.r_[np.full(6, BIG), np.minimum(dq_max, k_lim*(q_max - qj))]
    return lb, ub


# ----------------------------------------------------------------------------
# Tareas (llamar antes a robot.update(q) y calcular S = robot.S_world(q))
# ----------------------------------------------------------------------------
def tarea_pie(robot, frame, q, S, M_des, K, v_ff=None):
    """ Pose 6D de un pie (posición + orientación), 6 filas """
    M = robot.pose(frame)
    e = np.r_[M_des.translation - M.translation, orientation_error(M_des.rotation, M.rotation)]
    v = K*e if v_ff is None else v_ff + K*e
    return robot.jacobian(frame, q, S=S), v


def tarea_posicion(robot, frame, q, S, p_des, dp_des, K):
    """ Posición 3D de un punto (mano), 3 filas """
    return robot.jacobian(frame, q, S=S)[:3], dp_des + K*(p_des - robot.pose(frame).translation)


def tarea_com(robot, q, S, c_des, dc_des, K, ejes=(0, 1, 2)):
    """ Centro de masa (las componentes de 'ejes') """
    c, Jc = robot.com(q, S=S)
    ejes = list(ejes)
    return Jc[ejes], (dc_des + K*(c_des - c))[ejes]


def tarea_orientacion(robot, frame, q, S, R_des, K, ejes=(0, 1, 2)):
    """ Orientación de un eslabón (giros alrededor de los ejes del mundo en 'ejes') """
    ejes = list(ejes)
    e = orientation_error(R_des, robot.pose(frame).rotation)
    return robot.jacobian(frame, q, S=S)[3:][ejes], K*e[ejes]


def tarea_altura(robot, frame, q, S, z_des, dz_des, K):
    """ Altura (z) de un eslabón, 1 fila """
    return robot.jacobian(frame, q, S=S)[2:3], np.array([dz_des + K*(z_des - robot.pose(frame).translation[2])])


def tarea_mirar(robot, frame, q, S, punto, K):
    """
    La cabeza "mira" un punto: el eje x del eslabón debe apuntar hacia el punto.
    Velocidad angular deseada w = K (x_cabeza × d), con d la dirección al punto.
    Solo se usan los giros horizontales (yaw y pitch), 2 filas.
    """
    M = robot.pose(frame)
    d = punto - M.translation
    d = d/np.linalg.norm(d)
    w = K*np.cross(M.rotation[:, 0], d)
    J = robot.jacobian(frame, q, S=S)[3:]
    # Componentes en el marco de la cabeza: y (pitch) y z (yaw)
    R = M.rotation
    return R[:, 1:].T @ J, R[:, 1:].T @ w


def tarea_postura(robot, qj, qj_des, K):
    """ Postura articular J = [0 I] (25 filas): usa los GDL que sobran """
    return np.hstack([np.zeros((robot.na, 6)), np.eye(robot.na)]), K*(qj_des - qj)


# ----------------------------------------------------------------------------
# Trayectorias
# ----------------------------------------------------------------------------
def minimo_jerk(p0, p1, t, T):
    """
    Interpolación de mínimo jerk de p0 a p1 en T segundos: posición y velocidad
    (velocidad y aceleración nulas al inicio y al final)
    """
    s = np.clip(t/T, 0.0, 1.0)
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    pos = p0 + (10*s**3 - 15*s**4 + 6*s**5)*(p1 - p0)
    vel = (30*s**2 - 60*s**3 + 30*s**4)/T*(p1 - p0) if 0 < t < T else 0*p0
    return pos, vel


def arco_mano(p0, p1, hombro, t, T):
    """
    Trayectoria de la mano en arco alrededor del hombro: se interpolan (con mínimo jerk)
    la distancia al hombro y la dirección (slerp). Una recta entre dos puntos puede pasar
    muy cerca del hombro y obligar a doblar el codo hasta su límite; el arco no.
    Devuelve posición y velocidad.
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
# PyBullet: motores y mediciones
# ----------------------------------------------------------------------------
def enviar_a_motores(robot, qj, dqj, kp, kd=1.0):
    """ Control PD de posición de PyBullet con el torque máximo de cada motor """
    p.setJointMotorControlArray(robot.robot_id, robot.motor_ids, p.POSITION_CONTROL,
                                targetPositions=qj, targetVelocities=dqj, forces=robot.tau_max,
                                positionGains=np.broadcast_to(kp, robot.na).tolist(), velocityGains=[kd]*robot.na)


def colocar_de_pie(robot, base_pos, base_quat, qj, kp, pasos=200):
    """ Pone el robot en la postura dada y lo deja asentarse en el piso """
    robot.set_pybullet_state(base_pos, base_quat, qj)
    for _ in range(pasos):
        enviar_a_motores(robot, qj, np.zeros(robot.na), kp)
        p.stepSimulation()


def zmp_medido(robot, otros=()):
    """
    ZMP medido con los puntos de contacto con el piso (y con los cuerpos 'otros', p. ej. escalones):
        p = sum(f_z,i r_i) / sum(f_z,i)
    Devuelve (p_xy, fuerza normal total); p_xy = None si el robot no toca el piso.
    """
    cps = [c for b in (robot.plane_id, *otros) for c in p.getContactPoints(robot.robot_id, b)]
    fz = sum(c[9] for c in cps)
    if fz < 1.0:
        return None, fz
    return sum(np.array(c[6][:2])*c[9] for c in cps)/fz, fz
