"""Dinámica de base flotante y control de cuerpo completo por torque.

    M(q) a + h(q, nu) = S^T tau + sum_i J_i(q)^T f_i

    M    matriz de inercia
    h    Coriolis, centrífugas y gravedad
    S    selecciona las 24 articulaciones con motor
    f_i  fuerza y momento de contacto del pie i, en el mundo

Las 6 primeras filas son la base, que no tiene motores: solo la mueven las fuerzas
de contacto. En cada instante se resuelve un QP con x = [a, f_izq, f_der]:

    min   sum_t w_t ||J_t a + Jdot_t nu - a_t||^2 + w_f ||f - f_nom||^2 + w_tau ||tau||^2
    s.a.  dinámica de la base                       (6 igualdades)
          aceleración pedida en los pies            (12 igualdades)
          cono de fricción y CoP dentro de cada pie
          |tau| <= tau_max

Aquí nu es la velocidad nativa de Pinocchio, con la base en su propio marco.
Jdot nu se calcula por diferencias finitas del jacobiano.
"""

from __future__ import annotations

import numpy as np

try:  # antes de usar numpy (ver pi_plus_pin)
    import proxsuite
except Exception:  # pragma: no cover
    proxsuite = None

import pinocchio as pin
import pi_plus_lipm as plip
import pi_plus_pin as ppin

G = 9.81
LWA = pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
FOOT_FRAMES = ("l_ankle_roll_link", "r_ankle_roll_link")
FD_STEP = 1e-5


# ---------------------------------------------------------------------------
# 1) Dinamica de base flotante  (silabo 6.4.4)
# ---------------------------------------------------------------------------
def mass_matrix(model, data, q) -> np.ndarray:
    """M(q): matriz de inercia (nv x nv)."""
    pin.crba(model, data, q)
    M = np.array(data.M, dtype=float)
    return np.triu(M) + np.triu(M, 1).T      # crba llena solo el triangulo superior


def nonlinear(model, data, q, v) -> np.ndarray:
    """h(q,nu) = C(q,nu) nu + g(q)."""
    return np.array(pin.nonLinearEffects(model, data, q, v), dtype=float)


def gravity(model, data, q) -> np.ndarray:
    """g(q): termino gravitatorio solo."""
    return np.array(pin.computeGeneralizedGravity(model, data, q), dtype=float)


def jac_native(model, data, frame_id, ref=LWA) -> np.ndarray:
    """Jacobiano (6 x nv) de un frame respecto al nu nativo de Pinocchio."""
    return np.array(pin.getFrameJacobian(model, data, frame_id, ref), dtype=float)


def com_jac_native(model, data, q, mass=None) -> np.ndarray:
    """Jacobiano (3 x nv) del CoM (mundo) respecto al nu nativo."""
    if mass is None:
        mass = ppin.total_mass(model)
    pin.computeCentroidalMap(model, data, q)
    return np.array(data.Ag[:3, :], dtype=float) / mass


def jdot_nu(model, data, data2, q, v, frame_id, ref=LWA) -> np.ndarray:
    """Jdot(q,nu)*nu  (6,) por diferencias finitas.  `data` debe estar al dia."""
    J0 = jac_native(model, data, frame_id, ref)
    q2 = pin.integrate(model, q, v * FD_STEP)
    ppin.update_kinematics(model, data2, q2)
    J1 = np.array(pin.getFrameJacobian(model, data2, frame_id, ref), dtype=float)
    return (J1 - J0) @ v / FD_STEP


def com_jdot_nu(model, data, data2, q, v, mass) -> np.ndarray:
    """Jdot_com(q,nu)*nu  (3,) por diferencias finitas.  `data` debe estar al dia."""
    J0 = com_jac_native(model, data, q, mass)
    q2 = pin.integrate(model, q, v * FD_STEP)
    ppin.update_kinematics(model, data2, q2)
    pin.computeCentroidalMap(model, data2, q2)
    J1 = np.array(data2.Ag[:3, :], dtype=float) / mass
    return (J1 - J0) @ v / FD_STEP


def state_from_pybullet(base_quat, lin_world, ang_world, dq) -> np.ndarray:
    """nu nativo de Pinocchio desde lo que da PyBullet.

    PyBullet devuelve la velocidad de la base en el mundo; Pinocchio la quiere en
    el marco de la base: nu_base = [R^T v ; R^T w].
    """
    q = np.asarray(base_quat, float)
    R = np.array(pin.Quaternion(q / np.linalg.norm(q)).matrix())
    v = np.empty(6 + len(dq))
    v[:3] = R.T @ np.asarray(lin_world, float)
    v[3:6] = R.T @ np.asarray(ang_world, float)
    v[6:] = np.asarray(dq, float)
    return v


# Posición de la base: PyBullet da el centro de masa del link raíz y Pinocchio usa su
# origen. En este robot hay 56.45 mm entre los dos (ver pi_plus_pin.base_com_lever).
def base_com_local(model) -> np.ndarray:
    """Centro de masa del link raíz en su propio marco [m]."""
    return ppin.base_com_lever(model)


def base_frame_from_com(model, com_pos, R) -> np.ndarray:
    """De la posicion del CoM (lo que da PyBullet) al frame del link raiz."""
    return np.asarray(com_pos, float) - np.asarray(R, float) @ base_com_local(model)


def base_com_from_frame(model, frame_pos, R) -> np.ndarray:
    """Del frame del link raiz (lo que quiere Pinocchio) a la posicion del CoM."""
    return np.asarray(frame_pos, float) + np.asarray(R, float) @ base_com_local(model)


def estado_pybullet(model, pbuf, robot, ids, pb_ids):
    """Lee el estado de PyBullet y lo pasa a la convención de Pinocchio.

    pb_ids[i] es la articulación de PyBullet con el mismo nombre que ids[i].
    Devuelve (q, nu, base_com_pos, base_quat).
    """
    pos, quat = pbuf.getBasePositionAndOrientation(robot)
    lin, ang = pbuf.getBaseVelocity(robot)
    qj = np.array([pbuf.getJointState(robot, i)[0] for i in pb_ids], float)
    dq = np.array([pbuf.getJointState(robot, i)[1] for i in pb_ids], float)
    R = np.array(pbuf.getMatrixFromQuaternion(quat)).reshape(3, 3)
    frame_pos = base_frame_from_com(model, pos, R)
    q = ppin.q_from_state(model, frame_pos, quat, qj, ids)
    nu = state_from_pybullet(quat, lin, ang, dq)
    return q, nu, np.asarray(pos, float), np.asarray(quat, float)


# ---------------------------------------------------------------------------
# 2) Contacto: huella, CoP y medicion en PyBullet
# ---------------------------------------------------------------------------
def foot_box() -> tuple[float, float, float, float]:
    """Huella (x_lo,x_hi,y_lo,y_hi) del pie en su marco (de pi_plus_lipm)."""
    return (float(plip.FOOT_LO[0]), float(plip.FOOT_HI[0]),
            float(plip.FOOT_LO[1]), float(plip.FOOT_HI[1]))


# Altura del origen del link del tobillo sobre la suela (z minimo de la malla STL del pie).
# El wrench se expresa en el tobillo y el CoP esta en la suela: las fuerzas horizontales
# aportan momento con este brazo.  Vale para el pie plano.
ALTURA_SUELA = 0.050


def cop_from_wrench(f, h: float = ALTURA_SUELA) -> np.ndarray:
    """CoP (x,y) en la suela de un wrench f (mundo, en el origen del pie, a altura h)."""
    fx, fy, fz, tx, ty, tz = f
    if fz < 1e-9:
        return np.zeros(2)
    return np.array([(-ty - h * fx) / fz, (tx - h * fy) / fz])


def medir_contacto(pbuf, robot, plane, foot_links):
    """(CoP(x,y), Fz total, links en contacto) desde las fuerzas reales de PyBullet."""
    fz = 0.0
    acc = np.zeros(2)
    links = set()
    for c in pbuf.getContactPoints(robot, plane):
        if c[3] not in foot_links:
            continue
        f = float(c[9])
        if f <= 0.0:
            continue
        pt = c[5]
        fz += f
        acc += f * np.array([pt[0], pt[1]])
        links.add(c[3])
    if fz < 1e-9:
        return None, 0.0, links
    return acc / fz, fz, links


def carga_por_pie(pbuf, robot, plane, foot_links) -> dict:
    """Fz y CoP de cada pie, desde las fuerzas reales."""
    out = {}
    for name, idx in foot_links.items():
        fz, acc = 0.0, np.zeros(2)
        for c in pbuf.getContactPoints(robot, plane):
            if c[3] != idx:
                continue
            f = float(c[9])
            if f <= 0.0:
                continue
            pt = c[5]
            fz += f
            acc += f * np.array([pt[0], pt[1]])
        out[name] = (fz, None if fz < 1e-9 else acc / fz)
    return out


# ---------------------------------------------------------------------------
# 3) Verificacion del modelo dinamico contra PyBullet
# ---------------------------------------------------------------------------
def masa_pybullet(pbuf, robot) -> float:
    """Masa total que ve PyBullet (base + links)."""
    n = pbuf.getNumJoints(robot)
    return float(sum(pbuf.getDynamicsInfo(robot, i)[0] for i in range(-1, n)))


def com_pybullet(pbuf, robot) -> np.ndarray:
    """Centro de masa del robot calculado con los datos de PyBullet.

    computeForwardKinematics se pasa por nombre: el tercer argumento posicional es
    computeLinkVelocity.
    """
    n = pbuf.getNumJoints(robot)
    tot, acc = 0.0, np.zeros(3)
    for i in range(-1, n):
        d = pbuf.getDynamicsInfo(robot, i)
        m = float(d[0])
        if m <= 0.0:
            continue
        if i == -1:
            # En la base, PyBullet ya devuelve el centro de masa.
            pos, quat = pbuf.getBasePositionAndOrientation(robot)
            acc += m * np.asarray(pos, float)
        else:
            st = pbuf.getLinkState(robot, i, computeForwardKinematics=True)
            R = np.array(pbuf.getMatrixFromQuaternion(st[5])).reshape(3, 3)
            acc += m * (np.asarray(st[4], float) + R @ np.asarray(d[3], float))
        tot += m
    return acc / tot


def check_vs_pybullet(pbuf, robot, model, data, q, verbose=True) -> dict:
    """Compara masa y centro de masa entre Pinocchio y PyBullet.

    PyBullet debe cargarse con URDF_USE_INERTIA_FROM_FILE para usar las inercias del URDF.
    """
    m_pb = masa_pybullet(pbuf, robot)
    m_pin = ppin.total_mass(model)
    ppin.update_kinematics(model, data, q)
    c_pin = ppin.com_position(model, data, q)
    c_pb = com_pybullet(pbuf, robot)
    err_com = float(np.linalg.norm(c_pin - c_pb))
    if verbose:
        print("  --- Modelo dinamico: Pinocchio vs PyBullet ---")
        print(f"  Masa total : Pinocchio {m_pin:8.4f} kg | PyBullet {m_pb:8.4f} kg "
              f"| dif {abs(m_pin - m_pb) * 1000:7.3f} g")
        print(f"  CoM        : Pinocchio {np.round(c_pin, 5)}")
        print(f"               PyBullet  {np.round(c_pb, 5)}   dif {err_com * 1000:7.3f} mm")
    return dict(m_pin=m_pin, m_pb=m_pb, com_pin=c_pin, com_pb=c_pb, err_com=err_com)


def verificar_dinamica_directa(pbuf, robot, model, data, pb_ids, dt,
                               base_z=1.5, verbose=True) -> dict:
    """Compara un paso de PyBullet con a = M^-1 (S^T tau - h).

    El robot está en el aire, con velocidades y torques conocidos, y se compara la
    aceleración resultante. Comprueba M(q) y h(q, nu) completas.
    """
    rng = np.random.default_rng(7)
    ids = ppin.joint_ids(model)
    n = len(pb_ids)
    nombres = ppin.joint_names(model)
    nv = model.nv

    # Dos articulaciones de los brazos tienen inercia casi nula en el URDF: M queda mal
    # condicionada en esas direcciones y se excluyen de la comparación.
    qj0 = ppin.qj_from_q(model, pin.neutral(model), ids)
    q0 = ppin.q_from_state(model, [0, 0, base_z], [0, 0, 0, 1], qj0, ids)
    Mdiag = np.abs(np.diag(mass_matrix(model, data, q0))[6:])
    ok = Mdiag > 1e-5
    malos = [nombres[i] for i in range(n) if not ok[i]]
    sel = np.r_[np.ones(6, bool), ok]

    # damping a cero: si no, la comparacion se contamina
    pbuf.changeDynamics(robot, -1, linearDamping=0.0, angularDamping=0.0)
    for i in pb_ids:
        pbuf.changeDynamics(robot, i, jointDamping=0.0)
    pbuf.setJointMotorControlArray(robot, pb_ids, pbuf.VELOCITY_CONTROL,
                                   targetVelocities=[0.0] * n, forces=[0.0] * n)

    # Se elige una aceleración moderada de las articulaciones y se calcula, con la misma
    # ecuación, la de la base y los torques que la producen.
    casos = [
        ("dq=0,  aj=0      (solo gravedad, base cae)", np.zeros(n)),
        ("dq=0,  aj~U(+-5) (prueba M y g)", rng.uniform(-5, 5, n)),
        ("dq!=0, aj~U(+-5) (prueba M, g y C v)", rng.uniform(-5, 5, n)),
    ]
    dqs = [np.zeros(n), np.zeros(n), rng.uniform(-0.5, 0.5, n)]
    peor = 0.0
    for (etiqueta, aj0), dq in zip(casos, dqs):
        aj = aj0.copy()
        aj[~ok] = 0.0
        qj = np.zeros(n)
        q = ppin.q_from_state(model, [0, 0, base_z], [0, 0, 0, 1], qj, ids)
        nu = np.r_[np.zeros(6), dq]
        M = mass_matrix(model, data, q)
        h = nonlinear(model, data, q, nu)
        ab = -np.linalg.solve(M[:6, :6], M[:6, 6:] @ aj + h[:6])
        tau = M[6:, :6] @ ab + M[6:, 6:] @ aj + h[6:]
        a_t = np.r_[ab, aj]

        for k, i in enumerate(pb_ids):
            pbuf.resetJointState(robot, i, qj[k], targetVelocity=dq[k])
        pbuf.resetBasePositionAndOrientation(robot, [0, 0, base_z], [0, 0, 0, 1])
        pbuf.resetBaseVelocity(robot, [0, 0, 0], [0, 0, 0])
        pbuf.setJointMotorControlArray(robot, pb_ids, pbuf.TORQUE_CONTROL,
                                       forces=[float(x) for x in tau])
        pbuf.stepSimulation()

        qj1 = np.array([pbuf.getJointState(robot, i)[1] for i in pb_ids], float)
        lin, ang = pbuf.getBaseVelocity(robot)
        # PyBullet da la velocidad de la base en el mundo. Se pasa al marco de la base con la
        # orientación final, porque integra con Euler semi-implícito.
        quat1 = pbuf.getBasePositionAndOrientation(robot)[1]
        R1 = np.array(pbuf.getMatrixFromQuaternion(quat1)).reshape(3, 3)
        nu1 = np.r_[R1.T @ np.asarray(lin, float), R1.T @ np.asarray(ang, float), qj1]
        a_pb = (nu1 - nu) / dt

        err = np.abs(a_pb - a_t)[sel]
        rel = float(err.max() / max(1.0, np.abs(a_t[sel]).max()))
        peor = max(peor, rel)
        if verbose:
            print(f"  [{etiqueta}]  max|a_PyBullet - a_pedida| = {err.max():.3e} rad/s^2"
                  f"   (|a| <= {np.abs(a_t).max():5.2f}, rel {100 * rel:.3e} %)"
                  f"   tau max {np.abs(tau).max():5.2f} N*m")
    if verbose:
        M = mass_matrix(model, data, q0)
        print(f"  cond(M) = {np.linalg.cond(M):.3e}   autovalores min/max = "
              f"{np.linalg.eigvalsh(M).min():.2e} / {np.linalg.eigvalsh(M).max():.2e}")
        print("  Las munecas tienen inercia casi nula: ~1 % de diferencia es esperable.")
    if verbose and malos:
        print(f"  (aj=0 y excluidos: {malos} -> inercia ~0 en el URDF)")
    return dict(peor=peor)


# ---------------------------------------------------------------------------
# 4) WBC a nivel de par con contactos  (silabo 6.4.4 + 6.3 + 6.5)
# ---------------------------------------------------------------------------
class FootDes:
    """Pose/velocidad/aceleracion deseadas de un pie (mundo, en el origen del pie).

    `a_ff` es la aceleracion de feedforward (6,): [acel. lineal | acel. angular].
    """

    __slots__ = ("p", "R", "v", "w", "a_ff")

    def __init__(self, p=None, R=None, v=None, w=None, a_ff=None):
        self.p = np.zeros(3) if p is None else np.asarray(p, float)
        self.R = np.eye(3) if R is None else np.asarray(R, float)
        self.v = np.zeros(3) if v is None else np.asarray(v, float)
        self.w = np.zeros(3) if w is None else np.asarray(w, float)
        self.a_ff = np.zeros(6) if a_ff is None else np.asarray(a_ff, float)


class TorqueWBC:
    """x = [a (nv); f_L (6); f_R (6)]  ->  tau (24).

    Igualdades   : 6 (dinamica de la base) + 12 (aceleracion de los pies).
    Desigualdades: por pie 4 del cono de friccion + 4 del CoP en la huella,
                   mas 48 del limite de par (|tau| <= tau_max).
    """

    def __init__(self, model, data, dt=1.0 / 240.0, mu=0.7,
                 left_foot=FOOT_FRAMES[0], right_foot=FOOT_FRAMES[1],
                 base_link="base_link",
                 w_com=1e4, w_orn=1e3, w_post=1e-2, w_f=1e-3, w_tau=1e-6,
                 kp_foot=100.0, kd_foot=20.0,
                 kp_com=30.0, kd_com=12.0,
                 kp_orn=100.0, kd_orn=20.0,
                 kp_post=25.0, kd_post=8.0,
                 tau_max=100.0, eps=1e-6, damping=None):
        self.model, self.data = model, data
        self.data2 = model.createData()
        self.dt = dt
        self.mu = mu
        self.mu_xy = mu / np.sqrt(2.0)          # piramide inscrita en el cono
        self.box = foot_box()
        self.fL = model.getFrameId(left_foot)
        self.fR = model.getFrameId(right_foot)
        self.fB = model.getFrameId(base_link)
        self.ids = ppin.joint_ids(model)
        self.mass = ppin.total_mass(model)
        self.nv = model.nv
        # damping viscoso articular D (nv,): la ecuacion es M a + h + D nu = S^T tau,
        # asi que hay que incluir D nu en el modelo o el QP no sabe que existe.
        self.damping = (np.zeros(self.nv) if damping is None
                        else np.asarray(damping, float))
        self.n = self.nv + 12
        self.n_eq = 18
        self.n_in = 16 + 48
        for k, val in dict(w_com=w_com, w_orn=w_orn, w_post=w_post, w_f=w_f,
                           w_tau=w_tau, kp_foot=kp_foot, kd_foot=kd_foot,
                           kp_com=kp_com, kd_com=kd_com, kp_orn=kp_orn,
                           kd_orn=kd_orn, kp_post=kp_post, kd_post=kd_post,
                           tau_max=tau_max, eps=eps).items():
            setattr(self, k, val)
        self.qp = proxsuite.proxqp.dense.QP(self.n, self.n_eq, self.n_in, True)
        s = self.qp.settings
        s.eps_abs = 1e-9
        s.eps_rel = 0.0
        s.verbose = False
        for a in ("max_iter", "max_iter_in", "max_iter_out"):
            if hasattr(s, a):
                setattr(s, a, 500)
        self.last = None

    # ------------------------------------------------------------------
    def solve(self, q, v, stance, feet_des, com_des=None, orn_des=None,
              posture=None, f_nom=None, tau_max=None,
              a_com_ff=None, posture_dq=None):
        """Resuelve el QP. Devuelve un dict, o None si no hay solución.

        stance     : (bool, bool) pies en contacto (izquierdo, derecho)
        feet_des   : (FootDes, FootDes)
        com_des    : (posición, velocidad) o None
        orn_des    : orientación deseada de la base (3x3) o None
        posture    : (ángulos (24), máscara (24)) o None
        f_nom      : fuerzas de contacto nominales (12); por defecto, peso repartido
        tau_max    : límite de torque, escalar o (24)
        a_com_ff   : aceleración del CoM como prealimentación; sin ella queda un error
                     permanente de a/kp al seguir el LIPM
        posture_dq : velocidad de la postura como prealimentación (24)
        """
        model, data = self.model, self.data
        ppin.update_kinematics(model, data, q)
        M = mass_matrix(model, data, q)
        h = nonlinear(model, data, q, v) + self.damping * v

        JL = jac_native(model, data, self.fL)
        JR = jac_native(model, data, self.fR)
        Jc = np.vstack([JL, JR])                       # (12, nv)
        dJc = np.r_[jdot_nu(model, data, self.data2, q, v, self.fL),
                    jdot_nu(model, data, self.data2, q, v, self.fR)]

        # ---- igualdades de los pies (12) ---------------------------------
        A_c = np.zeros((12, self.n))
        A_c[:, :self.nv] = Jc
        b_c = np.zeros(12)
        for i, (fid, des) in enumerate(zip((self.fL, self.fR), feet_des)):
            # El mismo PD se usa en apoyo y en vuelo: en apoyo la referencia es
            # fija (corrige deriva) y en vuelo es la trayectoria del plan.
            r = slice(6 * i, 6 * i + 6)
            sv = Jc[r] @ v                              # velocidad del pie (mundo)
            p_now, R_now = ppin.frame_pose(data, fid)
            a_des = np.r_[
                self.kp_foot * (des.p - p_now) + self.kd_foot * (des.v - sv[:3]),
                self.kp_foot * ppin.orientation_error(des.R, R_now)
                + self.kd_foot * (des.w - sv[3:]),
            ]
            b_c[r] = a_des + des.a_ff - dJc[r]

        # ---- igualdad de la base flotante (6) -----------------------------
        A_d = np.zeros((6, self.n))
        A_d[:, :self.nv] = M[:6, :]
        A_d[:, self.nv:] = -Jc.T[:6, :]
        A_eq = np.vstack([A_d, A_c])
        b_eq = np.r_[-h[:6], b_c]

        # ---- tareas (coste) ------------------------------------------------
        H = self.eps * np.eye(self.n)
        g = np.zeros(self.n)

        def add_task(J, y, w):
            """w * || J a - y ||^2  (J sobre las primeras nv columnas)."""
            A = np.zeros((J.shape[0], self.n))
            A[:, :self.nv] = J
            H[:] += w * (A.T @ A)
            g[:] += -w * (A.T @ np.asarray(y, float))

        # CoM
        if com_des is not None:
            p_ref, v_ref = (np.asarray(com_des[0], float), np.asarray(com_des[1], float))
            J_com = com_jac_native(model, data, q, self.mass)
            b_com = com_jdot_nu(model, data, self.data2, q, v, self.mass)
            c = ppin.com_position(model, data, q)
            a_ff = np.zeros(3) if a_com_ff is None else np.asarray(a_com_ff, float)
            a_des = (a_ff + self.kp_com * (p_ref - c)
                     + self.kd_com * (v_ref - J_com @ v))
            add_task(J_com, a_des - b_com, self.w_com)

        # Actitud de la base
        if orn_des is not None:
            JB = jac_native(model, data, self.fB)
            dJB = jdot_nu(model, data, self.data2, q, v, self.fB)
            _, R_now = ppin.frame_pose(data, self.fB)
            e_orn = ppin.orientation_error(np.asarray(orn_des, float), R_now)
            # orientation_error es la rotación que lleva R_now a R_des, por eso el signo es positivo.
            a_des = self.kp_orn * e_orn - self.kd_orn * (JB[3:6] @ v)
            add_task(JB[3:6], a_des - dJB[3:6], self.w_orn)

        # Postura (regulariza el espacio nulo de las piernas)
        qj = ppin.qj_from_q(model, q, self.ids)
        if posture is not None:
            q_post, mask = posture
            dq_post = (np.zeros(len(qj)) if posture_dq is None
                       else np.asarray(posture_dq, float))
            a_post = (self.kp_post * (np.asarray(q_post, float) - qj)
                      + self.kd_post * (dq_post - v[6:]))
            a_post = np.where(np.asarray(mask, bool), a_post, 0.0)
        else:
            a_post = np.zeros(len(qj))
        A_post = np.zeros((len(qj), self.nv))       # tarea sobre las 24 aceleraciones
        A_post[:, 6:] = np.eye(len(qj))             # de los joints (a[6:])
        add_task(A_post, a_post, self.w_post)

        # Par minimo:  tau(x) = M[6:] a + h[6:] - Jc.T[6:] f = A_tau x + h[6:]
        A_tau = np.zeros((len(self.ids), self.n))
        A_tau[:, :self.nv] = M[6:, :]
        A_tau[:, self.nv:] = -Jc.T[6:, :]
        h_a = h[6:]
        H += self.w_tau * (A_tau.T @ A_tau)
        g += self.w_tau * (A_tau.T @ h_a)

        # Fuerzas de contacto hacia el reparto nominal
        if f_nom is None:
            f_nom = np.array([0.0, 0.0, self.mass * G * 0.5, 0.0, 0.0, 0.0] * 2)
        A_f = np.zeros((12, self.n))
        A_f[:, self.nv:] = np.eye(12)
        H += self.w_f * (A_f.T @ A_f)
        g += -self.w_f * (A_f.T @ np.asarray(f_nom, float))

        # ---- desigualdades: cono de friccion + CoP + limite de par ---------
        C = np.zeros((self.n_in, self.n))
        u = np.zeros(self.n_in)
        x_lo, x_hi, y_lo, y_hi = self.box
        m = self.mu_xy
        for i in range(2):                       # i=0 izquierdo, i=1 derecho
            b = self.nv + 6 * i
            o = 8 * i
            # cono de friccion (piramide de 4 planos): |fx|,|fy| <= m*fz
            C[o + 0, b + 0], C[o + 0, b + 2] = 1.0, -m
            C[o + 1, b + 0], C[o + 1, b + 2] = -1.0, -m
            C[o + 2, b + 1], C[o + 2, b + 2] = 1.0, -m
            C[o + 3, b + 1], C[o + 3, b + 2] = -1.0, -m
            # CoP (en la suela, hs debajo del tobillo) dentro de la huella:
            #   x_lo <= (-ty - hs*fx)/fz <= x_hi ;  y_lo <= (tx - hs*fy)/fz <= y_hi
            hs = ALTURA_SUELA
            C[o + 4, b + 0], C[o + 5, b + 0] = hs, -hs
            C[o + 6, b + 1], C[o + 7, b + 1] = hs, -hs
            C[o + 4, b + 4], C[o + 4, b + 2] = 1.0, x_lo      #  ty + hs*fx + fz*x_lo <= 0
            C[o + 5, b + 4], C[o + 5, b + 2] = -1.0, -x_hi    # -ty - hs*fx - fz*x_hi <= 0
            C[o + 6, b + 3], C[o + 6, b + 2] = -1.0, y_lo     # -tx + hs*fy + fz*y_lo <= 0
            C[o + 7, b + 3], C[o + 7, b + 2] = 1.0, -y_hi     #  tx - hs*fy - fz*y_hi <= 0

        tl = self.tau_max if tau_max is None else tau_max
        tl = np.full(len(self.ids), float(tl)) if np.isscalar(tl) else np.asarray(tl, float)
        C[16:40, :] = A_tau                              #  tau <= +tl
        C[40:64, :] = -A_tau                             # -tau <= +tl
        u[16:40] = tl - h_a
        u[40:64] = tl + h_a

        # ---- caja: el pie en vuelo lleva f = 0 -----------------------------
        l_box = np.full(self.n, -1e9)
        u_box = np.full(self.n, 1e9)
        for i, on in enumerate(stance):
            if not on:
                b = self.nv + 6 * i
                l_box[b:b + 6] = 0.0
                u_box[b:b + 6] = 0.0

        # ---- escalado (leccion del MPC: sin normalizar, ProxQP sufre) ------
        nrm = np.linalg.norm(A_eq, axis=1)
        nrm[nrm < 1e-12] = 1.0
        A_eq = A_eq / nrm[:, None]
        b_eq = b_eq / nrm
        sc = np.abs(H).max()
        if sc > 0:
            H, g = H / sc, g / sc

        H = np.ascontiguousarray(0.5 * (H + H.T))
        g = np.ascontiguousarray(g)
        A_eq = np.ascontiguousarray(A_eq)
        b_eq = np.ascontiguousarray(b_eq)
        C = np.ascontiguousarray(C)
        u = np.ascontiguousarray(u)
        if not (np.isfinite(H).all() and np.isfinite(g).all()
                and np.isfinite(A_eq).all() and np.isfinite(b_eq).all()
                and np.isfinite(C).all() and np.isfinite(u).all()):
            return None
        try:
            self.qp.init(H, g, A_eq, b_eq, C, np.full(self.n_in, -1e9), u, l_box, u_box)
            self.qp.solve()
        except Exception:
            return None
        x = np.array(self.qp.results.x)
        if x.shape != (self.n,) or not np.isfinite(x).all():
            return None

        a = x[:self.nv]
        f = x[self.nv:]
        tau = A_tau @ x + h_a
        # residual de la dinamica no actuada (deberia ser ~0): M[:6]a + h[:6] - Jc.T[:6]f
        res_base = M[:6, :] @ a + h[:6] - Jc.T[:6, :] @ f
        out = dict(a=a, f=f, tau=tau, M=M, h=h, Jc=Jc, res_base=res_base,
                   cop_L=cop_from_wrench(f[0:6]), cop_R=cop_from_wrench(f[6:12]),
                   fz=f[2] + f[8],
                   mu_uso=float(np.hypot(f[0], f[1]) / max(self.mu * f[2], 1e-9)),
                   info=self.qp.results.info)
        self.last = out
        return out


# ---------------------------------------------------------------------------
# 5) Utilidades de barrido / reporte
# ---------------------------------------------------------------------------
