"""
Optimización de trayectorias de cuerpo completo para la patada (clase 08).

Modelo: el humanoide en apoyo simple sobre un pie, con los brazos bloqueados en la postura
nominal (13 articulaciones: piernas + torso, base flotante -> nq = 20, nv = 19). El pie de
apoyo es un contacto rígido (6 restricciones), y la dinámica de cuerpo completo es

    M(q) a + h(q, v) = S^T tau + J_c(q)^T lambda          (lambda: llave del contacto)
    J_c(q) v_{k+1} = 0                                    (el pie de apoyo no se mueve)
    v_{k+1} = v_k + a_k dt,   q_{k+1} = q_k (+) v_{k+1} dt  (Euler semi-implícito)

El contacto es físicamente posible si la fuerza normal es positiva, la fuerza tangencial
cumple la fricción y el CoP (-m_y/f_z, m_x/f_z) cae dentro de la planta del pie.

  - optimizar_patada: transcripción directa (notebook 08-1) con CasADi + IPOPT. Todas las
    restricciones son duras (contacto, CoP, fricción, torques, golpe a la pelota).
  - tvlqr: TV-LQR alrededor de esa trayectoria (notebook 08-6).
  - ilqr: iLQR (sílabo 6.7.4) sobre la misma dinámica discreta y el mismo costo; las
    restricciones entran como penalizaciones. Entrega las ganancias K_k de realimentación.
"""
import time

import casadi as ca
import numpy as np
import pinocchio as pin
import pinocchio.casadi as cpin

from .config import URDF_PATH, FOOT_LINKS, SOLE_FRAMES, SOLE_OFFSET, FOOT_X, FOOT_Y, \
    postura_nominal

G = 9.81


def error_rot(R, R_d):
    """3 componentes del error de orientación (válido cerca de R = R_d)."""
    E = R_d.T @ R
    return 0.5 * ca.vertcat(E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1])


def _triu_sim(M):
    """crba de Pinocchio llena solo el triángulo superior: se completa la simetría."""
    U = ca.triu(M)
    return U + U.T - ca.diag(ca.diag(M))


class ModeloPatada:
    """Modelo reducido (brazos bloqueados) con funciones simbólicas de CasADi."""

    def __init__(self, motor_names, apoyo="L", z_punta=0.03):
        self.apoyo, self.libre = apoyo, ("R" if apoyo == "L" else "L")
        full = pin.buildModelFromUrdf(URDF_PATH, pin.JointModelFreeFlyer())
        for pie, link in FOOT_LINKS.items():
            fid = full.getFrameId(link)
            full.addFrame(pin.Frame(SOLE_FRAMES[pie], full.frames[fid].parentJoint, fid,
                                    full.frames[fid].placement * pin.SE3(np.eye(3), SOLE_OFFSET),
                                    pin.FrameType.OP_FRAME))
        self.motor_names = list(motor_names)
        self.qa_nom = postura_nominal(self.motor_names)
        q_full = pin.neutral(full)
        for n, v in zip(self.motor_names, self.qa_nom):
            q_full[full.idx_qs[full.getJointId(n)]] = v
        bloq = [full.getJointId(n) for n in self.motor_names if "arm" in n or "elbow" in n]
        self.model = pin.buildReducedModel(full, bloq, q_full)
        self.data = self.model.createData()
        m = self.model
        self.nq, self.nv, self.nu = m.nq, m.nv, m.nv - 6
        self.masa = pin.computeTotalMass(m)

        # Articulaciones del modelo reducido <-> motores de PyBullet
        self.nombres = [m.names[j] for j in range(2, m.njoints)]
        self.idx_motor = np.array([self.motor_names.index(n) for n in self.nombres])
        self.idx_bloq = np.array([i for i, n in enumerate(self.motor_names)
                                  if n not in self.nombres])
        self.q_min = m.lowerPositionLimit[7:].copy()
        self.q_max = m.upperPositionLimit[7:].copy()
        tau_max = {n: (18.0 if "ankle" in n else 80.0) for n in self.nombres}
        self.tau_max = np.array([tau_max[n] for n in self.nombres])

        self.fid_apoyo = m.getFrameId(SOLE_FRAMES[self.apoyo])
        self.fid_libre = m.getFrameId(SOLE_FRAMES[self.libre])
        self.p_punta = np.array([FOOT_X[1], 0.0, z_punta])   # punto de golpe (planta)

        # --------------------------------------------------- funciones simbólicas
        cm = cpin.Model(m)
        cd = cm.createData()
        q = ca.SX.sym("q", self.nq)
        v = ca.SX.sym("v", self.nv)
        a = ca.SX.sym("a", self.nv)
        dv = ca.SX.sym("dv", self.nv)
        self.f_rnea = ca.Function("rnea", [q, v, a], [cpin.rnea(cm, cd, q, v, a)])
        self.f_M = ca.Function("M", [q], [_triu_sim(cpin.crba(cm, cd, q))])
        cpin.framesForwardKinematics(cm, cd, q)
        cpin.computeJointJacobians(cm, cd, q)
        Ja = cpin.getFrameJacobian(cm, cd, self.fid_apoyo, pin.LOCAL)
        self.f_Jc = ca.Function("Jc", [q], [Ja])
        oMs, oMl = cd.oMf[self.fid_apoyo], cd.oMf[self.fid_libre]
        com = cpin.centerOfMass(cm, cd, q)
        self.f_poses = ca.Function("poses", [q], [oMs.translation, oMs.rotation,
                                                  oMl.translation, oMl.rotation, com])
        punta = oMl.translation + oMl.rotation @ self.p_punta
        Jl = cpin.getFrameJacobian(cm, cd, self.fid_libre, pin.LOCAL_WORLD_ALIGNED)
        tw = Jl @ v
        v_punta = tw[:3] + ca.cross(tw[3:], oMl.rotation @ self.p_punta)
        self.f_punta = ca.Function("punta", [q, v], [punta, v_punta])
        talon = oMl.translation + oMl.rotation @ np.array([FOOT_X[0], 0, 0])
        dedos = oMl.translation + oMl.rotation @ np.array([FOOT_X[1], 0, 0])
        self.f_bordes = ca.Function("bordes", [q], [talon, dedos])
        self.f_int = ca.Function("integrar", [q, dv], [cpin.integrate(cm, q, dv)])
        q2 = ca.SX.sym("q2", self.nq)
        self.f_dif = ca.Function("diferencia", [q, q2], [cpin.difference(cm, q, q2)])
        self.f_base_R = ca.Function("R_base", [q], [cd.oMi[1].rotation])

    # ------------------------------------------------------------ utilidades
    def q_de_pybullet(self, xb, quat_b, qa):
        q = np.zeros(self.nq)
        q[:3], q[3:7] = xb, np.asarray(quat_b) / np.linalg.norm(quat_b)
        q[7:] = np.asarray(qa)[self.idx_motor]
        return q

    def v_de_pybullet(self, q, vb, wb, dqa):
        """Velocidad de Pinocchio (base en el marco local) desde la medición de PyBullet."""
        R = np.array(self.f_base_R(q))
        return np.r_[R.T @ vb, R.T @ wb, np.asarray(dqa)[self.idx_motor]]

    def qa_completo(self, q):
        """Ángulos de los 23 motores (brazos en la postura nominal)."""
        qa = self.qa_nom.copy()
        qa[self.idx_motor] = np.asarray(q)[7:]
        return qa

    def dinamica_discreta(self, dt):
        """
        x_{k+1} = F(x_k, tau_k) con el contacto rígido (sistema KKT), en MX para poder
        derivarla: devuelve (q+, v+, lambda).
        """
        q = ca.MX.sym("q", self.nq)
        v = ca.MX.sym("v", self.nv)
        u = ca.MX.sym("u", self.nu)
        M = self.f_M(q)
        h = self.f_rnea(q, v, ca.MX.zeros(self.nv))
        J = self.f_Jc(q)
        St_u = ca.vertcat(ca.MX.zeros(6), u)
        K = ca.blockcat([[M, -J.T], [J, ca.MX.zeros(6, 6)]])
        sol = ca.solve(K, ca.vertcat(St_u - h, -J @ v / dt))
        a, lam = sol[:self.nv], sol[self.nv:]
        v1 = v + a * dt
        q1 = self.f_int(q, v1 * dt)
        return ca.Function("F", [q, v, u], [q1, v1, lam])


# ============================================================================
# Postura estática en un pie (estado inicial y final de la patada)
# ============================================================================
def postura_un_pie(mod, pies, altura=0.03, adelante_com=0.025, q_guess=None):
    """
    IK estática: pie de apoyo en su lugar, pie libre levantado 'altura', CoM sobre el centro
    del pie de apoyo y torques de gravedad compatibles con el contacto.
    """
    p_s, R_s = pies[mod.apoyo]
    p_l, R_l = pies[mod.libre]
    opti = ca.Opti()
    q = opti.variable(mod.nq)
    ps, Rs, pl, Rl, com = mod.f_poses(q)
    opti.subject_to(ps == p_s)
    opti.subject_to(error_rot(Rs, R_s) == 0)
    opti.subject_to(pl == p_l + np.array([0, 0, altura]))
    opti.subject_to(error_rot(Rl, R_l) == 0)
    centro = p_s + R_s @ np.array([adelante_com, 0, 0])
    opti.subject_to(com[:2] == centro[:2])
    opti.subject_to(ca.sumsqr(q[3:7]) == 1)
    opti.subject_to(opti.bounded(mod.q_min, q[7:], mod.q_max))
    qj_nom = mod.qa_nom[mod.idx_motor]
    opti.minimize(ca.sumsqr(q[7:] - qj_nom) + 10 * ca.sumsqr(q[3:6]))
    if q_guess is None:
        q_guess = np.r_[0, 0, 0.73, 0, 0, 0, 1, qj_nom]
    opti.set_initial(q, q_guess)
    opti.solver("ipopt", {"expand": True, "print_time": False},
                {"print_level": 0, "tol": 1e-10, "max_iter": 500})
    sol = opti.solve()
    return np.asarray(sol.value(q)).ravel()


# ============================================================================
# Transcripción directa de la patada (CasADi + IPOPT)
# ============================================================================
def optimizar_patada(mod, q0, p_contacto, direccion, v_golpe, T=1.2, N=60, t_golpe=0.66,
                     margen=(0.02, 0.01), mu=0.6, w_tau=1.0, w_post=0.5, w_acc=1e-3,
                     verbose=False, q_guess=None, v_guess=None, u_guess=None):
    """
    Minimiza el esfuerzo  sum dt (|tau/tau_max|^2 + ...)  sujeto a la dinámica con contacto,
    al golpe (en t_golpe la punta del pie libre está en p_contacto y avanza en 'direccion' a
    v_golpe m/s o más) y a volver quieto a la postura inicial al final.
    """
    dt = T / N
    k_golpe = int(round(t_golpe / dt))
    nq, nv, nu = mod.nq, mod.nv, mod.nu
    direccion = np.asarray(direccion, float) / np.linalg.norm(direccion)
    ps0, Rs0, pl0, Rl0, _ = [np.array(x) for x in mod.f_poses(q0)]
    qj0 = q0[7:]

    opti = ca.Opti()
    Q = opti.variable(nq, N + 1)
    V = opti.variable(nv, N + 1)
    U = opti.variable(nu, N)
    L = opti.variable(6, N)

    opti.subject_to(Q[:, 0] == q0)
    opti.subject_to(V[:, 0] == 0)
    opti.subject_to(V[:, 1] == 0)             # empieza quieto (equilibrio estático)
    costo = 0
    x_lo, x_hi = FOOT_X[0] + margen[0], FOOT_X[1] - margen[0]
    y_lo, y_hi = FOOT_Y[0] + margen[1], FOOT_Y[1] - margen[1]
    for k in range(N):
        qk, vk, vk1, uk, lk = Q[:, k], V[:, k], V[:, k + 1], U[:, k], L[:, k]
        ak = (vk1 - vk) / dt
        Jk = mod.f_Jc(qk)
        # Dinámica de cuerpo completo con contacto (dinámica inversa)
        opti.subject_to(mod.f_rnea(qk, vk, ak) == ca.vertcat(np.zeros(6), uk) + Jk.T @ lk)
        opti.subject_to(Jk @ vk1 == 0)
        opti.subject_to(Q[:, k + 1] == mod.f_int(qk, vk1 * dt))
        # Contacto: normal, fricción, CoP dentro del pie (reducido) y momento de giro
        fx, fy, fz, mx, my, mz = [lk[i] for i in range(6)]
        opti.subject_to(fz >= 0.2 * mod.masa * G)
        opti.subject_to(opti.bounded(-mu * fz, fx, mu * fz))
        opti.subject_to(opti.bounded(-mu * fz, fy, mu * fz))
        opti.subject_to(opti.bounded(x_lo * fz, -my, x_hi * fz))
        opti.subject_to(opti.bounded(y_lo * fz, mx, y_hi * fz))
        opti.subject_to(opti.bounded(-0.02 * fz, mz, 0.02 * fz))
        opti.subject_to(opti.bounded(-mod.tau_max, uk, mod.tau_max))
        costo += dt * (w_tau * ca.sumsqr(uk / mod.tau_max) + w_acc * ca.sumsqr(ak[6:])
                       + w_post * ca.sumsqr(qk[7:] - qj0))
    for k in range(1, N + 1):
        qk = Q[:, k]
        _, _, pl, Rl, _ = mod.f_poses(qk)
        talon, dedos = mod.f_bordes(qk)
        opti.subject_to(opti.bounded(mod.q_min, qk[7:], mod.q_max))
        opti.subject_to(opti.bounded(-10, V[6:, k], 10))   # límite del URDF: 10.47 rad/s
        # El pie libre no toca el piso ni choca con la pierna de apoyo
        opti.subject_to(pl[2] >= 0.012)
        opti.subject_to(talon[2] >= 0.006)
        opti.subject_to(dedos[2] >= 0.006)
        lado = np.sign(pl0[1] - ps0[1])
        opti.subject_to(lado * (pl[1] - ps0[1]) >= 0.10)
        # El pie libre se mantiene plano en roll y sin girar en yaw (costo suave)
        costo += 0.5 * dt * (ca.sumsqr(Rl[2, 1]) + ca.sumsqr(Rl[1, 0]))
    # Golpe
    punta, v_punta = mod.f_punta(Q[:, k_golpe], V[:, k_golpe])
    opti.subject_to(punta == p_contacto)
    opti.subject_to(ca.dot(v_punta, direccion) >= v_golpe)
    lateral = v_punta - ca.dot(v_punta, direccion) * direccion
    opti.subject_to(opti.bounded(-0.15, lateral, 0.15))
    # Final: quieto, pie libre donde empezó y CoM sobre el pie de apoyo
    _, _, plN, RlN, comN = mod.f_poses(Q[:, N])
    opti.subject_to(V[:, N] == 0)
    opti.subject_to(plN == pl0)
    opti.subject_to(error_rot(RlN, Rl0) == 0)
    opti.minimize(costo)

    # Estimación inicial: postura quieta con los torques de gravedad
    if q_guess is None:
        q_guess = np.repeat(q0[:, None], N + 1, axis=1)
        v_guess = np.zeros((nv, N + 1))
        lam0, tau0 = torques_estaticos(mod, q0)
        u_guess = np.repeat(tau0[:, None], N, axis=1)
    opti.set_initial(Q, q_guess)
    opti.set_initial(V, v_guess)
    opti.set_initial(U, u_guess)
    opti.set_initial(L, np.repeat(torques_estaticos(mod, q0)[0][:, None], N, axis=1))
    opti.solver("ipopt", {"expand": True, "print_time": False},
                {"print_level": 5 if verbose else 0, "tol": 1e-6, "max_iter": 3000,
                 "mu_strategy": "adaptive"})
    t0 = time.time()
    try:
        sol = opti.solve()
        ok, val = True, sol.value
    except RuntimeError:
        ok, val = False, opti.debug.value
    t_sol = time.time() - t0
    stats = opti.stats()
    res = dict(ok=ok, estado=stats["return_status"], iter=stats["iter_count"], t_sol=t_sol,
               Q=np.asarray(val(Q)), V=np.asarray(val(V)), U=np.asarray(val(U)),
               L=np.asarray(val(L)), costo=float(val(costo)), dt=dt, N=N, T=T,
               k_golpe=k_golpe, t=np.linspace(0, T, N + 1))
    it = stats.get("iterations", {})
    res["historia"] = np.asarray(it.get("obj", []), float)      # costo en cada iteración
    res["inf_pr"] = np.asarray(it.get("inf_pr", []), float)     # violación de restricciones
    return res


def evaluar_patada(mod, res, q0, p_contacto, direccion, v_golpe, mu=0.6, w_tau=1.0,
                   w_post=0.5, w_acc=1e-3):
    """
    Métricas comunes para comparar métodos sobre la misma trayectoria discreta
    (Q, V, U): costo, defecto de la dinámica, márgenes del contacto, golpe y final.
    """
    Q, V, U = res["Q"], res["V"], res["U"]
    N = U.shape[1]
    dt = float(res["t"][1] - res["t"][0])
    k_g = int(round(0.66 / dt)) if "k_golpe" not in res else int(res["k_golpe"])
    F = mod.dinamica_discreta(dt)
    _, _, pl0, Rl0, _ = [np.array(x) for x in mod.f_poses(q0)]
    qj0 = q0[7:]
    mg = mod.masa * G
    J = 0.0
    defecto = 0.0
    fz_min, fric, mz_rel, cop_margen = np.inf, 0.0, 0.0, np.inf
    L = np.zeros((6, N))
    for k in range(N):
        q1, v1, lam = [np.array(x).ravel() for x in F(Q[:, k], V[:, k], U[:, k])]
        defecto = max(defecto, np.abs(np.array(mod.f_dif(Q[:, k + 1], q1)).ravel()).max(),
                      np.abs(V[:, k + 1] - v1).max())
        L[:, k] = lam
        a = (V[:, k + 1] - V[:, k]) / dt
        J += dt * (w_tau * np.sum((U[:, k] / mod.tau_max) ** 2) + w_acc * np.sum(a[6:] ** 2)
                   + w_post * np.sum((Q[7:, k] - qj0) ** 2))
        fx, fy, fz, mx, my, mz = lam
        fz_min = min(fz_min, fz / mg)
        fric = max(fric, max(abs(fx), abs(fy)) / (mu * fz))
        mz_rel = max(mz_rel, abs(mz) / fz)
        cx, cy = -my / fz, mx / fz
        cop_margen = min(cop_margen, cx - FOOT_X[0], FOOT_X[1] - cx, cy - FOOT_Y[0],
                         FOOT_Y[1] - cy)
    for k in range(1, N + 1):
        Rl = np.array(mod.f_poses(Q[:, k])[3])
        J += 0.5 * dt * (Rl[2, 1] ** 2 + Rl[1, 0] ** 2)
    punta, vp = [np.array(x).ravel() for x in mod.f_punta(Q[:, k_g], V[:, k_g])]
    d = np.asarray(direccion, float) / np.linalg.norm(direccion)
    _, _, plN, RlN, _ = [np.array(x) for x in mod.f_poses(Q[:, N])]
    viol_q = max(0.0, np.max(mod.q_min[:, None] - Q[7:]), np.max(Q[7:] - mod.q_max[:, None]))
    return dict(costo=J, defecto=defecto, fz_min=fz_min, friccion=fric, mz=mz_rel,
                cop_margen=cop_margen, tau_rel=float(np.max(np.abs(U).T / mod.tau_max)),
                viol_q=viol_q, err_golpe=float(np.linalg.norm(punta - p_contacto)),
                v_golpe=float(vp @ d), v_falta=max(0.0, v_golpe - float(vp @ d)),
                v_final=float(np.abs(V[:, N]).max()),
                err_final=float(np.linalg.norm(plN.ravel() - pl0.ravel())), L=L)


def torques_estaticos(mod, q):
    """Llave del contacto y torques que sostienen la postura q quieta (v = a = 0)."""
    tau_g = np.array(mod.f_rnea(q, np.zeros(mod.nv), np.zeros(mod.nv))).ravel()
    J = np.array(mod.f_Jc(q))
    lam = np.linalg.solve(J[:, :6].T, tau_g[:6])
    tau = tau_g[6:] - J[:, 6:].T @ lam
    return lam, tau


# ============================================================================
# Linealización y TV-LQR (notebook 08-6)
# ============================================================================
def funcion_AB(mod, dt):
    """
    Linealización discreta alrededor de la referencia, en coordenadas del espacio tangente
    (la base tiene un cuaternión):  dx = [q_ref (-) q ; v - v_ref]  (2 nv),  du = tau - tau_ref.
    Devuelve una función (q_k, v_k, u_k, q_{k+1}, v_{k+1}) -> (A_k, B_k).
    """
    F = mod.dinamica_discreta(dt)
    nq, nv, nu = mod.nq, mod.nv, mod.nu
    dq, dv, du = ca.MX.sym("dq", nv), ca.MX.sym("dv", nv), ca.MX.sym("du", nu)
    qr, vr, ur = ca.MX.sym("qr", nq), ca.MX.sym("vr", nv), ca.MX.sym("ur", nu)
    qr1, vr1 = ca.MX.sym("qr1", nq), ca.MX.sym("vr1", nv)
    q1, v1, _ = F(mod.f_int(qr, dq), vr + dv, ur + du)
    x1 = ca.vertcat(mod.f_dif(qr1, q1), v1 - vr1)
    x = ca.vertcat(dq, dv)
    A = ca.jacobian(x1, x)
    B = ca.jacobian(x1, du)
    f = ca.Function("AB_", [dq, dv, du, qr, vr, ur, qr1, vr1], [A, B])
    z_x, z_u = np.zeros(nv), np.zeros(nu)

    def AB(q, v, u, q1_, v1_):
        A_, B_ = f(z_x, z_x, z_u, q, v, u, q1_, v1_)
        return np.array(A_), np.array(B_)
    return AB, F


def referencia_fina(mod, res, n_sub):
    """
    Divide cada intervalo de la transcripción en n_sub pasos de control: q se interpola en
    el espacio tangente, v linealmente y el torque se mantiene (ZOH).
    """
    Q, V, U = res["Q"], res["V"], res["U"]
    N = U.shape[1]
    Qf, Vf, Uf = [], [], []
    for k in range(N):
        dqk = np.array(mod.f_dif(Q[:, k], Q[:, k + 1])).ravel()
        for j in range(n_sub):
            s = j / n_sub
            Qf.append(np.array(mod.f_int(Q[:, k], s * dqk)).ravel())
            Vf.append((1 - s) * V[:, k] + s * V[:, k + 1])
            Uf.append(U[:, k])
    Qf.append(Q[:, N]); Vf.append(V[:, N])
    return np.array(Qf).T, np.array(Vf).T, np.array(Uf).T


def tvlqr(AB, Qr, Vr, Ur, Qx, Ru, P_N=None):
    """
    Recursión de Riccati hacia atrás (notebook 08-6):
        K_k = (R + B^T P B)^-1 B^T P A,   P <- Q + A^T P A - A^T P B K_k
    """
    N = Ur.shape[1]
    nx = Qx.shape[0]
    P = Qx.copy() * 10 if P_N is None else P_N.copy()
    K = np.zeros((N, Ur.shape[0], nx))
    for k in range(N - 1, -1, -1):
        A, B = AB(Qr[:, k], Vr[:, k], Ur[:, k], Qr[:, k + 1], Vr[:, k + 1])
        S = Ru + B.T @ P @ B
        K[k] = np.linalg.solve(S, B.T @ P @ A)
        P = Qx + A.T @ P @ A - (A.T @ P @ B) @ K[k]
        P = 0.5 * (P + P.T)
    return K
