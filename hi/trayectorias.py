"""
Optimización de trayectorias (sílabo 6.7).

1) Salto (en el lugar o hacia adelante) con modelos simplificados (sílabo 6.4.5; notas 07):
   Fases de duración fija: apoyo (agacharse e impulsarse) -> vuelo -> aterrizaje.
   a) Vertical, masa puntual:     m z'' = f_z - m g        (f_z = 0 en el vuelo)
   b) Horizontal, péndulo invertido de altura variable (VHIP, notas 07 sección 5.2):
                                  x'' = w(t)^2 (x - p),    w(t)^2 = f_z / (m z)
      con p = CdP (dentro del pie) y w(t) conocido del paso a). En el vuelo w = 0.
   Cada problema es lineal y se transcribe de dos formas (transcripción directa, 6.7.1):
     - colocación directa (6.7.3), regla trapezoidal: variables = estados y controles en cada
       nodo; la dinámica es una restricción de igualdad entre nodos consecutivos;
     - shooting directo simple (6.7.2): variables = solo los controles; los estados se obtienen
       integrando la dinámica desde el estado inicial (funciones afines de los controles).
   Ambas dan el mismo QP (ProxQP) y la misma solución; cambia el tamaño y la estructura.
"""
import numpy as np
import pinocchio as pin
import proxsuite

G = 9.81


# ----------------------------------------------------------------------------
# Transcripción de un sistema lineal  dx/dt = A_k x + B_k u + d_k  (estado 2, control 1)
# ----------------------------------------------------------------------------
def transcribir(A, B, d, dt, x0, xN, lo_x, hi_x, lo_u, hi_u, w_u, u_ref, w_du, metodo, fila_x=None, cota_x=None):
    """
    min  sum_k w_u[k] (u_k - u_ref[k])^2 + sum_k w_du[k] (u_k+1 - u_k)^2
    s.a. dinámica (trapezoidal), x_0 = x0, x_N = xN, lo_x <= x_k <= hi_x, lo_u <= u_k <= hi_u
         y, si se da, fila_x[k] . x_k <= cota_x[k]   (una restricción lineal del estado por nodo)
    A: (N+1, 2, 2), B: (N+1, 2), d: (N+1, 2), cotas por nodo.
    Devuelve (X (N+1, 2), U (N+1), número de variables).
    """
    n = len(A)
    # costo en u
    Hu = np.diag(w_u).astype(float)
    gu = -w_u*u_ref
    for k in range(n - 1):
        Hu[k:k + 2, k:k + 2] += w_du[k]*np.array([[1, -1], [-1, 1]])
    I = np.eye(2)
    if fila_x is None:
        fila_x, cota_x = np.zeros((n, 2)), np.ones(n)
    Fx = np.zeros((n, 2*n))                                   # fila_x[k] . x_k  como matriz sobre [x_0 ... x_N]
    for k in range(n):
        Fx[k, 2*k:2*k + 2] = fila_x[k]
    if metodo == "colocacion":
        nz = 3*n                                              # [x (2), u] por nodo
        ix, iu = (lambda k: 3*k), (lambda k: 3*k + 2)
        Aeq, beq = [], []
        for k in range(n - 1):                                # x+ - x - dt/2 (f_k + f_k+1) = 0
            fila = np.zeros((2, nz))
            fila[:, ix(k + 1):ix(k + 1) + 2] = I - dt/2*A[k + 1]
            fila[:, ix(k):ix(k) + 2] = -I - dt/2*A[k]
            fila[:, iu(k)] = -dt/2*B[k]
            fila[:, iu(k + 1)] = -dt/2*B[k + 1]
            Aeq.append(fila); beq.append(dt/2*(d[k] + d[k + 1]))
        for k, x in ((0, x0), (n - 1, xN)):
            fila = np.zeros((2, nz)); fila[:, ix(k):ix(k) + 2] = I
            Aeq.append(fila); beq.append(np.asarray(x, float))
        Sx, Su = np.zeros((2*n, nz)), np.zeros((n, nz))
        for k in range(n):
            Sx[2*k:2*k + 2, ix(k):ix(k) + 2] = I
            Su[k, iu(k)] = 1
        z = _qp(Su.T @ Hu @ Su + 1e-10*np.eye(nz), Su.T @ gu, np.vstack(Aeq), np.concatenate(beq),
                np.vstack([Sx, Su, Fx @ Sx]), np.r_[lo_x.ravel(), lo_u, np.full(n, -np.inf)],
                np.r_[hi_x.ravel(), hi_u, cota_x])
        Z = z.reshape(n, 3)
        return Z[:, :2], Z[:, 2], nz
    # shooting directo simple: x_k = Gam_k U + w_k
    Gam, w = np.zeros((2*n, n)), np.zeros(2*n)
    w[:2] = x0
    for k in range(n - 1):
        Minv = np.linalg.inv(I - dt/2*A[k + 1])
        Gam[2*k + 2:2*k + 4] = Minv @ (I + dt/2*A[k]) @ Gam[2*k:2*k + 2]
        Gam[2*k + 2:2*k + 4, k] += Minv @ (dt/2*B[k])
        Gam[2*k + 2:2*k + 4, k + 1] += Minv @ (dt/2*B[k + 1])
        w[2*k + 2:2*k + 4] = Minv @ ((I + dt/2*A[k]) @ w[2*k:2*k + 2] + dt/2*(d[k] + d[k + 1]))
    C = np.vstack([Gam[2:-2], np.eye(n), Fx @ Gam])
    U = _qp(Hu + 1e-10*np.eye(n), gu, Gam[-2:], np.asarray(xN, float) - w[-2:], C,
            np.r_[lo_x[1:-1].ravel() - w[2:-2], lo_u, np.full(n, -np.inf)],
            np.r_[hi_x[1:-1].ravel() - w[2:-2], hi_u, cota_x - Fx @ w])
    return (Gam @ U + w).reshape(n, 2), U, n


def _qp(H, g, A, b, C, l, u):
    qp = proxsuite.proxqp.dense.QP(H.shape[0], A.shape[0], C.shape[0], False)
    qp.settings.eps_abs = 1e-8
    qp.settings.max_iter = 20000
    qp.settings.eps_primal_inf = 1e-12            # que no declare infactible antes de tiempo
    qp.settings.eps_dual_inf = 1e-12
    qp.settings.verbose = False
    qp.init(H, g, A, b, C, np.nan_to_num(l, neginf=-1e20), np.nan_to_num(u, posinf=1e20))
    qp.solve()
    assert qp.results.info.status == proxsuite.proxqp.QPSolverOutput.PROXQP_SOLVED, qp.results.info.status
    return np.asarray(qp.results.x).copy()


# ----------------------------------------------------------------------------
# Salto hacia adelante
# ----------------------------------------------------------------------------
class PlanSalto:
    def __init__(self, masa, c0, x_pie, dx, T_apoyo=0.7, T_vuelo=0.08, T_aterrizaje=0.7, dt=0.01,
                 z_min=0.38, z_max=0.44, vz_lim=(0.41, 7.5, 0.433), pie=(-0.06, 0.07)):
        """
        masa; c0 = (x0, z0) CdM inicial; x_pie: x del centro de los pies al inicio;
        dx: avance (los pies aterrizan dx más adelante);
        z_min, z_max: alturas del CdM alcanzables por las piernas en el apoyo;
        vz_lim = (v0, k, z_ref): velocidad vertical máxima del CdM  vz <= 0.85 (v0 + k (z_ref - z)),
          ajustada con los límites de velocidad de los motores (5.5 rad/s): con las piernas
          dobladas el CdM puede subir más rápido que con las piernas casi rectas;
        pie: rango del CdP respecto del centro del pie [m] (talón, punta), con margen.
        """
        self.m, self.dt, self.dx = masa, dt, dx
        self.x0, self.z0, self.x_pie = c0[0], c0[1], x_pie
        n1, n2, n3 = (int(round(T/dt)) for T in (T_apoyo, T_vuelo, T_aterrizaje))
        self.N = n1 + n2 + n3
        self.t = dt*np.arange(self.N + 1)
        # fase de cada nodo: 0 apoyo, 1 vuelo, 2 aterrizaje
        self.fase = np.r_[np.zeros(n1 + 1), np.ones(n2 - 1), 2*np.ones(n3 + 1)].astype(int)
        self.t_despegue, self.t_contacto = n1*dt, (n1 + n2)*dt
        self.z_min, self.z_max, self.vz_lim, self.pie = z_min, z_max, vz_lim, pie

    def resolver(self, metodo="colocacion"):
        n, m, apoyo = self.N + 1, self.m, self.fase != 1
        uno = np.ones(n)
        # ---- a) vertical: x = [z, vz], u = f_z/(m g) (en pesos corporales: QP bien escalado) ----
        A = np.tile([[0.0, 1.0], [0.0, 0.0]], (n, 1, 1))
        B = np.tile([0.0, G], (n, 1))
        d = np.tile([0.0, -G], (n, 1))
        lo_x = np.where(apoyo[:, None], [self.z_min, -np.inf], -np.inf)
        hi_x = np.where(apoyo[:, None], [self.z_max, np.inf], np.inf)
        lo_u, hi_u = np.zeros(n), np.where(apoyo, 3.0, 0.0)
        w_du = 20.0*(apoyo[:-1] & apoyo[1:])
        v0, kv, zr = self.vz_lim                              # 0.85 k z + vz <= 0.85 (v0 + k zr)
        fila = np.where(apoyo[:, None], [0.85*kv, 1.0], 0.0)
        cota = np.where(apoyo, 0.85*(v0 + kv*zr), 1.0)
        Xz, fz, nv1 = transcribir(A, B, d, self.dt, [self.z0, 0], [self.z0, 0], lo_x, hi_x, lo_u, hi_u,
                                  apoyo*1.0, uno, w_du, metodo, fila, cota)
        fz = m*G*np.maximum(fz, 0.0)
        # ---- b) horizontal (VHIP): x = [x, vx], u = p (CdP) ----
        w2 = fz/(m*Xz[:, 0])
        A = np.zeros((n, 2, 2)); A[:, 0, 1] = 1.0; A[:, 1, 0] = w2
        B = np.zeros((n, 2)); B[:, 1] = -w2
        centro = self.x_pie + np.where(self.fase == 2, self.dx, 0.0)     # centro de los pies de cada fase
        lo_u = np.where(apoyo, centro + self.pie[0], -1e3)
        hi_u = np.where(apoyo, centro + self.pie[1], 1e3)
        lo_x, hi_x = np.full((n, 2), -np.inf), np.full((n, 2), np.inf)
        Xx, p, nv2 = transcribir(A, B, np.zeros((n, 2)), self.dt, [self.x0, 0], [self.x0 + self.dx, 0],
                                 lo_x, hi_x, lo_u, hi_u, 100.0*apoyo, centro, 1000.0*(apoyo[:-1] & apoyo[1:]), metodo)
        ddx = w2*(Xx[:, 0] - p)
        return dict(t=self.t, fase=self.fase, metodo=metodo, n_var=nv1 + nv2,
                    c=np.c_[Xx[:, 0], Xz[:, 0]], dc=np.c_[Xx[:, 1], Xz[:, 1]],
                    ddc=np.c_[ddx, fz/m - G], f=np.c_[m*ddx, fz], cdp=np.where(apoyo, p, np.nan))

    @staticmethod
    def interpolar(sol, t):
        """ CdM, velocidad, aceleración y fuerza (x, z) en el instante t (interpolación lineal) """
        k = int(np.clip(np.searchsorted(sol["t"], t) - 1, 0, len(sol["t"]) - 2))
        s = np.clip((t - sol["t"][k])/(sol["t"][k + 1] - sol["t"][k]), 0, 1)
        return [(1 - s)*sol[n][k] + s*sol[n][k + 1] for n in ("c", "dc", "ddc", "f")]


# ----------------------------------------------------------------------------
# 2) iLQR (sílabo 6.7.4) para el golpe de una pierna
# ----------------------------------------------------------------------------
class PiernaILQR:
    """
    Modelo de una pierna con la pelvis fija (las demás articulaciones bloqueadas):
        M(q) q'' + h(q, q') = tau,   q = [cadera pitch, rodilla, tobillo pitch]
    discretizado con Euler semi-implícito (dt). El iLQR minimiza
        J = sum_k [w_u |u_k|^2 + w_lim |exceso_k|^2 + w_piso |hundimiento_k|^2]
            + w_p |p(q_N) - p*|^2 + w_vel |J(q_N) q'_N - v*|^2
    (exceso = lo que q y q' se pasan de sus límites; hundimiento = cuánto bajan la punta o el
     talón de la altura mínima sobre el piso: restricciones suaves)
    (p: punto del pie que golpea, en el marco de la pelvis). Cada iteración: pasada hacia atrás
    (Riccati de la aproximación lineal-cuadrática, como un LQR variante en el tiempo) y pasada
    hacia adelante con búsqueda lineal. Devuelve la trayectoria (q, q', u) y las ganancias K_k
    de la realimentación local  u = u_k + K_k (x - x_k).
    """
    def __init__(self, urdf, articulaciones, q_resto, marco_padre, offset, suela=(), R_pelvis=np.eye(3), dt=0.01):
        """ offset: punto que golpea; suela: puntos de la planta (punta, talón) que no deben tocar el piso """
        modelo = pin.buildModelFromUrdf(urdf)                  # base fija en la pelvis
        bloquear = [modelo.getJointId(n) for n in modelo.names[1:] if n not in articulaciones]
        self.model = pin.buildReducedModel(modelo, bloquear, q_resto)
        fp = self.model.getFrameId(marco_padre)
        f = self.model.frames[fp]
        self.fid = self.model.addFrame(pin.Frame("punto_golpe", f.parentJoint, fp,
                                                 f.placement*pin.SE3(np.eye(3), np.asarray(offset)), pin.FrameType.OP_FRAME))
        self.suela = [self.model.addFrame(pin.Frame(f"suela_{i}", f.parentJoint, fp, f.placement*pin.SE3(np.eye(3), np.asarray(o)),
                                                    pin.FrameType.OP_FRAME)) for i, o in enumerate(suela)]
        self.z_min = -np.inf
        self.model.gravity.linear = R_pelvis.T @ np.array([0, 0, -G])
        self.data = self.model.createData()
        self.n, self.dt = self.model.nv, dt

    def punto(self, q, v=None):
        pin.forwardKinematics(self.model, self.data, q, np.zeros(self.n) if v is None else v)
        pin.updateFramePlacements(self.model, self.data)
        J = pin.computeFrameJacobian(self.model, self.data, q, self.fid, pin.LOCAL_WORLD_ALIGNED)[:3]
        return self.data.oMf[self.fid].translation.copy(), J

    def paso(self, x, u):
        """ x+ = f(x, u) y sus Jacobianos A = df/dx, B = df/du """
        n, dt = self.n, self.dt
        q, v = x[:n], x[n:]
        pin.computeABADerivatives(self.model, self.data, q, v, u)
        a = self.data.ddq.copy()
        Minv = pin.computeMinverse(self.model, self.data, q)
        Minv = np.triu(Minv) + np.triu(Minv, 1).T
        da_dq, da_dv = self.data.ddq_dq.copy(), self.data.ddq_dv.copy()
        v1 = v + dt*a
        I = np.eye(n)
        A = np.block([[I + dt**2*da_dq, dt*I + dt**2*da_dv], [dt*da_dq, I + dt*da_dv]])
        B = np.vstack([dt**2*Minv, dt*Minv])
        return np.r_[q + dt*v1, v1], A, B

    def hundimiento(self, q):
        """ Cuánto baja cada punto de la suela de z_min (0 si está más arriba) y sus Jacobianos en z """
        pin.framesForwardKinematics(self.model, self.data, q)
        pin.computeJointJacobians(self.model, self.data, q)
        r, Jz = [], []
        for fid in self.suela:
            r.append(max(self.z_min - self.data.oMf[fid].translation[2], 0.0))
            Jz.append(pin.getFrameJacobian(self.model, self.data, fid, pin.LOCAL_WORLD_ALIGNED)[2])
        return np.array(r), np.array(Jz)

    def resolver(self, q0, p_obj, v_obj, N, dq_max=5.0, q_lim=None, z_min=-np.inf, w_u=1e-3, w_lim=(1e2, 1e3, 1e4),
                 w_piso=(1e2, 1e3, 1e4), w_p=1e4, w_vel=1e2, iteraciones=60, U_inicial=None):
        """
        Empieza quieto en q0 y termina con el punto de golpe en p_obj a la velocidad v_obj.
        q_lim = (q_min, q_max) articulares; z_min: altura mínima de la suela en el marco de la pelvis
        (piso + margen). Los límites entran como costos (restricciones suaves) con pesos w_lim y w_piso
        que crecen por etapas (continuación: cada etapa parte de la solución de la anterior).
        U_inicial: torques de una solución anterior (arranque en caliente: solo la última etapa).
        Devuelve X, U y la historia [error de posición, error de velocidad] del golpe en cada iteración.
        """
        n = self.n
        self.z_min = z_min
        x0 = np.r_[q0, np.zeros(n)]
        g0 = pin.computeGeneralizedGravity(self.model, self.data, np.asarray(q0, float))
        U = np.tile(g0, (N, 1))                                # inicio: la pierna quieta (compensa la gravedad)
        if U_inicial is not None:
            U, w_lim, w_piso = U_inicial.copy(), w_lim[-1:], w_piso[-1:]
        X = self._simular(x0, U)
        historia = [self._errores(X[-1], p_obj, v_obj)]
        for wl, wp in zip(w_lim, w_piso):
            self.lim = dict(dq_max=dq_max, q_lim=q_lim, w_lim=wl, w_piso=wp)
            X, U = self._iterar(x0, X, U, p_obj, v_obj, w_u, w_p, w_vel, iteraciones, historia)
        return X, U, np.array(historia)

    def _errores(self, x, p_obj, v_obj):
        r, _ = self._residuo_final(x, p_obj, v_obj)
        return [np.linalg.norm(r[:3]), np.linalg.norm(r[3:])]

    def _iterar(self, x0, X, U, p_obj, v_obj, w_u, w_p, w_vel, iteraciones, historia):
        n, N = self.n, len(U)
        costo = self._costo(X, U, p_obj, v_obj, w_u, w_p, w_vel)
        mu = 1e-6
        for _ in range(iteraciones):
            # ---- pasada hacia atrás ----
            AB = [self.paso(X[k], U[k])[1:] for k in range(N)]
            Vx, Vxx = self._costo_final_derivadas(X[-1], p_obj, v_obj, w_p, w_vel)
            _, lx, lxx = self._costo_estado(X[-1])                # los límites también valen en el último nodo
            Vx, Vxx = Vx + lx, Vxx + lxx
            ks, Ks = np.zeros((N, n)), np.zeros((N, n, 2*n))
            for k in reversed(range(N)):
                A, B = AB[k]
                _, lx, lxx = self._costo_estado(X[k])
                Qx, Qu = lx + A.T @ Vx, 2*w_u*U[k] + B.T @ Vx
                Qxx = lxx + A.T @ Vxx @ A
                Quu = 2*w_u*np.eye(n) + B.T @ Vxx @ B + mu*np.eye(n)
                Qux = B.T @ Vxx @ A
                ks[k] = -np.linalg.solve(Quu, Qu)
                Ks[k] = -np.linalg.solve(Quu, Qux)
                Vx = Qx + Ks[k].T @ Quu @ ks[k] + Ks[k].T @ Qu + Qux.T @ ks[k]
                Vxx = Qxx + Ks[k].T @ Quu @ Ks[k] + Ks[k].T @ Qux + Qux.T @ Ks[k]
                Vxx = (Vxx + Vxx.T)/2
            # ---- pasada hacia adelante con búsqueda lineal ----
            for alfa in (1.0, 0.5, 0.25, 0.1, 0.03):
                Xn, Un = np.zeros_like(X), np.zeros_like(U)
                Xn[0] = x0
                for k in range(N):
                    Un[k] = U[k] + alfa*ks[k] + Ks[k] @ (Xn[k] - X[k])
                    Xn[k + 1] = self.paso(Xn[k], Un[k])[0]
                c = self._costo(Xn, Un, p_obj, v_obj, w_u, w_p, w_vel)
                if c < costo:
                    break
            if c >= costo:
                mu *= 10
                if mu > 1e3:
                    break
                continue
            mejora = costo - c
            X, U, costo, mu = Xn, Un, c, max(mu/10, 1e-8)
            historia.append(self._errores(X[-1], p_obj, v_obj))
            if mejora < 1e-7*costo:
                break
        self.K = Ks
        return X, U

    def _simular(self, x0, U):
        X = np.zeros((len(U) + 1, len(x0)))
        X[0] = x0
        for k in range(len(U)):
            X[k + 1] = self.paso(X[k], U[k])[0]
        return X

    def _residuo_final(self, x, p_obj, v_obj):
        n = self.n
        p, J = self.punto(x[:n])
        return np.r_[p - p_obj, J @ x[n:] - v_obj], J

    def _costo_estado(self, x):
        """ Costo de los límites en un nodo (lo que se pasa de cada límite, al cuadrado), gradiente y hessiano """
        n, L = self.n, self.lim
        q, v = x[:n], x[n:]
        e = np.zeros(2*n)                                      # exceso sobre los límites de q y q'
        e[n:] = np.sign(v)*np.maximum(np.abs(v) - L["dq_max"], 0)
        if L["q_lim"] is not None:
            e[:n] = np.minimum(q - L["q_lim"][0], 0) + np.maximum(q - L["q_lim"][1], 0)
        l = L["w_lim"]*e @ e
        lx = 2*L["w_lim"]*e
        lxx = np.diag(2*L["w_lim"]*(e != 0))
        if self.suela:
            r, Jz = self.hundimiento(q)
            l += L["w_piso"]*r @ r
            lx[:n] -= 2*L["w_piso"]*Jz.T @ r
            lxx[:n, :n] += 2*L["w_piso"]*Jz.T @ np.diag(r > 0) @ Jz
        return l, lx, lxx

    def _costo(self, X, U, p_obj, v_obj, w_u, w_p, w_vel):
        r, _ = self._residuo_final(X[-1], p_obj, v_obj)
        return (w_u*np.sum(U**2) + sum(self._costo_estado(x)[0] for x in X[1:])
                + w_p*r[:3] @ r[:3] + w_vel*r[3:] @ r[3:])

    def _costo_final_derivadas(self, x, p_obj, v_obj, w_p, w_vel):
        """ Gauss-Newton: gradiente R^T W r y hessiano R^T W R del costo final """
        n = self.n
        r, J = self._residuo_final(x, p_obj, v_obj)
        dJv = np.zeros((3, n))                                 # d(J v)/dq por diferencias finitas
        for i in range(n):
            dq = np.zeros(n); dq[i] = 1e-6
            dJv[:, i] = (self.punto(x[:n] + dq)[1] @ x[n:] - J @ x[n:])/1e-6
        R = np.block([[J, np.zeros((3, n))], [dJv, J]])
        W = np.diag(np.r_[w_p*np.ones(3), w_vel*np.ones(3)])
        return 2*R.T @ W @ r, 2*R.T @ W @ R
