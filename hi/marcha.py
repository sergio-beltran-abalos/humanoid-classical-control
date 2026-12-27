"""
Generación de marcha con el péndulo invertido lineal (LIP) y el ZMP
(temas 6.4.5 y 6.6 del sílabo).

* Plan de pasos y referencia de ZMP
* Modelo LIP discreto con jerk como entrada (Kajita 2003, Wieber 2006)
* Control LQR con preview (Kajita) y MPC con restricciones de ZMP (ProxQP)
* Trayectorias de los pies (pie en vuelo)
"""
import numpy as np
import scipy.linalg
import proxsuite

G = 9.81


# ----------------------------------------------------------------------------
# Plan de pasos
# ----------------------------------------------------------------------------
class PlanPasos:
    def __init__(self, p_left0, p_right0, n_pasos=6, largo=0.06, T_ss=0.4, T_ds=0.1,
                 T_ini=1.0, T_fin=1.0, pie_inicial="r", largos=None, alturas=None, z0=0.0, laterales=None):
        """
        Plan de pasos en línea recta (eje x).
        - p_left0, p_right0: posiciones iniciales (x, y) de las plantas
        - n_pasos: número de pasos (alternando pies)
        - largo: distancia en x entre huellas consecutivas. Cada pie en vuelo aterriza a "largo"
          delante del pie de apoyo, salvo el último paso, que lo alinea con el de apoyo
          (se empieza y se termina con los pies juntos)
        - T_ss: tiempo de apoyo simple, T_ds: tiempo de doble apoyo
        - T_ini, T_fin: doble apoyo inicial y final
        - largos, alturas (opcional, para escaleras): avance de cada paso respecto al pie de apoyo
          y altura (z) a la que aterriza cada pie; z0 = altura inicial de las plantas
        - laterales (opcional): corrimiento en y de cada pie en vuelo respecto de su posición inicial
          (para acercarse de costado a un objetivo)
        Se generan "fases": cada fase es un dict con tipo ('ds' o 'ss'), tiempos, pie de apoyo,
        pie en vuelo y las posiciones de los pies.
        """
        self.T_ss, self.T_ds = T_ss, T_ds
        if largos is None:
            largos = [largo]*(n_pasos - 1) + [0.0]
        if alturas is None:
            alturas = [z0]*n_pasos
        pies = {"l": np.array(p_left0, dtype=float), "r": np.array(p_right0, dtype=float)}
        y0 = {k: v[1] for k, v in pies.items()}
        z = {"l": z0, "r": z0}
        self.fases = []
        t = 0.0
        self.fases.append(dict(tipo="ds", t0=t, t1=t + T_ini, pies={k: v.copy() for k, v in pies.items()}, z=dict(z)))
        t += T_ini
        vuelo = pie_inicial
        for i in range(n_pasos):
            apoyo = "l" if vuelo == "r" else "r"
            destino = pies[vuelo].copy()
            destino[0] = pies[apoyo][0] + largos[i]
            if laterales is not None:
                destino[1] = y0[vuelo] + laterales[i]
            self.fases.append(dict(tipo="ss", t0=t, t1=t + T_ss, apoyo=apoyo, vuelo=vuelo,
                                   inicio=pies[vuelo].copy(), destino=destino.copy(),
                                   z_inicio=z[vuelo], z_destino=alturas[i],
                                   pies={k: v.copy() for k, v in pies.items()}, z=dict(z)))
            t += T_ss
            pies[vuelo] = destino
            z[vuelo] = alturas[i]
            T = T_ds if i < n_pasos - 1 else T_fin
            self.fases.append(dict(tipo="ds", t0=t, t1=t + T, pies={k: v.copy() for k, v in pies.items()},
                                   z=dict(z), siguiente_apoyo=vuelo))
            t += T
            vuelo = apoyo
        self.T_total = t

    def fase(self, t):
        for f in self.fases:
            if t < f["t1"]:
                return f
        return self.fases[-1]

    def zmp_ref(self, t):
        """
        ZMP de referencia: en apoyo simple, centro del pie de apoyo; en doble apoyo, interpolación
        lineal entre el pie de apoyo anterior y el siguiente (en el doble apoyo inicial y final,
        transición suave desde/hacia el punto medio entre los pies).
        """
        f = self.fase(t)
        if f["tipo"] == "ss":
            return f["pies"][f["apoyo"]].copy()
        idx = self.fases.index(f)
        prev_ss = self.fases[idx - 1] if idx > 0 else None
        next_ss = self.fases[idx + 1] if idx + 1 < len(self.fases) else None
        centro = 0.5*(f["pies"]["l"] + f["pies"]["r"])
        a = (t - f["t0"])/(f["t1"] - f["t0"])
        if prev_ss is None:                         # doble apoyo inicial
            p0, p1 = centro, f["pies"][next_ss["apoyo"]]
            a = min(1.0, max(0.0, (a - 0.3)/0.6))   # espera y luego se desplaza
        elif next_ss is None:                       # doble apoyo final
            p0, p1 = f["pies"][prev_ss["apoyo"]], centro
            a = min(1.0, a/0.5)
        else:
            p0, p1 = f["pies"][prev_ss["apoyo"]], f["pies"][next_ss["apoyo"]]
        s = 0.5 - 0.5*np.cos(np.pi*a)               # transición suave
        return (1 - s)*p0 + s*p1

    def zmp_limites(self, t, medio_largo, medio_ancho):
        """
        Caja (en x e y) que contiene al polígono de soporte (rectángulos de las plantas reducidos).
        En doble apoyo se usa la caja que encierra ambos pies (aproximación conservadora en y solo
        si los pies están alineados en x).
        """
        f = self.fase(t)
        if f["tipo"] == "ss":
            c = f["pies"][f["apoyo"]]
            return c - [medio_largo, medio_ancho], c + [medio_largo, medio_ancho]
        pl, pr = f["pies"]["l"], f["pies"]["r"]
        lo = np.minimum(pl, pr) - [medio_largo, medio_ancho]
        hi = np.maximum(pl, pr) + [medio_largo, medio_ancho]
        return lo, hi

    def pies(self, t, altura=0.03):
        """
        Posiciones de ambos pies, sus velocidades y el contacto en el instante t.
        El pie en vuelo sigue un perfil de mínimo jerk en (x, y) y una campana en z:
            z(s) = altura * 64 s^3 (1 - s)^3   (máximo en s = 0.5, velocidad y aceleración nulas en los extremos)
        Si sube un escalón: primero sube (mínimo jerk en el primer 40 % del paso) y avanza después
        (último 80 %), para que la punta del pie no choque con el borde del escalón.
        """
        f = self.fase(t)
        pos = {k: np.r_[v, f["z"][k]] for k, v in f["pies"].items()}
        vel = {k: np.zeros(3) for k in pos}
        contacto = {"l": True, "r": True}
        if f["tipo"] == "ss":
            T = f["t1"] - f["t0"]
            s = (t - f["t0"])/T
            sm = 10*s**3 - 15*s**4 + 6*s**5
            dsm = (30*s**2 - 60*s**3 + 30*s**4)/T
            sw = f["vuelo"]
            d = f["destino"] - f["inicio"]
            z = altura*64*s**3*(1 - s)**3
            dz = altura*64*(3*s**2*(1 - s)**3 - 3*s**3*(1 - s)**2)/T
            h = f["z_destino"] - f["z_inicio"]
            if abs(h) > 1e-6:                           # escalón: subir y luego avanzar
                sz, dsz = minimo_jerk_01(s/0.4, 1/(0.4*T))
                z, dz = z + h*sz, dz + h*dsz
                sm, dsm = minimo_jerk_01((s - 0.2)/0.8, 1/(0.8*T))
            pos[sw] = np.r_[f["inicio"] + sm*d, f["z_inicio"] + z]
            vel[sw] = np.r_[dsm*d, dz]
            contacto[sw] = False
        return pos, vel, contacto


def minimo_jerk_01(s, ds_dt):
    """ Perfil de mínimo jerk de 0 a 1 (s se satura en [0, 1]) y su derivada temporal """
    if s <= 0 or s >= 1:
        return float(s >= 1), 0.0
    return 10*s**3 - 15*s**4 + 6*s**5, (30*s**2 - 60*s**3 + 30*s**4)*ds_dt


# ----------------------------------------------------------------------------
# Modelo LIP discreto (entrada: jerk)
# ----------------------------------------------------------------------------
def lip_discreto(dt, zc):
    """
    Estado x = [c, dc, ddc] (una dimensión), entrada u = dddc (jerk), salida ZMP p = c - zc/g ddc
        x_{k+1} = A x_k + B u_k ,   p_k = C x_k
    """
    A = np.array([[1, dt, dt**2/2],
                  [0, 1, dt],
                  [0, 0, 1]])
    B = np.array([[dt**3/6], [dt**2/2], [dt]])
    C = np.array([[1, 0, -zc/G]])
    return A, B, C


# ----------------------------------------------------------------------------
# Control LQR con preview (Kajita et al., 2003)
# ----------------------------------------------------------------------------
class PreviewControl:
    def __init__(self, dt, zc, N, Qe=1.0, R=1e-6):
        """
        Sistema aumentado con el error integrado de ZMP:
            X_k = [e_k ; Δx_k],  e_k = p_k - p_ref,k
        Costo:  J = sum Qe e_k^2 + R Δu_k^2
        Ley de control:
            u_k = -Gi sum e - Gx x_k - sum_{j=1}^{N} Gd_j p_ref,k+j
        Las ganancias se obtienen de la ecuación de Riccati discreta (LQR).
        """
        A, B, C = lip_discreto(dt, zc)
        self.A, self.B, self.C, self.N = A, B, C, N
        Bt = np.vstack([C @ B, B])
        It = np.array([[1.0], [0.0], [0.0], [0.0]])
        Ft = np.vstack([C @ A, A])
        At = np.hstack([It, Ft])
        Qt = np.zeros((4, 4)); Qt[0, 0] = Qe
        P = scipy.linalg.solve_discrete_are(At, Bt, Qt, np.array([[R]]))
        K = np.linalg.solve(R + Bt.T @ P @ Bt, Bt.T @ P @ At)
        self.Gi = K[0, 0]
        self.Gx = K[0, 1:]
        # Ganancias del preview
        Ac = At - Bt @ K
        Xp = -Ac.T @ P @ It
        Gd = np.zeros(N)
        Gd[0] = -self.Gi
        for j in range(1, N):
            Gd[j] = np.linalg.solve(R + Bt.T @ P @ Bt, Bt.T @ Xp).item()
            Xp = Ac.T @ Xp
        self.Gd = Gd

    def simular(self, zmp_ref, x0=None, perturbacion=None):
        """
        Simula el LIP en una dimensión con el control preview.
        zmp_ref: arreglo (n + N) con la referencia de ZMP (incluye el futuro)
        perturbacion: dict {k: dv} cambio instantáneo de velocidad del CdM en la muestra k
        """
        n = len(zmp_ref) - self.N
        x = np.zeros(3) if x0 is None else np.array(x0, dtype=float)
        sum_e = 0.0
        xs, ps, us = [], [], []
        for k in range(n):
            if perturbacion and k in perturbacion:
                x[1] += perturbacion[k]
            p = (self.C @ x).item()
            sum_e += p - zmp_ref[k]
            u = -self.Gi*sum_e - self.Gx @ x - self.Gd @ zmp_ref[k + 1:k + 1 + self.N]
            xs.append(x.copy()); ps.append(p); us.append(u)
            x = self.A @ x + self.B[:, 0]*u
        return np.array(xs), np.array(ps), np.array(us)


# ----------------------------------------------------------------------------
# MPC con restricciones de ZMP (Wieber, 2006)
# ----------------------------------------------------------------------------
class MPCZmp:
    def __init__(self, dt, zc, N, Q_jerk=1e-6, R_zmp=1.0, R_vel=0.0):
        """
        Predicción sobre el horizonte N (una dimensión):
            P = Pps x_k + Ppu U,   U = [u_k, ..., u_{k+N-1}]  (jerk)
        QP en cada instante:
            min_U  Q/2 ||U||^2 + R/2 ||P - P_ref||^2
            s.a.   P_min <= Pps x_k + Ppu U <= P_max
        """
        A, B, C = lip_discreto(dt, zc)
        self.A, self.B, self.C, self.N = A, B, C, N
        Pps = np.zeros((N, 3))
        Ppu = np.zeros((N, N))
        Pvs = np.zeros((N, 3))
        Pvu = np.zeros((N, N))
        Ak = np.eye(3)
        for i in range(N):
            Ak = A @ Ak                       # A^{i+1}
            Pps[i] = (C @ Ak)[0]
            Pvs[i] = Ak[1]
            for j in range(i + 1):
                Aij = np.linalg.matrix_power(A, i - j)
                Ppu[i, j] = (C @ Aij @ B).item()
                Pvu[i, j] = (Aij @ B)[1, 0]
        self.Pps, self.Ppu, self.Pvs, self.Pvu = Pps, Ppu, Pvs, Pvu
        self.H = Q_jerk*np.eye(N) + R_zmp*Ppu.T @ Ppu + R_vel*Pvu.T @ Pvu
        self.R_zmp, self.R_vel = R_zmp, R_vel
        self.qp = None

    def resolver(self, x, p_ref, p_min=None, p_max=None, v_ref=None):
        """
        Resuelve el QP del MPC y retorna el primer jerk u_k y la predicción de ZMP
        """
        N = self.N
        g = self.R_zmp*self.Ppu.T @ (self.Pps @ x - p_ref)
        if self.R_vel > 0 and v_ref is not None:
            g += self.R_vel*self.Pvu.T @ (self.Pvs @ x - v_ref)
        if p_min is None:
            U = np.linalg.solve(self.H, -g)
        else:
            l = p_min - self.Pps @ x
            u = p_max - self.Pps @ x
            if self.qp is None:
                self.qp = proxsuite.proxqp.dense.QP(N, 0, N)
                self.qp.settings.eps_abs = 1e-8
                self.qp.settings.eps_rel = 0.0
                self.qp.settings.verbose = False
                self.qp.init(self.H, g, None, None, self.Ppu, l, u)
            else:
                self.qp.update(g=g, l=l, u=u)
            self.qp.solve()
            U = np.asarray(self.qp.results.x).copy()
        return U[0], self.Pps @ x + self.Ppu @ U

    def simular(self, zmp_ref, zmp_min=None, zmp_max=None, x0=None, perturbacion=None):
        """
        Simula el LIP en una dimensión con el MPC (los arreglos incluyen N muestras futuras)
        """
        n = len(zmp_ref) - self.N
        x = np.zeros(3) if x0 is None else np.array(x0, dtype=float)
        xs, ps, us = [], [], []
        for k in range(n):
            if perturbacion and k in perturbacion:
                x[1] += perturbacion[k]
            sl = slice(k + 1, k + 1 + self.N)
            if zmp_min is None:
                u, _ = self.resolver(x, zmp_ref[sl])
            else:
                u, _ = self.resolver(x, zmp_ref[sl], zmp_min[sl], zmp_max[sl])
            xs.append(x.copy()); ps.append((self.C @ x).item()); us.append(u)
            x = self.A @ x + self.B[:, 0]*u
        return np.array(xs), np.array(ps), np.array(us)
