"""
Generación de la caminata con el Péndulo Invertido Lineal (LIP) y control predictivo (MPC).

Sigue la sección 7.1 de las notas de la clase 07 ("Patrones de marcha usando LIP y MPC"):

  Estado por eje:   x = (x_cm, xdot_cm, xddot_cm)      entrada: jerk  u = xdddot_cm
  Discretización:   x_{k+1} = Ad x_k + Bd u_k,   ZMP: x_z = C x = x_cm - (z_c/g) xddot_cm
  Predicción:       Z = Pzs x_k + Pzu U,   Vcm = Pvs x_k + Pvu U,   Xcm = Pps x_k + Ppu U
  QP (ambos ejes):  min 1/2 (Z-Zref)' Qz (Z-Zref) + 1/2 (V-Vref)' Qv (V-Vref) + 1/2 U' R U
                    s.a. el ZMP predicho dentro de la región de soporte de cada instante:
                         H_j z_j <= d_j   (semiplanos del polígono de soporte)   ->  D U <= b
  Horizonte deslizante: se aplica solo el primer jerk y se vuelve a resolver.

El QP se resuelve con ProxQP (proxsuite), igual que el HQP de la clase 06.
"""

import numpy as np
import proxsuite


def matrices_lip(dt, z_c, g=9.81):
    """Modelo discreto del LIP con jerk constante en cada intervalo (Ad, Bd, C)."""
    Ad = np.array([[1.0, dt, dt**2 / 2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
    Bd = np.array([dt**3 / 6, dt**2 / 2, dt])
    C = np.array([1.0, 0.0, -z_c / g])
    return Ad, Bd, C


def matrices_prediccion(Ad, Bd, fila, N):
    """
    Ps (N x 3) y Pu (N x N) tales que  y_{k+1..k+N} = Ps x_k + Pu U  para la salida
    y = fila @ x (fila = C para el ZMP, [1,0,0] posición, [0,1,0] velocidad).
    """
    Ps = np.zeros((N, 3))
    Pu = np.zeros((N, N))
    A_j = np.eye(3)
    potencias = []  # Ad^0, Ad^1, ..., Ad^(N-1)
    for _ in range(N):
        potencias.append(A_j.copy())
        A_j = Ad @ A_j
    for j in range(N):  # fila j  <->  instante k + j + 1
        Ps[j] = fila @ (Ad @ potencias[j])
        for r in range(j + 1):
            Pu[j, r] = fila @ potencias[j - r] @ Bd
    return Ps, Pu


def semiplanos(poligono):
    """Polígono convexo antihorario -> (H, d) con  H z <= d  para los puntos interiores."""
    P = np.asarray(poligono, float)
    H, d = [], []
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        borde = b - a
        n_out = np.array([borde[1], -borde[0]]) / np.linalg.norm(borde)  # normal exterior
        H.append(n_out)
        d.append(n_out @ a)
    return np.array(H), np.array(d)


class MPCLIP:
    """MPC lineal del LIP en x e y (variables de decisión: U = (Ux, Uy), 2N jerks)."""

    def __init__(self, z_c, dt=0.05, N=32, q_z=1.0, q_v=0.0, r=1e-6, g=9.81, terminal=False):
        if terminal and N < 2:
            raise ValueError('La condición terminal requiere al menos dos entradas por eje')
        self.z_c, self.dt, self.N, self.g = z_c, dt, N, g
        self.terminal = bool(terminal)
        self.q_z, self.q_v, self.r = q_z, q_v, r
        self.Ad, self.Bd, self.C = matrices_lip(dt, z_c, g)
        self.Pzs, self.Pzu = matrices_prediccion(self.Ad, self.Bd, self.C, N)
        self.Pps, self.Ppu = matrices_prediccion(self.Ad, self.Bd, np.array([1.0, 0, 0]), N)
        self.Pvs, self.Pvu = matrices_prediccion(self.Ad, self.Bd, np.array([0, 1.0, 0]), N)
        omega = np.sqrt(g / z_c)
        self.Pxis, self.Pxiu = self.Pps + self.Pvs / omega, self.Ppu + self.Pvu / omega
        # Hessiano (igual para x e y y constante en el tiempo)
        Hx = q_z * self.Pzu.T @ self.Pzu + q_v * self.Pvu.T @ self.Pvu + r * np.eye(N)
        self.H = np.kron(np.eye(2), Hx)
        self.ultimo = None
        self.fallos = 0
        self.instantes_fallo = []
        self.U_prev = None

    def resolver(self, x, y, zmp_ref, v_ref, regiones):
        """
        x, y     : estado actual (pos, vel, acc) del CdM en cada eje.
        zmp_ref  : (N, 2) ZMP de referencia en k+1..k+N.
        v_ref    : (N, 2) velocidad de referencia del CdM.
        regiones : lista de N polígonos (antihorarios) de la región de soporte prevista.
        Devuelve (jerk_x, jerk_y) a aplicar y guarda la predicción en self.ultimo.
        """
        N = self.N
        x, y = np.asarray(x, float), np.asarray(y, float)
        g = np.r_[
            self.q_z * self.Pzu.T @ (self.Pzs @ x - zmp_ref[:, 0])
            + self.q_v * self.Pvu.T @ (self.Pvs @ x - v_ref[:, 0]),
            self.q_z * self.Pzu.T @ (self.Pzs @ y - zmp_ref[:, 1])
            + self.q_v * self.Pvu.T @ (self.Pvs @ y - v_ref[:, 1]),
        ]

        # Restricciones del ZMP:  H_j [zx_j, zy_j] <= d_j  ->  D U <= b
        filas_D, filas_b = [], []
        zx0, zy0 = self.Pzs @ x, self.Pzs @ y  # parte libre (sin entradas)
        for j, pol in enumerate(regiones):
            Hj, dj = semiplanos(pol)
            for h, dd in zip(Hj, dj):
                fila = np.zeros(2 * N)
                fila[:N] = h[0] * self.Pzu[j]
                fila[N:] = h[1] * self.Pzu[j]
                filas_D.append(fila)
                filas_b.append(dd - h[0] * zx0[j] - h[1] * zy0[j])
        D, b = np.array(filas_D), np.array(filas_b)

        Aeq = beq = None
        if self.terminal:
            # ZMP constante desde el final del horizonte: xi_N = z_N = z_ref_N, con xi = c + v/omega.
            # Esta igualdad evita que el LIP diverja después del horizonte.
            A1 = np.vstack([self.Pxiu[-1], self.Pzu[-1]])
            Aeq = np.zeros((4, 2 * N))
            Aeq[:2, :N] = A1
            Aeq[2:, N:] = A1
            beq = np.r_[
                zmp_ref[-1, 0] - self.Pxis[-1] @ x,
                zmp_ref[-1, 0] - self.Pzs[-1] @ x,
                zmp_ref[-1, 1] - self.Pxis[-1] @ y,
                zmp_ref[-1, 1] - self.Pzs[-1] @ y,
            ]
        qp = proxsuite.proxqp.dense.QP(2 * N, 4 if self.terminal else 0, D.shape[0])
        qp.settings.eps_abs = 1e-8
        qp.settings.verbose = False
        qp.init(self.H, g, Aeq, beq, D, np.full(len(b), -1e20), b)
        qp.solve()
        status = str(qp.results.info.status)
        U = np.asarray(qp.results.x).copy()
        if "SOLVED" not in status.upper() or not np.all(np.isfinite(U)):
            # QP infactible (el CoM estimado ya no puede mantener el ZMP en el pie) o sin
            # converger: la "solución" de ProxQP puede tener jerks enormes que hacen
            # divergir el LIP. Se usa el plan anterior desplazado un intervalo.
            self.fallos += 1
            self.instantes_fallo.append(status)
            if self.U_prev is not None:
                Ux_p, Uy_p = self.U_prev[:N], self.U_prev[N:]
                U = np.r_[Ux_p[1:], Ux_p[-1], Uy_p[1:], Uy_p[-1]]
            else:
                U = np.zeros(2 * N)
        self.U_prev = U.copy()
        Ux, Uy = U[:N], U[N:]
        self.ultimo = dict(
            status=status,
            U=U,
            zmp=np.c_[self.Pzs @ x + self.Pzu @ Ux, self.Pzs @ y + self.Pzu @ Uy],
            com=np.c_[self.Pps @ x + self.Ppu @ Ux, self.Pps @ y + self.Ppu @ Uy],
            vel=np.c_[self.Pvs @ x + self.Pvu @ Ux, self.Pvs @ y + self.Pvu @ Uy],
            viol=float(max(0.0, np.max(D @ U - b))) if len(b) else 0.0,
            terminal_residuo_max_m=float(np.max(abs(Aeq @ U - beq))) if self.terminal else None,
            dcm=np.c_[self.Pxis @ x + self.Pxiu @ Ux, self.Pxis @ y + self.Pxiu @ Uy],
        )
        if self.terminal and (
            self.ultimo['viol'] > 1e-6 or self.ultimo['terminal_residuo_max_m'] > 1e-6
        ):
            # El plan anterior puede no ser factible si cambió el estado o el apoyo: se comprueba.
            raise RuntimeError(
                'MPC terminal sin plan admisible: '
                + status
                + f"; viol={self.ultimo['viol']:.3g}; terminal={self.ultimo['terminal_residuo_max_m']:.3g}"
            )
        return Ux[0], Uy[0]


def integrar_lip(estado, jerk, dt):
    """Avanza (pos, vel, acc) un tiempo dt con jerk constante (modelo exacto)."""
    Ad = np.array([[1.0, dt, dt**2 / 2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
    Bd = np.array([dt**3 / 6, dt**2 / 2, dt])
    return Ad @ estado + Bd * jerk
