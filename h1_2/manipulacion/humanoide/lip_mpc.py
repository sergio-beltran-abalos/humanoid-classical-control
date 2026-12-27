"""
Walking pattern with the Linear Inverted Pendulum (LIP) and model predictive control (MPC).

Follows section 7.1 of the class 07 notes (walking patterns with LIP and MPC):

  State per axis:   x = (x_cm, xdot_cm, xddot_cm)      input: jerk  u = xdddot_cm
  Discretization:   x_{k+1} = Ad x_k + Bd u_k,   ZMP: x_z = C x = x_cm - (z_c/g) xddot_cm
  Prediction:       Z = Pzs x_k + Pzu U,   Vcm = Pvs x_k + Pvu U,   Xcm = Pps x_k + Ppu U
  QP (both axes):   min 1/2 (Z-Zref)' Qz (Z-Zref) + 1/2 (V-Vref)' Qv (V-Vref) + 1/2 U' R U
                    s.t. the predicted ZMP inside the support region of each instant:
                         H_j z_j <= d_j   (half-planes of the support polygon)   ->  D U <= b
  Receding horizon: only the first jerk is applied, then it is solved again.

The QP is solved with ProxQP (proxsuite), like the HQP of class 06.
"""

import numpy as np
import proxsuite


def matrices_lip(dt, z_c, g=9.81):
    """Discrete LIP model with constant jerk in each interval (Ad, Bd, C)."""
    Ad = np.array([[1.0, dt, dt**2 / 2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
    Bd = np.array([dt**3 / 6, dt**2 / 2, dt])
    C = np.array([1.0, 0.0, -z_c / g])
    return Ad, Bd, C


def matrices_prediccion(Ad, Bd, fila, N):
    """
    Ps (N x 3) and Pu (N x N) such that  y_{k+1..k+N} = Ps x_k + Pu U  for the output
    y = row @ x (row = C for the ZMP, [1,0,0] position, [0,1,0] velocity).
    """
    Ps = np.zeros((N, 3))
    Pu = np.zeros((N, N))
    A_j = np.eye(3)
    potencias = []  # Ad^0, Ad^1, ..., Ad^(N-1)
    for _ in range(N):
        potencias.append(A_j.copy())
        A_j = Ad @ A_j
    for j in range(N):  # row j  <->  instant k + j + 1
        Ps[j] = fila @ (Ad @ potencias[j])
        for r in range(j + 1):
            Pu[j, r] = fila @ potencias[j - r] @ Bd
    return Ps, Pu


def semiplanos(poligono):
    """Counterclockwise convex polygon -> (H, d) with  H z <= d  for the interior points."""
    P = np.asarray(poligono, float)
    H, d = [], []
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        borde = b - a
        n_out = np.array([borde[1], -borde[0]]) / np.linalg.norm(borde)  # outward normal
        H.append(n_out)
        d.append(n_out @ a)
    return np.array(H), np.array(d)


class MPCLIP:
    """Linear MPC of the LIP in x and y (decision variables: U = (Ux, Uy), 2N jerks)."""

    def __init__(self, z_c, dt=0.05, N=32, q_z=1.0, q_v=0.0, r=1e-6, g=9.81, terminal=False):
        if terminal and N < 2:
            raise ValueError('The terminal condition needs at least two inputs per axis')
        self.z_c, self.dt, self.N, self.g = z_c, dt, N, g
        self.terminal = bool(terminal)
        self.q_z, self.q_v, self.r = q_z, q_v, r
        self.Ad, self.Bd, self.C = matrices_lip(dt, z_c, g)
        self.Pzs, self.Pzu = matrices_prediccion(self.Ad, self.Bd, self.C, N)
        self.Pps, self.Ppu = matrices_prediccion(self.Ad, self.Bd, np.array([1.0, 0, 0]), N)
        self.Pvs, self.Pvu = matrices_prediccion(self.Ad, self.Bd, np.array([0, 1.0, 0]), N)
        omega = np.sqrt(g / z_c)
        self.Pxis, self.Pxiu = self.Pps + self.Pvs / omega, self.Ppu + self.Pvu / omega
        # Hessian (same for x and y, constant over time)
        Hx = q_z * self.Pzu.T @ self.Pzu + q_v * self.Pvu.T @ self.Pvu + r * np.eye(N)
        self.H = np.kron(np.eye(2), Hx)
        self.ultimo = None
        self.fallos = 0
        self.instantes_fallo = []
        self.U_prev = None

    def resolver(self, x, y, zmp_ref, v_ref, regiones):
        """
        x, y     : current CoM state (pos, vel, acc) on each axis.
        zmp_ref  : (N, 2) reference ZMP at k+1..k+N.
        v_ref    : (N, 2) reference CoM velocity.
        regiones : list of N polygons (counterclockwise) of the planned support region.
        Returns (jerk_x, jerk_y) to apply and stores the prediction in self.ultimo.
        """
        N = self.N
        x, y = np.asarray(x, float), np.asarray(y, float)
        g = np.r_[
            self.q_z * self.Pzu.T @ (self.Pzs @ x - zmp_ref[:, 0])
            + self.q_v * self.Pvu.T @ (self.Pvs @ x - v_ref[:, 0]),
            self.q_z * self.Pzu.T @ (self.Pzs @ y - zmp_ref[:, 1])
            + self.q_v * self.Pvu.T @ (self.Pvs @ y - v_ref[:, 1]),
        ]

        # ZMP constraints:  H_j [zx_j, zy_j] <= d_j  ->  D U <= b
        filas_D, filas_b = [], []
        zx0, zy0 = self.Pzs @ x, self.Pzs @ y  # free response (no inputs)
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
            # Constant ZMP from the end of the horizon: xi_N = z_N = z_ref_N, with xi = c + v/omega.
            # This equality keeps the LIP from diverging after the horizon.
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
            # Infeasible QP (the estimated CoM can no longer keep the ZMP in the foot) or no
            # convergence: the ProxQP "solution" can have huge jerks that make the LIP
            # diverge. The previous plan is used, shifted by one interval.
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
            # The previous plan may be infeasible if the state or the support changed: it is checked.
            raise RuntimeError(
                'Terminal MPC without an admissible plan: '
                + status
                + f"; viol={self.ultimo['viol']:.3g}; terminal={self.ultimo['terminal_residuo_max_m']:.3g}"
            )
        return Ux[0], Uy[0]


def integrar_lip(estado, jerk, dt):
    """Advance (pos, vel, acc) a time dt with constant jerk (exact model)."""
    Ad = np.array([[1.0, dt, dt**2 / 2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
    Bd = np.array([dt**3 / 6, dt**2 / 2, dt])
    return Ad @ estado + Bd * jerk
