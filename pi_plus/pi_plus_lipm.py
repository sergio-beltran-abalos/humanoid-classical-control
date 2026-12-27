"""Patrón de marcha con el péndulo invertido lineal (LIPM) y el ZMP.

    com_ddot = omega^2 (com - zmp),    omega = sqrt(g / z_c)

    1) las pisadas definen el ZMP de referencia
    2) del ZMP se obtiene la trayectoria del CoM
    3) el control de cuerpo completo sigue el CoM y los pies

Para que la solución no diverja se usa el DCM, xi = com + com_dot / omega, que se
calcula hacia atrás en el tiempo:

    xi[k] = zmp[k] + (xi[k+1] - zmp[k]) exp(-omega dt)

Referencia: Kajita et al., "Introduction to Humanoid Robotics".
"""

from __future__ import annotations

import math

import numpy as np

GRAVITY = 9.81


def _smoothstep(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


# ---------------------------------------------------------------------------
# 1) Planificador de pasos -> trayectorias de pies + ZMP de referencia
# ---------------------------------------------------------------------------
class WalkPlan:
    """Pisadas y ZMP de referencia muestreados en el tiempo.

    PL[k], PR[k] : posición deseada del pie izquierdo y derecho
    Z[k]         : ZMP de referencia (x, y)
    """

    def __init__(self, pL0, pR0, base0, T: float = 1.5, step_len: float = 0.08,
                 step_height: float = 0.04, swing_frac: float = 0.42):
        self.pL0 = np.asarray(pL0, float)
        self.pR0 = np.asarray(pR0, float)
        self.base0 = np.asarray(base0, float)
        self.T = T
        self.L = step_len
        self.h = step_height
        self.sf = swing_frac
        self.v = step_len / T            # velocidad nominal de avance

    def build(self, dt: float, t_end: float):
        N = int(round(t_end / dt)) + 1
        PL = np.zeros((N, 3))
        PR = np.zeros((N, 3))
        B = np.zeros((N, 3))
        Z = np.zeros((N, 2))

        fh = {"L": self.pL0.copy(), "R": self.pR0.copy()}       # foothold actual
        frm = {"L": self.pL0.copy(), "R": self.pR0.copy()}      # inicio del vuelo
        sw = {"L": False, "R": False}

        for k in range(N):
            t = k * dt
            for leg, P in (("L", PL), ("R", PR)):
                off = 0.0 if leg == "L" else 0.5
                ph = ((t / self.T) + off) % 1.0
                if ph < self.sf:                                # vuelo
                    if not sw[leg]:
                        sw[leg] = True
                        frm[leg] = fh[leg].copy()
                        fh[leg] = fh[leg] + np.array([self.L, 0.0, 0.0])
                    u = ph / self.sf
                    horiz = frm[leg] + (fh[leg] - frm[leg]) * _smoothstep(u)
                    P[k] = horiz + np.array([0.0, 0.0, self.h * math.sin(math.pi * u)])
                else:                                            # soporte
                    sw[leg] = False
                    P[k] = fh[leg].copy()

            # --- ZMP ---
            if sw["L"] and not sw["R"]:          # soporte sobre la derecha
                Z[k] = fh["R"][:2]
            elif sw["R"] and not sw["L"]:        # soporte sobre la izquierda
                Z[k] = fh["L"][:2]
            else:                                # doble soporte: transferencia
                phL = (t / self.T) % 1.0
                if phL < 0.5:
                    u = (phL - self.sf) / (0.5 - self.sf)
                    a, b = fh["R"], fh["L"]
                else:
                    u = (phL - (0.5 + self.sf)) / (0.5 - self.sf)
                    a, b = fh["L"], fh["R"]
                s = _smoothstep(u)
                Z[k] = a[:2] * (1.0 - s) + b[:2] * s

            B[k] = np.array([self.base0[0] + self.v * t, self.base0[1], self.base0[2]])

        return PL, PR, B, Z


# ---------------------------------------------------------------------------
# 2) LIPM: generar el CoM a partir del ZMP  (con DCM estable)
# ---------------------------------------------------------------------------
def omega_from(z_c: float, g: float = GRAVITY) -> float:
    return math.sqrt(g / z_c)


def dcm_from_zmp(zmp, dt: float, omega: float):
    """DCM de referencia para un ZMP dado, calculado hacia atrás para que no diverja."""
    N = len(zmp)
    e = math.exp(-omega * dt)
    xi = np.zeros((N, 2))
    xi[-1] = zmp[-1]
    for k in range(N - 2, -1, -1):
        xi[k] = zmp[k] + (xi[k + 1] - zmp[k]) * e
    return xi


def reference_com(zmp, dt: float, z_c: float, com0, g: float = GRAVITY):
    """CoM de referencia a partir del ZMP. Devuelve (com, com_dot, omega).

    Primero se obtiene el DCM hacia atrás y luego el CoM con la solución exacta del LIPM.
    """
    omega = omega_from(z_c, g)
    com0 = np.asarray(com0, float)
    xi = dcm_from_zmp(zmp, dt, omega)

    N = len(zmp)
    com = np.zeros((N, 2))
    vcom = np.zeros((N, 2))
    com[0] = com0
    c = math.cosh(omega * dt)
    s = math.sinh(omega * dt)
    for k in range(N - 1):
        vcom[k] = omega * (xi[k] - com[k])
        d = com[k] - zmp[k]
        com[k + 1] = zmp[k] + d * c + (vcom[k] / omega) * s
    vcom[-1] = omega * (xi[-1] - com[-1])
    return com, vcom, omega


def implied_zmp(com, dt: float, z_c: float, g: float = GRAVITY):
    """ZMP que corresponde a un CoM medido: p = com - com_ddot / omega^2."""
    omega2 = (g / z_c)
    if len(com) < 3:
        return np.zeros_like(com)
    acc = np.zeros_like(com)
    acc[1:-1] = (com[2:] - 2 * com[1:-1] + com[:-2]) / (dt * dt)
    acc[0] = acc[1]
    acc[-1] = acc[-2]
    return com - acc / omega2


# ---------------------------------------------------------------------------
# 3) Geometria del poligono de apoyo (para "no caerse": ZMP dentro o fuera)
# ---------------------------------------------------------------------------
# Huella del pie en el marco del link del tobillo (medida con getAABB, pie plano)
FOOT_LO = np.array([-0.115, -0.039])   # esquina (talon, -y)
FOOT_HI = np.array([0.063, 0.039])     # esquina (punta, +y)


def foot_rect(center_xy, lo=FOOT_LO, hi=FOOT_HI) -> np.ndarray:
    """4 esquinas (4x2) de la huella del pie centrada en center_xy=(x,y)."""
    c = np.asarray(center_xy, float)
    a, b = c + lo, c + hi
    return np.array([[a[0], a[1]], [b[0], a[1]], [b[0], b[1]], [a[0], b[1]]])


def convex_hull(points) -> np.ndarray:
    """Envolvente convexa (Andrew). points: (N,2) -> (M,2) en sentido CCW."""
    pts = sorted({(float(x), float(y)) for x, y in np.asarray(points, float)})
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for pt in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], pt) <= 0:
            lower.pop()
        lower.append(pt)
    upper = []
    for pt in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], pt) <= 0:
            upper.pop()
        upper.append(pt)
    return np.array(lower[:-1] + upper[:-1])


def point_in_convex(p, hull, tol: float = 1e-9) -> bool:
    """True si p=(x,y) esta dentro de la envolvente convexa (CCW)."""
    p = np.asarray(p, float)
    n = len(hull)
    if n < 3:
        return False
    for i in range(n):
        a, b = hull[i], hull[(i + 1) % n]
        if (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) < -tol:
            return False
    return True


def support_polygon(rects) -> np.ndarray:
    """Envolvente convexa de las huellas de los pies en contacto."""
    pts = np.vstack([np.asarray(r, float) for r in rects]) if len(rects) else np.zeros((0, 2))
    return convex_hull(pts) if len(pts) else np.zeros((0, 2))
