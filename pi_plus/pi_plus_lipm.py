"""Walking pattern with the linear inverted pendulum (LIPM) and the ZMP.

    com_ddot = omega^2 (com - zmp),    omega = sqrt(g / z_c)

    1) the footsteps define the reference ZMP
    2) the ZMP gives the CoM trajectory
    3) the whole-body control tracks the CoM and the feet

To keep the solution from diverging the DCM is used, xi = com + com_dot / omega, computed
backwards in time:

    xi[k] = zmp[k] + (xi[k+1] - zmp[k]) exp(-omega dt)

Reference: Kajita et al., "Introduction to Humanoid Robotics".
"""

from __future__ import annotations

import math

import numpy as np

GRAVITY = 9.81


def _smoothstep(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


# ---------------------------------------------------------------------------
# 1) Step planner -> foot trajectories + reference ZMP
# ---------------------------------------------------------------------------
class WalkPlan:
    """Footsteps and reference ZMP sampled over time.

    PL[k], PR[k] : desired position of the left and right foot
    Z[k]         : reference ZMP (x, y)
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
        self.v = step_len / T            # nominal forward speed

    def build(self, dt: float, t_end: float):
        N = int(round(t_end / dt)) + 1
        PL = np.zeros((N, 3))
        PR = np.zeros((N, 3))
        B = np.zeros((N, 3))
        Z = np.zeros((N, 2))

        fh = {"L": self.pL0.copy(), "R": self.pR0.copy()}       # current foothold
        frm = {"L": self.pL0.copy(), "R": self.pR0.copy()}      # start of the swing
        sw = {"L": False, "R": False}

        for k in range(N):
            t = k * dt
            for leg, P in (("L", PL), ("R", PR)):
                off = 0.0 if leg == "L" else 0.5
                ph = ((t / self.T) + off) % 1.0
                if ph < self.sf:                                # swing
                    if not sw[leg]:
                        sw[leg] = True
                        frm[leg] = fh[leg].copy()
                        fh[leg] = fh[leg] + np.array([self.L, 0.0, 0.0])
                    u = ph / self.sf
                    horiz = frm[leg] + (fh[leg] - frm[leg]) * _smoothstep(u)
                    P[k] = horiz + np.array([0.0, 0.0, self.h * math.sin(math.pi * u)])
                else:                                            # support
                    sw[leg] = False
                    P[k] = fh[leg].copy()

            # --- ZMP ---
            if sw["L"] and not sw["R"]:          # support on the right foot
                Z[k] = fh["R"][:2]
            elif sw["R"] and not sw["L"]:        # support on the left foot
                Z[k] = fh["L"][:2]
            else:                                # double support: transfer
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
# 2) LIPM: generate the CoM from the ZMP  (with a stable DCM)
# ---------------------------------------------------------------------------
def omega_from(z_c: float, g: float = GRAVITY) -> float:
    return math.sqrt(g / z_c)


def dcm_from_zmp(zmp, dt: float, omega: float):
    """Reference DCM for a given ZMP, computed backwards so that it does not diverge."""
    N = len(zmp)
    e = math.exp(-omega * dt)
    xi = np.zeros((N, 2))
    xi[-1] = zmp[-1]
    for k in range(N - 2, -1, -1):
        xi[k] = zmp[k] + (xi[k + 1] - zmp[k]) * e
    return xi


def reference_com(zmp, dt: float, z_c: float, com0, g: float = GRAVITY):
    """Reference CoM from the ZMP. Returns (com, com_dot, omega).

    First the DCM is computed backwards and then the CoM with the exact LIPM solution.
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
    """ZMP of a measured CoM: p = com - com_ddot / omega^2."""
    omega2 = (g / z_c)
    if len(com) < 3:
        return np.zeros_like(com)
    acc = np.zeros_like(com)
    acc[1:-1] = (com[2:] - 2 * com[1:-1] + com[:-2]) / (dt * dt)
    acc[0] = acc[1]
    acc[-1] = acc[-2]
    return com - acc / omega2


# ---------------------------------------------------------------------------
# 3) Geometry of the support polygon (ZMP inside or outside)
# ---------------------------------------------------------------------------
# Footprint in the ankle link frame (measured with getAABB, flat foot)
FOOT_LO = np.array([-0.115, -0.039])   # corner (heel, -y)
FOOT_HI = np.array([0.063, 0.039])     # corner (toe, +y)


def foot_rect(center_xy, lo=FOOT_LO, hi=FOOT_HI) -> np.ndarray:
    """4 corners (4x2) of the footprint centered at center_xy=(x,y)."""
    c = np.asarray(center_xy, float)
    a, b = c + lo, c + hi
    return np.array([[a[0], a[1]], [b[0], a[1]], [b[0], b[1]], [a[0], b[1]]])


def convex_hull(points) -> np.ndarray:
    """Convex hull (Andrew). points: (N,2) -> (M,2) in CCW order."""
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
    """True if p=(x,y) is inside the convex hull (CCW)."""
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
    """Convex hull of the footprints of the feet in contact."""
    pts = np.vstack([np.asarray(r, float) for r in rects]) if len(rects) else np.zeros((0, 2))
    return convex_hull(pts) if len(pts) else np.zeros((0, 2))
