"""
Divergent component of motion (DCM) and capture point (CP).
Class 07 notes, sections 4 (divergent dynamics) and 7.2 (balance control with the DCM).

  DCM / CP          :  xi = x_cm + xdot_cm / omega,      xidot = omega (xi - x_z)       (9), (12)
  CoM               :  xdot_cm = omega (xi - x_cm)                                      (11)
  Control law       :  x_z^d = xi - xidot_ref/omega + (k_xi/omega) (xi - xi_ref)          (24)
  Feasible ZMP      :  min 1/2 |x_z - x_z^d|^2   s.t.  H x_z <= d   (support region)
  CP at touchdown   :  x_cp^T = xbar_z + (x_cp^0 - xbar_z) e^(omega T)   (step of duration T)
"""
import numpy as np
import proxsuite

from .lip_mpc import semiplanos


def dcm(com_xy, vcom_xy, omega):
    return np.asarray(com_xy) + np.asarray(vcom_xy) / omega


def zmp_deseado(xi, xi_ref, omega, k_xi, dxi_ref=None):
    """DCM control law (eq. 24): the DCM error converges as e^(-k_xi t)."""
    dxi_ref = np.zeros(2) if dxi_ref is None else np.asarray(dxi_ref)
    return xi - dxi_ref / omega + (k_xi / omega) * (xi - xi_ref)


def simplificar_poligono(poligono, tol=1e-6):
    """Remove almost collinear vertices (almost parallel edges make the QP ill-conditioned)."""
    P = np.asarray(poligono, float)
    keep = []
    n = len(P)
    for i in range(n):
        a, b, c = P[i - 1], P[i], P[(i + 1) % n]
        u, v = b - a, c - b
        if abs(u[0] * v[1] - u[1] * v[0]) > tol * max(np.linalg.norm(u) * np.linalg.norm(v), 1e-12):
            keep.append(i)
    return P[keep] if len(keep) >= 3 else P


def _proyeccion_geometrica(z, P):
    """Closest point on the edge of a convex polygon (exact fallback for the QP)."""
    mejor, dmin = None, np.inf
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        ab = b - a
        s = np.clip(np.dot(z - a, ab) / max(np.dot(ab, ab), 1e-16), 0.0, 1.0)
        q = a + s * ab
        dq = np.linalg.norm(z - q)
        if dq < dmin:
            mejor, dmin = q, dq
    return mejor


def proyectar_zmp(z_d, poligono):
    """Feasible ZMP closest to z_d inside the support polygon (QP with ProxQP)."""
    z_d = np.asarray(z_d, float)
    P = simplificar_poligono(poligono)
    H, d = semiplanos(P)
    if np.all(H @ z_d <= d):
        return z_d.copy(), False
    qp = proxsuite.proxqp.dense.QP(2, 0, len(d))
    qp.settings.eps_abs = 1e-9
    qp.settings.verbose = False
    qp.init(np.eye(2), -z_d, None, None, H, np.full(len(d), -1e20), d)
    qp.solve()
    if qp.results.info.status != proxsuite.proxqp.QPSolverOutput.PROXQP_SOLVED:
        return _proyeccion_geometrica(z_d, P), True
    return np.asarray(qp.results.x).copy(), True


def cp_al_contacto(xi0, z_bar, omega, T):
    """Capture point predicted at the end of a step of duration T with the ZMP fixed at z_bar."""
    return np.asarray(z_bar) + (np.asarray(xi0) - np.asarray(z_bar)) * np.exp(omega * T)
