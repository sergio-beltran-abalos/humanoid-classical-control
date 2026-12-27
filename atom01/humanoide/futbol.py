"""
Ejecución de la patada optimizada en PyBullet (fase 6), con control por torque.

La patada se optimiza una sola vez en un marco "canónico" (pie de apoyo izquierdo en una
pose fija). En la simulación el pie de apoyo queda donde terminó la caminata, así que el
estado medido se lleva al marco canónico con la transformación rígida

      T = T_pie_medido * T_pie_canonico^-1        (solo posición y giro en z, yaw)

y la trayectoria se sigue con  u = u_ref - K_k (x - x_ref)  (x en coordenadas tangentes).

Controladores comparados:
  - "tvlqr"   K_k de la recursión de Riccati sobre la referencia de la transcripción
              (o de iLQR), discretizada con el periodo del control (clase 08-6).
  - "ilqr"    las ganancias K_k que entrega el propio iLQR (paso dt de la optimización).
  - "abierto" solo los torques de la referencia (lazo abierto) -> se cae.
"""
import numpy as np

from .trayectorias import funcion_AB, referencia_fina, torques_estaticos, tvlqr


def _rot_z(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _yaw(R):
    return np.arctan2(R[1, 0], R[0, 0])


class MarcoApoyo:
    """Transformación mundo <-> marco canónico definida por el pie de apoyo."""

    def __init__(self, p_can, R_can, p_med, R_med):
        self.R = _rot_z(_yaw(R_med) - _yaw(R_can))         # canónico -> mundo
        self.p_can = np.asarray(p_can, float).ravel()
        self.p_med = np.asarray(p_med, float).ravel()

    def a_mundo(self, x):
        return self.p_med + self.R @ (np.asarray(x, float).ravel() - self.p_can)

    def a_canonico(self, x):
        return self.p_can + self.R.T @ (np.asarray(x, float).ravel() - self.p_med)

    def rot_a_canonico(self, R):
        return self.R.T @ R

    def vec_a_canonico(self, v):
        return self.R.T @ np.asarray(v)


def _quat_de_R(R):
    import pinocchio as pin
    return pin.Quaternion(R).coeffs()                       # (x, y, z, w)


def _R_de_quat(q):
    import pybullet as p
    return np.array(p.getMatrixFromQuaternion(list(q))).reshape(3, 3)


class EjecutorPatada:
    """
    Sigue una trayectoria (res de optimizar_patada o de ilqr) en PyBullet con torques.

    pesos (Q y R del TV-LQR): posición base, orientación base, articulaciones, velocidades.
    """

    def __init__(self, mod, res, q0, n_sub=5, sim_dt=0.002, pesos=None):
        self.mod = mod
        self.res = res
        self.q0 = q0
        dt = float(res["t"][1] - res["t"][0])
        self.dt, self.n_sub = dt, n_sub
        self.dtc = dt / n_sub
        self.nsim = int(round(self.dtc / sim_dt))
        self.k_golpe = int(round(float(res.get("t_golpe", 0.66)) / dt)) * n_sub
        self.Qr, self.Vr, self.Ur = referencia_fina(mod, res, n_sub)
        self.N = self.Ur.shape[1]
        w = dict(wbp=50, wbo=200, wj=50, wbv=2, wjv=1, wr=1.0)
        w.update(pesos or {})
        nv, nu = mod.nv, mod.nu
        wq = np.r_[[w["wbp"]] * 3, [w["wbo"]] * 3, [w["wj"]] * nu]
        wv = np.r_[[w["wbv"]] * 6, [w["wjv"]] * nu]
        self.Qx = self.dtc * np.diag(np.r_[wq, wv])
        self.Ru = self.dtc * np.diag(w["wr"] / mod.tau_max ** 2)
        self.AB, _ = funcion_AB(mod, self.dtc)
        # LQR estático para sostenerse quieto en q0 (antes y después de la patada)
        self.lam0, self.tau0 = torques_estaticos(mod, q0)
        A0, B0 = self.AB(q0, np.zeros(nv), self.tau0, q0, np.zeros(nv))
        A0, B0 = np.array(A0), np.array(B0)
        P = self.Qx.copy()
        for _ in range(500):
            S = self.Ru + B0.T @ P @ B0
            Kh = np.linalg.solve(S, B0.T @ P @ A0)
            P = self.Qx + A0.T @ P @ A0 - A0.T @ P @ B0 @ Kh
        self.Kh = Kh
        self.K_tv = None
        self.marco = None

    def calcular_tvlqr(self):
        self.K_tv = tvlqr(self.AB, self.Qr, self.Vr, self.Ur, self.Qx, self.Ru)
        return self.K_tv

    # ------------------------------------------------------------------ medición
    def fijar_marco(self, p_can, R_can, p_med, R_med):
        self.marco = MarcoApoyo(p_can, R_can, p_med, R_med)

    def medir(self, st):
        """Estado (q, v) del modelo reducido, en el marco canónico."""
        m = self.marco
        xb = m.a_canonico(st["xb"])
        Rb = m.rot_a_canonico(_R_de_quat(st["quat_b"]))
        q = self.mod.q_de_pybullet(xb, _quat_de_R(Rb), st["qa"])
        v = self.mod.v_de_pybullet(q, m.vec_a_canonico(st["vb"]), m.vec_a_canonico(st["wb"]),
                                   st["dqa"])
        return q, v

    def error(self, q, v, k):
        """Error de estado en coordenadas tangentes respecto de la referencia en k."""
        if k is None:
            q_ref, v_ref = self.q0, np.zeros(self.mod.nv)
        else:
            k = min(k, self.N)
            q_ref = self.Qr[:, k]
            v_ref = self.Vr[:, k] if k < self.Vr.shape[1] else np.zeros(self.mod.nv)
        return np.r_[np.array(self.mod.f_dif(q_ref, q)).ravel(), v - v_ref]

    def torque(self, q, v, k, modo="tvlqr"):
        """
        Torque de control.  k = None -> sostenerse en q0 (LQR estático);
        k >= N -> sostenerse al final (LQR estático en la postura final).
        """
        if k is None or k >= self.N:
            dx = self.error(q, v, None if k is None else self.N)
            return self.tau0 - self.Kh @ dx, dx
        dx = self.error(q, v, k)
        if modo == "abierto":
            return self.Ur[:, k].copy(), dx
        if modo == "ilqr":
            Kk = -self.res["K"][min(k // self.n_sub, self.res["K"].shape[0] - 1)]
        else:
            Kk = self.K_tv[k]
        return self.Ur[:, k] - Kk @ dx, dx
