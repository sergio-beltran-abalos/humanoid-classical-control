"""Marcha con control predictivo (MPC) sobre el LIPM y ajuste de pisadas.

Cada 0.05 s se resuelve un QP por eje, con el ZMP del horizonte (32 pasos, 1.6 s)
como incógnita:

    min  sum_k w_com |c_k - c_ref|^2 + w_vel |c'_k - v_ref|^2
             + w_zmp |p_k - p_ref|^2 + w_rate |p_k - p_{k-1}|^2
    s.a. p_k dentro del apoyo (caja envolvente con margen)

y se aplica solo el primer valor. Sin perturbaciones da casi lo mismo que el patrón
analítico; ante un empujón mueve el ZMP hasta el borde del pie para frenar el CoM.
Si no alcanza, se corre la siguiente pisada según el error del capture point:

    p_nueva = p_anterior + paso + k (xi - xi_ref)

Dos detalles de implementación:
  - La marcha arranca con la velocidad del patrón periódico. Desde el reposo el ZMP
    necesario quedaría fuera del pie.
  - En 1.6 s la respuesta crece como cosh(w t) y el QP queda mal condicionado
    (~1e8), por eso se divide entre max|H| antes de resolverlo.
"""

from __future__ import annotations

import bisect
import math

import numpy as np
import proxsuite

import pi_plus_lipm as plip

GRAVITY = 9.81

# ---------------------------------------------------------------------------
# 0) Utilidades
# ---------------------------------------------------------------------------
def _smoothstep(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


def capture_point(com, vcom, omega: float) -> np.ndarray:
    """xi = c + c_dot/omega  (DCM, "capture point")."""
    return np.asarray(com, float) + np.asarray(vcom, float) / omega


def lipm_matrices(dt: float, omega: float):
    """Matrices exactas del LIPM por eje con ZMP constante:  X+ = A X + B u."""
    c, s = math.cosh(omega * dt), math.sinh(omega * dt)
    A = np.array([[c, s / omega], [omega * s, c]])
    B = np.array([1.0 - c, -omega * s])
    return A, B


# ---------------------------------------------------------------------------
# 1) Pisadas ajustables (para el capture point)
# ---------------------------------------------------------------------------
class FootSchedule:
    """Pisadas con sus tiempos y trayectoria de los pies.

    El vuelo k de una pierna con desfase `off` empieza en (k + off) T y dura swing_frac T.
    nudge_landing() corre una pisada pendiente y todas las siguientes de esa pierna.
    """

    def __init__(self, pL0, pR0, T: float = 1.5, step_len: float = 0.08,
                 step_height: float = 0.04, swing_frac: float = 0.42):
        self.p0 = {"L": np.asarray(pL0, float), "R": np.asarray(pR0, float)}
        self.off = {"L": 0.0, "R": 0.5}
        self.T, self.L = float(T), float(step_len)
        self.h, self.sf = float(step_height), float(swing_frac)
        self.v = self.L / self.T
        self.dx = np.array([self.L, 0.0, 0.0])
        self.sw = {leg: {"lift": [], "land": [], "pfrom": [], "pto": []}
                   for leg in ("L", "R")}

    def _extend(self, leg: str, t: float) -> None:
        s = self.sw[leg]
        n = len(s["land"])
        while n == 0 or s["land"][-1] <= t:
            t_lift = (n + self.off[leg]) * self.T
            s["lift"].append(t_lift)
            s["land"].append(t_lift + self.sf * self.T)
            s["pfrom"].append(self.p0[leg] + n * self.dx)
            s["pto"].append(self.p0[leg] + (n + 1) * self.dx)
            n += 1

    def state(self, leg: str, t: float):
        """(posicion(3), en_contacto) del pie `leg` en el instante t."""
        self._extend(leg, t)
        s = self.sw[leg]
        k = bisect.bisect_right(s["land"], t)          # vuelos ya aterrizados
        if k < len(s["lift"]) and t >= s["lift"][k]:   # esta en el vuelo k
            u = (t - s["lift"][k]) / (s["land"][k] - s["lift"][k])
            horiz = s["pfrom"][k] + (s["pto"][k] - s["pfrom"][k]) * _smoothstep(u)
            return horiz + np.array([0.0, 0.0, self.h * math.sin(math.pi * u)]), False
        pos = s["pto"][k - 1] if k > 0 else self.p0[leg]
        return pos.copy(), True

    def contact(self, leg: str, t: float) -> bool:
        return self.state(leg, t)[1]

    def box(self, t: float, margin: float = 0.02):
        """Caja (lo_xy(2), hi_xy(2)) que contiene el poligono de apoyo en t.

        Aproximacion clasica: caja envolvente de las huellas de los pies en
        contacto, encogida `margin`.  Devuelve None si no hay contacto.
        """
        rects = [plip.foot_rect(self.state(leg, t)[0][:2])
                 for leg in ("L", "R") if self.contact(leg, t)]
        if not rects:
            return None
        pts = np.vstack(rects)
        return pts.min(axis=0) + margin, pts.max(axis=0) - margin

    def nudge_landing(self, leg: str, k: int, delta_xy) -> None:
        """Corre la pisada k y las siguientes de esa pierna, sin cortar el vuelo en curso."""
        d3 = np.asarray([*np.asarray(delta_xy, float), 0.0], float)
        if not np.any(np.abs(d3[:2]) > 1e-12):
            return
        s = self.sw[leg]
        s["pto"][k] = s["pto"][k] + d3
        for q in range(k + 1, len(s["pto"])):
            s["pfrom"][q] = s["pfrom"][q] + d3
            s["pto"][q] = s["pto"][q] + d3

    def build(self, dt: float, t_end: float):
        """(PL, PR, contact_L, contact_R) a paso dt hasta t_end."""
        n = int(round(t_end / dt)) + 1
        PL = np.zeros((n, 3))
        PR = np.zeros((n, 3))
        onL = np.zeros(n, dtype=bool)
        onR = np.zeros(n, dtype=bool)
        for k in range(n):
            t = k * dt
            PL[k], onL[k] = self.state("L", t)
            PR[k], onR[k] = self.state("R", t)
        return PL, PR, onL, onR


# ---------------------------------------------------------------------------
# 2) MPC del ZMP (dos QPs, uno por eje)
# ---------------------------------------------------------------------------
class MPCPlanner:
    """QP de horizonte deslizante sobre la trayectoria de ZMP.

    Parametros (los del QP):
        z_c      : altura del CoM (define omega = sqrt(g/z_c))
        dt       : paso de control (el de la planta y el WBC)
        n_sub    : pasos de control por paso de MPC  ->  dtm = n_sub*dt
        horizon  : N pasos de MPC en el horizonte
        margin   : cuanto se encoge la caja del poligono de apoyo [m]
        w_com    : peso del tracking de CoM
        w_vel    : peso del tracking de velocidad del CoM
        w_zmp    : peso de alejarse de la referencia de ZMP (regularizador)
        w_rate   : peso de la suavidad del ZMP (p_k - p_{k-1})
        w_slope  : los pesos de tracking crecen linealmente con k (estabiliza
                   el MPC: el futuro lejano importa mas)  [0 = plano]
    """

    def __init__(self, z_c: float, dt: float = 1.0 / 240.0, n_sub: int = 12,
                 horizon: int = 32, g: float = GRAVITY, margin: float = 0.02,
                 w_com: float = 1e5, w_vel: float = 1e3, w_zmp: float = 1e4,
                 w_rate: float = 1e2, w_slope: float = 1.0):
        self.omega = plip.omega_from(z_c, g)
        self.dt = float(dt)
        self.n_sub = int(n_sub)
        self.dtm = self.dt * self.n_sub
        self.N = int(horizon)
        self.margin = float(margin)
        self.w_zmp, self.w_rate = float(w_zmp), float(w_rate)
        self.horizon_time = self.N * self.dtm

        # --- respuesta del LIPM (exacta) ---
        A, B = lipm_matrices(self.dtm, self.omega)
        self.P = [np.eye(2)]
        for _ in range(self.N):
            self.P.append(A @ self.P[-1])
        phi_c = np.zeros(self.N)
        phi_v = np.zeros(self.N)
        v = B.copy()
        for i in range(self.N):
            phi_c[i], phi_v[i] = v[0], v[1]
            v = A @ v
        # Psi[k, j] = respuesta en el instante k a un ZMP unitario en el j
        self.Psi_c = np.zeros((self.N + 1, self.N))
        self.Psi_v = np.zeros((self.N + 1, self.N))
        for k in range(1, self.N + 1):
            for j in range(k):
                self.Psi_c[k, j] = phi_c[k - 1 - j]
                self.Psi_v[k, j] = phi_v[k - 1 - j]
        D = np.eye(self.N) - np.eye(self.N, k=-1)
        self.DtD = D.T @ D
        self.D = D

        # pesos de tracking con pendiente
        ramp = 1.0 + float(w_slope) * np.arange(self.N + 1) / self.N
        self.wc = float(w_com) * ramp
        self.wv = float(w_vel) * ramp

        # --- QP (ProxQP, solo caja) ---
        self.qp = proxsuite.proxqp.dense.QP(self.N, 0, 0, True)
        self.qp.settings.eps_abs = 1e-9
        self.qp.settings.eps_rel = 0.0
        self.qp.settings.verbose = False
        # El LIPM sobre 1.6 s de horizonte esta mal condicionado (la respuesta
        # del CoM crece como cosh), asi que hace falta mas margen de iteraciones.
        for attr, val in (("max_iter", 500), ("max_iter_in", 500),
                          ("max_iter_out", 500)):
            if hasattr(self.qp.settings, attr):
                setattr(self.qp.settings, attr, val)

    # -- un eje ------------------------------------------------------------
    def _solve_axis(self, x0, c_ref, v_ref, p_ref, lo, hi, u_prev):
        """Resuelve el QP de un eje y devuelve (u_0, saturado)."""
        N = self.N
        mid = 0.5 * (lo + hi)
        lo = np.minimum(lo, mid)          # caja factible garantizada
        hi = np.maximum(hi, mid)
        p_ref = np.clip(p_ref, lo, hi)

        free_c = np.array([(self.P[k] @ x0)[0] for k in range(N + 1)])
        free_v = np.array([(self.P[k] @ x0)[1] for k in range(N + 1)])

        H = 2.0 * (self.Psi_c.T @ (self.wc[:, None] * self.Psi_c)
                   + self.Psi_v.T @ (self.wv[:, None] * self.Psi_v)
                   + self.w_zmp * np.eye(N) + self.w_rate * self.DtD)
        g = 2.0 * (self.Psi_c.T @ (self.wc * (free_c - c_ref))
                   + self.Psi_v.T @ (self.wv * (free_v - v_ref))
                   - self.w_zmp * p_ref)
        g[0] -= 2.0 * self.w_rate * u_prev          # suavidad con el ZMP anterior

        if not (np.isfinite(H).all() and np.isfinite(g).all()):
            return float(mid[0]), True
        # Se normaliza el QP (dividir H y g por lo mismo no cambia el minimo):
        # el horizonte mal condicionado hace que eps_abs absoluto no se alcance.
        scale = max(1.0, float(np.abs(H).max()))
        self.qp.init(H / scale, g / scale, None, None, None, None, None, lo, hi)
        self.qp.solve()
        x = np.array(self.qp.results.x)
        if not np.isfinite(x).all():
            return float(mid[0]), True
        u0 = float(x[0])
        sat = bool(min(abs(u0 - lo[0]), abs(u0 - hi[0])) < 1e-6)
        return u0, sat

    def _solve(self, c, v, k0, com_ref, vcom_ref, zmp_ref, sched):
        """(ZMP(2), saturado) para los proximos n_sub pasos de control."""
        N, ns = self.N, self.n_sub
        idx = np.minimum(k0 + ns * np.arange(N + 1), len(com_ref) - 1)
        cr, vr, pr = com_ref[idx], vcom_ref[idx], zmp_ref[idx][:N]
        lo = np.zeros((N, 2))
        hi = np.zeros((N, 2))
        last = None
        for j in range(N):
            b = sched.box(idx[j] * self.dt, self.margin)
            if b is None:                    # nunca deberia pasar: sin apoyo
                b = last if last is not None else (np.zeros(2), np.zeros(2))
            lo[j], hi[j] = b
            last = b
        ux, sx = self._solve_axis(np.array([c[0], v[0]]), cr[:, 0], vr[:, 0],
                                  pr[:, 0], np.ascontiguousarray(lo[:, 0]),
                                  np.ascontiguousarray(hi[:, 0]), self._uprev[0])
        uy, sy = self._solve_axis(np.array([c[1], v[1]]), cr[:, 1], vr[:, 1],
                                  pr[:, 1], np.ascontiguousarray(lo[:, 1]),
                                  np.ascontiguousarray(hi[:, 1]), self._uprev[1])
        return np.array([ux, uy]), (sx or sy)

    # -- regla del capture point -------------------------------------------
    def _adjust(self, sched, k, c, v, com_ref, vcom_ref, adj):
        """Corre la pisada en curso según el error del capture point.

        p = p_anterior + paso + k (xi - xi_ref). Cada paso hereda el desplazamiento anterior.
        Solo se corrige en la primera parte del vuelo (`freeze`).
        """
        t = k * self.dt
        err = capture_point(c, v, self.omega) - capture_point(com_ref[k],
                                                             vcom_ref[k], self.omega)
        mx, my = float(adj.get("max", 0.18)), float(adj.get("max_y", 0.05))
        for leg in ("L", "R"):
            sched._extend(leg, t)
            s = sched.sw[leg]
            j = bisect.bisect_right(s["land"], t)
            if j >= len(s["lift"]) or t < s["lift"][j]:
                continue                        # ese pie esta en el suelo
            span = s["land"][j] - s["lift"][j]
            if span <= 0.0 or (t - s["lift"][j]) / span > float(adj.get("freeze", 0.6)):
                continue                        # ya casi aterrizando: no se toca
            prev = s["pto"][j - 1][:2] if j > 0 else sched.p0[leg][:2]
            corr = np.clip(float(adj.get("k", 1.0)) * err, [-mx, -my], [mx, my])
            want = prev + sched.dx[:2] + corr
            nom = sched.p0[leg][:2] + (j + 1) * sched.dx[:2]
            want = nom + np.clip(want - nom, [-mx, -my], [mx, my])   # tope total
            delta = want - s["pto"][j][:2]
            if np.any(np.abs(delta) > 1e-9):
                sched.nudge_landing(leg, j, delta)
                return np.abs(want - nom)
        return None

    # -- horizonte deslizante ----------------------------------------------
    def plan(self, sched, com0, vcom0, com_ref, vcom_ref, zmp_ref, n_total,
             dist=None, adjust=None):
        """Genera (com, vcom, zmp, sat) a paso de control, para n_total pasos.

        com_ref/vcom_ref/zmp_ref: referencia analitica (arrays (M,2)) en la misma
            rejilla de paso dt; M ha de cubrir n_total + el horizonte.
        dist: (indice_de_control, dv(2)) = patada instantanea en la velocidad del
            CoM [m/s].  Es el "empujon".
        adjust: None, o dict del ajuste por capture point
            {"k": ganancia, "max": tope en x [m], "max_y": tope en y [m],
             "freeze": fraccion del vuelo tras la cual ya no se corrige}
        """
        omega, dt = self.omega, self.dt
        c = np.array(com0, float)
        v = np.array(vcom0, float)
        com = np.zeros((n_total, 2))
        vcom = np.zeros((n_total, 2))
        zmp = np.zeros((n_total, 2))
        sat = np.zeros(n_total, dtype=bool)
        self._uprev = np.array(zmp_ref[0], float)
        ch, sh = math.cosh(omega * dt), math.sinh(omega * dt)
        n_adj, adj_max = 0, np.zeros(2)
        u = np.array(zmp_ref[0], float)
        hit = False
        for k in range(n_total):
            if dist is not None and k == int(dist[0]):
                v = v + np.asarray(dist[1], float)      # el empujon
                k_solve = True
            else:
                k_solve = False
            if k % self.n_sub == 0 or k_solve:
                u, hit = self._solve(c, v, k, com_ref, vcom_ref, zmp_ref, sched)
                self._uprev = u
            com[k] = c
            vcom[k] = v
            zmp[k] = u
            sat[k] = hit
            if adjust is not None:
                got = self._adjust(sched, k, c, v, com_ref, vcom_ref, adjust)
                if got is not None:
                    n_adj += 1
                    adj_max = np.maximum(adj_max, got)
            d = c - u                                   # integracion exacta
            c = u + d * ch + (v / omega) * sh
            v = omega * d * sh + v * ch
        return {"com": com, "vcom": vcom, "zmp": zmp, "sat": sat,
                "n_adj": n_adj, "adj_max": adj_max}


# ---------------------------------------------------------------------------
# 3) Interfaz lista para usar (la que llama sim_mpc_walk.py)
# ---------------------------------------------------------------------------
def plan_mpc(plan, z_c: float, com0, vcom0, dt: float, t_end: float,
             push=None, adjust=False, planner: MPCPlanner | None = None,
             margin: float = 0.02, vcom0_dcm: bool = True) -> dict:
    """Marcha con MPC a partir de un pi_plus_lipm.WalkPlan.

    Devuelve el dict que usa sim_walk_lipm.plan_walk como com_planner, con las trayectorias,
    la saturación del ZMP, el ajuste de pisadas y la referencia analítica. Arranca con la
    velocidad del patrón periódico, salvo que se indique vcom0.
    """
    planner = planner or MPCPlanner(z_c, dt=dt, margin=margin)
    com0 = np.asarray(com0, float)[:2]      # el LIPM es solo x,y
    vcom0 = np.asarray(vcom0, float)[:2]
    n_total = int(round(t_end / dt)) + 1
    t_ext = t_end + planner.horizon_time + 2.0 * plan.T

    # Referencia analitica sobre una rejilla extendida: el MPC mira al futuro,
    # asi que necesita el patron un poco mas alla del final de la marcha.
    _, _, _, Z_ext = plan.build(dt, t_ext)
    com_a, vcom_a, _ = plip.reference_com(Z_ext, dt, z_c, com0[:2])
    if vcom0_dcm and not np.any(vcom0):
        vcom0 = np.array(vcom_a[0], float)

    sched = FootSchedule(plan.pL0, plan.pR0, T=plan.T, step_len=plan.L,
                         step_height=plan.h, swing_frac=plan.sf)
    adj = None if not adjust else (adjust if isinstance(adjust, dict) else {})
    out = planner.plan(sched, com0, vcom0, com_a, vcom_a, Z_ext, n_total,
                       dist=push, adjust=adj)

    PL, PR, onL, onR = sched.build(dt, t_end)
    return {
        "PL": PL[:n_total], "PR": PR[:n_total], "B": plan.build(dt, t_end)[2],
        "Z": out["zmp"], "com": out["com"], "vcom": out["vcom"],
        "sat": out["sat"], "contact_L": onL[:n_total], "contact_R": onR[:n_total],
        "com_analitico": com_a[:n_total], "vcom_analitico": vcom_a[:n_total],
        "zmp_analitico": Z_ext[:n_total], "n_adj": out["n_adj"],
        "adj_max": out["adj_max"],
    }


def plan_ff(plan, z_c: float, com0, vcom0, dt: float, t_end: float,
            push=None, vcom0_dcm: bool = True, clip: float | None = 0.35) -> dict:
    """Patrón analítico en lazo abierto, para comparar con el MPC.

    Con un empujón el CoM diverge. `clip` limita ese desvío para que la simulación no
    llegue a valores enormes; None lo deja libre.
    """
    n_total = int(round(t_end / dt)) + 1
    t_ext = t_end + 2.0 * plan.T
    com0 = np.asarray(com0, float)[:2]
    vcom0 = np.asarray(vcom0, float)[:2]
    _, _, _, Z_ext = plan.build(dt, t_ext)
    com_a, vcom_a, _ = plip.reference_com(Z_ext, dt, z_c, com0[:2])
    if vcom0_dcm and not np.any(vcom0):
        vcom0 = np.array(vcom_a[0], float)
    com, vcom = analytic_plan_with_push(Z_ext, dt, z_c, com0, vcom0, n_total,
                                        dist=push)
    if clip is not None:
        nom = com_a[:n_total]
        com = nom + np.clip(com - nom, -clip, clip)
    sched = FootSchedule(plan.pL0, plan.pR0, T=plan.T, step_len=plan.L,
                         step_height=plan.h, swing_frac=plan.sf)
    PL, PR, onL, onR = sched.build(dt, t_end)
    return {
        "PL": PL[:n_total], "PR": PR[:n_total], "B": plan.build(dt, t_end)[2],
        "Z": Z_ext[:n_total], "com": com, "vcom": vcom,
        "sat": np.zeros(n_total, dtype=bool), "contact_L": onL[:n_total],
        "contact_R": onR[:n_total], "com_analitico": com_a[:n_total],
        "vcom_analitico": vcom_a[:n_total], "zmp_analitico": Z_ext[:n_total],
        "n_adj": 0, "adj_max": np.zeros(2),
    }


def make_hook(push=None, adjust=False, ff: bool = False, **mpc_kwargs):
    """Devuelve el com_planner que usa sim_walk_lipm.plan_walk.

    push       : None o (velocidad [m/s], instante [s]) del empujón
    adjust     : False, True o dict con {"k", "max", "max_y", "freeze"}
    ff         : True para lazo abierto
    mpc_kwargs : parámetros de MPCPlanner
    """

    def hook(plan, z_c, com0, dt, t_end):
        dist = None
        if push is not None:
            v_p, t_p = push
            dist = (int(round(t_p / dt)), np.array([v_p, 0.0]))
        if ff:
            return plan_ff(plan, z_c, com0, np.zeros(2), dt, t_end, push=dist)
        planner = MPCPlanner(z_c, dt=dt, **mpc_kwargs)
        return plan_mpc(plan, z_c, com0, np.zeros(2), dt, t_end, push=dist,
                        adjust=adjust, planner=planner)

    return hook


def analytic_plan_with_push(Z, dt: float, z_c: float, com0, vcom0, n_total: int,
                            dist=None):
    """CoM que resulta del ZMP analítico en lazo abierto, con un empujón."""
    omega = plip.omega_from(z_c)
    c = np.array(com0, float)
    v = np.array(vcom0, float)
    com = np.zeros((n_total, 2))
    vcom = np.zeros((n_total, 2))
    ch, sh = math.cosh(omega * dt), math.sinh(omega * dt)
    for k in range(n_total):
        if dist is not None and k == int(dist[0]):
            v = v + np.asarray(dist[1], float)
        com[k], vcom[k] = c, v
        p = np.asarray(Z[k], float)
        d = c - p
        c = p + d * ch + (v / omega) * sh
        v = omega * d * sh + v * ch
    return com, vcom
