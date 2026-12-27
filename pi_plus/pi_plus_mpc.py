"""Walking with model predictive control (MPC) on the LIPM and footstep adjustment.

Every 0.05 s one QP per axis is solved, with the ZMP over the horizon (32 steps, 1.6 s) as
the unknown:

    min  sum_k w_com |c_k - c_ref|^2 + w_vel |c'_k - v_ref|^2
             + w_zmp |p_k - p_ref|^2 + w_rate |p_k - p_{k-1}|^2
    s.t. p_k inside the support (bounding box with a margin)

and only the first value is applied. Without disturbances it is almost the same as the
analytic pattern; after a push it moves the ZMP to the edge of the foot to stop the CoM. If
that is not enough, the next footstep moves according to the capture point error:

    p_new = p_previous + step + k (xi - xi_ref)

Two implementation details:
  - The walk starts with the velocity of the periodic pattern. From rest the required ZMP
    would be outside the foot.
  - Over 1.6 s the response grows as cosh(w t) and the QP is ill-conditioned (~1e8), so it
    is divided by max|H| before solving it.
"""

from __future__ import annotations

import bisect
import math

import numpy as np
import proxsuite

import pi_plus_lipm as plip

GRAVITY = 9.81

# ---------------------------------------------------------------------------
# 0) Utilities
# ---------------------------------------------------------------------------
def _smoothstep(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


def capture_point(com, vcom, omega: float) -> np.ndarray:
    """xi = c + c_dot/omega  (DCM, "capture point")."""
    return np.asarray(com, float) + np.asarray(vcom, float) / omega


def lipm_matrices(dt: float, omega: float):
    """Exact LIPM matrices per axis with constant ZMP:  X+ = A X + B u."""
    c, s = math.cosh(omega * dt), math.sinh(omega * dt)
    A = np.array([[c, s / omega], [omega * s, c]])
    B = np.array([1.0 - c, -omega * s])
    return A, B


# ---------------------------------------------------------------------------
# 1) Adjustable footsteps (for the capture point)
# ---------------------------------------------------------------------------
class FootSchedule:
    """Footsteps with their times and the foot trajectories.

    Swing k of a leg with offset `off` starts at (k + off) T and lasts swing_frac T.
    nudge_landing() moves a pending footstep and all the next ones of that leg.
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
        """(position(3), in_contact) of the foot `leg` at time t."""
        self._extend(leg, t)
        s = self.sw[leg]
        k = bisect.bisect_right(s["land"], t)          # swings that already landed
        if k < len(s["lift"]) and t >= s["lift"][k]:   # it is in swing k
            u = (t - s["lift"][k]) / (s["land"][k] - s["lift"][k])
            horiz = s["pfrom"][k] + (s["pto"][k] - s["pfrom"][k]) * _smoothstep(u)
            return horiz + np.array([0.0, 0.0, self.h * math.sin(math.pi * u)]), False
        pos = s["pto"][k - 1] if k > 0 else self.p0[leg]
        return pos.copy(), True

    def contact(self, leg: str, t: float) -> bool:
        return self.state(leg, t)[1]

    def box(self, t: float, margin: float = 0.02):
        """Box (lo_xy(2), hi_xy(2)) that contains the support polygon at t.

        Classic approximation: bounding box of the footprints of the feet in contact, reduced by
        `margin`.  Returns None if there is no contact.
        """
        rects = [plip.foot_rect(self.state(leg, t)[0][:2])
                 for leg in ("L", "R") if self.contact(leg, t)]
        if not rects:
            return None
        pts = np.vstack(rects)
        return pts.min(axis=0) + margin, pts.max(axis=0) - margin

    def nudge_landing(self, leg: str, k: int, delta_xy) -> None:
        """Move footstep k and the next ones of that leg, without cutting the current swing."""
        d3 = np.asarray([*np.asarray(delta_xy, float), 0.0], float)
        if not np.any(np.abs(d3[:2]) > 1e-12):
            return
        s = self.sw[leg]
        s["pto"][k] = s["pto"][k] + d3
        for q in range(k + 1, len(s["pto"])):
            s["pfrom"][q] = s["pfrom"][q] + d3
            s["pto"][q] = s["pto"][q] + d3

    def build(self, dt: float, t_end: float):
        """(PL, PR, contact_L, contact_R) with step dt until t_end."""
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
# 2) ZMP MPC (two QPs, one per axis)
# ---------------------------------------------------------------------------
class MPCPlanner:
    """Receding horizon QP on the ZMP trajectory.

    QP parameters:
        z_c      : CoM height (sets omega = sqrt(g/z_c))
        dt       : control step (that of the plant and the WBC)
        n_sub    : control steps per MPC step  ->  dtm = n_sub*dt
        horizon  : N MPC steps in the horizon
        margin   : how much the box of the support polygon is reduced [m]
        w_com    : weight of the CoM tracking
        w_vel    : weight of the CoM velocity tracking
        w_zmp    : weight for moving away from the ZMP reference (regularization)
        w_rate   : weight of the ZMP smoothness (p_k - p_{k-1})
        w_slope  : the tracking weights grow linearly with k (it stabilizes the MPC: the
                   far future matters more)  [0 = flat]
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

        # --- LIPM response (exact) ---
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
        # Psi[k, j] = response at time k to a unit ZMP at j
        self.Psi_c = np.zeros((self.N + 1, self.N))
        self.Psi_v = np.zeros((self.N + 1, self.N))
        for k in range(1, self.N + 1):
            for j in range(k):
                self.Psi_c[k, j] = phi_c[k - 1 - j]
                self.Psi_v[k, j] = phi_v[k - 1 - j]
        D = np.eye(self.N) - np.eye(self.N, k=-1)
        self.DtD = D.T @ D
        self.D = D

        # tracking weights with a slope
        ramp = 1.0 + float(w_slope) * np.arange(self.N + 1) / self.N
        self.wc = float(w_com) * ramp
        self.wv = float(w_vel) * ramp

        # --- QP (ProxQP, box only) ---
        self.qp = proxsuite.proxqp.dense.QP(self.N, 0, 0, True)
        self.qp.settings.eps_abs = 1e-9
        self.qp.settings.eps_rel = 0.0
        self.qp.settings.verbose = False
        # The LIPM over a 1.6 s horizon is ill-conditioned (the CoM response
        # grows as cosh), so more iterations are needed.
        for attr, val in (("max_iter", 500), ("max_iter_in", 500),
                          ("max_iter_out", 500)):
            if hasattr(self.qp.settings, attr):
                setattr(self.qp.settings, attr, val)

    # -- one axis ----------------------------------------------------------
    def _solve_axis(self, x0, c_ref, v_ref, p_ref, lo, hi, u_prev):
        """Solve the QP of one axis and return (u_0, saturated)."""
        N = self.N
        mid = 0.5 * (lo + hi)
        lo = np.minimum(lo, mid)          # feasible box guaranteed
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
        g[0] -= 2.0 * self.w_rate * u_prev          # smoothness with the previous ZMP

        if not (np.isfinite(H).all() and np.isfinite(g).all()):
            return float(mid[0]), True
        # The QP is normalized (dividing H and g by the same number does not
        # change the minimum): with this conditioning an absolute eps_abs is not reached.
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
        """(ZMP(2), saturated) for the next n_sub control steps."""
        N, ns = self.N, self.n_sub
        idx = np.minimum(k0 + ns * np.arange(N + 1), len(com_ref) - 1)
        cr, vr, pr = com_ref[idx], vcom_ref[idx], zmp_ref[idx][:N]
        lo = np.zeros((N, 2))
        hi = np.zeros((N, 2))
        last = None
        for j in range(N):
            b = sched.box(idx[j] * self.dt, self.margin)
            if b is None:                    # it should never happen: no support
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

    # -- capture point rule ------------------------------------------------
    def _adjust(self, sched, k, c, v, com_ref, vcom_ref, adj):
        """Move the current footstep according to the capture point error.

        p = p_previous + step + k (xi - xi_ref). Each step inherits the previous shift.
        It is only corrected in the first part of the swing (`freeze`).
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
                continue                        # that foot is on the ground
            span = s["land"][j] - s["lift"][j]
            if span <= 0.0 or (t - s["lift"][j]) / span > float(adj.get("freeze", 0.6)):
                continue                        # almost landing: it is not changed
            prev = s["pto"][j - 1][:2] if j > 0 else sched.p0[leg][:2]
            corr = np.clip(float(adj.get("k", 1.0)) * err, [-mx, -my], [mx, my])
            want = prev + sched.dx[:2] + corr
            nom = sched.p0[leg][:2] + (j + 1) * sched.dx[:2]
            want = nom + np.clip(want - nom, [-mx, -my], [mx, my])   # total limit
            delta = want - s["pto"][j][:2]
            if np.any(np.abs(delta) > 1e-9):
                sched.nudge_landing(leg, j, delta)
                return np.abs(want - nom)
        return None

    # -- receding horizon --------------------------------------------------
    def plan(self, sched, com0, vcom0, com_ref, vcom_ref, zmp_ref, n_total,
             dist=None, adjust=None):
        """Generate (com, vcom, zmp, sat) at the control step, for n_total steps.

        com_ref/vcom_ref/zmp_ref: analytic reference (arrays (M,2)) on the same grid with
            step dt; M must cover n_total + the horizon.
        dist: (control_index, dv(2)) = instantaneous change of the CoM velocity
            [m/s].  It is the "push".
        adjust: None, or dict of the capture point adjustment
            {"k": gain, "max": limit in x [m], "max_y": limit in y [m],
             "freeze": fraction of the swing after which it is no longer corrected}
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
                v = v + np.asarray(dist[1], float)      # the push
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
            d = c - u                                   # exact integration
            c = u + d * ch + (v / omega) * sh
            v = omega * d * sh + v * ch
        return {"com": com, "vcom": vcom, "zmp": zmp, "sat": sat,
                "n_adj": n_adj, "adj_max": adj_max}


# ---------------------------------------------------------------------------
# 3) Interface used by sim_mpc_walk.py
# ---------------------------------------------------------------------------
def plan_mpc(plan, z_c: float, com0, vcom0, dt: float, t_end: float,
             push=None, adjust=False, planner: MPCPlanner | None = None,
             margin: float = 0.02, vcom0_dcm: bool = True) -> dict:
    """MPC walk from a pi_plus_lipm.WalkPlan.

    Returns the dict used by sim_walk_lipm.plan_walk as com_planner, with the trajectories, the
    ZMP saturation, the footstep adjustment and the analytic reference. It starts with the
    velocity of the periodic pattern, unless vcom0 is given.
    """
    planner = planner or MPCPlanner(z_c, dt=dt, margin=margin)
    com0 = np.asarray(com0, float)[:2]      # the LIPM is only x,y
    vcom0 = np.asarray(vcom0, float)[:2]
    n_total = int(round(t_end / dt)) + 1
    t_ext = t_end + planner.horizon_time + 2.0 * plan.T

    # Analytic reference on an extended grid: the MPC looks at the future, so it
    # needs the pattern a little beyond the end of the walk.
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
    """Analytic pattern in open loop, to compare with the MPC.

    With a push the CoM diverges. `clip` limits that deviation so that the simulation does not
    reach huge values; None leaves it free.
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
    """Return the com_planner used by sim_walk_lipm.plan_walk.

    push       : None or (velocity [m/s], time [s]) of the push
    adjust     : False, True or dict with {"k", "max", "max_y", "freeze"}
    ff         : True for open loop
    mpc_kwargs : MPCPlanner parameters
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
    """CoM that results from the analytic ZMP in open loop, with a push."""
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
