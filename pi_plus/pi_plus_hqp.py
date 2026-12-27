"""Hierarchical whole-body control with null space projection.

The tasks are solved by levels, so a lower priority one does not affect those above.
Levels (the order can be changed with `order`):
    feet > CoM (x, y) > torso (z, orientation) > arm and head posture

For each level i (Siciliano and Slotine, 1991):

    Jp  = J_i N_{i-1}
    z   = Jp^+ (k_i e_i - J_i v_{i-1})
    v_i = v_{i-1} + N_{i-1} z
    N_i = N_{i-1} (I - Jp^+ Jp)          with Jp^+ = damped pseudoinverse

The order matters: with feet > torso > CoM the center of mass stays 59 mm behind, and with
feet > CoM > torso, 11 mm. A level takes all the directions of its Jacobian, even if it
does not need them.

If a level asks for more velocity than allowed, only its own contribution is clipped (alpha
in [0, 1]). The higher levels are not damaged.
"""

from __future__ import annotations

import numpy as np

import pi_plus_pin as ppin

# Default order: contact first (feet), then balance (CoM), then the torso and
# last the arm/head posture.  The feet are the contact with the ground: the only
# thing that should never be violated.
ORDEN_DEFECTO = ("pies", "com", "base", "postura")


# ---------------------------------------------------------------------------
# Damped pseudoinverse
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Hierarchical WBC
# ---------------------------------------------------------------------------
class HierarchicalQP:
    """Whole-body control by levels, with null space projection.

    It has the same solve interface as WholeBodyController.
    """

    def __init__(self, model, data, dt: float = 1.0 / 240.0,
                 left_foot: str = "l_ankle_roll_link",
                 right_foot: str = "r_ankle_roll_link",
                 base_link: str = "base_link",
                 k_feet: float = 25.0, k_torso: float = 8.0, k_post: float = 20.0,
                 w_feet: float = 1000.0, w_torso: float = 10.0,
                 dq_max: float = 4.0, v_base_max: float = 2.0,
                 v_base_ang_max: float = 4.0, eps: float = 1e-4,
                 damping: float = 1e-4, order=ORDEN_DEFECTO):
        # w_feet / w_torso / eps are accepted only for compatibility with the
        # WholeBodyController signature: a strict hierarchy has no weights.
        self.model = model
        self.data = data
        self.dt = dt
        self.nv = model.nv
        self.fL = model.getFrameId(left_foot)
        self.fR = model.getFrameId(right_foot)
        self.fB = model.getFrameId(base_link)
        self.ids = ppin.joint_ids(model)
        self.q_min, self.q_max = ppin.joint_limits(model, self.ids)
        self.mass = ppin.total_mass(model)
        self.k_feet, self.k_torso, self.k_post = k_feet, k_torso, k_post
        self.dq_max = dq_max
        self.v_base_max = v_base_max
        self.v_base_ang_max = v_base_ang_max
        self.damping = damping
        self.order = tuple(order)

        # --- Diagnostics (to show the hierarchy and the null space) ---
        self.steps = 0
        self.rank = {}           # {level: [ranks]} of the projected Jacobian
        self.null_dims = []      # free degrees of freedom at the end
        self.leak = []           # ||Jc v - k e|| (leak of the priority 1 task)
        self.leak_pos = []       # same, only foot position (m/s)
        self.alpha_hist = []     # {level: alpha} per step (1 = achieved)
        self.n_top = []          # components of v at the edge of the box

    # -- task utilities ------------------------------------------------------
    def _feet_task(self, p_feet, R_feet):
        model, data = self.model, self.data
        JL = ppin.frame_jacobian(model, data, self.fL)
        JR = ppin.frame_jacobian(model, data, self.fR)
        Jc = np.vstack([JL, JR])
        pL, RL = ppin.frame_pose(data, self.fL)
        pR, RR = ppin.frame_pose(data, self.fR)
        e = np.r_[p_feet[0] - pL, ppin.orientation_error(R_feet[0], RL),
                  p_feet[1] - pR, ppin.orientation_error(R_feet[1], RR)]
        return Jc, e

    def _sat(self, v, dv, lo, hi) -> float:
        """Factor alpha in [0, 1] such that v + alpha dv respects the velocity limits."""
        with np.errstate(divide="ignore", invalid="ignore"):
            pos = np.where(dv > 0.0, (hi - v) / dv, np.inf)
            neg = np.where(dv < 0.0, (lo - v) / dv, np.inf)
        return float(np.clip(min(pos.min(), neg.min()), 0.0, 1.0))

    def _push(self, J, e, k, v, N, lo, hi):
        """Solve one level in the available null space.

        Returns (v, N, rank, alpha, ||dv||).
        """
        Jp = J @ N                                  # task seen from the null space
        ep = k * e - J @ v                          # what is still missing
        m = Jp.shape[0]
        A = Jp @ Jp.T + (self.damping ** 2) * np.eye(m)
        dv = N @ (Jp.T @ np.linalg.solve(A, ep))    # N (Jp)^+ ep
        alpha = self._sat(v, dv, lo, hi)            # clipping of this level only
        v = v + alpha * dv
        # Projector update: remove from the null space the directions that this
        # level already "owns".  P = (Jp)^+ Jp projects on its rows.
        P = Jp.T @ np.linalg.solve(A, Jp)
        N = N @ (np.eye(self.nv) - P)
        rank = int(np.sum(np.linalg.svd(Jp, compute_uv=False) > 1e-6))
        return v, N, rank, alpha, float(np.linalg.norm(dv))

    # -- solve ---------------------------------------------------------------
    def solve(self, q, p_feet, R_feet, p_base, R_base, posture=None,
              com=None, base_mask=None) -> np.ndarray:
        """Return v = [base_linvel(3), base_angvel(3), dq(24)] (nv,).

        Same signature as WholeBodyController.solve, but solved by levels.
        """
        model = self.model
        ppin.update_kinematics(model, self.data, q)

        # --- Velocity box: joint limits + base limits -------------------------
        qj = ppin.qj_from_q(model, q, self.ids)
        dq_lo = np.maximum(-self.dq_max, (self.q_min - qj) / self.dt)
        dq_hi = np.minimum(self.dq_max, (self.q_max - qj) / self.dt)
        dq_hi = np.maximum(dq_hi, dq_lo)     # feasible box
        lo = np.r_[-self.v_base_max * np.ones(3),
                   -self.v_base_ang_max * np.ones(3), dq_lo]
        hi = np.r_[self.v_base_max * np.ones(3),
                   self.v_base_ang_max * np.ones(3), dq_hi]

        # --- Tasks of this instant ------------------------------------------
        Jc, e_feet = self._feet_task(p_feet, R_feet)
        pB, RB = ppin.frame_pose(self.data, self.fB)
        JB = ppin.frame_jacobian(model, self.data, self.fB)
        e_base = np.r_[p_base - pB, ppin.orientation_error(R_base, RB)]
        if base_mask is not None:
            rows_b = np.where(base_mask)[0]
            JB = JB[rows_b]
            e_base = e_base[rows_b]

        tareas = {"pies": (Jc, e_feet, self.k_feet),
                  "base": (JB, e_base, self.k_torso)}

        if com is not None:
            com_ref, _w_ignorado, k_com = com
            p_com = ppin.com_position(model, self.data, q)
            J_com = ppin.com_jacobian(model, self.data, q, self.mass)[:2]
            e_com = np.asarray(com_ref)[:2] - p_com[:2]
            tareas["com"] = (J_com, e_com, k_com)

        if posture is not None:
            q_post, mask, _w_ignorado = posture
            rows = np.where(mask)[0]
            if len(rows):
                Jp = np.zeros((len(rows), self.nv))
                Jp[np.arange(len(rows)), 6 + rows] = 1.0
                tareas["postura"] = (Jp, q_post[rows] - qj[rows], self.k_post)

        # --- Solution by levels (strict hierarchy) ---------------------------
        v = np.zeros(self.nv)
        N = np.eye(self.nv)          # available null space (it starts as everything)
        alpha, rank_por_nivel = {}, {}

        for nombre in self.order:
            if nombre not in tareas:
                continue
            J, e, k = tareas[nombre]
            v, N, r, a, _d = self._push(J, e, k, v, N, lo, hi)
            alpha[nombre] = a
            rank_por_nivel[nombre] = r

        # The box was already respected level by level; this is only a numerical safeguard.
        v = np.clip(v, lo, hi)
        n_top = int(np.sum((np.abs(v - hi) < 1e-9) | (np.abs(v - lo) < 1e-9)))

        # --- Diagnostics ------------------------------------------------------
        r1 = rank_por_nivel.get(self.order[0], 0)
        leak = Jc @ v - self.k_feet * e_feet
        self.steps += 1
        for nm, r in rank_por_nivel.items():
            self.rank.setdefault(nm, []).append(r)
        self.null_dims.append(self.nv - int(sum(rank_por_nivel.values())))
        self.leak.append(float(np.linalg.norm(leak)))
        self.leak_pos.append(float(np.linalg.norm(np.r_[leak[0:3], leak[6:9]])))
        self.alpha_hist.append(alpha)
        self.n_top.append(n_top)
        self._rank_pies = rank_por_nivel.get("pies", r1)

        if not np.isfinite(v).all():
            return np.zeros(self.nv)
        return v

    # -- summary -------------------------------------------------------------
    def summary(self) -> str:
        """Text with the hierarchy, the null space and the measured leak."""
        if not self.steps:
            return "  (HQP: no data)"
        nd = np.array(self.null_dims)
        lp = np.array(self.leak_pos) * 1000.0        # mm/s
        nl = np.array(self.leak)
        rp = np.array(self.rank.get("pies", [0]))
        lineas = [
            f"  HQP: {self.steps} solves   order = {' > '.join(self.order)}",
            f"  Rank of the feet Jacobian: {rp.min()}..{rp.max()} rows "
            f"({rp.max()} of {self.nv} DoF belong to the feet task)",
            f"  Free null space at the end: {nd.min()}..{nd.max()} DoF "
            f"(redundancy for the lower tasks)",
            f"  LEAK of the priority 1 task: max {nl.max():.2e} / "
            f"mean {nl.mean():.2e}  (0 = perfect hierarchy)",
            f"  Leak (foot position only): max {lp.max():.3f} mm/s  "
            f"mean {lp.mean():.3f} mm/s",
            "  Achievement per level (alpha: 1 = achieved, <1 = clipped by limits):",
        ]
        for nm in self.order:
            vals = [a[nm] for a in self.alpha_hist if nm in a]
            if vals:
                va = np.array(vals)
                lineas.append(f"    {nm:<8} alpha min {va.min():.3f}  "
                              f"mean {va.mean():.3f}  (clipped in "
                              f"{int(np.sum(va < 0.999))}/{len(va)} steps)")
        vt = np.array(self.n_top)
        lineas.append(f"  Components of v at the edge of the box: "
                      f"max {vt.max()}, mean {vt.mean():.1f} of {self.nv}")
        return "\n".join(lineas)


# ---------------------------------------------------------------------------
# Probe to measure the leak of any controller (weighted QP included)
# ---------------------------------------------------------------------------
class PriorityProbe:
    """Wrap a controller and measure how much the feet task is violated."""

    def __init__(self, controller, model, data):
        self.ctrl = controller
        self.model = model
        self.data = data
        self.fL = controller.fL
        self.fR = controller.fR
        self.k_feet = getattr(controller, "k_feet", 25.0)
        self.leak = []           # full norm (m/s and rad/s mixed)
        self.leak_pos = []       # only foot position (m/s)

    def solve(self, q, p_feet, R_feet, p_base, R_base, posture=None,
              com=None, base_mask=None):
        v = self.ctrl.solve(q, p_feet, R_feet, p_base, R_base,
                            posture=posture, com=com, base_mask=base_mask)
        ppin.update_kinematics(self.model, self.data, q)
        Jc = np.vstack([ppin.frame_jacobian(self.model, self.data, self.fL),
                        ppin.frame_jacobian(self.model, self.data, self.fR)])
        pL, RL = ppin.frame_pose(self.data, self.fL)
        pR, RR = ppin.frame_pose(self.data, self.fR)
        e = np.r_[p_feet[0] - pL, ppin.orientation_error(R_feet[0], RL),
                  p_feet[1] - pR, ppin.orientation_error(R_feet[1], RR)]
        r = Jc @ v - self.k_feet * e
        self.leak.append(float(np.linalg.norm(r)))
        self.leak_pos.append(float(np.linalg.norm(np.r_[r[0:3], r[6:9]])))
        return v

    def summary(self) -> str:
        if not self.leak:
            return "  (probe without data)"
        nl = np.array(self.leak)
        lp = np.array(self.leak_pos) * 1000.0
        return (f"LEAK of the feet: max {nl.max():.2e} / mean {nl.mean():.2e} "
                f"| position: max {lp.max():.3f} mm/s mean {lp.mean():.3f} mm/s")
