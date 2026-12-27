"""Control de cuerpo completo jerárquico, con proyección al espacio nulo.

Resuelve las tareas por niveles, de modo que una de menor prioridad no afecta a las
de arriba. Niveles (el orden se cambia con `order`):
    pies > CoM (x, y) > torso (z, orientación) > postura de brazos y cabeza

Para cada nivel i (Siciliano y Slotine, 1991):

    Jp  = J_i N_{i-1}
    z   = Jp^+ (k_i e_i - J_i v_{i-1})
    v_i = v_{i-1} + N_{i-1} z
    N_i = N_{i-1} (I - Jp^+ Jp)          con Jp^+ = pseudoinversa amortiguada

El orden importa: con pies > torso > CoM el centro de masa queda 59 mm atrás, y con
pies > CoM > torso, 11 mm. Un nivel ocupa todas las direcciones de su jacobiano,
aunque no las necesite.

Si un nivel pide más velocidad de la permitida se recorta solo su aporte (alpha en
[0, 1]). Así no se dañan los niveles superiores.
"""

from __future__ import annotations

import numpy as np

import pi_plus_pin as ppin

# Orden por defecto: primero el contacto (pies), luego el balance (CoM), luego el
# torso y por ultimo la postura de brazos/cabeza.  Los pies son el contacto con
# el suelo: son lo unico que no deberia incumplirse nunca.
ORDEN_DEFECTO = ("pies", "com", "base", "postura")


# ---------------------------------------------------------------------------
# Pseudoinversa amortiguada
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# WBC jerarquico
# ---------------------------------------------------------------------------
class HierarchicalQP:
    """Control de cuerpo completo por niveles, con proyección al espacio nulo.

    Tiene la misma interfaz de solve que WholeBodyController.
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
        # w_feet / w_torso / eps se aceptan solo por compatibilidad con la firma
        # de WholeBodyController: en una jerarquia estricta no hay pesos.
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

        # --- Diagnostico (para poder mostrar la jerarquia y el espacio nulo) ---
        self.steps = 0
        self.rank = {}           # {nivel: [rangos]} del jacobiano proyectado
        self.null_dims = []      # grados de libertad libres al final
        self.leak = []           # ||Jc v - k e|| (fuga de la tarea de prioridad 1)
        self.leak_pos = []       # idem, solo posicion de los pies (m/s)
        self.alpha_hist = []     # {nivel: alpha} por paso (1 = cumplido)
        self.n_top = []          # componentes de v en el tope de la caja

    # -- utilidades de tarea -------------------------------------------------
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
        """Factor alpha en [0, 1] para que v + alpha dv respete los límites de velocidad."""
        with np.errstate(divide="ignore", invalid="ignore"):
            pos = np.where(dv > 0.0, (hi - v) / dv, np.inf)
            neg = np.where(dv < 0.0, (lo - v) / dv, np.inf)
        return float(np.clip(min(pos.min(), neg.min()), 0.0, 1.0))

    def _push(self, J, e, k, v, N, lo, hi):
        """Resuelve un nivel en el espacio nulo disponible.

        Devuelve (v, N, rango, alpha, ||dv||).
        """
        Jp = J @ N                                  # tarea vista desde el espacio nulo
        ep = k * e - J @ v                          # lo que aun falta por cumplir
        m = Jp.shape[0]
        A = Jp @ Jp.T + (self.damping ** 2) * np.eye(m)
        dv = N @ (Jp.T @ np.linalg.solve(A, ep))    # N (Jp)^+ ep
        alpha = self._sat(v, dv, lo, hi)            # recorte solo de este nivel
        v = v + alpha * dv
        # Actualizacion del proyector: quitar del espacio nulo las direcciones
        # que este nivel ya "posee".  P = (Jp)^+ Jp proyecta sobre sus filas.
        P = Jp.T @ np.linalg.solve(A, Jp)
        N = N @ (np.eye(self.nv) - P)
        rank = int(np.sum(np.linalg.svd(Jp, compute_uv=False) > 1e-6))
        return v, N, rank, alpha, float(np.linalg.norm(dv))

    # -- solve ---------------------------------------------------------------
    def solve(self, q, p_feet, R_feet, p_base, R_base, posture=None,
              com=None, base_mask=None) -> np.ndarray:
        """Devuelve v = [base_linvel(3), base_angvel(3), dq(24)] (nv,).

        Misma firma que WholeBodyController.solve, pero resolviendo por niveles.
        """
        model = self.model
        ppin.update_kinematics(model, self.data, q)

        # --- Caja de velocidades: limites articulares + limites de la base ----
        qj = ppin.qj_from_q(model, q, self.ids)
        dq_lo = np.maximum(-self.dq_max, (self.q_min - qj) / self.dt)
        dq_hi = np.minimum(self.dq_max, (self.q_max - qj) / self.dt)
        dq_hi = np.maximum(dq_hi, dq_lo)     # caja factible
        lo = np.r_[-self.v_base_max * np.ones(3),
                   -self.v_base_ang_max * np.ones(3), dq_lo]
        hi = np.r_[self.v_base_max * np.ones(3),
                   self.v_base_ang_max * np.ones(3), dq_hi]

        # --- Tareas del instante --------------------------------------------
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

        # --- Resolucion por niveles (jerarquia estricta) ---------------------
        v = np.zeros(self.nv)
        N = np.eye(self.nv)          # espacio nulo disponible (empieza siendo todo)
        alpha, rank_por_nivel = {}, {}

        for nombre in self.order:
            if nombre not in tareas:
                continue
            J, e, k = tareas[nombre]
            v, N, r, a, _d = self._push(J, e, k, v, N, lo, hi)
            alpha[nombre] = a
            rank_por_nivel[nombre] = r

        # La caja ya se respeto nivel a nivel; esto es solo un seguro numerico.
        v = np.clip(v, lo, hi)
        n_top = int(np.sum((np.abs(v - hi) < 1e-9) | (np.abs(v - lo) < 1e-9)))

        # --- Diagnostico ------------------------------------------------------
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

    # -- resumen -------------------------------------------------------------
    def summary(self) -> str:
        """Texto con la jerarquia, el espacio nulo y la fuga medida."""
        if not self.steps:
            return "  (HQP: sin datos)"
        nd = np.array(self.null_dims)
        lp = np.array(self.leak_pos) * 1000.0        # mm/s
        nl = np.array(self.leak)
        rp = np.array(self.rank.get("pies", [0]))
        lineas = [
            f"  HQP: {self.steps} resoluciones   orden = {' > '.join(self.order)}",
            f"  Rango jacobiano de pies: {rp.min()}..{rp.max()} filas "
            f"({rp.max()} de {self.nv} gdl los posee la tarea de pies)",
            f"  Espacio nulo libre al final: {nd.min()}..{nd.max()} gdl "
            f"(redundancia para las tareas de abajo)",
            f"  FUGA de la tarea de prioridad 1: max {nl.max():.2e} / "
            f"medio {nl.mean():.2e}  (0 = jerarquia perfecta)",
            f"  Fuga (solo posicion de pies): max {lp.max():.3f} mm/s  "
            f"medio {lp.mean():.3f} mm/s",
            "  Satisfaccion por nivel (alpha: 1 = cumplido, <1 = recortado por limites):",
        ]
        for nm in self.order:
            vals = [a[nm] for a in self.alpha_hist if nm in a]
            if vals:
                va = np.array(vals)
                lineas.append(f"    {nm:<8} alpha min {va.min():.3f}  "
                              f"medio {va.mean():.3f}  (recortado en "
                              f"{int(np.sum(va < 0.999))}/{len(va)} pasos)")
        vt = np.array(self.n_top)
        lineas.append(f"  Componentes de v en el tope de la caja: "
                      f"max {vt.max()}, medio {vt.mean():.1f} de {self.nv}")
        return "\n".join(lineas)


# ---------------------------------------------------------------------------
# Sonda para medir la fuga de cualquier controlador (QP ponderado incluido)
# ---------------------------------------------------------------------------
class PriorityProbe:
    """Envuelve un controlador y mide cuánto se incumple la tarea de los pies."""

    def __init__(self, controller, model, data):
        self.ctrl = controller
        self.model = model
        self.data = data
        self.fL = controller.fL
        self.fR = controller.fR
        self.k_feet = getattr(controller, "k_feet", 25.0)
        self.leak = []           # norma completa (m/s y rad/s mezclados)
        self.leak_pos = []       # solo posicion de los pies (m/s)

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
            return "  (sonda sin datos)"
        nl = np.array(self.leak)
        lp = np.array(self.leak_pos) * 1000.0
        return (f"FUGA de los pies: max {nl.max():.2e} / medio {nl.mean():.2e} "
                f"| posicion: max {lp.max():.3f} mm/s medio {lp.mean():.3f} mm/s")
