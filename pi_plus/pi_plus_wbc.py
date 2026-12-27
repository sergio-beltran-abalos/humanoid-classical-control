"""Control cinemático de cuerpo completo con un QP ponderado (ProxQP).

Tareas, con prioridad dada por los pesos:
    pies (posición y orientación), torso, CoM (x, y) y postura de brazos y cabeza
con límites de posición y velocidad articular.
"""

from __future__ import annotations

import math

import numpy as np
import proxsuite

import pi_plus_pin as ppin


class WholeBodyController:
    def __init__(self, model, data, dt=1.0 / 240.0,
                 left_foot="l_ankle_roll_link", right_foot="r_ankle_roll_link",
                 base_link="base_link",
                 k_feet=25.0, k_torso=8.0, k_post=20.0, w_feet=1000.0, w_torso=10.0,
                 dq_max=4.0, v_base_max=2.0, v_base_ang_max=4.0, eps=1e-4):
        self.model = model
        self.data = data
        self.dt = dt
        self.fL = model.getFrameId(left_foot)
        self.fR = model.getFrameId(right_foot)
        self.fB = model.getFrameId(base_link)
        self.ids = ppin.joint_ids(model)
        self.q_min, self.q_max = ppin.joint_limits(model, self.ids)
        self.mass = ppin.total_mass(model)
        self.k_feet, self.k_torso = k_feet, k_torso
        self.k_post = k_post
        self.w_feet, self.w_torso = w_feet, w_torso
        self.dq_max = dq_max
        self.v_base_max = v_base_max
        self.v_base_ang_max = v_base_ang_max
        self.eps = eps
        self.qp = proxsuite.proxqp.dense.QP(model.nv, 0, 0, True)
        # Tolerancia baja: el QP es pequeño (30x30) y mal condicionado.
        self.qp.settings.eps_abs = 1e-12
        self.qp.settings.eps_rel = 0.0
        self.qp.settings.verbose = False
        # Límite de iteraciones, por si el QP no converge.
        for _attr, _val in (("max_iter", 200), ("max_iter_in", 200),
                            ("max_iter_out", 200)):
            if hasattr(self.qp.settings, _attr):
                setattr(self.qp.settings, _attr, _val)

    def solve(self, q, p_feet, R_feet, p_base, R_base, posture=None,
              com=None, base_mask=None) -> np.ndarray:
        """Devuelve v = [base_linvel(3), base_angvel(3), dq(24)].

        posture:   (q_target, mask, w_post) — tarea opcional que lleva ciertos
                   joints (mask=True) hacia q_target. Util para el swing de brazos.
        com:       (com_ref, w_com, k_com) — tarea opcional que lleva el CoM (solo
                   x,y) hacia com_ref. Es el balance LIPM/ZMP.
        base_mask: vector booleano de 6 para elegir que filas de la tarea de base
                   usar (x,y,z,rot). Con el CoM activo conviene desactivar x,y
                   (los define el CoM) y dejar z + orientacion.
        """
        model, data = self.model, self.data
        ppin.update_kinematics(model, data, q)

        # --- T1: pies ---
        JL = ppin.frame_jacobian(model, data, self.fL)
        JR = ppin.frame_jacobian(model, data, self.fR)
        Jc = np.vstack([JL, JR])
        pL, RL = ppin.frame_pose(data, self.fL)
        pR, RR = ppin.frame_pose(data, self.fR)
        e_feet = np.r_[p_feet[0] - pL, ppin.orientation_error(R_feet[0], RL),
                       p_feet[1] - pR, ppin.orientation_error(R_feet[1], RR)]
        v_feet = self.k_feet * e_feet

        # --- T2: base/torso (opcionalmente enmascarada) ---
        pB, RB = ppin.frame_pose(data, self.fB)
        JB = ppin.frame_jacobian(model, data, self.fB)
        e_base = np.r_[p_base - pB, ppin.orientation_error(R_base, RB)]
        if base_mask is not None:
            rows_b = np.where(base_mask)[0]
            JB = JB[rows_b]
            e_base = e_base[rows_b]
        v_base = self.k_torso * e_base

        # --- QP ponderado ---
        stack_J = [math.sqrt(self.w_feet) * Jc, math.sqrt(self.w_torso) * JB]
        stack_v = [math.sqrt(self.w_feet) * v_feet, math.sqrt(self.w_torso) * v_base]

        # --- T3 (opcional): CoM (x,y) ---
        if com is not None:
            com_ref, w_com, k_com = com
            p_com = ppin.com_position(model, data, q)
            J_com = ppin.com_jacobian(model, data, q, self.mass)[:2]
            v_com = k_com * (np.asarray(com_ref)[:2] - p_com[:2])
            stack_J.append(math.sqrt(w_com) * J_com)
            stack_v.append(math.sqrt(w_com) * v_com)

        if posture is not None:
            q_post, mask, w_post = posture
            qj = ppin.qj_from_q(model, q, self.ids)
            rows = np.where(mask)[0]
            if len(rows):
                Jp = np.zeros((len(rows), model.nv))
                Jp[np.arange(len(rows)), 6 + rows] = 1.0
                v_p = self.k_post * (q_post[rows] - qj[rows])
                stack_J.append(math.sqrt(w_post) * Jp)
                stack_v.append(math.sqrt(w_post) * v_p)

        Jw = np.vstack(stack_J)
        vw = np.r_[*stack_v]
        H = Jw.T @ Jw + self.eps * np.eye(model.nv)
        g = -Jw.T @ vw

        qj = ppin.qj_from_q(model, q, self.ids)
        dq_lo = np.maximum(-self.dq_max, (self.q_min - qj) / self.dt)
        dq_hi = np.minimum(self.dq_max, (self.q_max - qj) / self.dt)
        # Si la articulación está fuera de rango, evita que el límite inferior supere al superior.
        dq_hi = np.maximum(dq_hi, dq_lo)
        # La base también se limita; si no, las direcciones sin tarea dejan mal condicionado el QP.
        l_box = np.r_[-self.v_base_max * np.ones(3),
                      -self.v_base_ang_max * np.ones(3), dq_lo]
        u_box = np.r_[self.v_base_max * np.ones(3),
                      self.v_base_ang_max * np.ones(3), dq_hi]

        # Si hay NaN o Inf, no se resuelve y se devuelve velocidad cero.
        if not (np.isfinite(H).all() and np.isfinite(g).all()):
            return np.zeros(model.nv)

        self.qp.init(H, g, None, None, None, None, None, l_box, u_box)
        self.qp.solve()
        # .copy(): results.x apunta a memoria interna de ProxQP que se reescribe
        # en el siguiente solve.
        v = np.array(self.qp.results.x)
        return v if np.isfinite(v).all() else np.zeros(model.nv)
