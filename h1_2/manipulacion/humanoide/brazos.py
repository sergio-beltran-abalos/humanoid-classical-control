"""
Torque control of the arms for the friction grasp.

A position reference that goes into a box can create large contact forces and saturation,
because the position servo does not regulate the grip force directly. This controller adds a
nominal force through J^T f; it has no force feedback and does not guarantee the full
equilibrium of the box.

Control law (dynamics class: joint space + J^T F):
    tau = g(q) + Kp (q_ref - q) + Kd (dq_ref - dq) + J_palm^T f_grip
  - g(q): gravity with Pinocchio (RNEA with v = a = 0). If the box is already in the model
    (Pin.poner_carga), g includes its weight: the arm does not drop when lifting it.
  - q_ref, dq_ref: those of the HQP (same reference model as the rest of the body).
  - f_grip: force of each palm on the box, normal to its face (N newtons).
The other joints (legs, waist, wrists) stay with position servos.
"""

import numpy as np
import pinocchio as pin

from .config import PALM_FRAMES
from .referencias import ReferenciaLineal

# Gains per joint type (Kp [Nm/rad], Kd [Nm s/rad]), tuned in simulation for the arm
# inertia (~0.02-0.05 kg m^2).
GANANCIAS = {
    "shoulder_pitch": (150.0, 6.0),
    "shoulder_roll": (150.0, 6.0),
    "shoulder_yaw": (60.0, 2.0),
    "elbow": (80.0, 3.0),
}


class ControlBrazos:
    def __init__(self, robot):
        self.robot = robot
        self.idx = np.array(
            [i for i, n in enumerate(robot.motor_names) if any(g in n for g in GANANCIAS)], int
        )
        self.nombres = [robot.motor_names[i] for i in self.idx]
        self.kp = np.array(
            [next(v[0] for g, v in GANANCIAS.items() if g in n) for n in self.nombres]
        )
        self.kd = np.array(
            [next(v[1] for g, v in GANANCIAS.items() if g in n) for n in self.nombres]
        )
        self.q_ref = robot.get_joints()[self.idx]
        self.dq_ref = np.zeros(len(self.idx))
        self.tau_ff = np.zeros(len(self.idx))
        self.tau = np.zeros(len(self.idx))
        self.interpolador = None
        self.proyector_pd = None  # optional: separate the PD torque from the grip directions
        robot.modo_torque(self.idx)
        # Other motors: they stay with position servos
        self.idx_pos = np.array(
            [i for i in range(len(robot.motor_names)) if i not in set(self.idx)], int
        )

    def feedforward(self, medido, fuerza_apriete):
        """
        g(q) + J^T f with the measured model (Pin already updated with the real state).
        fuerza_apriete: N [N] that each palm applies towards the box.
        The left palm pushes along -y_palm and the right one along +y_palm (see config).
        """
        g = pin.computeGeneralizedGravity(medido.model, medido.data, medido.q)
        g_brazos = g[medido.pin_v_indices[self.idx]]
        tau_ap = np.zeros(len(self.idx))
        if fuerza_apriete > 0:
            for lado, signo in (("L", -1.0), ("R", 1.0)):
                R = medido.pose(PALM_FRAMES[lado])[1]
                f = signo * fuerza_apriete * R[:, 1]
                J = medido.jacobian(PALM_FRAMES[lado])[:3, 6 + self.idx]
                tau_ap += J.T @ f
        return g_brazos + tau_ap, g_brazos, tau_ap

    def referencia(self, qa_ref, dqa_ref, tau_ff):
        self.q_ref = np.asarray(qa_ref)[self.idx]
        self.dq_ref = np.asarray(dqa_ref)[self.idx]
        self.tau_ff = np.asarray(tau_ff)
        if self.interpolador is not None:
            self.interpolador.programar(self.q_ref, self.robot.pasos_fisicos)
        self.robot.referencia_torque(self.idx, self.q_ref, self.dq_ref)

    def activar_interpolacion_referencia(self, periodo):
        self.interpolador = ReferenciaLineal(
            self.q_ref, periodo, self.robot.sim_dt, self.robot.pasos_fisicos
        )

    def aplicar(self):
        """PD + feedforward with the current state; call it at every simulation step."""
        st = self.robot.get_joints_vel(self.idx)
        qr, dqr = (
            self.interpolador.evaluar(self.robot.pasos_fisicos)
            if self.interpolador is not None
            else (self.q_ref, self.dq_ref)
        )
        self.robot.referencia_torque(self.idx, qr, dqr)
        pd = self.kp * (qr - st[0]) + self.kd * (dqr - st[1])
        if self.proyector_pd is not None:
            pd = self.proyector_pd @ pd
        tau = self.tau_ff + pd
        self.tau = self.robot.set_torques(self.idx, tau)
        return self.tau
