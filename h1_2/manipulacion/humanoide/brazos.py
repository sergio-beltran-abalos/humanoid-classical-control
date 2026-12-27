"""
Control por torque de los brazos para el agarre por fricción.

Una referencia de posición que penetra en una caja puede generar grandes fuerzas
de contacto y saturación. El servo de posición no regula directamente la fuerza
de apriete. Este controlador añade una fuerza nominal mediante J^T f; todavía no
incluye realimentación de fuerza ni garantiza el equilibrio completo de la caja.

Ley de control (clase de dinámica: espacio articular + J^T F):
    tau = g(q) + Kp (q_ref - q) + Kd (dq_ref - dq) + J_palma^T f_apriete
  - g(q): gravedad con Pinocchio (RNEA con v = a = 0). Si la caja ya está en el modelo
    (Pin.poner_carga), g incluye su peso: el brazo no "se cae" al levantarla.
  - q_ref, dq_ref: los del HQP (mismo modelo de referencia que el resto del cuerpo).
  - f_apriete: fuerza de cada palma sobre la caja, normal a su cara (N newtons).
El resto de las articulaciones (piernas, cintura, muñecas) siguen con servo de
posición.
"""

import numpy as np
import pinocchio as pin

from .config import PALM_FRAMES
from .referencias import ReferenciaLineal

# Ganancias por tipo de articulación (Kp [Nm/rad], Kd [Nm s/rad]), ajustadas en simulación
# para la inercia del brazo (~0.02-0.05 kg m^2).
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
        self.proyector_pd = None  # opcional: separar torque PD de direcciones de apriete
        robot.modo_torque(self.idx)
        # Resto de motores: siguen con servo de posición
        self.idx_pos = np.array(
            [i for i in range(len(robot.motor_names)) if i not in set(self.idx)], int
        )

    def feedforward(self, medido, fuerza_apriete):
        """
        g(q) + J^T f con el modelo medido (Pin ya actualizado con el estado real).
        fuerza_apriete: N [N] que cada palma ejerce hacia la caja.
        La palma izquierda empuja en -y_palma y la derecha en +y_palma (ver config).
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
        """PD + feedforward con el estado actual; llamar en cada paso de simulación."""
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
