"""
Constantes del humanoide roboto_origin (Atom01) compartidas por todos los scripts.
"""
import os

import numpy as np

CARPETA_PROYECTO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URDF_PATH = os.path.join(CARPETA_PROYECTO, "urdf", "roboto_origin.urdf")

# Marco de la base flotante (en el URDF y en Pinocchio)
BASE_FRAME = "base_link"
TORSO_FRAME = "torso_link"

# Pies: eslabón del tobillo (roll) al que está unida la planta
FOOT_LINKS = {"L": "left_ankle_roll_link", "R": "right_ankle_roll_link"}
SOLE_FRAMES = {"L": "left_sole", "R": "right_sole"}

# La planta del pie está 4.5 cm debajo del marco del tobillo (medido del STL).
SOLE_OFFSET = np.array([0.0, 0.0, -0.045])

# Rectángulo de la planta, en el marco de la planta [m] (medido del STL):
# 15.8 cm de largo (x) y 5.8 cm de ancho (y).
FOOT_X = (-0.054, 0.104)
FOOT_Y = (-0.029, 0.029)

# Altura de base_link con q = 0 para que la planta quede a ras del suelo
ALTURA_BASE_Q0 = 0.756


def postura_nominal(motor_names):
    """
    Postura de pie con rodillas ligeramente flexionadas (más estable y lejos de la
    singularidad de rodilla estirada). Cadera + rodilla + tobillo suman 0 para que
    el pie quede plano.
    """
    q = np.zeros(len(motor_names))
    for i, n in enumerate(motor_names):
        if "thigh_pitch" in n:
            q[i] = -0.25
        elif "knee" in n:
            q[i] = 0.50
        elif "ankle_pitch" in n:
            q[i] = -0.25
        elif "elbow_pitch" in n:
            q[i] = 0.30
    return q
