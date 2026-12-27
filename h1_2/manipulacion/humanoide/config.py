"""
Constantes del humanoide Unitree H1-2 compartidas por todos los scripts.

Modelo: h1_2_handless.urdf (oficial de Unitree, repositorio unitree_ros, licencia
BSD-3). 27 articulaciones: 6 por pierna, 1 de torso y 7 por brazo, sin dedos.
Se usa la copia h1_2_pybullet.urdf, idéntica salvo dos cambios: cada <material> tiene
nombre (PyBullet rechaza el original sin eso) y los eslabones de sensores
(logo/imu/camera/lidar) tienen 1 g de masa (sin inercia PyBullet les asigna 1 kg a
cada uno y la masa no coincidiría con Pinocchio).
"""

import os

import numpy as np

CARPETA_PROYECTO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URDF_PATH = os.path.join(CARPETA_PROYECTO, "..", "urdf", "h1_2_description", "h1_2_pybullet.urdf")

# Marco de la base flotante (en el URDF y en Pinocchio)
BASE_FRAME = "pelvis"
TORSO_FRAME = "torso_link"

# Pies: eslabón del tobillo (roll) al que está unida la planta
FOOT_LINKS = {"L": "left_ankle_roll_link", "R": "right_ankle_roll_link"}
SOLE_FRAMES = {"L": "left_sole", "R": "right_sole"}

# Muñecas (último eslabón de cada brazo): ahí irán las tareas de las manos
HAND_LINKS = {"L": "left_wrist_yaw_link", "R": "right_wrist_yaw_link"}

# Palmas: centro de la cara interior de cada muñeca, la que aprieta la caja en el
# agarre bimanual. De los tres eslabones de la muñeca (medidos de los STL) el más
# ancho es wrist_roll (10 cm de largo en x, de y = -3.66 a +3.5 cm en el izquierdo,
# espejo en el derecho), así que es el que toca la caja: la palma es el centro de su
# cara interior. El eje y del marco de la palma es la normal de esa cara (apunta
# hacia afuera en la mano izquierda y hacia adentro en la derecha).
PALM_LINKS = {"L": "left_wrist_roll_link", "R": "right_wrist_roll_link"}
PALM_FRAMES = {"L": "left_palm", "R": "right_palm"}
PALM_OFFSET = {"L": np.array([0.05, -0.0366, 0.0]), "R": np.array([0.05, 0.0366, 0.0])}
# Eslabones que pueden tocar la caja en cada mano (para medir la fuerza de agarre)
GRIP_LINKS = {
    lado: [f"{s}_wrist_roll_link", f"{s}_wrist_pitch_link", f"{s}_wrist_yaw_link"]
    for lado, s in (("L", "left"), ("R", "right"))
}

# La planta del pie está 4.5 cm debajo del marco del tobillo (medido del STL).
SOLE_OFFSET = np.array([0.0, 0.0, -0.045])

# Rectángulo conservador inscrito en la cara inferior plana del STL [m].
# La caja envolvente del pie completo no es su superficie de apoyo: la punta
# se estrecha y los bordes están 5 mm más altos. Ver verificar_geometria_suela.
# Suela plana: x=[-.081,.169], ancho máximo .076; a x=.169 ancho .042.
FOOT_X = (-0.075, 0.130)
FOOT_Y = (-0.037, 0.037)

# Altura de la pelvis con q = 0 para que la planta quede a ras del suelo:
# 0.1632 (cadera) + 0.4 (muslo) + 0.4 (pierna) + 0.02 (tobillo) + 0.045 (planta)
ALTURA_BASE_Q0 = 1.03


def postura_nominal(motor_names):
    """
    Postura de pie con rodillas ligeramente flexionadas (más estable y lejos de la
    singularidad de rodilla estirada). Cadera + rodilla + tobillo suman 0 para que
    el pie quede plano. Codos algo flexionados para que los antebrazos no rocen
    las caderas.
    """
    q = np.zeros(len(motor_names))
    for i, n in enumerate(motor_names):
        if "hip_pitch" in n:
            q[i] = -0.20
        elif "knee" in n:
            q[i] = 0.40
        elif "ankle_pitch" in n:
            q[i] = -0.20
        elif "elbow" in n:
            q[i] = 0.30
    return q
