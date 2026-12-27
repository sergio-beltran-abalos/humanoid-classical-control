"""
Constants of the roboto_origin humanoid (Atom01) shared by all the scripts.
"""
import os

import numpy as np

CARPETA_PROYECTO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URDF_PATH = os.path.join(CARPETA_PROYECTO, "urdf", "roboto_origin.urdf")

# Floating base frame (in the URDF and in Pinocchio)
BASE_FRAME = "base_link"
TORSO_FRAME = "torso_link"

# Feet: ankle link (roll) that holds the sole
FOOT_LINKS = {"L": "left_ankle_roll_link", "R": "right_ankle_roll_link"}
SOLE_FRAMES = {"L": "left_sole", "R": "right_sole"}

# The sole is 4.5 cm below the ankle frame (measured from the STL).
SOLE_OFFSET = np.array([0.0, 0.0, -0.045])

# Sole rectangle, in the sole frame [m] (measured from the STL):
# 15.8 cm long (x) and 5.8 cm wide (y).
FOOT_X = (-0.054, 0.104)
FOOT_Y = (-0.029, 0.029)

# Height of base_link with q = 0 that leaves the sole at ground level
ALTURA_BASE_Q0 = 0.756


def postura_nominal(motor_names):
    """
    Standing posture with the knees slightly bent (more stable and away from the
    straight-knee singularity). Hip + knee + ankle add up to 0 so that the foot is flat.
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
