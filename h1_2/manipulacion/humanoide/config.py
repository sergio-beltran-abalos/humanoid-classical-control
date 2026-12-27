"""
Constants of the Unitree H1-2 humanoid shared by all the scripts.

Model: h1_2_handless.urdf (official from Unitree, unitree_ros repository, BSD-3 license).
27 joints: 6 per leg, 1 in the torso and 7 per arm, no fingers. The copy h1_2_pybullet.urdf
is used; it only has two changes: every <material> has a name (PyBullet rejects the original
without it) and the sensor links (logo/imu/camera/lidar) have a mass of 1 g (without inertia
PyBullet gives them 1 kg each and the mass would not match Pinocchio).
"""

import os

import numpy as np

CARPETA_PROYECTO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URDF_PATH = os.path.join(CARPETA_PROYECTO, "..", "urdf", "h1_2_description", "h1_2_pybullet.urdf")

# Floating base frame (in the URDF and in Pinocchio)
BASE_FRAME = "pelvis"
TORSO_FRAME = "torso_link"

# Feet: ankle link (roll) that holds the sole
FOOT_LINKS = {"L": "left_ankle_roll_link", "R": "right_ankle_roll_link"}
SOLE_FRAMES = {"L": "left_sole", "R": "right_sole"}

# Wrists (last link of each arm): the hand tasks go here
HAND_LINKS = {"L": "left_wrist_yaw_link", "R": "right_wrist_yaw_link"}

# Palms: center of the inner face of each wrist, the one that presses the box in the
# two-hand grasp. Of the three wrist links (measured from the STLs) the widest is wrist_roll
# (10 cm long in x, from y = -3.66 to +3.5 cm on the left one, mirrored on the right), so it
# is the one that touches the box: the palm is the center of its inner face. The y axis of the
# palm frame is the normal of that face (it points outwards on the left hand and inwards on
# the right one).
PALM_LINKS = {"L": "left_wrist_roll_link", "R": "right_wrist_roll_link"}
PALM_FRAMES = {"L": "left_palm", "R": "right_palm"}
PALM_OFFSET = {"L": np.array([0.05, -0.0366, 0.0]), "R": np.array([0.05, 0.0366, 0.0])}
# Links that can touch the box on each hand (to measure the grip force)
GRIP_LINKS = {
    lado: [f"{s}_wrist_roll_link", f"{s}_wrist_pitch_link", f"{s}_wrist_yaw_link"]
    for lado, s in (("L", "left"), ("R", "right"))
}

# The sole is 4.5 cm below the ankle frame (measured from the STL).
SOLE_OFFSET = np.array([0.0, 0.0, -0.045])

# Conservative rectangle inside the flat lower face of the STL [m].
# The bounding box of the whole foot is not its support surface: the toe gets narrower
# and the edges are 5 mm higher. See verificar_geometria_suela.
# Flat sole: x=[-.081,.169], maximum width .076; at x=.169 width .042.
FOOT_X = (-0.075, 0.130)
FOOT_Y = (-0.037, 0.037)

# Pelvis height with q = 0 that leaves the sole at ground level:
# 0.1632 (hip) + 0.4 (thigh) + 0.4 (shank) + 0.02 (ankle) + 0.045 (sole)
ALTURA_BASE_Q0 = 1.03


def postura_nominal(motor_names):
    """
    Standing posture with the knees slightly bent (more stable and away from the
    straight-knee singularity). Hip + knee + ankle add up to 0 so that the foot is flat.
    Elbows a little bent so that the forearms do not touch the hips.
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
