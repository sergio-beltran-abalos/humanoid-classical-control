"""Common functions to simulate the PI Plus (24 joints) in PyBullet: model paths, loading of the
robot and the ground, and joint queries.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pybullet as p
import pybullet_data

# ---------------------------------------------------------------------------
# Paths (relative to this file, not to the working directory)
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
ROBOT_DIR = PROJECT_DIR / "robot_urdf" / "pi_plus_24dof"
URDF_SRC = ROBOT_DIR / "urdf" / "pi_plus_24dof.urdf"
MESH_DIR = ROBOT_DIR / "meshes"
PACKAGE_PREFIX = "package://pi_plus_24dof/meshes/"

# Initial height of the base, measured in PyBullet so that the sole touches the ground in the
# standing posture. It is the height of the center of mass of the root link, not of its origin
# (see pi_plus_pin.base_com_lever).
FOOT_SOLE_OFFSET = 0.0602
START_HEIGHT = 0.36 + FOOT_SOLE_OFFSET  # = 0.4202

# Standing posture recommended by the manufacturer.
DEFAULT_ANGLES = {
    "r_hip_pitch_joint": -0.25,
    "r_hip_roll_joint": 0.0,
    "r_thigh_joint": 0.0,
    "r_calf_joint": 0.65,
    "r_ankle_pitch_joint": -0.4,
    "r_ankle_roll_joint": 0.0,
    "l_hip_pitch_joint": -0.25,
    "l_hip_roll_joint": 0.0,
    "l_thigh_joint": 0.0,
    "l_calf_joint": 0.65,
    "l_ankle_pitch_joint": -0.4,
    "l_ankle_roll_joint": 0.0,
}

# Foot and hand links
FOOT_LINK = {"left": "l_ankle_roll_link", "right": "r_ankle_roll_link"}
HAND_LINK = {"left": "l_wrist_link", "right": "r_wrist_link"}


# ---------------------------------------------------------------------------
# URDF
# ---------------------------------------------------------------------------
def build_pybullet_urdf() -> str:
    """Temporary copy of the URDF with the full mesh paths."""
    text = URDF_SRC.read_text(encoding="utf-8")
    fixed = text.replace(PACKAGE_PREFIX, MESH_DIR.as_posix() + "/")
    tmp = Path(tempfile.gettempdir()) / "pi_plus_pybullet.urdf"
    tmp.write_text(fixed, encoding="utf-8")
    return str(tmp)


def joint_damping() -> dict:
    """Viscous damping of each joint, read from the URDF [N m s].

    PyBullet does not apply it when loading the robot; it must be set with changeDynamics. Without
    it, the joints with almost zero inertia accelerate without control.
    """
    import xml.etree.ElementTree as ET
    root = ET.fromstring(URDF_SRC.read_text(encoding="utf-8"))
    out = {}
    for j in root.findall("joint"):
        dyn = j.find("dynamics")
        out[j.get("name")] = float(dyn.get("damping", 0.0)) if dyn is not None else 0.0
    return out


# ---------------------------------------------------------------------------
# World / loading
# ---------------------------------------------------------------------------
def connect(gui: bool = True) -> int:
    """Open the connection to PyBullet (GUI or DIRECT) and return its id."""
    cid = p.connect(p.GUI if gui else p.DIRECT)
    if gui:
        p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
    return cid


def setup_world(gravity: float = -9.81) -> None:
    """Set the gravity and add the ground."""
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, gravity)
    p.loadURDF("plane.urdf")


def load_robot(base_pos=(0, 0, START_HEIGHT), fixed_base: bool = True):
    """Load the robot and return its id."""
    return p.loadURDF(build_pybullet_urdf(), base_pos, useFixedBase=fixed_base)


# ---------------------------------------------------------------------------
# Joints
# ---------------------------------------------------------------------------
def revolute_joint_ids(robot: int) -> list[int]:
    """Indices of all the revolute (movable) joints."""
    return [
        i for i in range(p.getNumJoints(robot))
        if p.getJointInfo(robot, i)[2] == p.JOINT_REVOLUTE
    ]


def joint_map(robot: int) -> dict[str, int]:
    """Dictionary {joint_name: index}."""
    return {p.getJointInfo(robot, i)[1].decode(): i for i in range(p.getNumJoints(robot))}


def link_map(robot: int) -> dict[str, int]:
    """Dictionary {link_name: index}. The base is 'base_link' -> -1."""
    m = {"base_link": -1}
    for i in range(p.getNumJoints(robot)):
        m[p.getJointInfo(robot, i)[12].decode()] = i
    return m


# ---------------------------------------------------------------------------
# Kinematics
# ---------------------------------------------------------------------------
