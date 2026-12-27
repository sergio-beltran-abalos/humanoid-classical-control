"""Funciones comunes para simular el PI Plus (24 articulaciones) en PyBullet: rutas del
modelo, carga del robot y del piso, y consulta de articulaciones.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pybullet as p
import pybullet_data

# ---------------------------------------------------------------------------
# Rutas (relativas a este archivo, no al directorio de trabajo)
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
ROBOT_DIR = PROJECT_DIR / "robot_urdf" / "pi_plus_24dof"
URDF_SRC = ROBOT_DIR / "urdf" / "pi_plus_24dof.urdf"
MESH_DIR = ROBOT_DIR / "meshes"
PACKAGE_PREFIX = "package://pi_plus_24dof/meshes/"

# Altura inicial de la base, medida en PyBullet para que la suela toque el piso en la
# postura de pie. Es la altura del centro de masa del link raíz, no la de su origen
# (ver pi_plus_pin.base_com_lever).
FOOT_SOLE_OFFSET = 0.0602
START_HEIGHT = 0.36 + FOOT_SOLE_OFFSET  # = 0.4202

# Postura de pie recomendada por el fabricante.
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

# Links de pies y manos
FOOT_LINK = {"left": "l_ankle_roll_link", "right": "r_ankle_roll_link"}
HAND_LINK = {"left": "l_wrist_link", "right": "r_wrist_link"}


# ---------------------------------------------------------------------------
# URDF
# ---------------------------------------------------------------------------
def build_pybullet_urdf() -> str:
    """Copia temporal del URDF con las rutas de las mallas completas."""
    text = URDF_SRC.read_text(encoding="utf-8")
    fixed = text.replace(PACKAGE_PREFIX, MESH_DIR.as_posix() + "/")
    tmp = Path(tempfile.gettempdir()) / "pi_plus_pybullet.urdf"
    tmp.write_text(fixed, encoding="utf-8")
    return str(tmp)


def joint_damping() -> dict:
    """Amortiguamiento viscoso de cada articulación, leído del URDF [N m s].

    PyBullet no lo aplica al cargar el robot; hay que ponerlo con changeDynamics. Sin él,
    las articulaciones de inercia casi nula se aceleran sin control.
    """
    import xml.etree.ElementTree as ET
    root = ET.fromstring(URDF_SRC.read_text(encoding="utf-8"))
    out = {}
    for j in root.findall("joint"):
        dyn = j.find("dynamics")
        out[j.get("name")] = float(dyn.get("damping", 0.0)) if dyn is not None else 0.0
    return out


# ---------------------------------------------------------------------------
# Mundo / carga
# ---------------------------------------------------------------------------
def connect(gui: bool = True) -> int:
    """Abre la conexion con PyBullet (GUI o DIRECT) y devuelve su id."""
    cid = p.connect(p.GUI if gui else p.DIRECT)
    if gui:
        p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
    return cid


def setup_world(gravity: float = -9.81) -> None:
    """Configura la gravedad y agrega el piso."""
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, gravity)
    p.loadURDF("plane.urdf")


def load_robot(base_pos=(0, 0, START_HEIGHT), fixed_base: bool = True):
    """Carga el robot y devuelve su id."""
    return p.loadURDF(build_pybullet_urdf(), base_pos, useFixedBase=fixed_base)


# ---------------------------------------------------------------------------
# Joints
# ---------------------------------------------------------------------------
def revolute_joint_ids(robot: int) -> list[int]:
    """Indices de todos los joints revoluta (movibles)."""
    return [
        i for i in range(p.getNumJoints(robot))
        if p.getJointInfo(robot, i)[2] == p.JOINT_REVOLUTE
    ]


def joint_map(robot: int) -> dict[str, int]:
    """Diccionario {nombre_de_joint: indice}."""
    return {p.getJointInfo(robot, i)[1].decode(): i for i in range(p.getNumJoints(robot))}


def link_map(robot: int) -> dict[str, int]:
    """Diccionario {nombre_de_link: indice}. La base es 'base_link' -> -1."""
    m = {"base_link": -1}
    for i in range(p.getNumJoints(robot)):
        m[p.getJointInfo(robot, i)[12].decode()] = i
    return m


# ---------------------------------------------------------------------------
# Cinematica
# ---------------------------------------------------------------------------
