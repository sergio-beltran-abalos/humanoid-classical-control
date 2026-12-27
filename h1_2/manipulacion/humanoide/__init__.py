"""H1-2 project package: simulation (PyBullet) and model (Pinocchio) of the humanoid."""

from .config import URDF_PATH, FOOT_LINKS, SOLE_FRAMES, postura_nominal
from .robot import Robot
from .modelo import Pin
from . import almacen
