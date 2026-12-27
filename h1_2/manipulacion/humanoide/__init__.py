"""Paquete del proyecto H1-2: simulación (PyBullet) y modelo (Pinocchio) del humanoide."""

from .config import URDF_PATH, FOOT_LINKS, SOLE_FRAMES, postura_nominal
from .robot import Robot
from .modelo import Pin
from . import almacen
