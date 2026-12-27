"""Gestos de brazos y cabeza del PI Plus.

Una línea de tiempo devuelve la postura objetivo en cada instante, que se usa como
tarea de postura del control de cuerpo completo.

Signos (medidos con cinemática directa):
    r_shoulder_pitch = -2.0  levanta el brazo (mano a ~0.55 m)
    r_shoulder_roll  = -1.0  abre el brazo hacia afuera
"""

from __future__ import annotations

import math

import numpy as np

import pi_plus_robot as ppr

ARM_HEAD_KEYS = ("shoulder", "upper_arm", "elbow", "wrist", "head")


def arm_head_mask(names) -> np.ndarray:
    return np.array([any(k in nm for k in ARM_HEAD_KEYS) for nm in names])


class Gestures:
    """Reproductor de una secuencia de gestos que se repite en bucle."""

    def __init__(self, names):
        self.names = names
        self.idx = {n: i for i, n in enumerate(names)}
        self.mask = arm_head_mask(names)
        self.rest = np.array([ppr.DEFAULT_ANGLES.get(n, 0.0) for n in names])
        self.segments = [
            ("quieto",   1.0, self._idle),
            ("saludar",  3.2, self._wave),
            ("mirar",    2.6, self._look),
            ("celebrar", 2.6, self._celebrate),
            ("quieto",   1.0, self._idle),
        ]
        self.total = sum(d for _, d, _ in self.segments)

    # --- gestos individuales (modifican q en el lugar; u en [0,1]) ---
    def _idle(self, u, q):
        pass

    def _wave(self, u, q):
        i = self.idx
        s = math.sin(2 * math.pi * 1.6 * u)
        q[i["r_shoulder_pitch_joint"]] = -2.0
        q[i["r_shoulder_roll_joint"]] = -0.75 + 0.30 * s
        q[i["r_elbow_joint"]] = 0.70 + 0.25 * math.sin(2 * math.pi * 1.6 * u + 0.6)
        q[i["r_wrist_joint"]] = 0.35 * s

    def _look(self, u, q):
        i = self.idx
        q[i["head_yaw_joint"]] = 0.9 * math.sin(2 * math.pi * u)
        q[i["head_pitch_joint"]] = 0.15 + 0.1 * math.sin(4 * math.pi * u)

    def _celebrate(self, u, q):
        i = self.idx
        s = math.sin(2 * math.pi * 1.5 * u)
        for side, sign in (("r", -1.0), ("l", 1.0)):
            q[i[f"{side}_shoulder_pitch_joint"]] = -2.3
            q[i[f"{side}_shoulder_roll_joint"]] = sign * 0.5
            q[i[f"{side}_elbow_joint"]] = 0.5 + 0.30 * s
        q[i["head_pitch_joint"]] = 0.55

    # --- interfaz ---
    def segment_bounds(self):
        """Lista de (nombre, t_inicio, duracion)."""
        out, acc = [], 0.0
        for name, dur, _ in self.segments:
            out.append((name, acc, dur))
            acc += dur
        return out

    def label(self, t: float) -> str:
        tt = t % self.total
        acc = 0.0
        for name, dur, _ in self.segments:
            if tt < acc + dur:
                return name
            acc += dur
        return self.segments[-1][0]

    def pose(self, t: float):
        """Devuelve (q_target, mask, peso) para la tarea de postura."""
        tt = t % self.total
        acc = 0.0
        for _, dur, fn in self.segments:
            if tt < acc + dur:
                q = self.rest.copy()
                fn((tt - acc) / dur, q)
                return q, self.mask, 12.0
            acc += dur
        return self.rest.copy(), self.mask, 12.0
