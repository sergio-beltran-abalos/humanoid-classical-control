"""Interpolación de referencias articulares entre dos pasos del controlador."""

import numpy as np


class TramoQuintico:
    """Trayectoria quíntica desde la posición, velocidad y aceleración actuales hasta el reposo."""

    def __init__(self, t0, duracion, p0, v0, a0, destino):
        self.t0, self.T = float(t0), float(duracion)
        p0, v0, a0, destino = (np.asarray(x, float) for x in (p0, v0, a0, destino))
        if (
            not np.isfinite(self.t0)
            or not np.isfinite(self.T)
            or self.T <= 0
            or any(x.shape != p0.shape or not np.all(np.isfinite(x)) for x in (p0, v0, a0, destino))
        ):
            raise ValueError('Condiciones de tramo quíntico inválidas')
        c0, c1, c2 = p0, self.T * v0, 0.5 * self.T**2 * a0
        rhs = np.stack([destino - c0 - c1 - c2, -c1 - 2 * c2, -2 * c2])
        ultimos = np.linalg.solve(
            np.array([[1.0, 1.0, 1.0], [3.0, 4.0, 5.0], [6.0, 12.0, 20.0]]), rhs
        )
        self.coef = np.concatenate([np.stack([c0, c1, c2]), ultimos], axis=0)

    def evaluar(self, t):
        s = np.clip((t - self.t0) / self.T, 0.0, 1.0)
        c = self.coef
        p = sum(c[k] * s**k for k in range(6))
        v = sum(k * c[k] * s ** (k - 1) for k in range(1, 6)) / self.T
        a = sum(k * (k - 1) * c[k] * s ** (k - 2) for k in range(2, 6)) / self.T**2
        return p, v, a


class ReferenciaLineal:
    def __init__(self, q_inicial, periodo, dt, tick):
        self.q0 = np.asarray(q_inicial, float).copy()
        self.q1 = self.q0.copy()
        if (
            not np.all(np.isfinite(self.q0))
            or not np.isfinite(periodo)
            or not np.isfinite(dt)
            or dt <= 0
            or periodo < dt
        ):
            raise ValueError('Parámetros de referencia lineal inválidos')
        self.n = int(round(periodo / dt))
        self.T = self.n * dt
        if not np.isclose(self.T, periodo, rtol=0, atol=1e-10):
            raise ValueError('El periodo debe ser múltiplo del paso físico')
        self.tick0 = int(tick) - self.n

    def programar(self, q_siguiente, tick):
        q = np.asarray(q_siguiente, float)
        if q.shape != self.q1.shape or not np.all(np.isfinite(q)):
            raise ValueError('Nodo articular inválido')
        self.q0, self.q1, self.tick0 = self.q1.copy(), q.copy(), int(tick)

    def evaluar(self, tick):
        paso = max(0, int(tick) - self.tick0)
        h = min(paso / self.n, 1.0)
        v = (self.q1 - self.q0) / self.T if paso < self.n else np.zeros_like(self.q1)
        return self.q0 + h * (self.q1 - self.q0), v
