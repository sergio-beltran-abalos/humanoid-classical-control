"""Detección de contactos y reloj de la marcha.

Un pie cuenta como apoyado cuando su fuerza supera un umbral durante varios pasos, para
no cambiar de apoyo por ruido.
"""

import numpy as np


class DetectorContactos:
    def __init__(self, peso, dt, fraccion_on=0.02, fraccion_off=0.01, persistencia=0.02):
        if peso <= 0 or dt <= 0 or not 0 <= fraccion_off < fraccion_on:
            raise ValueError("Parámetros de contacto inválidos")
        self.on, self.off = peso * fraccion_on, peso * fraccion_off
        self.dt, self.persistencia = dt, persistencia
        self.activo = {f: False for f in "LR"}
        self.tiempo = {f: 0.0 for f in "LR"}

    def actualizar(self, fuerzas):
        for f in "LR":
            fuerza = float(fuerzas[f])
            if not np.isfinite(fuerza) or fuerza < 0:
                raise ValueError("Fuerza normal inválida")
            candidato = fuerza >= (self.off if self.activo[f] else self.on)
            if candidato == self.activo[f]:
                self.tiempo[f] = 0.0
            else:
                self.tiempo[f] += self.dt
                if self.tiempo[f] + 1e-12 >= self.persistencia:
                    self.activo[f] = candidato
                    self.tiempo[f] = 0.0
        return [f for f in "LR" if self.activo[f]]


class ContactoNoConfirmado(RuntimeError):
    pass


class RelojMarcha:
    """Reloj del plan que espera a que el pie de apoyo cargue peso.

    Al terminar el doble apoyo, si el siguiente pie todavía no pisa, el reloj se detiene. Si
    el contacto no llega en un tiempo límite, la prueba se corta.
    """

    def __init__(self, dt, espera_max=0.6):
        if not np.isfinite(dt) or dt <= 0 or not np.isfinite(espera_max) or espera_max < 0:
            raise ValueError('Parámetros del reloj inválidos')
        self.dt, self.espera_max = dt, espera_max
        self.t, self.espera, self.espera_total = 0.0, 0.0, 0.0
        self.eventos = []
        self.t_fisico = 0.0
        self.pendiente = None
        self.tick = 0
        self.perdida_apoyo_s = self.perdida_apoyo_max_s = 0.0

    def avanzar(self, plan, contactos):
        self.t_fisico += self.dt
        if self.pendiente is not None and self.pendiente['pie'] in contactos:
            evento = self.pendiente.copy()
            evento['retraso_s'] = self.t_fisico - evento.pop('t_previsto_fisico')
            self.eventos.append(evento)
            self.pendiente = None
        # Multiplicación por contador entero: acumular dt introduce errores que
        # cambian de lado los nodos del horizonte justo en un cambio de contacto.
        siguiente = min((self.tick + 1) * self.dt, plan.duracion)
        actual = plan.segmento(self.t)
        if actual['tipo'] == 'SS' and actual['apoyo'][0] not in contactos:
            self.perdida_apoyo_s += self.dt
            self.perdida_apoyo_max_s = max(self.perdida_apoyo_s, self.perdida_apoyo_max_s)
        else:
            self.perdida_apoyo_s = 0.0
        nuevo = plan.segmento(siguiente)
        if actual["tipo"] == "SS" and nuevo is not actual:
            self.pendiente = dict(
                paso=actual['paso'], pie=actual['libre'], t_previsto_fisico=self.t_fisico
            )
            if actual['libre'] in contactos:
                self.eventos.append(dict(paso=actual['paso'], pie=actual['libre'], retraso_s=0.0))
                self.pendiente = None
        if actual['tipo'] == 'DS' and nuevo['tipo'] == 'SS':
            apoyo = nuevo['apoyo'][0]
            if apoyo not in contactos:
                self.espera += self.dt
                self.espera_total += self.dt
                if self.espera > self.espera_max:
                    raise ContactoNoConfirmado(
                        f"Paso {nuevo['paso']}: pie de apoyo {apoyo} sin carga confirmada "
                        f"tras {self.espera_max:.2f} s de transferencia"
                    )
                return self.t
        self.espera = 0.0
        self.tick += 1
        self.t = siguiente
        return self.t

    @property
    def bajada_busqueda(self):
        return 0.0


def iteraciones_fase(n, reloj=None, plan=None):
    if reloj is None:
        yield from range(n)
        return
    # Cota finita independiente de que el contacto llegue o no.
    extra = int(np.ceil(plan.n_pasos * reloj.espera_max / reloj.dt)) + 2
    for k in range(n + extra):
        if reloj.t >= plan.duracion - 1e-9:
            break
        yield k
