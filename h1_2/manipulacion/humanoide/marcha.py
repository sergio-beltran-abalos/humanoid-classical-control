"""
Plan de la caminata: pisadas, fases de apoyo, ZMP de referencia, regiones de soporte y
trayectoria del pie en el aire (notas de la clase 07, sección 7.1):

  - Secuencia de pisadas conocida y tiempos de transición entre contactos.
  - Apoyo simple: la región de soporte es el pie apoyado.  Doble apoyo: la envolvente
    convexa de los dos pies.  El ZMP de referencia está en el centro del pie de apoyo
    y en doble apoyo pasa linealmente de un pie al otro.
  - Pie en el aire: xy con el polinomio sigma(s) = 10 s^3 - 15 s^4 + 6 s^5 y
    z(s) = z_suelo + h sin^2(pi s),  s = (t - t0) / Ts.  Si la pisada gira (H1-2: giro
    en el sitio), la orientación va por la geodésica R0 exp(sigma(s) log(R0^T R1)).
"""

import numpy as np
import pinocchio as pin

from .config import FOOT_X, FOOT_Y
from .modelo import envolvente_convexa
from .referencias import TramoQuintico

# Punto de referencia del ZMP bajo el pie; no es el centro del rectángulo reducido.
OFF_X = 0.044


def altura_vuelo(s, T, altura, perfil='seno2'):
    """Altura, velocidad y aceleración de una misma curva de vuelo."""
    s = float(np.clip(s, 0.0, 1.0))
    if T <= 0 or altura < 0 or perfil not in ('seno2', 'c2'):
        raise ValueError('Perfil vertical inválido')
    if perfil == 'c2':
        h = 64 * s**3 * (1 - s) ** 3
        dh = 192 * s**2 - 768 * s**3 + 960 * s**4 - 384 * s**5
        ddh = 384 * s - 2304 * s**2 + 3840 * s**3 - 1920 * s**4
    else:
        h = np.sin(np.pi * s) ** 2
        dh = np.pi * np.sin(2 * np.pi * s)
        ddh = 2 * np.pi**2 * np.cos(2 * np.pi * s)
    return altura * h, altura * dh / T, altura * ddh / T**2


def centro_pie(pos, R):
    """Punto de referencia del ZMP para una pisada, en el mundo."""
    return np.asarray(pos) + np.asarray(R) @ [OFF_X, 0.0, 0.0]


def rectangulo_reducido(pos, R, *margen):
    """
    Esquinas (antihorario) de la planta reducida: margen = (mx, my) igual adelante y atrás,
    o (mx_atras, mx_adelante, my). H1-2: el tobillo pitch (60 Nm) solo lleva el CoP a
    ~9 cm delante del tobillo, aunque la punta esté a 17 cm -> margen delantero mayor.
    """
    if len(margen) == 2:
        (ma, my), md = margen, margen[0]
    else:
        ma, md, my = margen
    esq = np.array(
        [
            [FOOT_X[0] + ma, FOOT_Y[0] + my, 0],
            [FOOT_X[1] - md, FOOT_Y[0] + my, 0],
            [FOOT_X[1] - md, FOOT_Y[1] - my, 0],
            [FOOT_X[0] + ma, FOOT_Y[1] - my, 0],
        ]
    )
    return (np.asarray(pos) + esq @ np.asarray(R).T)[:, :2]


class PlanMarcha:
    """
    pies0  : {"L": (pos, R), "R": (pos, R)} poses iniciales de las plantas.
    pasos  : [(pie, avance), ...] avance de cada pisada respecto de la posición inicial
             de ese pie (el último paso suele juntar los pies).  avance es un número
             (solo en x) o un par (dx, dy) para pasos con desplazamiento lateral (fase 6:
             pisadas optimizadas que esquivan un obstáculo), o un dict {"pos", "R"} con
             la pose absoluta de la pisada (pasos con giro; z se conserva).
    Tiempos: t_inicio (doble apoyo inicial), t_ss (apoyo simple), t_ds (doble apoyo entre
             pasos), t_final (doble apoyo final).  El plan empieza en t = 0.
    """

    def __init__(
        self,
        pies0,
        pasos,
        t_inicio,
        t_ss,
        t_ds,
        t_final,
        altura,
        margen=(0.02, 0.012),
        zmp_adentro=0.0,
        fraccion_vuelo=1.0,
        retraso_xy=0.0,
        perfil_vertical='seno2',
    ):
        """
        zmp_adentro   : el ZMP de referencia se pone este tanto hacia el centro (en y) desde
                        el centro del pie de apoyo -> menos balanceo lateral del CoM.
        fraccion_vuelo: fracción del apoyo simple que dura el vuelo del pie; el resto el pie
                        ya está apoyado (toca el piso antes del doble apoyo).
        retraso_xy    : fracción del vuelo al inicio y al final en que el pie solo sube/baja
                        (el avance xy ocurre en el medio): evita que la punta roce el piso en
                        pasos largos o laterales (fase 6).
        """
        if not pasos or min(t_inicio, t_ss, t_ds, t_final) <= 0:
            raise ValueError('Se necesitan pisadas y duraciones positivas')
        if not 0 < fraccion_vuelo <= 1 or not 0 <= retraso_xy < 0.5 or altura < 0:
            raise ValueError('Parámetros de vuelo inválidos')
        self.altura, self.margen = altura, margen
        self.t_ss = t_ss
        self.fraccion_vuelo = fraccion_vuelo
        self.retraso_xy = retraso_xy
        if perfil_vertical not in ('seno2', 'c2'):
            raise ValueError('Perfil vertical desconocido')
        self.perfil_vertical = perfil_vertical
        plan = {f: (np.array(pies0[f][0], float), np.array(pies0[f][1], float)) for f in "LR"}
        medio = 0.5 * (centro_pie(*plan["L"]) + centro_pie(*plan["R"]))

        def zmp_pie(f):
            # "hacia adentro" = hacia el otro pie (no hacia la línea media inicial: con pasos
            # laterales los dos pies pueden quedar del mismo lado de esa línea)
            # Se mueve a lo largo del eje lateral del pie (eje y de la planta): con pies
            # girados (giro en el sitio) "adentro" ya no es el eje y del mundo.
            c = centro_pie(*plan[f]).copy()
            otro = centro_pie(*plan["R" if f == "L" else "L"])
            lateral = np.asarray(plan[f][1])[:, 1]
            c += np.sign(lateral @ (otro - c)) * zmp_adentro * lateral
            return c

        self.segmentos = []
        t = 0.0

        def agregar(tipo, T, apoyo, libre, zmp_a, zmp_b, destino=None, paso=0):
            nonlocal t
            self.segmentos.append(
                dict(
                    tipo=tipo,
                    t0=t,
                    t1=t + T,
                    apoyo=list(apoyo),
                    libre=libre,
                    zmp_a=np.asarray(zmp_a)[:2],
                    zmp_b=np.asarray(zmp_b)[:2],
                    destino=destino,
                    paso=paso,
                    plan={f: (v[0].copy(), v[1].copy()) for f, v in plan.items()},
                )
            )
            t += T

        primero = "L" if pasos[0][0] == "R" else "R"  # pie de apoyo del paso 1
        agregar("DS", t_inicio, "LR", None, medio, zmp_pie(primero))
        for k, (f, avance) in enumerate(pasos, start=1):
            s = "L" if f == "R" else "R"
            p0, R0 = plan[f]
            p1, R1 = p0.copy(), R0
            if isinstance(avance, dict):  # pose absoluta (giro)
                p1[:2] = np.asarray(avance["pos"], float)[:2]
                R1 = np.asarray(avance["R"], float)
            else:
                d = np.atleast_1d(np.asarray(avance, float))
                p1[0] = pies0[f][0][0] + d[0]
                if d.size > 1:
                    p1[1] = pies0[f][0][1] + d[1]
            zmp_s = zmp_pie(s)
            agregar("SS", t_ss, s, f, zmp_s, zmp_s, destino=(p1, R1), paso=k)
            plan[f] = (p1, R1)
            if k < len(pasos):  # doble apoyo: el ZMP pasa al pie que acaba de pisar
                agregar("DS", t_ds, "LR", None, zmp_s, zmp_pie(f), paso=k)
            else:
                medio = 0.5 * (centro_pie(*plan["L"]) + centro_pie(*plan["R"]))
                agregar("DS", t_final, "LR", None, zmp_s, medio, paso=k)
        self.duracion = t
        self.n_pasos = len(pasos)

    def ajustar_pisada(self, i, d, t_actual=None):
        """
        Corrección de la pisada por DCM: el pie libre del apoyo simple i pisa en
        destino_nominal + d (xy). Se mueven también lo que depende de esa pisada: la pose
        planificada de ese pie en los segmentos siguientes y los ZMP de referencia que estaban
        sobre él (doble apoyo siguiente, su apoyo simple y el doble apoyo de después).
        """
        sg = self.segmentos[i]
        if t_actual is not None:
            if sg['tipo'] != 'SS' or not sg['t0'] - 1e-10 <= t_actual < sg[
                't0'
            ] + self.fraccion_vuelo * (sg['t1'] - sg['t0']):
                raise ValueError('Solo se replantea XY durante el vuelo de esta pisada')
            t_actual = max(float(t_actual), sg['t0'])
            pxy, vxy, axy = self._estado_xy(sg, t_actual)
        sg.setdefault("destino_nom", (sg["destino"][0].copy(), sg["destino"][1]))
        sg.setdefault("d_aplicado", np.zeros(2))
        d = np.asarray(d, float)[:2]
        inc = d - sg["d_aplicado"]
        sg["d_aplicado"] = d.copy()
        f = sg["libre"]
        p = sg["destino_nom"][0].copy()
        p[:2] += d
        sg["destino"] = (p, sg["destino"][1])
        if t_actual is not None:
            final = sg['t0'] + self.fraccion_vuelo * (sg['t1'] - sg['t0'])
            sg['_tramo_xy'] = TramoQuintico(t_actual, final - t_actual, pxy, vxy, axy, p[:2])
        etapa = 0
        for sj in self.segmentos[i + 1 :]:
            final = sj is self.segmentos[-1]
            if etapa == 0:  # doble apoyo: el ZMP llega al pie movido
                sj["zmp_b"] = sj["zmp_b"] + (inc / 2 if final else inc)
            elif etapa == 1:  # apoyo simple sobre el pie movido
                sj["zmp_a"], sj["zmp_b"] = sj["zmp_a"] + inc, sj["zmp_b"] + inc
            elif etapa == 2:  # doble apoyo: el ZMP sale del pie movido
                sj["zmp_a"] = sj["zmp_a"] + inc
                if final:
                    sj["zmp_b"] = sj["zmp_b"] + inc / 2
            etapa += 1
            pf = sj["plan"][f][0].copy()
            pf[:2] += inc
            sj["plan"][f] = (pf, sj["plan"][f][1])
            if sj["tipo"] == "SS" and sj["libre"] == f:
                break

    def pesos_pisadas(self, t):
        """
        {índice del apoyo simple i: peso a}: el ZMP de referencia (y la región de soporte)
        en t se mueve a·d si la pisada del apoyo simple i se mueve d (lo mismo que hace
        ajustar_pisada). Para el MPC con pisadas como variables (Herdt et al. 2010).
        Segmentos: 0 = DS inicial, SS en índices impares, DS en pares.
        """
        j = self.indice_segmento(t)
        sg = self.segmentos[j]
        s = float(np.clip((t - sg["t0"]) / (sg["t1"] - sg["t0"]), 0.0, 1.0))
        final = j == len(self.segmentos) - 1
        w = {}
        if sg["tipo"] == "SS":
            if j - 2 >= 1:  # pie de apoyo = el que pisó en j-2
                w[j - 2] = 1.0
        elif j >= 1:  # DS: el ZMP pasa del pie de j-3 al de j-1
            w[j - 1] = s / 2 if final else s
            if j - 3 >= 1:
                w[j - 3] = (1 - s) + (s / 2 if final else 0.0)
        return w

    # ------------------------------------------------------------------ consultas
    def indice_segmento(self, t):
        """Fase en el instante t, con una tolerancia para el redondeo del reloj en las fronteras."""
        return next(
            (k for k, sg in enumerate(self.segmentos) if t < sg['t1'] - 1e-10),
            len(self.segmentos) - 1,
        )

    def segmento(self, t):
        return self.segmentos[self.indice_segmento(t)]

    def zmp_ref(self, t):
        sg = self.segmento(t)
        s = np.clip((t - sg["t0"]) / (sg["t1"] - sg["t0"]), 0.0, 1.0)
        return sg["zmp_a"] + s * (sg["zmp_b"] - sg["zmp_a"])

    def region(self, t, plan=None, reparto_fijo=False):
        """Región de soporte prevista en t (pies reducidos por el margen de seguridad)."""
        sg = self.segmento(t)
        plan = plan or sg["plan"]
        if reparto_fijo and sg['tipo'] == 'DS':
            # Con el reparto de fuerzas fijo, el CoP está en la suma de Minkowski ponderada de las
            # plantas: es una región interior a la envolvente y se mueve con las pisadas (pesos_pisadas).
            j = next(i for i, item in enumerate(self.segmentos) if item is sg)
            s = float(np.clip((t - sg['t0']) / (sg['t1'] - sg['t0']), 0, 1))
            if j == 0:
                target = self.segmentos[1]['apoyo'][0]
                aL = (1 - s) * 0.5 + s * (target == 'L')
            else:
                anterior = self.segmentos[j - 1]
                old = anterior['apoyo'][0]
                new = anterior['libre']
                target_weight = s / 2 if j == len(self.segmentos) - 1 else s
                aL = (1 - target_weight) * (old == 'L') + target_weight * (new == 'L')
            L = rectangulo_reducido(*plan['L'], *self.margen)
            R = rectangulo_reducido(*plan['R'], *self.margen)
            return envolvente_convexa(np.array([aL * l + (1 - aL) * r for l in L for r in R]))
        pts = np.vstack([rectangulo_reducido(*plan[f], *self.margen) for f in sg["apoyo"]])
        return envolvente_convexa(pts)

    def _estado_xy(self, sg, t):
        if '_tramo_xy' in sg:
            return sg['_tramo_xy'].evaluar(t)
        T = (sg['t1'] - sg['t0']) * self.fraccion_vuelo
        s = np.clip((t - sg['t0']) / T, 0.0, 1.0)
        r = self.retraso_xy
        sx = np.clip((s - r) / (1 - 2 * r), 0.0, 1.0)
        sig = 10 * sx**3 - 15 * sx**4 + 6 * sx**5
        ds = (30 * sx**2 - 60 * sx**3 + 30 * sx**4) / (T * (1 - 2 * r)) if 0 < sx < 1 else 0.0
        dds = (60 * sx - 180 * sx**2 + 120 * sx**3) / (T * (1 - 2 * r)) ** 2 if 0 < sx < 1 else 0.0
        p0 = sg['plan'][sg['libre']][0][:2]
        delta = sg['destino'][0][:2] - p0
        return p0 + sig * delta, ds * delta, dds * delta

    def pie_libre(self, t, origen=None, con_giro=False, segmento=None):
        """
        (pos, vel, R) deseados del pie en el aire durante el apoyo simple.
        con_giro=True devuelve además la velocidad angular: (pos, vel, R, w).
        """
        sg = self.segmento(t) if segmento is None else segmento
        if sg['tipo'] != 'SS':
            raise ValueError(
                'La referencia de vuelo requiere un segmento SS explícito en su extremo final'
            )
        f = sg["libre"]
        p0, R0 = origen if origen is not None else sg["plan"][f]
        p1, R1 = sg["destino"]
        T = (sg["t1"] - sg["t0"]) * self.fraccion_vuelo
        s = np.clip((t - sg["t0"]) / T, 0.0, 1.0)
        r = self.retraso_xy
        sx = np.clip((s - r) / (1 - 2 * r), 0.0, 1.0)  # avance xy en el medio
        sig = 10 * sx**3 - 15 * sx**4 + 6 * sx**5
        dsig = (30 * sx**2 - 60 * sx**3 + 30 * sx**4) / (T * (1 - 2 * r)) if 0 < sx < 1 else 0.0
        pos = p0 + sig * (p1 - p0)
        vel = dsig * (p1 - p0)
        if '_tramo_xy' in sg:
            if origen is not None:
                raise ValueError('El tramo XY replanteado ya tiene su origen C2')
            pos[:2], vel[:2], _ = self._estado_xy(sg, t)
        hz, vz, _ = altura_vuelo(s, T, self.altura, self.perfil_vertical)
        pos[2] = p0[2] + sig * (p1[2] - p0[2]) + hz
        vel[2] = dsig * (p1[2] - p0[2]) + vz
        if not con_giro:
            return pos, vel, R0
        # orientación por la geodésica (giro alrededor de un eje fijo, perfil sigma)
        eje_ang = pin.log3(np.asarray(R0).T @ np.asarray(R1))
        R = np.asarray(R0) @ pin.exp3(sig * eje_ang)
        w = np.asarray(R0) @ (dsig * eje_ang)  # en ejes del mundo
        return pos, vel, R, w
