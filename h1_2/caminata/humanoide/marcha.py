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

OFF_X = 0.5 * (FOOT_X[0] + FOOT_X[1])        # centro de la planta respecto del tobillo


def centro_pie(pos, R):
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
    esq = np.array([[FOOT_X[0] + ma, FOOT_Y[0] + my, 0], [FOOT_X[1] - md, FOOT_Y[0] + my, 0],
                    [FOOT_X[1] - md, FOOT_Y[1] - my, 0], [FOOT_X[0] + ma, FOOT_Y[1] - my, 0]])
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

    def __init__(self, pies0, pasos, t_inicio, t_ss, t_ds, t_final, altura,
                 margen=(0.02, 0.012), zmp_adentro=0.0, fraccion_vuelo=1.0, retraso_xy=0.0):
        """
        zmp_adentro   : el ZMP de referencia se pone este tanto hacia el centro (en y) desde
                        el centro del pie de apoyo -> menos balanceo lateral del CoM.
        fraccion_vuelo: fracción del apoyo simple que dura el vuelo del pie; el resto el pie
                        ya está apoyado (toca el piso antes del doble apoyo).
        retraso_xy    : fracción del vuelo al inicio y al final en que el pie solo sube/baja
                        (el avance xy ocurre en el medio): evita que la punta roce el piso en
                        pasos largos o laterales (fase 6).
        """
        self.altura, self.margen = altura, margen
        self.t_ss = t_ss
        self.fraccion_vuelo = fraccion_vuelo
        self.retraso_xy = retraso_xy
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
            self.segmentos.append(dict(
                tipo=tipo, t0=t, t1=t + T, apoyo=list(apoyo), libre=libre,
                zmp_a=np.asarray(zmp_a)[:2], zmp_b=np.asarray(zmp_b)[:2], destino=destino,
                paso=paso, plan={f: (v[0].copy(), v[1].copy()) for f, v in plan.items()}))
            t += T

        primero = "L" if pasos[0][0] == "R" else "R"            # pie de apoyo del paso 1
        agregar("DS", t_inicio, "LR", None, medio, zmp_pie(primero))
        for k, (f, avance) in enumerate(pasos, start=1):
            s = "L" if f == "R" else "R"
            p0, R0 = plan[f]
            p1, R1 = p0.copy(), R0
            if isinstance(avance, dict):                         # pose absoluta (giro)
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
            if k < len(pasos):        # doble apoyo: el ZMP pasa al pie que acaba de pisar
                agregar("DS", t_ds, "LR", None, zmp_s, zmp_pie(f), paso=k)
            else:
                medio = 0.5 * (centro_pie(*plan["L"]) + centro_pie(*plan["R"]))
                agregar("DS", t_final, "LR", None, zmp_s, medio, paso=k)
        self.duracion = t
        self.n_pasos = len(pasos)

    # ------------------------------------------------------------------ consultas
    def segmento(self, t):
        for sg in self.segmentos:
            if t < sg["t1"]:
                return sg
        return self.segmentos[-1]

    def zmp_ref(self, t):
        sg = self.segmento(t)
        s = np.clip((t - sg["t0"]) / (sg["t1"] - sg["t0"]), 0.0, 1.0)
        return sg["zmp_a"] + s * (sg["zmp_b"] - sg["zmp_a"])

    def region(self, t, plan=None):
        """Región de soporte prevista en t (pies reducidos por el margen de seguridad)."""
        sg = self.segmento(t)
        plan = plan or sg["plan"]
        pts = np.vstack([rectangulo_reducido(*plan[f], *self.margen) for f in sg["apoyo"]])
        return envolvente_convexa(pts)

    def pie_libre(self, t, origen=None, con_giro=False):
        """
        (pos, vel, R) deseados del pie en el aire durante el apoyo simple.
        con_giro=True devuelve además la velocidad angular: (pos, vel, R, w).
        """
        sg = self.segmento(t)
        f = sg["libre"]
        p0, R0 = origen if origen is not None else sg["plan"][f]
        p1, R1 = sg["destino"]
        T = (sg["t1"] - sg["t0"]) * self.fraccion_vuelo
        s = np.clip((t - sg["t0"]) / T, 0.0, 1.0)
        r = self.retraso_xy
        sx = np.clip((s - r) / (1 - 2 * r), 0.0, 1.0)           # avance xy en el medio
        sig = 10 * sx**3 - 15 * sx**4 + 6 * sx**5
        dsig = (30 * sx**2 - 60 * sx**3 + 30 * sx**4) / (T * (1 - 2 * r)) if 0 < sx < 1 else 0.0
        pos = p0 + sig * (p1 - p0)
        vel = dsig * (p1 - p0)
        pos[2] = p0[2] + sig * (p1[2] - p0[2]) + self.altura * np.sin(np.pi * s) ** 2
        vel[2] = dsig * (p1[2] - p0[2]) + self.altura * np.pi / T * np.sin(2 * np.pi * s)
        if not con_giro:
            return pos, vel, R0
        # orientación por la geodésica (giro alrededor de un eje fijo, perfil sigma)
        eje_ang = pin.log3(np.asarray(R0).T @ np.asarray(R1))
        R = np.asarray(R0) @ pin.exp3(sig * eje_ang)
        w = np.asarray(R0) @ (dsig * eje_ang)                  # en ejes del mundo
        return pos, vel, R, w
