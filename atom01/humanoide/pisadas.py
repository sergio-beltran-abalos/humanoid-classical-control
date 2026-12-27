"""
Planificación de pisadas por optimización (fase 6), para esquivar un obstáculo.

Idea de Deits & Tedrake (2014) "Footstep planning on uneven terrain with mixed-integer
convex optimization", pero con un NLP continuo (CasADi + IPOPT) porque hay un solo
obstáculo y el lado por el que se esquiva se decide con la estimación inicial.

Variables: posiciones xy de cada pisada  P_1 ... P_n  (pies alternados, orientación fija).
Restricciones (por cada paso k, pie libre f y pie de apoyo s):
  - alcance cinemático respecto del pie de apoyo:  dx in [dx_min, dx_max],
    ancho |dy| in [ancho_min, ancho_max]  (el pie izq. siempre a la izquierda);
  - largo del recorrido del pie libre:  |P_f+ - P_f-| <= recorrido_max  y su parte
    lateral |dy| <= dy_max (los pasos laterales largos son los que desestabilizan);
  - obstáculo: talón, centro y punta del pie (en la pisada y a mitad del recorrido) a
    distancia >= r_seguro del centro del cono  ->  |p - c|^2 >= r_seguro^2
    (restricción no convexa); r_seguro = radio del cono + medio ancho del pie + margen;
  - las dos últimas pisadas son la postura final pedida (pies paralelos frente a la pelota).
Costo:  sum |P_f+ - P_f-|^2 + w_lat * sum (dy - ancho_nom)^2   (pasos cortos y cómodos).
Se busca el menor número de pasos factible (barrido creciente de n).
"""
import time

import casadi as ca
import numpy as np

from .config import FOOT_X
from .marcha import OFF_X


def optimizar_pisadas(pies0, final, obstaculos, n_pasos, primero="L", dx_lim=(-0.03, 0.08),
                      ancho_lim=(0.13, 0.20), recorrido_max=0.14, dy_max=None, ancho_nom=0.145,
                      w_lat=0.5, lado=1.0, verbose=False):
    """
    pies0, final : {"L": xy, "R": xy} posiciones de la planta (marco del tobillo).
    obstaculos   : [(cx, cy, r_seguro), ...] distancia mínima de talón, centro y punta.
    lado         : +1 esquiva por la izquierda, -1 por la derecha (solo estimación inicial).
    Devuelve dict(ok, pasos=[(pie, xy)], P (n x 2), t_sol, costo).
    """
    opti = ca.Opti()
    P = opti.variable(n_pasos, 2)
    pos = {f: ca.DM(np.asarray(pies0[f], float)[:2]).T for f in "LR"}
    pies = []
    costo = 0
    # puntos del pie (respecto del tobillo) que deben quedar lejos: talón, centro y punta
    puntos_pie = [np.array([x, 0.0]) for x in (FOOT_X[0] + 0.03, OFF_X, FOOT_X[1] - 0.03)]
    for k in range(n_pasos):
        f = primero if k % 2 == 0 else ("R" if primero == "L" else "L")
        s = "R" if f == "L" else "L"
        pk = P[k, :]
        d = pk - pos[s]
        sgn = 1.0 if f == "L" else -1.0
        opti.subject_to(opti.bounded(dx_lim[0], d[0], dx_lim[1]))
        opti.subject_to(opti.bounded(ancho_lim[0], sgn * d[1], ancho_lim[1]))
        recorrido = pk - pos[f]
        opti.subject_to(ca.sumsqr(recorrido) <= recorrido_max ** 2)
        if dy_max is not None:                         # desplazamiento lateral por paso
            opti.subject_to(opti.bounded(-dy_max, recorrido[1], dy_max))
        for (cx, cy, rs) in obstaculos:
            c = ca.DM([[cx, cy]])
            for a in (0.0, 0.5):                       # pisada y mitad del recorrido
                for off in puntos_pie:
                    punto = pk - a * recorrido + off.reshape(1, 2)
                    opti.subject_to(ca.sumsqr(punto - c) >= rs ** 2)
        costo += ca.sumsqr(recorrido) + w_lat * (sgn * d[1] - ancho_nom) ** 2
        pos[f] = pk
        pies.append(f)
    # Postura final: los dos últimos pasos dejan cada pie en su lugar final
    for f in "LR":
        opti.subject_to(pos[f] == ca.DM(np.asarray(final[f], float)[:2]).T)
    opti.minimize(costo)
    # Estimación inicial: interpolación recta desviada hacia 'lado' alrededor del obstáculo
    P0 = np.zeros((n_pasos, 2))
    for k, f in enumerate(pies):
        s = (k + 1) / n_pasos
        p = (1 - s) * np.asarray(pies0[f][:2]) + s * np.asarray(final[f][:2])
        for (cx, cy, rs) in obstaculos:
            p[1] += lado * 1.2 * rs * np.sin(np.pi * s)
        P0[k] = p
    opti.set_initial(P, P0)
    opti.solver("ipopt", {"print_time": False},
                {"print_level": 5 if verbose else 0, "max_iter": 500, "tol": 1e-8})
    t0 = time.time()
    try:
        sol = opti.solve()
        ok = True
        Pv = np.asarray(sol.value(P)).reshape(n_pasos, 2)
        J = float(sol.value(costo))
    except RuntimeError:
        ok = False
        Pv = np.asarray(opti.debug.value(P)).reshape(n_pasos, 2)
        J = np.nan
    return dict(ok=ok, pasos=list(zip(pies, Pv)), P=Pv, pies=pies, t_sol=time.time() - t0,
                costo=J, n=n_pasos)


def minimo_pasos(pies0, final, obstaculos, n_min=4, n_max=30, **kw):
    """Barrido creciente de n: devuelve la primera solución factible y el historial."""
    historial = []
    for n in range(n_min, n_max + 1):
        for primero in ("L", "R"):
            r = optimizar_pisadas(pies0, final, obstaculos, n, primero=primero, **kw)
            historial.append((n, primero, r["ok"], r["costo"], r["t_sol"]))
            if r["ok"]:
                return r, historial
    return None, historial


def pasos_para_plan(res, pies0):
    """Convierte las pisadas absolutas en la lista (pie, (dx, dy)) de PlanMarcha."""
    return [(f, (xy[0] - pies0[f][0], xy[1] - pies0[f][1])) for f, xy in res["pasos"]]
