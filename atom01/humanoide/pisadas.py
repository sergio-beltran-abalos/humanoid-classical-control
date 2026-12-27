"""
Footstep planning by optimization (phase 6), to avoid an obstacle.

Idea from Deits & Tedrake (2014) "Footstep planning on uneven terrain with mixed-integer
convex optimization", but with a continuous NLP (CasADi + IPOPT): there is a single obstacle
and the initial guess decides the side.

Variables: xy position of each footstep  P_1 ... P_n  (alternating feet, fixed orientation).
Constraints (for each step k, swing foot f and stance foot s):
  - kinematic reach from the stance foot:  dx in [dx_min, dx_max],
    width |dy| in [ancho_min, ancho_max]  (the left foot always on the left);
  - path length of the swing foot:  |P_f+ - P_f-| <= recorrido_max  and its lateral part
    |dy| <= dy_max (long lateral steps are the ones that destabilize);
  - obstacle: heel, center and toe (at the footstep and at half of the path) at a
    distance >= r_seguro from the cone center  ->  |p - c|^2 >= r_seguro^2
    (non-convex constraint); r_seguro = cone radius + half foot width + margin;
  - the last two footsteps are the requested final posture (parallel feet at the ball).
Cost:  sum |P_f+ - P_f-|^2 + w_lat * sum (dy - ancho_nom)^2   (short and comfortable steps).
The smallest feasible number of steps is used (increasing sweep of n).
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
    pies0, final : {"L": xy, "R": xy} sole positions (ankle frame).
    obstaculos   : [(cx, cy, r_seguro), ...] minimum distance of heel, center and toe.
    lado         : +1 goes around on the left, -1 on the right (initial guess only).
    Returns dict(ok, pasos=[(foot, xy)], P (n x 2), t_sol, costo).
    """
    opti = ca.Opti()
    P = opti.variable(n_pasos, 2)
    pos = {f: ca.DM(np.asarray(pies0[f], float)[:2]).T for f in "LR"}
    pies = []
    costo = 0
    # foot points (relative to the ankle) that must stay away: heel, center and toe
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
        if dy_max is not None:                         # lateral displacement per step
            opti.subject_to(opti.bounded(-dy_max, recorrido[1], dy_max))
        for (cx, cy, rs) in obstaculos:
            c = ca.DM([[cx, cy]])
            for a in (0.0, 0.5):                       # footstep and midpoint of the path
                for off in puntos_pie:
                    punto = pk - a * recorrido + off.reshape(1, 2)
                    opti.subject_to(ca.sumsqr(punto - c) >= rs ** 2)
        costo += ca.sumsqr(recorrido) + w_lat * (sgn * d[1] - ancho_nom) ** 2
        pos[f] = pk
        pies.append(f)
    # Final posture: the last two steps leave each foot at its final place
    for f in "LR":
        opti.subject_to(pos[f] == ca.DM(np.asarray(final[f], float)[:2]).T)
    opti.minimize(costo)
    # Initial guess: straight interpolation bent towards 'lado' around the obstacle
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
    """Increasing sweep of n: returns the first feasible solution and the history."""
    historial = []
    for n in range(n_min, n_max + 1):
        for primero in ("L", "R"):
            r = optimizar_pisadas(pies0, final, obstaculos, n, primero=primero, **kw)
            historial.append((n, primero, r["ok"], r["costo"], r["t_sol"]))
            if r["ok"]:
                return r, historial
    return None, historial


def pasos_para_plan(res, pies0):
    """Convert absolute footsteps into the list (foot, (dx, dy)) of PlanMarcha."""
    return [(f, (xy[0] - pies0[f][0], xy[1] - pies0[f][1])) for f, xy in res["pasos"]]
