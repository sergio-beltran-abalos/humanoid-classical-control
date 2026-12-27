"""
Walking plan: footsteps, support phases, reference ZMP, support regions and trajectory of
the foot in the air (class 07 notes, section 7.1):

  - Known footstep sequence and transition times between contacts.
  - Single support: the support region is the stance foot.  Double support: the convex
    hull of both feet.  The reference ZMP is at the center of the stance foot and in
    double support it moves linearly from one foot to the other.
  - Foot in the air: xy with the polynomial sigma(s) = 10 s^3 - 15 s^4 + 6 s^5 and
    z(s) = z_ground + h sin^2(pi s),  s = (t - t0) / Ts.  If the footstep rotates (H1-2:
    turn in place), the orientation follows the geodesic R0 exp(sigma(s) log(R0^T R1)).
"""
import numpy as np
import pinocchio as pin

from .config import FOOT_X, FOOT_Y
from .modelo import envolvente_convexa

OFF_X = 0.5 * (FOOT_X[0] + FOOT_X[1])        # sole center relative to the ankle


def centro_pie(pos, R):
    return np.asarray(pos) + np.asarray(R) @ [OFF_X, 0.0, 0.0]


def rectangulo_reducido(pos, R, *margen):
    """
    Corners (counterclockwise) of the reduced sole: margen = (mx, my), same at front and back,
    or (mx_back, mx_front, my). H1-2: the ankle pitch (60 Nm) only takes the CoP to ~9 cm ahead
    of the ankle, although the toe is at 17 cm -> larger front margin.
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
    pies0  : {"L": (pos, R), "R": (pos, R)} initial sole poses.
    pasos  : [(foot, advance), ...] advance of each footstep from the initial position of that
             foot (the last step usually brings the feet together).  advance is a number
             (x only) or a pair (dx, dy) for steps with lateral motion (phase 6: optimized
             footsteps that avoid an obstacle), or a dict {"pos", "R"} with the absolute
             footstep pose (steps with rotation; z is kept).
    Times:   t_inicio (initial double support), t_ss (single support), t_ds (double support
             between steps), t_final (final double support).  The plan starts at t = 0.
    """

    def __init__(self, pies0, pasos, t_inicio, t_ss, t_ds, t_final, altura,
                 margen=(0.02, 0.012), zmp_adentro=0.0, fraccion_vuelo=1.0, retraso_xy=0.0):
        """
        zmp_adentro   : the reference ZMP is moved this much towards the center (in y) from the
                        center of the stance foot -> less lateral sway of the CoM.
        fraccion_vuelo: fraction of single support with the foot in the air; for the rest the foot
                        is already down (it touches the ground before double support).
        retraso_xy    : fraction of the swing at the start and at the end in which the foot only
                        goes up/down (xy moves in the middle): keeps the toe from brushing the
                        ground in long or lateral steps (phase 6).
        """
        self.altura, self.margen = altura, margen
        self.t_ss = t_ss
        self.fraccion_vuelo = fraccion_vuelo
        self.retraso_xy = retraso_xy
        plan = {f: (np.array(pies0[f][0], float), np.array(pies0[f][1], float)) for f in "LR"}
        medio = 0.5 * (centro_pie(*plan["L"]) + centro_pie(*plan["R"]))

        def zmp_pie(f):
            # "inwards" = towards the other foot (not towards the initial midline: with lateral
            # steps both feet can end up on the same side of that line)
            # It moves along the lateral axis of the foot (sole y axis): with rotated feet
            # (turn in place) "inwards" is no longer the world y axis.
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

        primero = "L" if pasos[0][0] == "R" else "R"            # stance foot of step 1
        agregar("DS", t_inicio, "LR", None, medio, zmp_pie(primero))
        for k, (f, avance) in enumerate(pasos, start=1):
            s = "L" if f == "R" else "R"
            p0, R0 = plan[f]
            p1, R1 = p0.copy(), R0
            if isinstance(avance, dict):                         # absolute pose (turn)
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
            if k < len(pasos):        # double support: the ZMP moves to the foot that just landed
                agregar("DS", t_ds, "LR", None, zmp_s, zmp_pie(f), paso=k)
            else:
                medio = 0.5 * (centro_pie(*plan["L"]) + centro_pie(*plan["R"]))
                agregar("DS", t_final, "LR", None, zmp_s, medio, paso=k)
        self.duracion = t
        self.n_pasos = len(pasos)

    # ------------------------------------------------------------------ queries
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
        """Planned support region at t (feet reduced by the safety margin)."""
        sg = self.segmento(t)
        plan = plan or sg["plan"]
        pts = np.vstack([rectangulo_reducido(*plan[f], *self.margen) for f in sg["apoyo"]])
        return envolvente_convexa(pts)

    def pie_libre(self, t, origen=None, con_giro=False):
        """
        Desired (pos, vel, R) of the foot in the air during single support.
        con_giro=True also returns the angular velocity: (pos, vel, R, w).
        """
        sg = self.segmento(t)
        f = sg["libre"]
        p0, R0 = origen if origen is not None else sg["plan"][f]
        p1, R1 = sg["destino"]
        T = (sg["t1"] - sg["t0"]) * self.fraccion_vuelo
        s = np.clip((t - sg["t0"]) / T, 0.0, 1.0)
        r = self.retraso_xy
        sx = np.clip((s - r) / (1 - 2 * r), 0.0, 1.0)           # xy advance in the middle
        sig = 10 * sx**3 - 15 * sx**4 + 6 * sx**5
        dsig = (30 * sx**2 - 60 * sx**3 + 30 * sx**4) / (T * (1 - 2 * r)) if 0 < sx < 1 else 0.0
        pos = p0 + sig * (p1 - p0)
        vel = dsig * (p1 - p0)
        pos[2] = p0[2] + sig * (p1[2] - p0[2]) + self.altura * np.sin(np.pi * s) ** 2
        vel[2] = dsig * (p1[2] - p0[2]) + self.altura * np.pi / T * np.sin(2 * np.pi * s)
        if not con_giro:
            return pos, vel, R0
        # orientation along the geodesic (rotation about a fixed axis, sigma profile)
        eje_ang = pin.log3(np.asarray(R0).T @ np.asarray(R1))
        R = np.asarray(R0) @ pin.exp3(sig * eje_ang)
        w = np.asarray(R0) @ (dsig * eje_ang)                  # in world axes
        return pos, vel, R, w
