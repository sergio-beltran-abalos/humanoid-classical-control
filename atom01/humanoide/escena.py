"""
Escena de fútbol en PyBullet (fase 6): pelota, arco y cono (obstáculo).

  - Pelota: esfera dinámica (r = 5.5 cm, 0.2 kg), con fricción de rodadura para que se
    frene como en césped sintético.
  - Arco: dos postes y un travesaño fijos (masa 0) con colisión; la red se dibuja con
    líneas.
  - Cono: cilindros naranjas apilados que se van afinando, fijo y con colisión (si el
    robot lo toca, se nota).

Todas las medidas están en metros y en el marco del mundo.
"""
import numpy as np
import pybullet as p

BLANCO = [1, 1, 1, 1]
NARANJA = [1.0, 0.45, 0.0, 1]
GRIS_ARCO = [0.92, 0.92, 0.92, 1]

R_PELOTA = 0.055
M_PELOTA = 0.2


def crear_pelota(client, pos_xy, r=R_PELOTA, m=M_PELOTA):
    """Pelota blanca con 6 manchas negras (eslabones fijos sin colisión, para verla girar)."""
    col = p.createCollisionShape(p.GEOM_SPHERE, radius=r, physicsClientId=client)
    vis = p.createVisualShape(p.GEOM_SPHERE, radius=r, rgbaColor=BLANCO,
                              specularColor=[0.4, 0.4, 0.4], physicsClientId=client)
    dirs = ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1])
    manchas = [p.createVisualShape(p.GEOM_SPHERE, radius=0.33 * r,
                                   rgbaColor=[0.05, 0.05, 0.05, 1], physicsClientId=client)
               for _ in dirs]
    n = len(dirs)
    pid = p.createMultiBody(
        m, col, vis, [float(pos_xy[0]), float(pos_xy[1]), r],
        linkMasses=[1e-4] * n, linkCollisionShapeIndices=[-1] * n,
        linkVisualShapeIndices=manchas,
        linkPositions=[[0.75 * r * float(x) for x in d] for d in dirs],
        linkOrientations=[[0, 0, 0, 1]] * n,
        linkInertialFramePositions=[[0, 0, 0]] * n,
        linkInertialFrameOrientations=[[0, 0, 0, 1]] * n,
        linkParentIndices=[0] * n, linkJointTypes=[p.JOINT_FIXED] * n,
        linkJointAxis=[[0, 0, 1]] * n, physicsClientId=client)
    # Inercia de cáscara esférica (2/3 m r^2); rodadura con algo de fricción (césped)
    p.changeDynamics(pid, -1, lateralFriction=0.6, rollingFriction=0.0012,
                     spinningFriction=0.001, restitution=0.6, linearDamping=0.05,
                     angularDamping=0.05, localInertiaDiagonal=[2 / 3 * m * r * r] * 3,
                     physicsClientId=client)
    return pid


def _caja(client, centro, medias, color, masa=0.0):
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=medias, physicsClientId=client)
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=medias, rgbaColor=color,
                              physicsClientId=client)
    return p.createMultiBody(masa, col, vis, list(centro), physicsClientId=client)


class Arco:
    """Arco mirando hacia -x: la línea de gol es x = x_linea, centrado en y = y_centro."""

    def __init__(self, client, x_linea, y_centro=0.0, ancho=0.9, alto=0.45, fondo=0.35,
                 grosor=0.025):
        self.c = client
        self.x = x_linea
        self.y0 = y_centro
        self.ancho, self.alto = ancho, alto
        g = grosor / 2
        self.ids = []
        for s in (-1, 1):
            self.ids.append(_caja(client, [x_linea, y_centro + s * (ancho / 2 + g), alto / 2],
                                  [g, g, alto / 2], GRIS_ARCO))
        self.ids.append(_caja(client, [x_linea, y_centro, alto + g],
                              [g, ancho / 2 + 2 * g, g], GRIS_ARCO))
        # La red frena la pelota: paredes invisibles (fondo y costados) dentro del arco
        invisible = [1, 1, 1, 0]
        xm = x_linea + 0.6 * fondo
        self.red = [_caja(client, [xm + 0.01, y_centro, alto / 2], [0.01, ancho / 2, alto / 2], invisible)]
        for s_ in (-1, 1):
            self.red.append(_caja(client, [x_linea + 0.3 * fondo, y_centro + s_ * (ancho / 2 + 0.01),
                                           alto / 2], [0.3 * fondo, 0.01, alto / 2], invisible))
        for i in self.red:
            p.changeDynamics(i, -1, restitution=0.1, lateralFriction=0.8, physicsClientId=client)
        # Red (solo visual) y línea de gol: se guardan para poder repintarlas (gol = verde)
        self.lineas = []
        gris = [0.6, 0.6, 0.6]
        xf = x_linea + fondo
        segs = []
        for yy in np.linspace(y_centro - ancho / 2, y_centro + ancho / 2, 10):
            segs.append(([x_linea, yy, alto], [xf, yy, 0], gris, 1))
        for zz in np.linspace(0.05, alto, 6):
            xx = x_linea + fondo * (1 - zz / alto)
            segs.append(([xx, y_centro - ancho / 2, zz], [xx, y_centro + ancho / 2, zz], gris, 1))
        for s in (-1, 1):
            segs.append(([x_linea, y_centro + s * ancho / 2, alto],
                         [xf, y_centro + s * ancho / 2, 0], gris, 1))
        segs.append(([x_linea, y_centro - ancho / 2 - 0.3, 0.002],
                     [x_linea, y_centro + ancho / 2 + 0.3, 0.002], [1, 1, 1], 3))
        for a, b, col, w in segs:
            i = p.addUserDebugLine(a, b, col, w, physicsClientId=client)
            self.lineas.append([a, b, w, i])

    def pintar(self, color):
        """Cambia el color de postes, travesaño, red y línea (ej. verde al hacer gol)."""
        for i in self.ids:
            p.changeVisualShape(i, -1, rgbaColor=list(color[:3]) + [1], physicsClientId=self.c)
        for ln in self.lineas:
            ln[3] = p.addUserDebugLine(ln[0], ln[1], list(color[:3]), max(ln[2], 2),
                                       replaceItemUniqueId=ln[3], physicsClientId=self.c)

    def es_gol(self, pos_pelota, r=R_PELOTA):
        """La pelota cruzó completa la línea entre los postes y bajo el travesaño."""
        x, y, z = pos_pelota
        return (x > self.x + r and abs(y - self.y0) < self.ancho / 2 and z < self.alto)


def crear_cono(client, pos_xy, alto=0.30, r_base=0.09, r_punta=0.02, n=6):
    """Cono de entrenamiento (tramos cilíndricos naranja/blanco). Devuelve los ids."""
    ids = []
    h = alto / n
    for i in range(n):
        rr = r_base + (r_punta - r_base) * (i + 0.5) / n
        color = BLANCO if i == n - 2 else NARANJA
        col = p.createCollisionShape(p.GEOM_CYLINDER, radius=rr, height=h, physicsClientId=client)
        vis = p.createVisualShape(p.GEOM_CYLINDER, radius=rr, length=h, rgbaColor=color,
                                  physicsClientId=client)
        ids.append(p.createMultiBody(0, col, vis, [pos_xy[0], pos_xy[1], 0.012 + h * (i + 0.5)],
                                     physicsClientId=client))
    # base redonda (disco) un poco más ancha que el cono
    col = p.createCollisionShape(p.GEOM_CYLINDER, radius=r_base + 0.01, height=0.012,
                                 physicsClientId=client)
    vis = p.createVisualShape(p.GEOM_CYLINDER, radius=r_base + 0.01, length=0.012,
                              rgbaColor=NARANJA, physicsClientId=client)
    ids.append(p.createMultiBody(0, col, vis, [pos_xy[0], pos_xy[1], 0.006],
                                 physicsClientId=client))
    return ids


def contacto(client, a, b):
    return len(p.getContactPoints(bodyA=a, bodyB=b, physicsClientId=client)) > 0
