"""
Visual aids in PyBullet: on-screen text, markers and traces.

Color convention (same in PyBullet and in the plots):
    red       measured CoM (sphere on the ground = projection, vertical line = height)
    green     desired CoM (task reference)
    yellow    CoP measured with the contact forces (class 07, balance measures)
    blue      support polygon
    orange    hand trajectories

Note: the PyBullet font has no accented characters, so they are removed from the texts.
"""
import numpy as np
import pybullet as p

ROJO = [0.9, 0.1, 0.1]
VERDE = [0.1, 0.7, 0.2]
AMARILLO = [0.95, 0.75, 0.0]
AZUL = [0.1, 0.4, 0.9]
NARANJA = [1.0, 0.5, 0.0]
NEGRO = [0.0, 0.0, 0.0]
GRIS = [0.25, 0.25, 0.25]


def _sin_tildes(texto):
    tabla = str.maketrans("áéíóúÁÉÍÓÚñÑ°", "aeiouAEIOUnN ")
    return texto.translate(tabla)


class Overlay:
    """
    Fixed on-screen text + markers of CoM, desired CoM and CoP + traces.

    The text is anchored to the camera: each row is placed at a fraction (u, v) of the
    screen (u: 0 left -> 1 right, v: 0 top -> 1 bottom). If the user moves the camera,
    `refrescar()` puts the rows back in place.
    """

    U0, V0, DV = 0.015, 0.04, 0.036       # upper left corner and row spacing

    LEYENDA = ("Red: measured CoM (projection)   Green: desired CoM   "
               "Yellow: CoP (contact forces)   Blue: support polygon   "
               "Orange: hands")

    def __init__(self, client, activo=True, leyenda=None):
        self.c = client
        self.activo = activo
        self.filas = {}                   # row -> [id, text, color, size, (u, v)]
        self.trazas = {}
        self._ultimo_punto = {}
        self._camara = None
        self.huellas = {}
        self.texto_leyenda = leyenda or self.LEYENDA
        if not activo:
            return

        def esfera(color, r, alpha=1.0):
            vis = p.createVisualShape(p.GEOM_SPHERE, radius=r, rgbaColor=list(color) + [alpha],
                                      physicsClientId=client)
            return p.createMultiBody(0, -1, vis, [0, 0, -1], physicsClientId=client)

        self.m_com_des = esfera(VERDE, 0.018, 0.8)
        self.m_cop = esfera(AMARILLO, 0.014)
        self.linea_com = -1
        self.leyenda()

    # ------------------------------------------------------------ text
    def _pantalla_a_mundo(self, u, v, prof=0.9):
        """3D point seen at the fraction (u, v) of the screen, at prof*dist from the camera."""
        cam = p.getDebugVisualizerCamera(physicsClientId=self.c)
        H, V, fwd = np.array(cam[6]), np.array(cam[7]), np.array(cam[5])
        dist, objetivo = cam[10], np.array(cam[11])
        fwd = fwd / np.linalg.norm(fwd)
        pos_cam = objetivo - dist * fwd
        lejano = 10000.0                  # H and V come scaled to the far plane of the viewer
        return pos_cam + (prof * dist / lejano) * (lejano * fwd + (u - 0.5) * H + (0.5 - v) * V)

    def _dibujar(self, fila):
        f = self.filas[fila]
        pos = self._pantalla_a_mundo(*f[4])
        f[0] = p.addUserDebugText(_sin_tildes(f[1]), pos.tolist(), textColorRGB=f[2],
                                  textSize=f[3], replaceItemUniqueId=f[0],
                                  physicsClientId=self.c)

    def texto(self, fila, contenido, color=NEGRO, size=1.2, uv=None):
        """Write/update a text row (0 = title, upper left)."""
        if not self.activo:
            return
        uv = uv or (self.U0, self.V0 + self.DV * fila)
        if fila not in self.filas:
            self.filas[fila] = [-1, "", color, size, uv]
        self.filas[fila][1:] = [contenido, color, size, uv]
        self._dibujar(fila)

    def leyenda(self):
        self.texto("leyenda", self.texto_leyenda, GRIS, 1.0,
                   uv=(self.U0, self.V0 + self.DV * 6.3))

    def refrescar(self):
        """Reposition the text if the camera changed (call it from time to time)."""
        if not self.activo:
            return
        cam = p.getDebugVisualizerCamera(physicsClientId=self.c)
        clave = (round(cam[8], 2), round(cam[9], 2), round(cam[10], 3),
                 tuple(np.round(cam[11], 3)))
        if clave != self._camara:
            self._camara = clave
            for fila in self.filas:
                self._dibujar(fila)

    # ------------------------------------------------------------ markers
    def marcadores(self, com, com_des=None, cop=None):
        if not self.activo:
            return
        if com_des is not None:
            p.resetBasePositionAndOrientation(self.m_com_des, [com_des[0], com_des[1], 0.006],
                                              [0, 0, 0, 1], physicsClientId=self.c)
        if cop is not None:
            p.resetBasePositionAndOrientation(self.m_cop, [cop[0], cop[1], 0.008],
                                              [0, 0, 0, 1], physicsClientId=self.c)
        self.linea_com = p.addUserDebugLine([com[0], com[1], com[2]], [com[0], com[1], 0.0],
                                            ROJO, lineWidth=2, replaceItemUniqueId=self.linea_com,
                                            physicsClientId=self.c)

    def punto(self, nombre, pos_xy, color, r=0.012, z=0.007):
        """Colored sphere on the ground (e.g. planned ZMP). Created the first time."""
        if not self.activo:
            return
        if not hasattr(self, "_esferas"):
            self._esferas = {}
        if nombre not in self._esferas:
            vis = p.createVisualShape(p.GEOM_SPHERE, radius=r, rgbaColor=list(color) + [1.0],
                                      physicsClientId=self.c)
            self._esferas[nombre] = p.createMultiBody(0, -1, vis, [0, 0, -1],
                                                      physicsClientId=self.c)
        p.resetBasePositionAndOrientation(self._esferas[nombre], [pos_xy[0], pos_xy[1], z],
                                          [0, 0, 0, 1], physicsClientId=self.c)

    def linea(self, nombre, puntos, color, z=0.004, ancho=2):
        """Polyline on the ground, replaced in each call (e.g. MPC prediction)."""
        if not self.activo:
            return
        if not hasattr(self, "_lineas"):
            self._lineas = {}
        ids = self._lineas.get(nombre, [])
        pts = np.asarray(puntos)
        n = len(pts) - 1
        while len(ids) < n:
            ids.append(-1)
        for i in range(n):
            ids[i] = p.addUserDebugLine([pts[i, 0], pts[i, 1], z], [pts[i+1, 0], pts[i+1, 1], z],
                                        color, lineWidth=ancho, replaceItemUniqueId=ids[i],
                                        physicsClientId=self.c)
        self._lineas[nombre] = ids

    def huella(self, nombre, esquinas_xy, color, z=0.003, ancho=2):
        """Rectangle on the ground (e.g. planned footstep). Replaced if it already exists."""
        if not self.activo:
            return
        ids = self.huellas.get(nombre, [-1] * 4)
        pts = np.asarray(esquinas_xy)
        for i in range(4):
            a, b = pts[i], pts[(i + 1) % 4]
            ids[i] = p.addUserDebugLine([a[0], a[1], z], [b[0], b[1], z], color, lineWidth=ancho,
                                        replaceItemUniqueId=ids[i], physicsClientId=self.c)
        self.huellas[nombre] = ids

    def borrar_huella(self, nombre):
        for i in self.huellas.pop(nombre, []):
            p.removeUserDebugItem(i, physicsClientId=self.c)

    def traza(self, nombre, punto, color, min_dist=0.005, ancho=2, max_seg=None):
        """
        Draw the trajectory of a point. max_seg=None: persistent segments; with max_seg = N only
        a trail with the last N segments remains (the oldest are deleted): the box sways ±13 cm
        sideways while walking and the full trace becomes an unreadable zigzag.
        """
        if not self.activo:
            return
        punto = np.asarray(punto, float)
        prev = self._ultimo_punto.get(nombre)
        if prev is not None and np.linalg.norm(punto - prev) >= min_dist:
            sid = p.addUserDebugLine(prev.tolist(), punto.tolist(), color, lineWidth=ancho,
                                     physicsClientId=self.c)
            if max_seg:
                cola = self.trazas.setdefault(nombre, [])
                cola.append(sid)
                while len(cola) > max_seg:
                    p.removeUserDebugItem(cola.pop(0), physicsClientId=self.c)
        if prev is None or np.linalg.norm(punto - prev) >= min_dist:
            self._ultimo_punto[nombre] = punto

    # ------------------------------------------------------------ camera
    def seguir(self, objetivo):
        """
        Camera that follows the robot without taking control from the user: it only moves the
        target point; rotation (Ctrl/Alt + drag), zoom (wheel) and tilt stay as the user left
        them. F key: stop following / follow again.
        """
        if not self.activo:
            return
        for tecla, estado in p.getKeyboardEvents(physicsClientId=self.c).items():
            if tecla in (ord("f"), ord("F")) and estado & p.KEY_WAS_TRIGGERED:
                self.siguiendo = not getattr(self, "siguiendo", True)
        if not getattr(self, "siguiendo", True):
            return
        cam = p.getDebugVisualizerCamera(physicsClientId=self.c)
        p.resetDebugVisualizerCamera(cam[10], cam[8], cam[9], list(objetivo),
                                     physicsClientId=self.c)


def capturar(client, objetivo=(0, 0, 0.8), distancia=2.5, yaw=-130, pitch=-15, ancho=300,
             alto=360, gui=False):
    """RGB image of the scene (for the snapshot figure)."""
    V = p.computeViewMatrixFromYawPitchRoll(list(objetivo), distancia, yaw, pitch, 0, 2)
    P = p.computeProjectionMatrixFOV(50, ancho / alto, 0.05, 10)
    renderer = p.ER_BULLET_HARDWARE_OPENGL if gui else p.ER_TINY_RENDERER
    img = p.getCameraImage(ancho, alto, V, P, renderer=renderer, physicsClientId=client)[2]
    return np.reshape(np.asarray(img, dtype=np.uint8), (alto, ancho, 4))[:, :, :3]
