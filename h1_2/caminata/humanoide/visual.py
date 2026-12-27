"""
Ayudas visuales en PyBullet: texto en pantalla, marcadores y trazas.

Convención de colores (igual en PyBullet y en las gráficas):
    rojo      CoM medido (esfera en el piso = proyección, línea vertical = altura)
    verde     CoM deseado (referencia de la tarea)
    amarillo  CoP medido con las fuerzas de contacto (clase 07, medidas de balance)
    azul      polígono de soporte
    naranja   trayectoria de las manos

Nota: la fuente de PyBullet no tiene tildes ni "ñ"; los textos van sin acentos.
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
    Texto fijo en pantalla + marcadores de CoM, CoM deseado y CoP + trazas.

    El texto se ancla a la cámara: cada fila se coloca en una fracción (u, v) de la
    pantalla (u: 0 izquierda -> 1 derecha, v: 0 arriba -> 1 abajo). Si el usuario mueve
    la cámara, `refrescar()` vuelve a colocar las filas en su sitio.
    """

    U0, V0, DV = 0.015, 0.04, 0.036       # esquina superior izquierda y separación entre filas

    LEYENDA = ("Rojo: CoM medido (proyeccion)   Verde: CoM deseado   "
               "Amarillo: CoP (fuerzas de contacto)   Azul: poligono de soporte   "
               "Naranja: manos")

    def __init__(self, client, activo=True, leyenda=None):
        self.c = client
        self.activo = activo
        self.filas = {}                   # fila -> [id, texto, color, size, (u, v)]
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

    # ------------------------------------------------------------ texto
    def _pantalla_a_mundo(self, u, v, prof=0.9):
        """Punto 3D que se ve en la fracción (u, v) de la pantalla, a prof*dist de la cámara."""
        cam = p.getDebugVisualizerCamera(physicsClientId=self.c)
        H, V, fwd = np.array(cam[6]), np.array(cam[7]), np.array(cam[5])
        dist, objetivo = cam[10], np.array(cam[11])
        fwd = fwd / np.linalg.norm(fwd)
        pos_cam = objetivo - dist * fwd
        lejano = 10000.0                  # H y V vienen escalados al plano lejano del visor
        return pos_cam + (prof * dist / lejano) * (lejano * fwd + (u - 0.5) * H + (0.5 - v) * V)

    def _dibujar(self, fila):
        f = self.filas[fila]
        pos = self._pantalla_a_mundo(*f[4])
        f[0] = p.addUserDebugText(_sin_tildes(f[1]), pos.tolist(), textColorRGB=f[2],
                                  textSize=f[3], replaceItemUniqueId=f[0],
                                  physicsClientId=self.c)

    def texto(self, fila, contenido, color=NEGRO, size=1.2, uv=None):
        """Escribe/actualiza una fila de texto (0 = título, arriba a la izquierda)."""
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
        """Recoloca el texto si la cámara cambió (llamar de vez en cuando)."""
        if not self.activo:
            return
        cam = p.getDebugVisualizerCamera(physicsClientId=self.c)
        clave = (round(cam[8], 2), round(cam[9], 2), round(cam[10], 3),
                 tuple(np.round(cam[11], 3)))
        if clave != self._camara:
            self._camara = clave
            for fila in self.filas:
                self._dibujar(fila)

    # ------------------------------------------------------------ marcadores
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
        """Esfera de color en el piso (ej. ZMP planificado). Se crea la primera vez."""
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
        """Polilínea en el piso que se reemplaza en cada llamada (ej. predicción del MPC)."""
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
        """Rectángulo en el piso (ej. pisada planificada). Se reemplaza si ya existe."""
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
        Dibuja la trayectoria de un punto. max_seg=None: segmentos persistentes; con
        max_seg = N queda solo una estela con los N últimos segmentos (los más viejos se
        borran): la caja se balancea ±13 cm de lado al caminar y la traza completa se
        vuelve un zigzag ilegible.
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

    # ------------------------------------------------------------ cámara
    def seguir(self, objetivo):
        """
        Cámara que sigue al robot sin quitarle el control al usuario: solo mueve el punto
        al que mira; el giro (Ctrl/Alt + arrastrar), el zoom (rueda) y la inclinación son los
        que el usuario dejó. Tecla F: deja de seguir / vuelve a seguir.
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
    """Imagen RGB de la escena (para la figura de capturas)."""
    V = p.computeViewMatrixFromYawPitchRoll(list(objetivo), distancia, yaw, pitch, 0, 2)
    P = p.computeProjectionMatrixFOV(50, ancho / alto, 0.05, 10)
    renderer = p.ER_BULLET_HARDWARE_OPENGL if gui else p.ER_TINY_RENDERER
    img = p.getCameraImage(ancho, alto, V, P, renderer=renderer, physicsClientId=client)[2]
    return np.reshape(np.asarray(img, dtype=np.uint8), (alto, ancho, 4))[:, :, :3]
