"""
Ayudas visuales en PyBullet: carteles, marcadores (esferas, cajas, huellas), cámara,
capturas de pantalla y video.

* Los marcadores (esferas, cajas) son cuerpos solo visuales (sin masa ni colisión):
  no afectan la simulación y también salen en las capturas.
* Los textos y líneas (addUserDebugText / addUserDebugLine) solo se ven en la ventana.
* Los textos usan solo caracteres ASCII (PyBullet no dibuja tildes).
"""
import time
import shutil
import subprocess
import numpy as np
import pybullet as p

ROJO = (0.85, 0.15, 0.15, 1)
VERDE = (0.15, 0.75, 0.2, 1)
AZUL = (0.15, 0.35, 0.9, 1)
NARANJA = (1.0, 0.55, 0.0, 1)
GRIS = (0.55, 0.55, 0.55, 1)
MORADO = (0.55, 0.2, 0.8, 1)
AMARILLO = (0.95, 0.8, 0.1, 1)


class Escena:
    def __init__(self, gui, velocidad=1.0):
        """
        gui: True si hay ventana de PyBullet.
        velocidad: 1 = tiempo real, 0.5 = el doble de lento (solo con ventana).
        """
        self.gui = gui
        self.velocidad = velocidad
        self.ids = {}
        self.capturas = []
        self.cam = (1.6, 50, -15, [0, 0, 0.45])
        if gui:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
            p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)

    # ------------------------------------------------------------ marcadores
    def esfera(self, pos, radio=0.025, color=ROJO):
        vis = p.createVisualShape(p.GEOM_SPHERE, radius=radio, rgbaColor=color)
        return p.createMultiBody(0, -1, vis, basePosition=list(pos))

    def caja(self, pos, medidas, color=GRIS, yaw=0.0, medible=False, solida=False):
        """
        medible=True: además tiene forma de colisión, pero sin chocar con nada (grupo y máscara 0);
        sirve para medir con distancia() si el robot la atraviesa, sin cambiar la simulación.
        solida=True: caja fija con la que el robot sí choca (p. ej. un escalón).
        """
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=list(np.asarray(medidas)/2), rgbaColor=color)
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=list(np.asarray(medidas)/2)) if medible or solida else -1
        cuerpo = p.createMultiBody(0, col, vis, basePosition=list(pos),
                                   baseOrientation=p.getQuaternionFromEuler([0, 0, yaw]))
        if medible:
            p.setCollisionFilterGroupMask(cuerpo, -1, 0, 0)
        return cuerpo

    def disco(self, pos, radio, alto=0.004, color=GRIS):
        """ Cilindro vertical delgado (p. ej. el fondo de un indicador de giro) """
        vis = p.createVisualShape(p.GEOM_CYLINDER, radius=radio, length=alto, rgbaColor=color)
        return p.createMultiBody(0, -1, vis, basePosition=list(pos))

    def huella(self, xy, largo, ancho, color=GRIS, z=0.0):
        """ Rectángulo plano sobre el piso, o a la altura z (huella de un pie) """
        return self.caja([xy[0], xy[1], z + 0.001], [largo, ancho, 0.002], color)

    def mover(self, cuerpo, pos, yaw=0.0):
        p.resetBasePositionAndOrientation(cuerpo, list(pos), p.getQuaternionFromEuler([0, 0, yaw]))

    def color(self, cuerpo, color):
        p.changeVisualShape(cuerpo, -1, rgbaColor=color)

    @staticmethod
    def distancia(cuerpo_a, cuerpo_b, maximo=0.2):
        """
        Distancia mínima entre las formas de colisión de dos cuerpos (negativa si se atraviesan)
        y el eslabón de cuerpo_a donde ocurre. Si están a más de 'maximo', devuelve (maximo, None).
        """
        puntos = p.getClosestPoints(cuerpo_a, cuerpo_b, maximo)
        if not puntos:
            return maximo, None
        c = min(puntos, key=lambda c: c[8])
        return c[8], c[3]

    # ------------------------------------------------------------ textos y líneas (solo ventana)
    def texto(self, clave, mensaje, pos, color=(0, 0, 0), tam=1.3):
        if self.gui:
            self.ids[clave] = p.addUserDebugText(mensaje, list(pos), list(color[:3]), textSize=tam,
                                                 replaceItemUniqueId=self.ids.get(clave, -1))

    def linea(self, clave, a, b, color=(0, 0, 0), ancho=3):
        if self.gui:
            self.ids[clave] = p.addUserDebugLine(list(a), list(b), list(color[:3]), lineWidth=ancho,
                                                 replaceItemUniqueId=self.ids.get(clave, -1))

    def poligono(self, clave, puntos, color=(0, 0, 0), ancho=2, z=0.003):
        """ Polígono cerrado sobre el piso (p. ej. el polígono de soporte) """
        n = len(puntos)
        for i in range(n):
            a, b = puntos[i], puntos[(i + 1) % n]
            self.linea(f"{clave}_{i}", [a[0], a[1], z], [b[0], b[1], z], color, ancho)
        for i in range(n, 8):                       # borra lados sobrantes de un polígono anterior
            if f"{clave}_{i}" in self.ids:
                p.removeUserDebugItem(self.ids.pop(f"{clave}_{i}"))

    def cartel(self, titulo, detalle="", info="", color=(0, 0, 0), x=0.0, z=1.05):
        """ Cartel de 3 líneas encima del robot """
        self.texto("titulo", titulo, [x, 0, z], color, 1.6)
        self.texto("detalle", detalle, [x, 0, z - 0.07], (0.2, 0.2, 0.2), 1.3)
        self.texto("info", info, [x, 0, z - 0.14], (0.1, 0.3, 0.7), 1.3)

    def borrar(self):
        if self.gui:
            p.removeAllUserDebugItems()
        self.ids.clear()

    # ------------------------------------------------------------ cámara y tiempo
    def camara(self, distancia, yaw, pitch, objetivo):
        self.cam = (distancia, yaw, pitch, list(objetivo))
        if self.gui:
            p.resetDebugVisualizerCamera(distancia, yaw, pitch, list(objetivo))

    def esperar(self, segundos):
        """ Pausa para que la animación vaya a la velocidad elegida (solo con ventana) """
        if self.gui:
            time.sleep(segundos/self.velocidad)

    # ------------------------------------------------------------ capturas
    def capturar(self, etiqueta, ancho=480, alto=360):
        """ Imagen de la escena con la cámara actual (los textos y líneas no salen) """
        d, yaw, pitch, obj = self.cam
        view = p.computeViewMatrixFromYawPitchRoll(obj, d, yaw, pitch, 0, 2)
        proj = p.computeProjectionMatrixFOV(50, ancho/alto, 0.05, 10)
        img = p.getCameraImage(ancho, alto, view, proj, renderer=p.ER_TINY_RENDERER)[2]
        self.capturas.append((etiqueta, np.reshape(img, (alto, ancho, 4))[:, :, :3]))

    def guardar_capturas(self, ruta, titulo, columnas=4):
        import matplotlib.pyplot as plt
        n = len(self.capturas)
        filas = int(np.ceil(n/columnas))
        fig, ax = plt.subplots(filas, columnas, figsize=(3.2*columnas, 2.6*filas))
        for a in np.ravel(ax):
            a.axis("off")
        for a, (etq, img) in zip(np.ravel(ax), self.capturas):
            a.imshow(img)
            a.set_title(etq, fontsize=9)
        fig.suptitle(titulo)
        fig.tight_layout()
        fig.savefig(ruta, dpi=110)
        plt.close(fig)
        self.capturas = []


# ----------------------------------------------------------------------------
# Video: ffmpeg graba la ventana de PyBullet (gdigrab de Windows)
# (el grabador interno de PyBullet produce videos dañados en Windows)
# ----------------------------------------------------------------------------
def _titulo_ventana_pybullet():
    import ctypes
    user32 = ctypes.windll.user32
    titulos = []

    def revisar(hwnd, _):
        n = user32.GetWindowTextLengthW(hwnd)
        if n > 0 and user32.IsWindowVisible(hwnd):
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, buf, n + 1)
            titulos.append(buf.value)
        return True

    user32.EnumWindows(ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)(revisar), 0)
    return next((t for t in titulos if "Bullet Physics" in t), None)


def iniciar_video(ruta_mp4, fps=30):
    """ Empieza a grabar la ventana de PyBullet. Devuelve el proceso de ffmpeg (o None) """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print("AVISO: no se encontro ffmpeg; instalarlo con:  conda install -n humanoide -c conda-forge ffmpeg")
        return None
    time.sleep(0.5)
    titulo = _titulo_ventana_pybullet()
    if titulo is None:
        print("AVISO: no se encontro la ventana de PyBullet, no se grabara el video.")
        return None
    comando = [ffmpeg, "-y", "-loglevel", "error", "-f", "gdigrab", "-framerate", str(fps),
               "-draw_mouse", "0", "-i", f"title={titulo}", "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2",
               "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", ruta_mp4]
    print("Grabando video en:", ruta_mp4)
    return subprocess.Popen(comando, stdin=subprocess.PIPE)


def detener_video(proceso):
    if proceso is None:
        return
    try:
        proceso.communicate(input=b"q", timeout=30)
    except subprocess.TimeoutExpired:
        proceso.kill()
    print("Video guardado.")
