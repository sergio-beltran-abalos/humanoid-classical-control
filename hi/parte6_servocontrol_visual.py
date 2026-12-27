# =============================================================================
# Proyecto humanoide Hi - Parte 6: servocontrol visual
# (sílabo 6.9 servocontrol visual: basado en imagen (IBVS) y basado en posición (PBVS))
#
# El robot tiene una cámara virtual en la cabeza (PyBullet getCameraImage: imagen RGB y buffer
# de profundidad, como una cámara RGB-D de 160x120 px a 30 Hz). En cada imagen se segmenta la
# pelota roja por color y su centroide es la característica visual s = (u, v).
#   a) IBVS (cámara en la cabeza, "eye-in-hand"): el cuello mueve la cabeza para dejar la pelota
#      en el centro de la imagen (s* = centro). Ley de control con la matriz de interacción L_s:
#           v_c = -lambda L_s^+ e,   e = s - s*   ->   dq_cuello = -lambda (L_s J_c)^+ e
#      Se prueban saltos de la pelota (el error debe decaer como e0 exp(-lambda t), en línea
#      recta en la imagen) y una pelota que gira en un círculo (error acotado |s'|/lambda).
#   b) PBVS (mano derecha): con la profundidad Z del buffer se reconstruye la posición 3D de la
#      pelota, p = Z [x, y, 1] (coordenadas normalizadas), y la mano va hacia ella con
#      v_mano = -lambda (p_mano - p*). La cabeza sigue centrando la pelota con IBVS.
#      A mitad de la prueba la pelota cambia de lugar: la mano la vuelve a buscar.
# Todo se ejecuta con el control dinámico por torques de la parte 4 (QP de cuerpo completo).
# Marcadores: la esfera chica sobre la pelota se pone verde cuando la pelota está centrada en la
# imagen (a) o cuando la mano la toca (b). Con ventana se abre además la imagen de la cámara
# del robot, con s* (cruz verde), s (círculo amarillo) y su recorrido.
#
# Ejecutar:   python parte6_servocontrol_visual.py             (con ventana)
#             python parte6_servocontrol_visual.py --sin-gui   (solo cálculo, gráficas y capturas)
#             python parte6_servocontrol_visual.py --video     (además graba resultados/parte6.mp4)
# =============================================================================

# %% Librerías
import os
import sys
import time
import numpy as np
import pinocchio as pin
import pybullet as p

from hi_robot import HiRobot
import control as ctl
import dinamica as dyn
import visual as vis

USE_GUI = "--sin-gui" not in sys.argv
GRABAR = "--video" in sys.argv and USE_GUI
SOLO = sys.argv[sys.argv.index("--solo") + 1] if "--solo" in sys.argv else "ab"
import matplotlib
if not USE_GUI:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True, linewidth=160)
CARPETA = os.path.dirname(os.path.abspath(__file__))
RESULTADOS = os.path.join(CARPETA, "resultados")
os.makedirs(RESULTADOS, exist_ok=True)


# %% =========================================================================
# 1. Parámetros
# ============================================================================
DT = 1/500              # periodo de control = paso de simulación [s] (500 Hz)
FRICCION = dict(lateralFriction=1.0, spinningFriction=0.02)    # pies - piso
KP_MOTOR = np.r_[[0.05]*12, [0.3]*13]                          # solo para ponerlo de pie al inicio

def pd(kp):
    return kp, 2*np.sqrt(kp)
K_COM, K_TORSO, K_POST = pd(100.0), pd(100.0), pd(30.0)
PESO = dict(com=100.0, torso=10.0, postura=0.02, cuello=100.0, mano=30.0)

# cámara virtual (modelo pinhole): parámetros intrínsecos
ANCHO, ALTO, FOV = 160, 120, 60.0                 # resolución [px] y campo de visión vertical [°]
F = (ALTO/2)/np.tan(np.deg2rad(FOV/2))            # distancia focal [px]
CU, CV = ANCHO/2, ALTO/2                          # punto principal [px]
CERCA, LEJOS = 0.03, 5.0                          # planos de recorte [m]
FPS = 30                                          # imágenes por segundo
# marco óptico (z hacia adelante, x a la derecha, y hacia abajo) delante de la cara
R_CAMARA = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])   # columnas: ejes de la cámara en la cabeza
P_CAMARA = np.array([0.06, 0.0, 0.025])
RADIO_BOLA = 0.04
COLOR_BOLA = (0.9, 0.1, 0.1, 1)

# a) IBVS con el cuello
LAMBDA = 3.0                                      # ganancia del servocontrol visual [1/s]
K_CUELLO = 50.0                                   # seguimiento de la velocidad pedida al cuello [1/s]
TOL_PX = 2.0                                      # pelota "centrada" si |e| < 2 px (~1.1°)
SALTOS = [(0.0, [1.0, 0.25, 0.70]), (2.0, [1.0, -0.20, 0.95]), (4.0, [1.0, 0.05, 0.62])]   # (t, posición)
T_CIRCULO, T_FIN_A = 6.0, 12.5                    # luego la pelota gira en un círculo
CENTRO, RADIO_C, OMEGA = np.array([1.0, 0.0, 0.78]), 0.20, 1.0

# b) PBVS con la mano derecha
BOLAS = [np.array([0.22, -0.14, 0.66]), np.array([0.21, -0.05, 0.71])]
MIRAR = np.array([-0.3, 0.6])                     # búsqueda: cuello [yaw, pitch] mirando abajo a la derecha
LAMBDA_MANO, V_MAX = 3.0, 0.3                     # ley PBVS [1/s] y velocidad máxima de la mano [m/s]
KD_MANO = 20.0                                    # seguimiento de la velocidad pedida a la mano [1/s]
ADENTRO = 0.005                                   # el objetivo está 5 mm dentro de la superficie (toque firme)
T_SOSTENER = 1.0                                  # tiempo tocando antes de mover la pelota [s]
PUNTA_MANO = np.array([0.015, -0.01, -0.085])     # punta de los dedos respecto de la muñeca


# %% =========================================================================
# 2. Robot, cámara y controlador
# ============================================================================
robot = HiRobot(use_gui=USE_GUI, gravedad=-9.81, dt_sim=DT)
escena = vis.Escena(USE_GUI)
for s in "lr":
    p.changeDynamics(robot.robot_id, robot.link_ids[f"{s}_ankle_roll_link"], **FRICCION)

# marcos nuevos en el modelo de Pinocchio: la cámara (en la cabeza) y la punta de la mano
def agregar_marco(nombre, padre, M):
    fp = robot.model.getFrameId(padre)
    f = robot.model.frames[fp]
    robot.fid[nombre] = robot.model.addFrame(pin.Frame(nombre, f.parentJoint, fp, f.placement*M, pin.FrameType.OP_FRAME))
agregar_marco("camara", "head_pitch_link", pin.SE3(R_CAMARA, P_CAMARA))
agregar_marco("punta_mano", "r_wrist_link", pin.SE3(np.eye(3), PUNTA_MANO))
robot.data = robot.model.createData()

cd = dyn.ControlDinamico(robot)
cd.dq_max = robot.dq_max
qj0 = robot.postura_nominal()
quat0 = np.array([0., 0., 0., 1.])
pos0 = robot.base_sobre_piso(qj0, quat0)
CUELLO = [robot.joint_names.index("head_yaw_joint"), robot.joint_names.index("head_pitch_joint")]
PROYECCION = p.computeProjectionMatrixFOV(FOV, ANCHO/ALTO, CERCA, LEJOS)
RENDER = p.ER_BULLET_HARDWARE_OPENGL if USE_GUI else p.ER_TINY_RENDERER
USO = []


def de_pie():
    USO.clear()
    ctl.colocar_de_pie(robot, pos0, quat0, qj0, KP_MOTOR, pasos=400)
    dyn.preparar_torque(robot)
    cd.pies = ["l_sole", "r_sole"]
    medir()
    return cd.c.copy(), cd.marco("base_link")[0].rotation.copy()


def medir():
    q, v = dyn.estado_medido(robot)
    cd.actualizar(q, v)


def paso(tareas):
    tau, _ = cd.resolver(tareas)
    dyn.enviar_torques(robot, tau)
    USO.append(np.max(np.abs(tau)/robot.tau_max))
    p.stepSimulation()


def inclinacion():
    _, bq = p.getBasePositionAndOrientation(robot.robot_id)
    return np.rad2deg(np.abs(p.getEulerFromQuaternion(bq)[:2]).max())


def pies():
    return np.r_[cd.marco("l_sole")[0].translation[:2], cd.marco("r_sole")[0].translation[:2]]


class Reloj:
    """ Con ventana, mantiene la animación en tiempo real """
    def __init__(self):
        self.t0 = time.time()

    def esperar(self, t):
        if USE_GUI:
            falta = t - (time.time() - self.t0)
            if falta > 0:
                time.sleep(falta)


# ---------------------------------------------------------------- visión
def imagen(Mc):
    """ Imagen RGB y profundidad Z [m] de la cámara con pose Mc (marco óptico) """
    o, R = Mc.translation, Mc.rotation
    vista = p.computeViewMatrix(o, o + R[:, 2], -R[:, 1])
    _, _, rgb, buf, _ = p.getCameraImage(ANCHO, ALTO, vista, PROYECCION, renderer=RENDER)
    rgb = np.reshape(rgb, (ALTO, ANCHO, 4))[:, :, :3].astype(np.uint8)
    buf = np.reshape(buf, (ALTO, ANCHO))
    return rgb, LEJOS*CERCA/(LEJOS - (LEJOS - CERCA)*buf)      # el buffer de profundidad no es lineal


def detectar(rgb, Z):
    """ Segmentación por color: centroide (u, v) [px] de la pelota, profundidad de su centro y n.º de píxeles """
    r, g, b = (rgb[:, :, i].astype(int) for i in range(3))
    m = (r > 100) & (r > 2*g) & (r > 2*b)
    if m.sum() < 5 or m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any():
        return None                                 # sin pelota, o cortada por el borde (centroide falso)
    v, u = np.nonzero(m)
    return u.mean() + 0.5, v.mean() + 0.5, Z[m].min() + RADIO_BOLA, m.sum()   # el punto más cercano está a Z - R


def normalizadas(u, v):
    return (u - CU)/F, (v - CV)/F


def matriz_interaccion(x, y, Z):
    """ L_s de un punto: s' = L_s v_c, con v_c = [v; w] de la cámara en su propio marco """
    return np.array([[-1/Z, 0, x/Z, x*y, -(1 + x*x), y],
                     [0, -1/Z, y/Z, 1 + y*y, -x*y, -x]])


def ibvs(det):
    """ Velocidad del cuello: dq = -lambda (L_s J_c)^+ e (J_c: Jacobiano de la cámara respecto del cuello) """
    u, v, Z, _ = det
    x, y = normalizadas(u, v)
    J_c = pin.getFrameJacobian(robot.model, robot.data, robot.fid["camara"], pin.LOCAL)[:, robot.pin_v_indices[CUELLO]]
    return -LAMBDA*np.linalg.pinv(matriz_interaccion(x, y, Z) @ J_c) @ np.array([x, y])


def proyectar(Mc, punto):
    """ Píxel (u, v) de un punto del mundo """
    pc = Mc.actInv(np.asarray(punto))
    return np.array([CU + F*pc[0]/pc[2], CV + F*pc[1]/pc[2]])


def marcar(img, uv, color, cruz=True, r=5):
    """ Dibuja una cruz (o un cuadrado) en la imagen, para las capturas """
    img = img.copy()
    u, v = int(uv[0]), int(uv[1])
    for d in range(-r, r + 1):
        for a, b in ([(v, u + d), (v + d, u)] if cruz else [(v - r, u + d), (v + r, u + d), (v + d, u - r), (v + d, u + r)]):
            if 0 <= a < ALTO and 0 <= b < ANCHO:
                img[a, b] = color
    return img


def captura_camara(etiqueta, rgb, det, extra=None):
    img = marcar(rgb, (CU, CV), (0, 200, 0))
    if det is not None:
        img = marcar(img, det[:2], (255, 255, 0), cruz=False, r=4)
    if extra is not None:
        img = marcar(img, extra, (40, 80, 255))
    escena.capturas.append((etiqueta, img))


def dibujar_camara(Mc, punto, ok):
    """ Con ventana: pirámide de visión, eje óptico (azul) y línea de visión a la pelota """
    o = Mc.translation
    esquinas = [Mc.act(0.25*np.array([(a - CU)/F, (b - CV)/F, 1.0])) for a, b in ((0, 0), (ANCHO, 0), (ANCHO, ALTO), (0, ALTO))]
    for i, e in enumerate(esquinas):
        escena.linea(f"cono{i}", o, e, (0.4, 0.4, 0.4), 1)
        escena.linea(f"borde{i}", e, esquinas[(i + 1) % 4], (0.4, 0.4, 0.4), 1)
    escena.linea("eje", o, Mc.act(np.array([0, 0, 1.3])), (0.15, 0.35, 0.9), 2)
    if punto is not None:
        escena.linea("vision", o, punto, (0.1, 0.7, 0.1) if ok else (1.0, 0.55, 0.0), 2)


class VistaCamara:
    """ Ventana con lo que ve el robot: s* (cruz verde), s (círculo amarillo) y su recorrido """
    def __init__(self, titulo):
        self.activa = USE_GUI
        if not self.activa:
            return
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(5.6, 4.6), num="Camara de la cabeza del robot")
        self.img = self.ax.imshow(np.zeros((ALTO, ANCHO, 3), np.uint8), extent=(0, ANCHO, ALTO, 0))
        self.ax.plot(CU, CV, "+", color="lime", ms=22, mew=2, label="s* (referencia: centro)")
        self.ruta, = self.ax.plot([], [], "r-", lw=1, alpha=0.7)
        self.s, = self.ax.plot([], [], "o", mfc="none", mec="yellow", ms=14, mew=2, label="s (centroide medido)")
        self.mano, = self.ax.plot([], [], "x", color="dodgerblue", ms=12, mew=2, label="punta de la mano (cinemática)")
        self.ax.legend(loc="lower left", fontsize=7)
        self.ax.set_xlabel("u [px]")
        self.ax.set_ylabel("v [px]")
        self.ax.set_title(titulo, fontsize=9)
        self.texto = self.ax.text(2, 8, "", color="w", fontsize=9, fontweight="bold")
        self.puntos = []
        self.t = 0.0

    def actualizar(self, t, rgb, det, texto, mano=None):
        if not self.activa:
            return
        if det is not None:
            self.puntos.append(det[:2])
            self.puntos = self.puntos[-90:]
        if t - self.t < 0.1:                        # 10 cuadros por segundo bastan
            return
        self.t = t
        self.img.set_data(rgb)
        P = np.array(self.puntos) if self.puntos else np.zeros((0, 2))
        self.ruta.set_data(P[:, 0], P[:, 1])
        self.s.set_data(*([det[0]], [det[1]]) if det is not None else ([], []))
        self.mano.set_data(*([mano[0]], [mano[1]]) if mano is not None else ([], []))
        self.texto.set_text(texto)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def cerrar(self):
        if self.activa:
            plt.close(self.fig)
            plt.ioff()


# %% =========================================================================
# 3. a) IBVS: la cabeza sigue a la pelota
# ============================================================================
def bola_a(t):
    if t < T_CIRCULO:
        return np.array([pb for ti, pb in SALTOS if ti <= t + 1e-9][-1])
    th = OMEGA*(t - T_CIRCULO)
    return CENTRO + RADIO_C*np.array([0.0, np.cos(th), np.sin(th)])


def prueba_ibvs():
    """
    Cada 1/30 s: imagen -> centroide s y profundidad Z -> e = s - s* (en coordenadas normalizadas)
    -> velocidad del cuello dq = -lambda (L_s J_c)^+ e. Entre imágenes se mantiene la última dq.
    El QP de cuerpo completo sigue esa velocidad (ddq = K (dq - dq_medida)) y mantiene el equilibrio.
    """
    titulo = "a) Servocontrol visual basado en imagen (IBVS) - camara en la cabeza (eye-in-hand)"
    c0, R0 = de_pie()
    bola = escena.esfera(bola_a(0), RADIO_BOLA, COLOR_BOLA)
    luz = escena.esfera(bola_a(0) + [0, 0, 0.08], 0.015, vis.GRIS)
    vista = VistaCamara("a) IBVS: el cuello lleva s hacia s*")
    log = {k: [] for k in ("t", "s", "s_real", "Z", "n_px", "cuello")}
    pies0, dq_c, t_cam, det, rgb = pies(), np.zeros(2), 0.0, None, None
    capturas = {0.10: "a) inicio: pelota fuera del centro", 1.90: "a) IBVS: pelota centrada"}
    reloj = Reloj()
    for k in range(int(T_FIN_A/DT)):
        t = k*DT
        pb = bola_a(t)
        escena.mover(bola, pb)
        escena.mover(luz, pb + [0, 0, 0.08])
        medir()
        if t >= t_cam - 1e-9:                                   # llega una imagen nueva
            t_cam += 1/FPS
            Mc = cd.marco("camara")[0]
            rgb, Z = imagen(Mc)
            det = detectar(rgb, Z)
            dq_c = ibvs(det) if det is not None else np.zeros(2)
            log["t"].append(t)
            log["s"].append(det[:2] if det is not None else [np.nan, np.nan])
            log["Z"].append(det[2] if det is not None else np.nan)
            log["n_px"].append(det[3] if det is not None else 0)
            log["s_real"].append(proyectar(Mc, pb))
            log["cuello"].append(cd.qj[CUELLO].copy())
            e_px = np.array(det[:2]) - [CU, CV] if det is not None else np.array([np.nan, np.nan])
            centrada = det is not None and np.linalg.norm(e_px) < TOL_PX
            escena.color(luz, vis.VERDE if centrada else vis.GRIS)
            vista.actualizar(t, rgb, det, f"error = ({e_px[0]:+.1f}, {e_px[1]:+.1f}) px" +
                             ("   CENTRADA" if centrada else ""))
            if USE_GUI:
                dibujar_camara(Mc, pb, centrada)
                fase = "pelota quieta (salto de posicion)" if t < T_CIRCULO else "pelota en movimiento (circulo)"
                escena.cartel(titulo, f"{fase}  |  caracteristica visual: centroide de la pelota",
                              f"error en la imagen: ({e_px[0]:+.0f}, {e_px[1]:+.0f}) px" + (" CENTRADA" if centrada else "") +
                              f"   |   profundidad Z = {det[2] if det else np.nan:.2f} m (buffer de profundidad)",
                              (0, 0.55, 0) if centrada else (0, 0, 0), x=0.5, z=1.25)
            for tc, etq in list(capturas.items()):
                if t >= tc:
                    escena.capturar(etq)
                    captura_camara(etq.split(":")[0] + ": imagen de la camara", rgb, det)
                    capturas.pop(tc)
        tareas = [cd.tarea_com(c0, 0*c0, 0*c0, *K_COM, PESO["com"]),
                  cd.tarea_orientacion("base_link", R0, *K_TORSO, PESO["torso"]),
                  cd.tarea_postura(qj0, *K_POST, PESO["postura"]),
                  cd.tarea_articulaciones(CUELLO, K_CUELLO*(dq_c - cd.dqj[CUELLO]), PESO["cuello"])]
        paso(tareas)
        reloj.esperar(t)
    vista.cerrar()
    escena.borrar()
    for b in (bola, luz):
        p.removeBody(b)
    L = {k: np.array(v) for k, v in log.items()}
    L.update(uso=100*max(USO), pies=1000*np.abs(pies() - pies0).max(), incl=inclinacion())
    return L


# %% =========================================================================
# 4. b) PBVS: la mano toca la pelota
# ============================================================================
def prueba_pbvs():
    """
    Estimación 3D: p_c = Z [x, y, 1] en el marco de la cámara -> p = M_camara p_c en el mundo.
    Objetivo de la mano: el punto de la superficie de la pelota por donde llega (5 mm adentro).
    Ley PBVS (error en el espacio cartesiano): v_mano = -lambda (p_mano - p*), saturada a V_MAX.
    La mano no se observa: se ubica con la cinemática directa (cámara fuera de la mano, eye-to-hand).
    """
    titulo = "b) Servocontrol visual basado en posicion (PBVS) - mano derecha"
    c0, R0 = de_pie()
    col = p.createCollisionShape(p.GEOM_SPHERE, radius=RADIO_BOLA)
    bola = p.createMultiBody(0, col, p.createVisualShape(p.GEOM_SPHERE, radius=RADIO_BOLA, rgbaColor=COLOR_BOLA),
                             basePosition=BOLAS[0].tolist())
    H_SOP = max(b[2] for b in BOLAS) - RADIO_BOLA                # soporte (gris): su punta queda bajo la pelota
    soporte = escena.caja(BOLAS[0] - [0, 0, RADIO_BOLA + H_SOP/2], [0.012, 0.012, H_SOP])
    luz = escena.esfera(BOLAS[0] + [0, 0, 0.07], 0.012, vis.GRIS)
    vista = VistaCamara("b) PBVS: la cabeza centra la pelota, la mano va a p*")
    log = {k: [] for k in ("t", "punta", "objetivo", "p_est", "p_vista", "toca", "i_bola", "dist")}
    pies0, dq_c, t_cam, det = pies(), np.zeros(2), 0.0, None
    p_est, llegada, i_bola, t_toque, toques, inicio = None, None, 0, None, [], [None, None]
    p_vista = BOLAS[0]                                      # dónde estaba la pelota en la última imagen
    reloj = Reloj()
    k = 0
    while True:
        t = k*DT
        if t_toque is not None and t > t_toque + T_SOSTENER:
            if i_bola == len(BOLAS) - 1:
                break
            i_bola, t_toque = i_bola + 1, None                  # alguien cambia la pelota de lugar
            for b, dz in ((bola, 0), (luz, 0.07)):
                escena.mover(b, BOLAS[i_bola] + [0, 0, dz])
            escena.mover(soporte, BOLAS[i_bola] - [0, 0, RADIO_BOLA + H_SOP/2])
        if t > 10.0:
            break
        medir()
        punta = cd.marco("punta_mano")[0].translation.copy()
        if t >= t_cam - 1e-9:
            t_cam += 1/FPS
            Mc = cd.marco("camara")[0]
            rgb, Z = imagen(Mc)
            det = detectar(rgb, Z)
            dq_c = ibvs(det) if det is not None else np.zeros(2)
            p_vista = BOLAS[i_bola]
            if det is not None:
                x, y = normalizadas(*det[:2])
                p_est = Mc.act(det[2]*np.array([x, y, 1.0]))
                if llegada is None or np.linalg.norm(p_est - llegada[0]) > 0.03:   # pelota nueva: dirección de llegada
                    llegada = (p_est.copy(), (p_est - punta)/np.linalg.norm(p_est - punta))
                    inicio[i_bola] = (t, punta.copy())
            if USE_GUI:
                dibujar_camara(Mc, p_est, det is not None)
            vista.actualizar(t, rgb, det, ("buscando la pelota..." if det is None else
                             f"profundidad Z = {det[2]:.3f} m"), proyectar(Mc, punta))
        tareas = [cd.tarea_com(c0, 0*c0, 0*c0, *K_COM, PESO["com"]),
                  cd.tarea_orientacion("base_link", R0, *K_TORSO, PESO["torso"]),
                  cd.tarea_postura(qj0, *K_POST, PESO["postura"])]
        if p_est is None:                                       # búsqueda: mira hacia abajo a la derecha
            tareas.append(cd.tarea_articulaciones(CUELLO, 100*(MIRAR - cd.qj[CUELLO]) - 20*cd.dqj[CUELLO], PESO["cuello"]))
            objetivo = punta
        else:
            tareas.append(cd.tarea_articulaciones(CUELLO, K_CUELLO*(dq_c - cd.dqj[CUELLO]), PESO["cuello"]))
            objetivo = p_est - (RADIO_BOLA - ADENTRO)*llegada[1]
            v_d = -LAMBDA_MANO*(punta - objetivo)
            if np.linalg.norm(v_d) > V_MAX:
                v_d *= V_MAX/np.linalg.norm(v_d)
            tareas.append(cd.tarea_posicion("punta_mano", punta, v_d, np.zeros(3), 0.0, KD_MANO, PESO["mano"]))
        paso(tareas)
        toca = len(p.getContactPoints(robot.robot_id, bola)) > 0
        if toca and t_toque is None:
            t_toque = t
            toques.append(t - inicio[i_bola][0])
            escena.capturar(f"b) PBVS: toca la pelota {i_bola + 1}")
            captura_camara(f"b) imagen de la camara (toque {i_bola + 1})", rgb, det, proyectar(Mc, punta))
        escena.color(luz, vis.VERDE if t_toque is not None else vis.GRIS)
        dist = vis.Escena.distancia(robot.robot_id, bola)[0]
        for clave, valor in zip(log, [t, punta, objetivo, p_est if p_est is not None else [np.nan]*3,
                                      p_vista, toca, i_bola, dist]):
            log[clave].append(np.copy(valor))
        if USE_GUI and k % 20 == 0:
            err = 1000*np.linalg.norm(p_est - BOLAS[i_bola]) if p_est is not None else np.nan
            escena.cartel(titulo, "buscando la pelota (cuello mirando abajo)" if p_est is None else
                          f"posicion 3D estimada de la pelota ({p_est[0]:.3f}, {p_est[1]:.3f}, {p_est[2]:.3f}) m"
                          f"  |  error de estimacion {err:.1f} mm",
                          "TOCADA" if t_toque is not None else f"distancia de la mano a la pelota {1000*dist:.0f} mm",
                          (0, 0.55, 0) if t_toque is not None else (0, 0, 0), x=0.3, z=1.1)
            if p_est is not None:
                for i, d in enumerate(np.eye(3)):
                    escena.linea(f"est{i}", p_est - 0.06*d, p_est + 0.06*d, (0.15, 0.35, 0.9), 2)
                escena.linea("error", punta, objetivo, (0.55, 0.2, 0.8), 3)
                escena.texto("p_est", "p estimada", p_est + [0, 0.07, 0.03], (0.15, 0.35, 0.9), 1.1)
        reloj.esperar(t)
        k += 1
    vista.cerrar()
    escena.esperar(1.0)
    escena.borrar()
    for b in (bola, soporte, luz):
        p.removeBody(b)
    L = {k: np.array(v) for k, v in log.items()}
    L.update(toques=toques, inicio=inicio, uso=100*max(USO), pies=1000*np.abs(pies() - pies0).max(), incl=inclinacion())
    return L


# %% =========================================================================
# 5. Ejecutar las pruebas
# ============================================================================
video = vis.iniciar_video(os.path.join(RESULTADOS, "parte6.mp4")) if GRABAR else None
t0 = time.time()
R = {}
if "a" in SOLO:
    escena.camara(1.8, -25, -10, [0.5, 0.0, 0.7])
    R["a"] = prueba_ibvs()
if "b" in SOLO:
    escena.camara(1.0, 20, -15, [0.12, -0.08, 0.62])
    R["b"] = prueba_pbvs()
vis.detener_video(video)
print(f"Tiempo de simulación: {time.time() - t0:.0f} s")


# %% =========================================================================
# 6. Resultados
# ============================================================================
def recta(P, a, b):
    """ Distancia máxima de los puntos P a la recta que pasa por a y b """
    d = (b - a)/np.linalg.norm(b - a)
    Q = P - a
    return np.linalg.norm(Q - np.outer(Q @ d, d), axis=1).max()

filas = []
if "a" in R:
    L = R["a"]
    e = np.linalg.norm(L["s"] - [CU, CV], axis=1)
    pasos_a = []
    for i, (ti, _) in enumerate(SALTOS):
        tf = SALTOS[i + 1][0] if i + 1 < len(SALTOS) else T_CIRCULO
        v = (L["t"] >= ti) & (L["t"] < tf)
        t_conv = L["t"][v][np.argmax(e[v] < TOL_PX)] - ti if (e[v] < TOL_PX).any() else np.nan
        S = L["s"][v]
        pasos_a.append(dict(e0=e[v][0], t_conv=t_conv, recta=recta(S[e[v] > TOL_PX], S[0], np.array([CU, CV]))))
    L["pasos"] = pasos_a
    filas.append(("a) IBVS, saltos de la pelota", f"|e| < {TOL_PX:.0f} px, en línea recta",
                  "; ".join(f"{d['e0']:.0f} px -> {TOL_PX:.0f} px en {d['t_conv']:.2f} s (desvío {d['recta']:.1f} px)" for d in pasos_a) +
                  f"; detección vs proyección real {np.nanmean(np.linalg.norm(L['s'] - L['s_real'], axis=1)):.1f} px",
                  all(d["t_conv"] < 2.0 and d["recta"] < 3.0 for d in pasos_a), np.nan))
    v = L["t"] >= T_CIRCULO + 1.0
    L["e_teo"] = F*RADIO_C*OMEGA/(np.nanmean(L["Z"][v])*LAMBDA)
    perdida = (L["n_px"] == 0).sum()
    filas.append(("a) IBVS, pelota en círculo", "error acotado ≈ |s'|/lambda",
                  f"error medio {np.nanmean(e[v]):.1f} px (teórico {L['e_teo']:.1f} px), máx {np.nanmax(e[v]):.1f} px; "
                  f"imágenes sin pelota: {perdida}; pies se mueven {L['pies']:.1f} mm",
                  perdida == 0 and abs(np.nanmean(e[v]) - L["e_teo"]) < 0.4*L["e_teo"], L["uso"]))
if "b" in R:
    L = R["b"]
    ok = ~np.isnan(L["p_est"][:, 0])
    err = 1000*np.linalg.norm(L["p_est"][ok] - L["p_vista"][ok], axis=1)
    filas.append(("b) PBVS, estimación 3D de la pelota", "error < 10 mm",
                  f"error medio {err.mean():.1f} mm, máx {err.max():.1f} mm (Z del buffer de profundidad)",
                  err.max() < 10, np.nan))
    desvios = []
    for i in range(len(BOLAS)):
        v = (L["i_bola"] == i) & ~L["toca"] & (L["t"] >= L["inicio"][i][0])
        v &= np.cumsum(L["toca"] & (L["i_bola"] == i)) == 0
        desvios.append(1000*recta(L["punta"][v], L["inicio"][i][1], L["objetivo"][v][-1]))
    L["desvios"] = desvios
    filas.append(("b) PBVS, la mano toca la pelota", f"tocar las {len(BOLAS)} pelotas",
                  "; ".join(f"pelota {i + 1}: toca en {tq:.2f} s, desvío de la recta {d:.0f} mm"
                            for i, (tq, d) in enumerate(zip(L["toques"], desvios))) +
                  f"; pies se mueven {L['pies']:.1f} mm; incl. {L['incl']:.1f}°",
                  len(L["toques"]) == len(BOLAS) and L["pies"] < 5, L["uso"]))

print("\n=== Resultados (medidos en la simulación) ===")
print(f"{'prueba':36s} {'qué se pide':30s} {'resultado':110s} {'cumple':>7s} {'torque máx [%]':>15s}")
for nombre, pide, res, ok, uso in filas:
    print(f"{nombre:36s} {pide:30s} {res:110s} {'SI' if ok else 'NO':>7s} {'' if np.isnan(uso) else f'{uso:.0f}':>15s}")

# Gráficas: cada panel responde una pregunta; la línea de referencia dice dónde debe quedar la curva
if set("ab") <= set(SOLO):
    fig, ax = plt.subplots(3, 2, figsize=(13, 11))
    ax = ax.ravel()
    # a) decaimiento exponencial del error
    L = R["a"]
    e = np.linalg.norm(L["s"] - [CU, CV], axis=1)
    v = L["t"] < T_CIRCULO
    ax[0].plot(L["t"][v], e[v], "C0", label="|e| medido")
    for i, (ti, _) in enumerate(SALTOS):
        tt = np.linspace(ti, ti + 2.0, 100)
        ax[0].plot(tt, L["pasos"][i]["e0"]*np.exp(-LAMBDA*(tt - ti)), "k--", lw=1,
                   label=r"ideal $|e_0|\,e^{-\lambda t}$" if i == 0 else None)
    ax[0].axhline(TOL_PX, color="g", ls="--", label=f"tolerancia {TOL_PX:.0f} px")
    ax[0].set_ylabel("|e| = |s - s*| [px]")
    ax[0].set_xlabel("t [s]")
    ax[0].set_title("a) IBVS: ¿el error de la característica visual decae como $e_0 e^{-\\lambda t}$?\n"
                    "La curva azul debe seguir la línea negra y terminar bajo la verde", loc="left", fontsize=10)
    # a) recorrido en el plano imagen
    ax[1].add_patch(plt.Rectangle((0, 0), ANCHO, ALTO, fill=False, color="k", lw=1.5))
    for i, (ti, _) in enumerate(SALTOS):
        tf = SALTOS[i + 1][0] if i + 1 < len(SALTOS) else T_CIRCULO
        w = (L["t"] >= ti) & (L["t"] < tf)
        S = L["s"][w]
        ax[1].plot([S[0, 0], CU], [S[0, 1], CV], "k--", lw=1, label="línea recta a s*" if i == 0 else None)
        ax[1].plot(S[:, 0], S[:, 1], "o-", color=f"C{i}", ms=3, label=f"salto {i + 1}: s medido")
    ax[1].plot(CU, CV, "g+", ms=18, mew=2, label="s* (centro de la imagen)")
    ax[1].set_xlim(-5, ANCHO + 5)
    ax[1].set_ylim(ALTO + 5, -5)
    ax[1].set_aspect("equal")
    ax[1].set_xlabel("u [px]")
    ax[1].set_ylabel("v [px]")
    ax[1].set_title("a) IBVS: ¿la característica va en línea recta en el plano imagen?\n"
                    "Los puntos deben ir sobre las rectas punteadas", loc="left", fontsize=10)
    # a) seguimiento del círculo
    v = L["t"] >= T_CIRCULO
    ax[2].plot(L["t"][v] - T_CIRCULO, e[v], "C0", label="|e| medido")
    ax[2].axhline(L["e_teo"], color="r", ls="--",
                  label=f"teórico $|\\dot s|/\\lambda$ = {L['e_teo']:.1f} px (pelota a {RADIO_C*OMEGA:.1f} m/s)")
    ax[2].axhline(TOL_PX, color="g", ls=":", label=f"tolerancia {TOL_PX:.0f} px (pelota quieta)")
    ax[2].set_ylim(0, 3*L["e_teo"])
    ax[2].set_xlabel("t desde que empieza el círculo [s]")
    ax[2].set_ylabel("|e| [px]")
    ax[2].set_title("a) IBVS con la pelota en movimiento: ¿el error queda acotado?\n"
                    "Debe oscilar cerca de la línea roja (error de seguimiento de una ley proporcional)", loc="left", fontsize=10)
    # b) estimación 3D
    L = R["b"]
    ok = ~np.isnan(L["p_est"][:, 0])
    ax[3].plot(L["t"][ok], 1000*np.linalg.norm(L["p_est"][ok] - L["p_vista"][ok], axis=1), "C0",
               label="|p estimada - p real|")
    ax[3].axhline(10, color="g", ls="--", label="tolerancia 1 cm")
    ax[3].set_ylim(0, 15)
    ax[3].set_xlabel("t [s]")
    ax[3].set_ylabel("error de estimación [mm]")
    ax[3].set_title("b) PBVS: ¿la reconstrucción 3D de la pelota, p = Z [x, y, 1], es correcta?\n"
                    "Debe quedar bajo la línea verde", loc="left", fontsize=10)
    # b) error de posición de la mano
    e_m = 1000*np.linalg.norm(L["punta"] - L["objetivo"], axis=1)
    ax[4].plot(L["t"], e_m, "C0", label="|p_mano - p*| medido")
    for i in range(len(BOLAS)):
        t_i = L["inicio"][i][0]
        e0 = np.linalg.norm(L["inicio"][i][1] - L["objetivo"][np.argmax(L["t"] >= t_i + 0.1)])
        tt, ee = [t_i], [e0]
        while tt[-1] < t_i + 2.5:
            ee.append(ee[-1] - DT*10*min(LAMBDA_MANO*ee[-1], V_MAX))
            tt.append(tt[-1] + 10*DT)
        ax[4].plot(tt, 1000*np.array(ee), "k--", lw=1, label="ley ideal: v = -λe saturada a V_MAX" if i == 0 else None)
    ax[4].axhline(1000*ADENTRO, color="r", ls=":", label=f"superficie de la pelota ({1000*ADENTRO:.0f} mm antes de p*)")
    for tq, (ti, _) in zip(L["toques"], L["inicio"]):
        ax[4].axvline(ti + tq, color="g", ls=":", label="toca la pelota" if ti == L["inicio"][0][0] else None)
    ax[4].set_xlabel("t [s]")
    ax[4].set_ylabel("error de posición de la mano [mm]")
    ax[4].set_title("b) PBVS: ¿el error cartesiano de la mano converge?\n"
                    "La curva azul debe seguir la línea negra hasta tocar (línea verde)", loc="left", fontsize=10)
    # b) camino de la mano (vista lateral)
    for i in range(len(BOLAS)):
        v = (L["i_bola"] == i) & (L["t"] >= L["inicio"][i][0])
        a, b = L["inicio"][i][1], L["objetivo"][v][-1]
        ax[5].plot([100*a[0], 100*b[0]], [100*a[2], 100*b[2]], "k--", lw=1, label="línea recta a p*" if i == 0 else None)
        ax[5].plot(100*L["punta"][v, 0], 100*L["punta"][v, 2], color=f"C{i}", label=f"punta de la mano, pelota {i + 1}")
        ax[5].plot(100*BOLAS[i][0], 100*BOLAS[i][2], "o", color="r", ms=14, alpha=0.4, label="pelota" if i == 0 else None)
    ax[5].set_xlabel("x [cm]")
    ax[5].set_ylabel("z [cm]")
    ax[5].set_title("b) PBVS: ¿la mano va en línea recta en el espacio? (vista lateral)\n"
                    "Debe ir sobre la recta punteada (con IBVS la recta está en la imagen)", loc="left", fontsize=10)
    for a in ax:
        a.grid(True, alpha=0.4)
        a.legend(loc="best", fontsize=8)
    fig.suptitle("Parte 6: servocontrol visual con la cámara de la cabeza (IBVS y PBVS)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTADOS, "parte6_resultados.png"), dpi=110)
    escena.guardar_capturas(os.path.join(RESULTADOS, "parte6_capturas.png"),
                            "Parte 6: escena y lo que ve la cámara del robot (cruz verde s*, cuadro amarillo s, cruz azul mano)",
                            columnas=4)
    print("Figuras guardadas en", RESULTADOS)
    if USE_GUI:
        plt.show()
robot.desconectar()
