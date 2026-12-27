# =============================================================================
# Hi humanoid - Part 6: visual servoing
# (syllabus 6.9 visual servoing: image-based (IBVS) and position-based (PBVS))
#
# The robot has a virtual camera in the head (PyBullet getCameraImage: RGB image and depth buffer, like
# a 160x120 px RGB-D camera at 30 Hz). In each image the red ball is segmented by color and its
# centroid is the visual feature s = (u, v).
#   a) IBVS (camera in the head, "eye-in-hand"): the neck moves the head to keep the ball at the center
#      of the image (s* = center). Control law with the interaction matrix L_s:
#           v_c = -lambda L_s^+ e,   e = s - s*   ->   dq_neck = -lambda (L_s J_c)^+ e
#      Tested with jumps of the ball (the error must decay as e0 exp(-lambda t), along a straight line
#      in the image) and with a ball moving in a circle (bounded error |s'|/lambda).
#   b) PBVS (right hand): the depth Z of the buffer gives the 3D position of the ball,
#      p = Z [x, y, 1] (normalized coordinates), and the hand goes to it with
#      v_hand = -lambda (p_hand - p*). The head keeps the ball centered with IBVS.
#      Halfway through the test the ball changes place and the hand looks for it again.
# Everything runs with the torque-based dynamic control of part 4 (whole-body QP).
# Markers: the small sphere on the ball turns green when the ball is centered in the image (a) or when
# the hand touches it (b). With the window, the robot camera image is also shown, with s* (green cross),
# s (yellow circle) and its path.
#
# Run:   python parte6_servocontrol_visual.py             (with window)
#        python parte6_servocontrol_visual.py --sin-gui   (results, plots and snapshots only)
#        python parte6_servocontrol_visual.py --video     (also records resultados/parte6.mp4)
# =============================================================================

# %% Libraries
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
# 1. Parameters
# ============================================================================
DT = 1/500              # control period = simulation step [s] (500 Hz)
FRICCION = dict(lateralFriction=1.0, spinningFriction=0.02)    # feet - ground
KP_MOTOR = np.r_[[0.05]*12, [0.3]*13]                          # only to make it stand at the start

def pd(kp):
    return kp, 2*np.sqrt(kp)
K_COM, K_TORSO, K_POST = pd(100.0), pd(100.0), pd(30.0)
PESO = dict(com=100.0, torso=10.0, postura=0.02, cuello=100.0, mano=30.0)

# virtual camera (pinhole model): intrinsic parameters
ANCHO, ALTO, FOV = 160, 120, 60.0                 # resolution [px] and vertical field of view [°]
F = (ALTO/2)/np.tan(np.deg2rad(FOV/2))            # focal length [px]
CU, CV = ANCHO/2, ALTO/2                          # principal point [px]
CERCA, LEJOS = 0.03, 5.0                          # clipping planes [m]
FPS = 30                                          # images per second
# optical frame (z forward, x right, y down) in front of the face
R_CAMARA = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])   # columns: camera axes in the head frame
P_CAMARA = np.array([0.06, 0.0, 0.025])
RADIO_BOLA = 0.04
COLOR_BOLA = (0.9, 0.1, 0.1, 1)

# a) IBVS with the neck
LAMBDA = 3.0                                      # visual servoing gain [1/s]
K_CUELLO = 50.0                                   # tracking of the velocity requested to the neck [1/s]
TOL_PX = 2.0                                      # ball "centered" if |e| < 2 px (~1.1°)
SALTOS = [(0.0, [1.0, 0.25, 0.70]), (2.0, [1.0, -0.20, 0.95]), (4.0, [1.0, 0.05, 0.62])]   # (t, position)
T_CIRCULO, T_FIN_A = 6.0, 12.5                    # then the ball moves in a circle
CENTRO, RADIO_C, OMEGA = np.array([1.0, 0.0, 0.78]), 0.20, 1.0

# b) PBVS with the right hand
BOLAS = [np.array([0.22, -0.14, 0.66]), np.array([0.21, -0.05, 0.71])]
MIRAR = np.array([-0.3, 0.6])                     # search: neck [yaw, pitch] looking down and to the right
LAMBDA_MANO, V_MAX = 3.0, 0.3                     # PBVS law [1/s] and maximum hand speed [m/s]
KD_MANO = 20.0                                    # tracking of the velocity requested to the hand [1/s]
ADENTRO = 0.005                                   # the target is 5 mm inside the surface (firm touch)
T_SOSTENER = 1.0                                  # contact time before moving the ball [s]
PUNTA_MANO = np.array([0.015, -0.01, -0.085])     # fingertips relative to the wrist


# %% =========================================================================
# 2. Robot, camera and controller
# ============================================================================
robot = HiRobot(use_gui=USE_GUI, gravedad=-9.81, dt_sim=DT)
escena = vis.Escena(USE_GUI)
for s in "lr":
    p.changeDynamics(robot.robot_id, robot.link_ids[f"{s}_ankle_roll_link"], **FRICCION)

# new frames in the Pinocchio model: the camera (in the head) and the hand tip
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
    """ With the window, keeps the animation in real time """
    def __init__(self):
        self.t0 = time.time()

    def esperar(self, t):
        if USE_GUI:
            falta = t - (time.time() - self.t0)
            if falta > 0:
                time.sleep(falta)


# ---------------------------------------------------------------- vision
def imagen(Mc):
    """ RGB image and depth Z [m] of the camera with pose Mc (optical frame) """
    o, R = Mc.translation, Mc.rotation
    vista = p.computeViewMatrix(o, o + R[:, 2], -R[:, 1])
    _, _, rgb, buf, _ = p.getCameraImage(ANCHO, ALTO, vista, PROYECCION, renderer=RENDER)
    rgb = np.reshape(rgb, (ALTO, ANCHO, 4))[:, :, :3].astype(np.uint8)
    buf = np.reshape(buf, (ALTO, ANCHO))
    return rgb, LEJOS*CERCA/(LEJOS - (LEJOS - CERCA)*buf)      # the depth buffer is not linear


def detectar(rgb, Z):
    """ Color segmentation: centroid (u, v) [px] of the ball, depth of its center and number of pixels """
    r, g, b = (rgb[:, :, i].astype(int) for i in range(3))
    m = (r > 100) & (r > 2*g) & (r > 2*b)
    if m.sum() < 5 or m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any():
        return None                                 # no ball, or cut by the border (wrong centroid)
    v, u = np.nonzero(m)
    return u.mean() + 0.5, v.mean() + 0.5, Z[m].min() + RADIO_BOLA, m.sum()   # the closest point is at Z - R


def normalizadas(u, v):
    return (u - CU)/F, (v - CV)/F


def matriz_interaccion(x, y, Z):
    """ L_s of a point: s' = L_s v_c, with v_c = [v; w] of the camera in its own frame """
    return np.array([[-1/Z, 0, x/Z, x*y, -(1 + x*x), y],
                     [0, -1/Z, y/Z, 1 + y*y, -x*y, -x]])


def ibvs(det):
    """ Neck velocity: dq = -lambda (L_s J_c)^+ e (J_c: camera Jacobian with respect to the neck) """
    u, v, Z, _ = det
    x, y = normalizadas(u, v)
    J_c = pin.getFrameJacobian(robot.model, robot.data, robot.fid["camara"], pin.LOCAL)[:, robot.pin_v_indices[CUELLO]]
    return -LAMBDA*np.linalg.pinv(matriz_interaccion(x, y, Z) @ J_c) @ np.array([x, y])


def proyectar(Mc, punto):
    """ Pixel (u, v) of a point in the world """
    pc = Mc.actInv(np.asarray(punto))
    return np.array([CU + F*pc[0]/pc[2], CV + F*pc[1]/pc[2]])


def marcar(img, uv, color, cruz=True, r=5):
    """ Draw a cross (or a square) on the image, for the snapshots """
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
    """ With the window: view pyramid, optical axis (blue) and line of sight to the ball """
    o = Mc.translation
    esquinas = [Mc.act(0.25*np.array([(a - CU)/F, (b - CV)/F, 1.0])) for a, b in ((0, 0), (ANCHO, 0), (ANCHO, ALTO), (0, ALTO))]
    for i, e in enumerate(esquinas):
        escena.linea(f"cono{i}", o, e, (0.4, 0.4, 0.4), 1)
        escena.linea(f"borde{i}", e, esquinas[(i + 1) % 4], (0.4, 0.4, 0.4), 1)
    escena.linea("eje", o, Mc.act(np.array([0, 0, 1.3])), (0.15, 0.35, 0.9), 2)
    if punto is not None:
        escena.linea("vision", o, punto, (0.1, 0.7, 0.1) if ok else (1.0, 0.55, 0.0), 2)


class VistaCamara:
    """ Window with what the robot sees: s* (green cross), s (yellow circle) and its path """
    def __init__(self, titulo):
        self.activa = USE_GUI
        if not self.activa:
            return
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(5.6, 4.6), num="Robot head camera")
        self.img = self.ax.imshow(np.zeros((ALTO, ANCHO, 3), np.uint8), extent=(0, ANCHO, ALTO, 0))
        self.ax.plot(CU, CV, "+", color="lime", ms=22, mew=2, label="s* (reference: center)")
        self.ruta, = self.ax.plot([], [], "r-", lw=1, alpha=0.7)
        self.s, = self.ax.plot([], [], "o", mfc="none", mec="yellow", ms=14, mew=2, label="s (measured centroid)")
        self.mano, = self.ax.plot([], [], "x", color="dodgerblue", ms=12, mew=2, label="hand tip (kinematics)")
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
        if t - self.t < 0.1:                        # 10 frames per second are enough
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
# 3. a) IBVS: the head follows the ball
# ============================================================================
def bola_a(t):
    if t < T_CIRCULO:
        return np.array([pb for ti, pb in SALTOS if ti <= t + 1e-9][-1])
    th = OMEGA*(t - T_CIRCULO)
    return CENTRO + RADIO_C*np.array([0.0, np.cos(th), np.sin(th)])


def prueba_ibvs():
    """
    Every 1/30 s: image -> centroid s and depth Z -> e = s - s* (in normalized coordinates)
    -> neck velocity dq = -lambda (L_s J_c)^+ e. Between images the last dq is held.
    The whole-body QP tracks that velocity (ddq = K (dq - dq_measured)) and keeps the balance.
    """
    titulo = "a) Image-based visual servoing (IBVS) - camera in the head (eye-in-hand)"
    c0, R0 = de_pie()
    bola = escena.esfera(bola_a(0), RADIO_BOLA, COLOR_BOLA)
    luz = escena.esfera(bola_a(0) + [0, 0, 0.08], 0.015, vis.GRIS)
    vista = VistaCamara("a) IBVS: the neck takes s to s*")
    log = {k: [] for k in ("t", "s", "s_real", "Z", "n_px", "cuello")}
    pies0, dq_c, t_cam, det, rgb = pies(), np.zeros(2), 0.0, None, None
    capturas = {0.10: "a) start: ball off center", 1.90: "a) IBVS: ball centered"}
    reloj = Reloj()
    for k in range(int(T_FIN_A/DT)):
        t = k*DT
        pb = bola_a(t)
        escena.mover(bola, pb)
        escena.mover(luz, pb + [0, 0, 0.08])
        medir()
        if t >= t_cam - 1e-9:                                   # a new image arrives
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
                             ("   CENTERED" if centrada else ""))
            if USE_GUI:
                dibujar_camara(Mc, pb, centrada)
                fase = "ball at rest (position jump)" if t < T_CIRCULO else "moving ball (circle)"
                escena.cartel(titulo, f"{fase}  |  visual feature: centroid of the ball",
                              f"image error: ({e_px[0]:+.0f}, {e_px[1]:+.0f}) px" + (" CENTERED" if centrada else "") +
                              f"   |   depth Z = {det[2] if det else np.nan:.2f} m (depth buffer)",
                              (0, 0.55, 0) if centrada else (0, 0, 0), x=0.5, z=1.25)
            for tc, etq in list(capturas.items()):
                if t >= tc:
                    escena.capturar(etq)
                    captura_camara(etq.split(":")[0] + ": camera image", rgb, det)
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
# 4. b) PBVS: the hand touches the ball
# ============================================================================
def prueba_pbvs():
    """
    3D estimation: p_c = Z [x, y, 1] in the camera frame -> p = M_camera p_c in the world.
    Hand target: the point of the ball surface where it arrives (5 mm inside).
    PBVS law (Cartesian error): v_hand = -lambda (p_hand - p*), saturated at V_MAX.
    The hand is not observed: forward kinematics gives its position (eye-to-hand).
    """
    titulo = "b) Position-based visual servoing (PBVS) - right hand"
    c0, R0 = de_pie()
    col = p.createCollisionShape(p.GEOM_SPHERE, radius=RADIO_BOLA)
    bola = p.createMultiBody(0, col, p.createVisualShape(p.GEOM_SPHERE, radius=RADIO_BOLA, rgbaColor=COLOR_BOLA),
                             basePosition=BOLAS[0].tolist())
    H_SOP = max(b[2] for b in BOLAS) - RADIO_BOLA                # stand (gray): its tip is under the ball
    soporte = escena.caja(BOLAS[0] - [0, 0, RADIO_BOLA + H_SOP/2], [0.012, 0.012, H_SOP])
    luz = escena.esfera(BOLAS[0] + [0, 0, 0.07], 0.012, vis.GRIS)
    vista = VistaCamara("b) PBVS: the head centers the ball, the hand goes to p*")
    log = {k: [] for k in ("t", "punta", "objetivo", "p_est", "p_vista", "toca", "i_bola", "dist")}
    pies0, dq_c, t_cam, det = pies(), np.zeros(2), 0.0, None
    p_est, llegada, i_bola, t_toque, toques, inicio = None, None, 0, None, [], [None, None]
    p_vista = BOLAS[0]                                      # where the ball was in the last image
    reloj = Reloj()
    k = 0
    while True:
        t = k*DT
        if t_toque is not None and t > t_toque + T_SOSTENER:
            if i_bola == len(BOLAS) - 1:
                break
            i_bola, t_toque = i_bola + 1, None                  # the ball is moved to another place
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
                if llegada is None or np.linalg.norm(p_est - llegada[0]) > 0.03:   # new ball: approach direction
                    llegada = (p_est.copy(), (p_est - punta)/np.linalg.norm(p_est - punta))
                    inicio[i_bola] = (t, punta.copy())
            if USE_GUI:
                dibujar_camara(Mc, p_est, det is not None)
            vista.actualizar(t, rgb, det, ("looking for the ball..." if det is None else
                             f"depth Z = {det[2]:.3f} m"), proyectar(Mc, punta))
        tareas = [cd.tarea_com(c0, 0*c0, 0*c0, *K_COM, PESO["com"]),
                  cd.tarea_orientacion("base_link", R0, *K_TORSO, PESO["torso"]),
                  cd.tarea_postura(qj0, *K_POST, PESO["postura"])]
        if p_est is None:                                       # search: looks down and to the right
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
            escena.capturar(f"b) PBVS: touches ball {i_bola + 1}")
            captura_camara(f"b) camera image (touch {i_bola + 1})", rgb, det, proyectar(Mc, punta))
        escena.color(luz, vis.VERDE if t_toque is not None else vis.GRIS)
        dist = vis.Escena.distancia(robot.robot_id, bola)[0]
        for clave, valor in zip(log, [t, punta, objetivo, p_est if p_est is not None else [np.nan]*3,
                                      p_vista, toca, i_bola, dist]):
            log[clave].append(np.copy(valor))
        if USE_GUI and k % 20 == 0:
            err = 1000*np.linalg.norm(p_est - BOLAS[i_bola]) if p_est is not None else np.nan
            escena.cartel(titulo, "looking for the ball (neck looking down)" if p_est is None else
                          f"estimated 3D position of the ball ({p_est[0]:.3f}, {p_est[1]:.3f}, {p_est[2]:.3f}) m"
                          f"  |  estimation error {err:.1f} mm",
                          "TOUCHED" if t_toque is not None else f"distance from the hand to the ball {1000*dist:.0f} mm",
                          (0, 0.55, 0) if t_toque is not None else (0, 0, 0), x=0.3, z=1.1)
            if p_est is not None:
                for i, d in enumerate(np.eye(3)):
                    escena.linea(f"est{i}", p_est - 0.06*d, p_est + 0.06*d, (0.15, 0.35, 0.9), 2)
                escena.linea("error", punta, objetivo, (0.55, 0.2, 0.8), 3)
                escena.texto("p_est", "estimated p", p_est + [0, 0.07, 0.03], (0.15, 0.35, 0.9), 1.1)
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
# 5. Run the tests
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
print(f"Simulation time: {time.time() - t0:.0f} s")


# %% =========================================================================
# 6. Results
# ============================================================================
def recta(P, a, b):
    """ Maximum distance from the points P to the line through a and b """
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
    filas.append(("a) IBVS, ball jumps", f"|e| < {TOL_PX:.0f} px, along a line",
                  "; ".join(f"{d['e0']:.0f} px -> {TOL_PX:.0f} px in {d['t_conv']:.2f} s (deviation {d['recta']:.1f} px)" for d in pasos_a) +
                  f"; detection vs real projection {np.nanmean(np.linalg.norm(L['s'] - L['s_real'], axis=1)):.1f} px",
                  all(d["t_conv"] < 2.0 and d["recta"] < 3.0 for d in pasos_a), np.nan))
    v = L["t"] >= T_CIRCULO + 1.0
    L["e_teo"] = F*RADIO_C*OMEGA/(np.nanmean(L["Z"][v])*LAMBDA)
    perdida = (L["n_px"] == 0).sum()
    filas.append(("a) IBVS, ball in a circle", "bounded error ≈ |s'|/lambda",
                  f"mean error {np.nanmean(e[v]):.1f} px (theory {L['e_teo']:.1f} px), max {np.nanmax(e[v]):.1f} px; "
                  f"images without the ball: {perdida}; the feet move {L['pies']:.1f} mm",
                  perdida == 0 and abs(np.nanmean(e[v]) - L["e_teo"]) < 0.4*L["e_teo"], L["uso"]))
if "b" in R:
    L = R["b"]
    ok = ~np.isnan(L["p_est"][:, 0])
    err = 1000*np.linalg.norm(L["p_est"][ok] - L["p_vista"][ok], axis=1)
    filas.append(("b) PBVS, 3D estimation of the ball", "error < 10 mm",
                  f"mean error {err.mean():.1f} mm, max {err.max():.1f} mm (Z from the depth buffer)",
                  err.max() < 10, np.nan))
    desvios = []
    for i in range(len(BOLAS)):
        v = (L["i_bola"] == i) & ~L["toca"] & (L["t"] >= L["inicio"][i][0])
        v &= np.cumsum(L["toca"] & (L["i_bola"] == i)) == 0
        desvios.append(1000*recta(L["punta"][v], L["inicio"][i][1], L["objetivo"][v][-1]))
    L["desvios"] = desvios
    filas.append(("b) PBVS, the hand touches the ball", f"touch the {len(BOLAS)} balls",
                  "; ".join(f"ball {i + 1}: touched in {tq:.2f} s, deviation from the line {d:.0f} mm"
                            for i, (tq, d) in enumerate(zip(L["toques"], desvios))) +
                  f"; the feet move {L['pies']:.1f} mm; tilt {L['incl']:.1f}°",
                  len(L["toques"]) == len(BOLAS) and L["pies"] < 5, L["uso"]))

print("\n=== Results (measured in the simulation) ===")
print(f"{'test':36s} {'requirement':30s} {'result':110s} {'pass':>7s} {'max torque [%]':>15s}")
for nombre, pide, res, ok, uso in filas:
    print(f"{nombre:36s} {pide:30s} {res:110s} {'YES' if ok else 'NO':>7s} {'' if np.isnan(uso) else f'{uso:.0f}':>15s}")

# Plots: each panel answers one question; the reference line shows where the curve must be
if set("ab") <= set(SOLO):
    fig, ax = plt.subplots(3, 2, figsize=(13, 11))
    ax = ax.ravel()
    # a) exponential decay of the error
    L = R["a"]
    e = np.linalg.norm(L["s"] - [CU, CV], axis=1)
    v = L["t"] < T_CIRCULO
    ax[0].plot(L["t"][v], e[v], "C0", label="|e| measured")
    for i, (ti, _) in enumerate(SALTOS):
        tt = np.linspace(ti, ti + 2.0, 100)
        ax[0].plot(tt, L["pasos"][i]["e0"]*np.exp(-LAMBDA*(tt - ti)), "k--", lw=1,
                   label=r"ideal $|e_0|\,e^{-\lambda t}$" if i == 0 else None)
    ax[0].axhline(TOL_PX, color="g", ls="--", label=f"tolerance {TOL_PX:.0f} px")
    ax[0].set_ylabel("|e| = |s - s*| [px]")
    ax[0].set_xlabel("t [s]")
    ax[0].set_title("a) IBVS: does the error of the visual feature decay as $e_0 e^{-\\lambda t}$?\n"
                    "The blue curve must follow the black line and end below the green one", loc="left", fontsize=10)
    # a) path in the image plane
    ax[1].add_patch(plt.Rectangle((0, 0), ANCHO, ALTO, fill=False, color="k", lw=1.5))
    for i, (ti, _) in enumerate(SALTOS):
        tf = SALTOS[i + 1][0] if i + 1 < len(SALTOS) else T_CIRCULO
        w = (L["t"] >= ti) & (L["t"] < tf)
        S = L["s"][w]
        ax[1].plot([S[0, 0], CU], [S[0, 1], CV], "k--", lw=1, label="straight line to s*" if i == 0 else None)
        ax[1].plot(S[:, 0], S[:, 1], "o-", color=f"C{i}", ms=3, label=f"jump {i + 1}: measured s")
    ax[1].plot(CU, CV, "g+", ms=18, mew=2, label="s* (image center)")
    ax[1].set_xlim(-5, ANCHO + 5)
    ax[1].set_ylim(ALTO + 5, -5)
    ax[1].set_aspect("equal")
    ax[1].set_xlabel("u [px]")
    ax[1].set_ylabel("v [px]")
    ax[1].set_title("a) IBVS: does the feature move in a straight line?\n"
                    "The points must lie on the dotted lines", loc="left", fontsize=10)
    # a) circle tracking
    v = L["t"] >= T_CIRCULO
    ax[2].plot(L["t"][v] - T_CIRCULO, e[v], "C0", label="|e| measured")
    ax[2].axhline(L["e_teo"], color="r", ls="--",
                  label=f"theory $|\\dot s|/\\lambda$ = {L['e_teo']:.1f} px (ball at {RADIO_C*OMEGA:.1f} m/s)")
    ax[2].axhline(TOL_PX, color="g", ls=":", label=f"tolerance {TOL_PX:.0f} px (ball at rest)")
    ax[2].set_ylim(0, 3*L["e_teo"])
    ax[2].set_xlabel("t since the start of the circle [s]")
    ax[2].set_ylabel("|e| [px]")
    ax[2].set_title("a) IBVS with a moving ball: does the error stay bounded?\n"
                    "It must oscillate near the red line (tracking error of a proportional law)", loc="left", fontsize=10)
    # b) 3D estimation
    L = R["b"]
    ok = ~np.isnan(L["p_est"][:, 0])
    ax[3].plot(L["t"][ok], 1000*np.linalg.norm(L["p_est"][ok] - L["p_vista"][ok], axis=1), "C0",
               label="|estimated p - real p|")
    ax[3].axhline(10, color="g", ls="--", label="tolerance 1 cm")
    ax[3].set_ylim(0, 15)
    ax[3].set_xlabel("t [s]")
    ax[3].set_ylabel("estimation error [mm]")
    ax[3].set_title("b) PBVS: is the 3D reconstruction of the ball, p = Z [x, y, 1], correct?\n"
                    "It must stay below the green line", loc="left", fontsize=10)
    # b) hand position error
    e_m = 1000*np.linalg.norm(L["punta"] - L["objetivo"], axis=1)
    ax[4].plot(L["t"], e_m, "C0", label="|p_hand - p*| measured")
    for i in range(len(BOLAS)):
        t_i = L["inicio"][i][0]
        e0 = np.linalg.norm(L["inicio"][i][1] - L["objetivo"][np.argmax(L["t"] >= t_i + 0.1)])
        tt, ee = [t_i], [e0]
        while tt[-1] < t_i + 2.5:
            ee.append(ee[-1] - DT*10*min(LAMBDA_MANO*ee[-1], V_MAX))
            tt.append(tt[-1] + 10*DT)
        ax[4].plot(tt, 1000*np.array(ee), "k--", lw=1, label="ideal law: v = -λe saturated at V_MAX" if i == 0 else None)
    ax[4].axhline(1000*ADENTRO, color="r", ls=":", label=f"ball surface ({1000*ADENTRO:.0f} mm before p*)")
    for tq, (ti, _) in zip(L["toques"], L["inicio"]):
        ax[4].axvline(ti + tq, color="g", ls=":", label="touches the ball" if ti == L["inicio"][0][0] else None)
    ax[4].set_xlabel("t [s]")
    ax[4].set_ylabel("hand position error [mm]")
    ax[4].set_title("b) PBVS: does the Cartesian error of the hand converge?\n"
                    "The blue curve must follow the black line until contact (green line)", loc="left", fontsize=10)
    # b) hand path (side view)
    for i in range(len(BOLAS)):
        v = (L["i_bola"] == i) & (L["t"] >= L["inicio"][i][0])
        a, b = L["inicio"][i][1], L["objetivo"][v][-1]
        ax[5].plot([100*a[0], 100*b[0]], [100*a[2], 100*b[2]], "k--", lw=1, label="straight line to p*" if i == 0 else None)
        ax[5].plot(100*L["punta"][v, 0], 100*L["punta"][v, 2], color=f"C{i}", label=f"hand tip, ball {i + 1}")
        ax[5].plot(100*BOLAS[i][0], 100*BOLAS[i][2], "o", color="r", ms=14, alpha=0.4, label="ball" if i == 0 else None)
    ax[5].set_xlabel("x [cm]")
    ax[5].set_ylabel("z [cm]")
    ax[5].set_title("b) PBVS: does the hand move along a straight line in space? (side view)\n"
                    "It must lie on the dotted line (with IBVS the straight line is in the image)", loc="left", fontsize=10)
    for a in ax:
        a.grid(True, alpha=0.4)
        a.legend(loc="best", fontsize=8)
    fig.suptitle("Part 6: visual servoing with the head camera (IBVS and PBVS)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTADOS, "parte6_resultados.png"), dpi=110)
    escena.guardar_capturas(os.path.join(RESULTADOS, "parte6_capturas.png"),
                            "Part 6: scene and view of the robot camera (green cross s*, yellow square s, blue cross hand)",
                            columnas=4)
    print("Figures saved in", RESULTADOS)
    if USE_GUI:
        plt.show()
robot.desconectar()
