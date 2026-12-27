# =============================================================================
# Proyecto humanoide Hi - Misión integradora: fútbol
# (une las partes 3, 4, 5 y 6: percepción -> planificación -> control, como en RoboCup)
#
# El robot está de pie y no sabe dónde está la pelota. Debe:
#   1) Buscarla con la cámara de la cabeza (baja la cabeza y barre) y centrarla en la imagen con
#      servocontrol visual basado en imagen (IBVS, parte 6).
#   2) Estimar su posición 3D con la profundidad (p = Z [x, y, 1], como en el PBVS de la parte 6)
#      y con eso planificar los pasos: cuántos, de qué largo y cuánto de costado, para que el pie
#      derecho quede justo detrás de la pelota.
#   3) Caminar hasta ella con el patrón de marcha LIP + MPC y el control de balance mediante DCM
#      (parte 3), mirándola todo el tiempo (IBVS en el cuello dentro del HQP).
#   4) Pasar a control por torques (QP de cuerpo completo de la parte 4), volver a estimar la
#      pelota (ahora de cerca) y planificar el golpe offline con iLQR (parte 5).
#   5) Patear al arco y seguir la pelota con la mirada.
# Marcadores: huellas planificadas grises -> verdes cuando el pie aterriza a < 1.5 cm; cruz azul =
# posición estimada de la pelota; postes del arco -> verdes con el GOL. Con ventana se abre además
# la imagen de la cámara del robot (cruz verde s*, círculo amarillo s).
#
# Ejecutar:   python mision_futbol.py             (con ventana)
#             python mision_futbol.py --sin-gui   (solo cálculo, gráficas y capturas)
#             python mision_futbol.py --video     (además graba resultados/mision.mp4)
# =============================================================================

# %% Librerías
import os
import sys
import time
import numpy as np
import pinocchio as pin
import pybullet as p

from hi_robot import HiRobot, URDF_PATH, SOLE_OFFSET, PIE_LARGO, PIE_ANCHO
import control as ctl
import dinamica as dyn
import marcha as mc
import trayectorias as tr
import visual as vis

USE_GUI = "--sin-gui" not in sys.argv
GRABAR = "--video" in sys.argv and USE_GUI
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
FRICCION = dict(lateralFriction=1.0, spinningFriction=0.02)

# cancha: la pelota está donde el robot no sabe; el arco, 1.16 m detrás de la pelota
RADIO_BOLA, MASA_BOLA = 0.06, 0.15
BOLA = np.array([0.62, 0.08, RADIO_BOLA])
ARCO_X, ARCO_Y, ARCO_ANCHO, ARCO_ALTO = BOLA[0] + 1.16, BOLA[1] - 0.02, 0.50, 0.30

# cámara virtual en la cabeza (modelo pinhole, como en la parte 6)
ANCHO, ALTO, FOV = 160, 120, 60.0
F = (ALTO/2)/np.tan(np.deg2rad(FOV/2))
CU, CV = ANCHO/2, ALTO/2
CERCA, LEJOS, FPS = 0.03, 5.0, 30
R_CAMARA = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
P_CAMARA = np.array([0.06, 0.0, 0.025])
LAMBDA, K_CUELLO, TOL_PX = 3.0, 50.0, 2.0
N_PROMEDIO = 10                                   # imágenes que se promedian para estimar la pelota

# caminata (parte 3): control cinemático HQP, motores en posición
DT_M, N_SUB, KP_MOTOR = 0.01, 4, 0.3              # control a 100 Hz, simulación a 400 Hz
T_SS, T_DS, ALTURA_PASO, ZC, NP = 0.5, 0.2, 0.03, 0.40, 100
LARGO_MAX = 0.06                                  # paso más largo permitido [m]
OMEGA = np.sqrt(mc.G/ZC)
MEDIO_LARGO, MEDIO_ANCHO = 0.075, 0.022
K_PIES, K_COM_M, K_VUELO, K_ORI, K_POST_M = 20.0, 10.0, 20.0, 10.0, 1.0
K_XI, A_C = 2.0, 3.0
TOL_HUELLA = 0.015

# patada (partes 4 y 5): QP por torques a 500 Hz y golpe con iLQR
DT = 1/500
def pd(kp):
    return kp, 2*np.sqrt(kp)
K_COM, K_TORSO, K_POST, K_PIE, K_ART = pd(100.0), pd(100.0), pd(30.0), pd(400.0), pd(400.0)
PESO = dict(com=100.0, torso=10.0, postura=0.02, pie=100.0, art=100.0, cuello=100.0)
ROLL_PATADA = -0.10
Q_ATRAS = np.array([0.3, 1.0, -0.5])
V_GOLPE = 1.2
N_ILQR, DT_ILQR, DQ_ILQR = 40, 0.01, 4.5
Q_LIM = (np.array([-1.5, 0.2, -0.9]), np.array([1.5, 2.0, 0.75]))
MARGEN_PISO = 0.01
ADENTRO = 0.02                                    # el plan apunta 2 cm dentro de la pelota
T_ENDEREZAR = 1.0                                 # al pasar a torques vuelve a la postura nominal [s]
PUNTA = SOLE_OFFSET + [0.085, 0, 0.02]
SUELA = [SOLE_OFFSET + [0.085, 0, 0], SOLE_OFFSET + [-0.09, 0, 0]]
BOLA0_P5 = np.array([0.24, -0.03])               # dónde estaba la pelota en la patada de la parte 5


# %% =========================================================================
# 2. Robot, cámara y escena
# ============================================================================
robot = HiRobot(use_gui=USE_GUI, gravedad=-9.81, dt_sim=DT_M/N_SUB)
escena = vis.Escena(USE_GUI)
for s in "lr":
    p.changeDynamics(robot.robot_id, robot.link_ids[f"{s}_ankle_roll_link"], **FRICCION)
fp = robot.model.getFrameId("head_pitch_link")
robot.fid["camara"] = robot.model.addFrame(pin.Frame("camara", robot.model.frames[fp].parentJoint, fp,
                                                     robot.model.frames[fp].placement*pin.SE3(R_CAMARA, P_CAMARA),
                                                     pin.FrameType.OP_FRAME))
robot.data = robot.model.createData()
datos_cam = robot.model.createData()              # para el Jacobiano de la cámara, sin tocar robot.data

NOMBRES = robot.joint_names
CUELLO = [NOMBRES.index("head_yaw_joint"), NOMBRES.index("head_pitch_joint")]
PIERNA = [NOMBRES.index(n) for n in ("r_hip_pitch_joint", "r_hip_calf_joint", "r_ankle_pitch_joint")]
FIJAS = [NOMBRES.index(n) for n in ("r_hip_roll_joint", "r_hip_thigh_joint", "r_ankle_roll_joint")]
qj0 = robot.postura_nominal()
quat0 = np.array([0., 0., 0., 1.])
pos0 = robot.base_sobre_piso(qj0, quat0)
q0 = robot.pin_q_from_state(pos0, quat0, qj0)
robot.update(q0)
PIES = {"l": "l_sole", "r": "r_sole"}
pies0 = {s: robot.pose(f).copy() for s, f in PIES.items()}
BOLA_PIE = BOLA0_P5 - pies0["r"].translation[:2]  # pelota respecto del pie derecho al patear
R_torso0 = robot.pose("waist_yaw_link").rotation.copy()
R_PELVIS = robot.pose("base_link").rotation.copy()
COM0 = robot.com(q0)[0].copy()                    # CdM en la postura nominal
q_min, q_max = robot.q_min.copy(), robot.q_max.copy()
for s in "lr":
    q_min[robot.idx[f"{s}_hip_calf_joint"]] = 0.2
PROYECCION = p.computeProjectionMatrixFOV(FOV, ANCHO/ALTO, CERCA, LEJOS)
RENDER = p.ER_BULLET_HARDWARE_OPENGL if USE_GUI else p.ER_TINY_RENDERER
S_CUELLO = np.zeros((2, 6 + robot.na))
S_CUELLO[0, 6 + CUELLO[0]] = S_CUELLO[1, 6 + CUELLO[1]] = 1.0

bola = p.createMultiBody(MASA_BOLA, p.createCollisionShape(p.GEOM_SPHERE, radius=RADIO_BOLA),
                         p.createVisualShape(p.GEOM_SPHERE, radius=RADIO_BOLA, rgbaColor=[0.9, 0.1, 0.1, 1]),
                         basePosition=BOLA.tolist())
p.changeDynamics(bola, -1, lateralFriction=0.5, rollingFriction=0.0005, spinningFriction=0.0005, restitution=0.5)
y0, y1 = ARCO_Y - ARCO_ANCHO/2, ARCO_Y + ARCO_ANCHO/2
postes = [escena.caja([ARCO_X, y, ARCO_ALTO/2], [0.03, 0.03, ARCO_ALTO], vis.GRIS) for y in (y0, y1)]
postes.append(escena.caja([ARCO_X, ARCO_Y, ARCO_ALTO], [0.03, ARCO_ANCHO + 0.03, 0.03], vis.GRIS))
red = escena.caja([ARCO_X + 0.25, ARCO_Y, ARCO_ALTO/2], [0.02, ARCO_ANCHO + 0.2, ARCO_ALTO], (0.85, 0.85, 0.9, 0.5), solida=True)
escena.caja([ARCO_X, ARCO_Y, 0.001], [0.01, ARCO_ANCHO, 0.002], (1, 1, 1, 1))
USO = []


def bola_real():
    return np.array(p.getBasePositionAndOrientation(bola)[0])


def inclinacion():
    _, bq = p.getBasePositionAndOrientation(robot.robot_id)
    return np.rad2deg(np.abs(p.getEulerFromQuaternion(bq)[:2]).max())


class Reloj:
    """ Con ventana, mantiene la animación en tiempo real """
    def __init__(self):
        self.t0 = time.time()

    def esperar(self, t):
        if USE_GUI:
            falta = t - (time.time() - self.t0)
            if falta > 0:
                time.sleep(falta)


# %% =========================================================================
# 3. Visión (como en la parte 6)
# ============================================================================
def imagen(Mc):
    o, R = Mc.translation, Mc.rotation
    _, _, rgb, buf, _ = p.getCameraImage(ANCHO, ALTO, p.computeViewMatrix(o, o + R[:, 2], -R[:, 1]), PROYECCION, renderer=RENDER)
    rgb = np.reshape(rgb, (ALTO, ANCHO, 4))[:, :, :3].astype(np.uint8)
    return rgb, LEJOS*CERCA/(LEJOS - (LEJOS - CERCA)*np.reshape(buf, (ALTO, ANCHO)))


def detectar(rgb, Z):
    """ Centroide (u, v) de la pelota roja, profundidad de su centro y n.º de píxeles (None si no está entera) """
    r, g, b = (rgb[:, :, i].astype(int) for i in range(3))
    m = (r > 100) & (r > 2*g) & (r > 2*b)
    if m.sum() < 5 or m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any():
        return None
    v, u = np.nonzero(m)
    return u.mean() + 0.5, v.mean() + 0.5, Z[m].min() + RADIO_BOLA, m.sum()


def ibvs(det, q):
    """ dq_cuello = -lambda (L_s J_c)^+ e """
    u, v, Z, _ = det
    x, y = (u - CU)/F, (v - CV)/F
    L = np.array([[-1/Z, 0, x/Z, x*y, -(1 + x*x), y], [0, -1/Z, y/Z, 1 + y*y, -x*y, -x]])
    J = pin.computeFrameJacobian(robot.model, datos_cam, q, robot.fid["camara"], pin.LOCAL)[:, robot.pin_v_indices[CUELLO]]
    return -LAMBDA*np.linalg.pinv(L @ J) @ np.array([x, y])


def estimar(det, Mc):
    """ Posición 3D de la pelota: p_c = Z [x, y, 1] en la cámara -> mundo """
    u, v, Z, _ = det
    return Mc.act(Z*np.array([(u - CU)/F, (v - CV)/F, 1.0]))


def marcar(img, uv, color, cruz=True, r=5):
    img = img.copy()
    u, v = int(uv[0]), int(uv[1])
    for d in range(-r, r + 1):
        for a, b in ([(v, u + d), (v + d, u)] if cruz else [(v - r, u + d), (v + r, u + d), (v + d, u - r), (v + d, u + r)]):
            if 0 <= a < ALTO and 0 <= b < ANCHO:
                img[a, b] = color
    return img


class Vision:
    """ Cámara a 30 Hz: imagen, detección, velocidad IBVS del cuello y estimación 3D; guarda el registro """
    def __init__(self):
        self.t_cam, self.det, self.rgb, self.dq, self.p_est = 0.0, None, None, np.zeros(2), None
        self.log = {k: [] for k in ("t", "e", "err", "fase", "pitch", "ocluida")}
        self.ocluida = False
        self.ventana = None
        if USE_GUI:
            plt.ion()
            fig, ax = plt.subplots(figsize=(5.6, 4.6), num="Camara de la cabeza del robot")
            self.img = ax.imshow(np.zeros((ALTO, ANCHO, 3), np.uint8), extent=(0, ANCHO, ALTO, 0))
            ax.plot(CU, CV, "+", color="lime", ms=22, mew=2, label="s* (centro)")
            self.s, = ax.plot([], [], "o", mfc="none", mec="yellow", ms=14, mew=2, label="s (pelota detectada)")
            ax.legend(loc="lower left", fontsize=7)
            ax.set_xlabel("u [px]")
            ax.set_ylabel("v [px]")
            self.texto = ax.text(2, 8, "", color="w", fontsize=9, fontweight="bold")
            self.ventana, self.t_vent = fig, 0.0

    def actualizar(self, t, q, Mc, fase, seguir=True):
        """ Si llegó una imagen nueva (30 Hz): detecta, calcula IBVS y estima. Devuelve True si hubo imagen """
        if t < self.t_cam - 1e-9:
            return False
        self.t_cam += 1/FPS
        self.rgb, Z = imagen(Mc)
        self.det = detectar(self.rgb, Z)
        self.ocluida = self.det is not None and self.det[3] < 0.6*np.pi*(F*RADIO_BOLA/self.det[2])**2
        if self.ocluida:                    # se ven muchos menos píxeles de los esperados a esa distancia:
            self.det = None                 # algo la tapa (la pierna al patear) y el centroide no sirve
        self.dq = ibvs(self.det, q) if (self.det is not None and seguir) else np.zeros(2)
        self.p_est = estimar(self.det, Mc) if self.det is not None else None
        e = np.hypot(self.det[0] - CU, self.det[1] - CV) if self.det is not None else np.nan
        self.log["t"].append(t)
        self.log["e"].append(e)
        self.log["err"].append(1000*np.linalg.norm(self.p_est - bola_real()) if self.det is not None else np.nan)
        self.log["fase"].append(fase)
        self.log["pitch"].append(q[robot.pin_q_indices[CUELLO[1]]])
        self.log["ocluida"].append(self.ocluida)
        if self.ventana is not None and t - self.t_vent > 0.1:
            self.t_vent = t
            self.img.set_data(self.rgb)
            self.s.set_data(*([self.det[0]], [self.det[1]]) if self.det is not None else ([], []))
            self.texto.set_text("pelota tapada (no se usa)" if self.ocluida else "buscando la pelota..." if self.det is None else
                                f"error = ({self.det[0] - CU:+.0f}, {self.det[1] - CV:+.0f}) px   Z = {self.det[2]:.2f} m")
            self.ventana.canvas.draw_idle()
            self.ventana.canvas.flush_events()
        return True

    def captura(self, etiqueta):
        img = marcar(self.rgb, (CU, CV), (0, 200, 0))
        if self.det is not None:
            img = marcar(img, self.det[:2], (255, 255, 0), cruz=False, r=4)
        escena.capturas.append((etiqueta, img))


def dibujar_estimacion(p_est, clave="est"):
    if USE_GUI and p_est is not None:
        for i, d in enumerate(np.eye(3)):
            escena.linea(f"{clave}{i}", p_est - 0.09*d, p_est + 0.09*d, (0.15, 0.35, 0.9), 3)


# %% =========================================================================
# 4. Etapa 1: buscar la pelota y estimar su posición (de pie, motores en posición)
# ============================================================================
def medir_m():
    bp, bq, qj, nu = robot.get_pybullet_state()
    q = robot.pin_q_from_state(bp, bq, qj)
    robot.update(q)
    return bp, bq, qj, nu, q


def buscar(vision, reloj):
    """ Baja la cabeza; si no ve la pelota barre a los lados. Al verla la centra (IBVS) y promedia N imágenes """
    ctl.colocar_de_pie(robot, pos0, quat0, qj0, KP_MOTOR)
    qj_cmd = qj0.copy()
    estimaciones, t_vista, t_centrada = [], None, None
    titulo = "1) Busqueda de la pelota con la camara de la cabeza"
    k = 0
    while len(estimaciones) < N_PROMEDIO:
        t = k*DT_M
        _, _, qj, _, q = medir_m()
        if vision.actualizar(t, q, robot.pose("camara").copy(), "buscar"):
            det = vision.det
            if det is None:
                bajo = qj_cmd[CUELLO[1]] < 0.7
                dq = np.array([0.0 if bajo else 0.6*np.sign(np.sin(t)), 0.8 if bajo else 0.0])
            else:
                t_vista = t if t_vista is None else t_vista
                dq = vision.dq
                if vision.log["e"][-1] < TOL_PX:
                    t_centrada = t if t_centrada is None else t_centrada
                    estimaciones.append(vision.p_est)
            if USE_GUI:
                escena.cartel(titulo, "bajando la cabeza y barriendo..." if det is None else
                              "pelota detectada: servocontrol visual (IBVS) la centra en la imagen",
                              "" if det is None else f"error en la imagen {vision.log['e'][-1]:.1f} px  |  "
                              f"estimando su posicion 3D ({len(estimaciones)} de {N_PROMEDIO} imagenes)",
                              (0, 0.55, 0) if estimaciones else (0, 0, 0), x=0.3, z=1.1)
                dibujar_estimacion(vision.p_est)
        qj_cmd[CUELLO] += DT_M*dq
        for _ in range(N_SUB):
            ctl.enviar_a_motores(robot, qj_cmd, np.zeros(robot.na), KP_MOTOR)
            p.stepSimulation()
        reloj.esperar(t)
        k += 1
    escena.capturar("1) busca y centra la pelota")
    vision.captura("1) imagen de la camara")
    return np.mean(estimaciones, axis=0), qj_cmd, t_vista, t_centrada, k*DT_M


# %% =========================================================================
# 5. Etapa 2: plan de pasos hacia la pelota y caminata mirándola (parte 3)
# ============================================================================
def planificar(p_bola):
    """ Pasos para que la pelota quede delante del pie derecho como en la parte 5 (BOLA_PIE) """
    D = p_bola[:2] - BOLA_PIE - pies0["r"].translation[:2]       # cuánto deben moverse los pies
    n = int(np.ceil(D[0]/LARGO_MAX)) + 1                          # el último paso junta los pies
    largo = D[0]/(n - 1)
    laterales = [D[1]*min(1.0, (i + 1)/(n - 1)) for i in range(n)]
    plan = mc.PlanPasos(pies0["l"].translation[:2], pies0["r"].translation[:2], n_pasos=n, T_ss=T_SS, T_ds=T_DS,
                        largos=[largo]*(n - 1) + [0.0], laterales=laterales,
                        pie_inicial="l" if D[1] > 0 else "r")      # hacia la izquierda: empieza el pie izquierdo
    return plan, D, n, largo


def caminar(plan, qj_ini, vision, reloj, t_ini):
    """ HQP de la parte 3 + control de balance mediante DCM; el cuello sigue la pelota (IBVS) """
    N = int(round((plan.T_total + 0.8)/DT_M))
    tc = np.minimum(DT_M*np.arange(N + NP), plan.T_total - 1e-9)
    zmp_ref = np.array([plan.zmp_ref(t) for t in tc])
    lims = [plan.zmp_limites(t, MEDIO_LARGO, MEDIO_ANCHO) for t in tc]
    zmp_min, zmp_max = np.array([l[0] for l in lims]), np.array([l[1] for l in lims])
    _, _, _, _, q = medir_m()
    c_ini, _ = robot.com(q)
    com_xy = np.stack([mc.MPCZmp(DT_M, ZC, NP).simular(zmp_ref[:, i], zmp_min[:, i], zmp_max[:, i], x0=[c_ini[i], 0, 0])[0]
                       for i in range(2)], axis=1)
    fases_ss = [f for f in plan.fases if f["tipo"] == "ss"]
    huellas = [(f["vuelo"], f["destino"].copy(), escena.huella(f["destino"], PIE_LARGO, PIE_ANCHO, vis.GRIS)) for f in fases_ss]
    bp, bq, qj = pos0.copy(), quat0.copy(), qj_ini.copy()            # modelo interno
    delta_c, p_filt, aterrizajes, i_h = np.zeros(2), None, [], 0
    log = {k: [] for k in ("t", "incl", "pies")}
    titulo = "2) Patron de marcha (LIP + MPC) con control de balance (DCM)"
    for k in range(N):
        t = k*DT_M
        bpm, bqm, qjm, num, qm = medir_m()
        c, Jc = robot.com(qm)
        dc = Jc @ num
        xi = c[:2] + dc[:2]/OMEGA
        p_med, _ = ctl.zmp_medido(robot)
        p_med = c[:2] if p_med is None else p_med
        p_filt = p_med if p_filt is None else 0.7*p_filt + 0.3*p_med
        pies_m = {s: robot.pose(f).translation.copy() for s, f in PIES.items()}
        Mc = robot.pose("camara").copy()
        if vision.actualizar(t_ini + t, qm, Mc, "caminar"):
            dibujar_estimacion(vision.p_est)
        # control de balance mediante DCM + admitancia del CdM (parte 3)
        kk = min(k, len(com_xy) - 1)
        z, dz = ctl.minimo_jerk(c_ini[2], ZC, t, 0.8)
        c_ref, dc_ref = np.r_[com_xy[kk, :, 0], z], np.r_[com_xy[kk, :, 1], dz]
        xi_ref = c_ref[:2] + dc_ref[:2]/OMEGA
        dxi_ref = com_xy[kk, :, 1] + com_xy[kk, :, 2]/OMEGA
        p_d = np.clip(xi - dxi_ref/OMEGA + K_XI/OMEGA*(xi - xi_ref), zmp_min[kk], zmp_max[kk])
        d_dc = A_C*(p_filt - p_d)
        delta_c += DT_M*d_dc
        # HQP: pies > CdM > pie en vuelo > torso > cuello (IBVS) > postura
        pos_f, vel_f, contacto = plan.pies(min(t, plan.T_total - 1e-9), ALTURA_PASO)
        q = robot.pin_q_from_state(bp, bq, qj)
        robot.update(q)
        S = robot.S_world(q)
        apoyo, vuelo = [], []
        for s, f in PIES.items():
            M_des = pin.SE3(pies0[s].rotation, pos_f[s])
            if contacto[s]:
                apoyo.append(ctl.tarea_pie(robot, f, q, S, M_des, K_PIES))
            else:
                vuelo.append(ctl.tarea_pie(robot, f, q, S, M_des, K_VUELO, v_ff=np.r_[vel_f[s], 0, 0, 0]))
        tareas = [(np.vstack([J for J, _ in apoyo]), np.concatenate([v for _, v in apoyo])),
                  ctl.tarea_com(robot, q, S, c_ref + np.r_[delta_c, 0], dc_ref + np.r_[d_dc, 0], K_COM_M)]
        if vuelo:
            tareas.append(vuelo[0])
        J_t, v_t = ctl.tarea_orientacion(robot, "waist_yaw_link", q, S, R_torso0, K_ORI)
        J_b, v_b = ctl.tarea_orientacion(robot, "base_link", q, S, np.eye(3), K_ORI)
        tareas += [(np.vstack([J_t, J_b]), np.r_[v_t, v_b]), (S_CUELLO, vision.dq), ctl.tarea_postura(robot, qj, qj0, K_POST_M)]
        nu = ctl.resolver_hqp(tareas, *ctl.limites(qj, q_min, q_max, robot.dq_max))
        bp, bq, qj = robot.integrate_state(bp, bq, qj, nu, DT_M)
        for i in range(N_SUB):
            ctl.enviar_a_motores(robot, qj - (N_SUB - 1 - i)/N_SUB*DT_M*nu[6:], nu[6:], KP_MOTOR)
            p.stepSimulation()
        log["t"].append(t_ini + t)
        log["incl"].append(inclinacion())
        log["pies"].append(np.r_[pies_m["l"][:2], pies_m["r"][:2]])
        if i_h < len(fases_ss) and t >= fases_ss[i_h]["t1"] + 0.05:      # ¿aterrizó sobre la huella?
            lado, xy, h = huellas[i_h]
            aterrizajes.append(np.linalg.norm(pies_m[lado][:2] - xy))
            escena.color(h, vis.VERDE if aterrizajes[-1] < TOL_HUELLA else vis.NARANJA)
            i_h += 1
        if USE_GUI and k % 5 == 0:
            f = plan.fase(t)
            fase = "doble apoyo" if f["tipo"] == "ds" else f"paso {fases_ss.index(f) + 1} de {len(fases_ss)}"
            escena.cartel(titulo, f"{fase}  |  la cabeza sigue la pelota (IBVS)",
                          f"huellas en verde: {sum(e < TOL_HUELLA for e in aterrizajes)} de {len(aterrizajes)}  |  "
                          f"inclinacion {log['incl'][-1]:.1f} grados", (0, 0, 0.6), x=c[0] + 0.2, z=1.1)
        if k % 5 == 0:                                       # la cámara de la escena acompaña al robot
            escena.camara(1.7, 50, -20, [c[0] + 0.25, 0.0, 0.35])
        if abs(t - plan.T_total/2) < DT_M/2:
            escena.capturar("2) camina mirando la pelota")
            vision.captura("2) imagen al caminar")
        reloj.esperar(t_ini + t)
    _, _, qj_fin, _, _ = medir_m()
    L = {k: np.array(v) for k, v in log.items()}
    L.update(aterrizajes=np.array(aterrizajes), huellas=[(s, xy) for s, xy, _ in huellas], com_xy=com_xy)
    return L, qj_fin, t_ini + N*DT_M


# %% =========================================================================
# 6. Etapa 3: control por torques, plan offline del golpe (iLQR) y patada (partes 4 y 5)
# ============================================================================
def postura_prevista(cd, q_post, c_obj):
    """ Cinemática inversa (como en la parte 5): pose de la pelvis en apoyo simple, antes de moverse """
    m, d = robot.model, robot.data
    fid = robot.fid["l_sole"]
    pin.framesForwardKinematics(m, d, cd.q)
    M_pie = d.oMf[fid].copy()
    q = cd.q.copy()
    q[robot.pin_q_indices] = q_post
    q[robot.pin_q_indices[PIERNA]] = Q_ATRAS
    col = np.r_[0:3, robot.pin_v_indices[:6]]
    for _ in range(30):
        pin.framesForwardKinematics(m, d, q)
        e = np.r_[pin.log6(d.oMf[fid].actInv(M_pie)).vector, c_obj - pin.centerOfMass(m, d, q)]
        if np.linalg.norm(e) < 1e-9:
            break
        J = np.vstack([pin.computeFrameJacobian(m, d, q, fid, pin.LOCAL), pin.jacobianCenterOfMass(m, d, q)])
        dv = np.zeros(robot.nv)
        dv[col] = np.linalg.solve(J[:, col], e)
        q = pin.integrate(m, q, dv)
    pin.framesForwardKinematics(m, d, q)
    return q, d.oMf[robot.fid["base_link"]].translation.copy()


def patear(qj_ini, vision, reloj, t_ini):
    titulo = "3) Patada al arco: control por torques (QP de cuerpo completo) + golpe optimo (iLQR)"
    p.setPhysicsEngineParameter(fixedTimeStep=DT)           # el control por torques corre a 500 Hz
    dyn.preparar_torque(robot)
    cd = dyn.ControlDinamico(robot)
    cd.dq_max = robot.dq_max
    cd.pies = ["l_sole", "r_sole"]

    def medir():
        cd.actualizar(*dyn.estado_medido(robot))

    def paso(tareas):
        tau, _ = cd.resolver(tareas)
        dyn.enviar_torques(robot, tau)
        USO.append(np.max(np.abs(tau)/robot.tau_max))
        p.stepSimulation()

    medir()
    c_cam = cd.c.copy()                                     # CdM al terminar de caminar (más agachado)
    c0 = np.r_[c_cam[:2], COM0[2]]                          # se endereza a la altura de la parte 5
    pies_ini = {s: cd.marco(s)[0].translation.copy() for s in ("l_sole", "r_sole")}
    c_apoyo = np.array([pies_ini["l_sole"][0], pies_ini["l_sole"][1] - 0.005, c0[2]])
    q_post = qj0.copy()
    q_post[NOMBRES.index("r_hip_roll_joint")] = ROLL_PATADA
    log = {k: [] for k in ("t", "fase", "punta", "punta_plan", "bola", "incl", "c")}
    escena.camara(2.3, 40, -22, [BOLA[0] + 0.5, BOLA[1], 0.2])     # robot, pelota y arco
    # ---- a) de pie con torques: se endereza (postura de la parte 5) y vuelve a estimar la pelota de cerca ----
    estimaciones, k = [], 0
    while len(estimaciones) < N_PROMEDIO:
        t = k*DT
        medir()
        if (vision.actualizar(t_ini + t, cd.q, cd.marco("camara")[0].copy(), "patear") and vision.det is not None
                and t >= T_ENDEREZAR):
            estimaciones.append(vision.p_est)
            dibujar_estimacion(vision.p_est)
        paso([cd.tarea_com(*dyn.minimo_jerk_pva(c_cam, c0, t, T_ENDEREZAR), *K_COM, PESO["com"]),
              cd.tarea_orientacion("base_link", R_PELVIS, *K_TORSO, PESO["torso"]),
              cd.tarea_postura(qj0, *K_POST, PESO["postura"]),
              cd.tarea_articulaciones(CUELLO, K_CUELLO*(vision.dq - cd.dqj[CUELLO]), PESO["cuello"])])
        log_paso(log, t_ini + t, "medir", cd, np.full(3, np.nan), np.full(3, np.nan))
        if USE_GUI and k % 10 == 0:
            escena.cartel(titulo, "cambio a control por torques: se endereza y vuelve a estimar la pelota de cerca",
                          f"{len(estimaciones)} de {N_PROMEDIO} imagenes", x=BOLA[0], z=1.0)
        reloj.esperar(t_ini + t)
        k += 1
    t_med = k*DT
    p_bola = np.mean(estimaciones, axis=0)
    cambio = np.linalg.norm(np.array(log["c"])[:, :2] - c0[:2], axis=1).max()
    q_pie = qj0
    # ---- b) plan offline del golpe (el robot espera de pie) ----
    if USE_GUI:
        escena.cartel(titulo, "Planificacion offline: se optimiza el golpe con iLQR hacia la pelota estimada", "", x=BOLA[0], z=1.0)
    modelo = pin.buildModelFromUrdf(URDF_PATH)
    q_resto = pin.neutral(modelo)
    for i, n in enumerate(NOMBRES):
        q_resto[modelo.idx_qs[modelo.getJointId(n)]] = q_post[i]
    L_ilqr = tr.PiernaILQR(URDF_PATH, [NOMBRES[i] for i in PIERNA], q_resto, "r_ankle_roll_link", PUNTA, suela=SUELA, dt=DT_ILQR)
    t0 = time.perf_counter()
    q_prev, pelvis_prev = postura_prevista(cd, q_post, c_apoyo)
    golpe = p_bola - [RADIO_BOLA - ADENTRO, 0, 0]
    corrimiento, U = np.zeros(3), None
    for pasada in range(2):
        p_obj = R_PELVIS.T @ (golpe - pelvis_prev - corrimiento)
        p_obj[1] = L_ilqr.punto(Q_ATRAS)[0][1]
        X, U, hist = L_ilqr.resolver(Q_ATRAS, p_obj, np.array([V_GOLPE, 0, 0]), N_ILQR, dq_max=DQ_ILQR,
                                     q_lim=Q_LIM, z_min=-pelvis_prev[2] + MARGEN_PISO, U_inicial=U)
        q_fin = q_prev.copy()
        q_fin[robot.pin_q_indices[PIERNA]] = X[-1, :3]
        corrimiento = -(pin.centerOfMass(robot.model, robot.data, q_fin) - pin.centerOfMass(robot.model, robot.data, q_prev))
        corrimiento[2] = 0.0
    t_ilqr = time.perf_counter() - t0
    print(f"3) plan offline del golpe: iLQR en {t_ilqr:.1f} s, error {1000*hist[-1, 0]:.1f} mm")
    medir()
    # ---- c) patada (como en la parte 5) ----
    T_ASENT, T_PESO, T_LEV, T_ESP, T_FRENO, T_BAJA, T_VUELTA = 0.3, 1.2, 0.8, 0.3, 0.4, 1.0, 1.0
    t_lev = t_med + T_ASENT + T_PESO
    fase, t_pat, t_golpe, v_golpe, gol, cap = "asentar", None, None, None, None, set()
    while True:
        t = k*DT
        medir()
        Mb = cd.marco("base_link")[0]
        if fase == "asentar" and t >= t_med + T_ASENT:
            fase = "peso"
        elif fase == "peso" and t >= t_lev:
            fase, cd.pies, q_ini = "levantar", ["l_sole"], cd.qj[PIERNA].copy()
        elif fase == "levantar" and t >= t_lev + T_LEV:
            fase = "esperar"
        elif fase == "esperar" and t >= t_lev + T_LEV + T_ESP:
            fase, t_pat = "patear", t
        elif fase == "patear" and t >= t_pat + N_ILQR*DT_ILQR:
            fase, t_fr = "frenar", t
        elif fase == "frenar" and t >= t_fr + T_FRENO:
            fase, t_baja, p_baja = "bajar", t, cd.marco("r_sole")[0].translation.copy()
        elif fase == "bajar" and t >= t_baja + T_BAJA:
            fase, t_vuelta, cd.pies = "volver", t, ["l_sole", "r_sole"]
        elif fase == "volver" and (t >= t_vuelta + T_VUELTA + 2.5 or (gol is not None and t >= t_vuelta + T_VUELTA + 0.5)):
            break
        vision.actualizar(t_ini + t, cd.q, cd.marco("camara")[0].copy(), "patear")
        tareas = [cd.tarea_orientacion("base_link", R_PELVIS, *K_TORSO, PESO["torso"]),
                  cd.tarea_postura(q_pie if fase in ("asentar", "volver") else q_post, *K_POST, PESO["postura"]),
                  cd.tarea_articulaciones(CUELLO, K_CUELLO*(vision.dq - cd.dqj[CUELLO]), PESO["cuello"])]
        if fase == "peso":
            c_d, dc_d, ddc_d = dyn.minimo_jerk_pva(c0, c_apoyo, t - t_med - T_ASENT, T_PESO)
        elif fase == "volver":
            c_d, dc_d, ddc_d = dyn.minimo_jerk_pva(c_apoyo, c0, t - t_vuelta, T_VUELTA)
        else:
            c_d, dc_d, ddc_d = (c0 if fase == "asentar" else c_apoyo), np.zeros(3), np.zeros(3)
        tareas.append(cd.tarea_com(c_d, dc_d, ddc_d, *K_COM, PESO["com"]))
        if fase in ("levantar", "esperar", "patear", "frenar"):
            tareas.append(cd.tarea_articulaciones(FIJAS, K_ART[0]*(q_post[FIJAS] - cd.qj[FIJAS]) - K_ART[1]*cd.dqj[FIJAS], PESO["art"]))
        punta_plan = np.full(3, np.nan)
        if fase in ("levantar", "esperar"):
            q_d, dq_d, ddq_d = dyn.minimo_jerk_pva(q_ini, Q_ATRAS, t - t_lev, T_LEV)
            tareas.append(cd.tarea_articulaciones(PIERNA, ddq_d + K_ART[0]*(q_d - cd.qj[PIERNA]) + K_ART[1]*(dq_d - cd.dqj[PIERNA]), PESO["art"]))
        elif fase == "patear":
            i = min(int((t - t_pat)/DT_ILQR), N_ILQR - 1)
            s_ = (t - t_pat)/DT_ILQR - i
            x_r = (1 - s_)*X[i] + s_*X[i + 1]
            ddq_r = (X[i + 1, 3:] - X[i, 3:])/DT_ILQR
            tareas.append(cd.tarea_articulaciones(PIERNA, ddq_r + K_ART[0]*(x_r[:3] - cd.qj[PIERNA]) + K_ART[1]*(x_r[3:] - cd.dqj[PIERNA]), PESO["art"]))
            punta_plan = Mb.act(L_ilqr.punto(x_r[:3])[0])
        elif fase == "frenar":
            tareas.append(cd.tarea_articulaciones(PIERNA, np.zeros(3) if t < t_fr + 0.05 else -15.0*cd.dqj[PIERNA], PESO["art"]))
        elif fase == "bajar":
            s_, meta = t - t_baja, pies_ini["r_sole"]
            pxy, vxy, axy = dyn.minimo_jerk_pva(p_baja[:2], meta[:2], s_, T_BAJA)
            if s_ < T_BAJA/2:
                pz, vz, az = dyn.minimo_jerk_pva(p_baja[2], meta[2] + 0.04, s_, T_BAJA/2)
            else:
                pz, vz, az = dyn.minimo_jerk_pva(meta[2] + 0.04, meta[2] - 0.003, s_ - T_BAJA/2, T_BAJA/2)
            tareas += [cd.tarea_posicion("r_sole", np.r_[pxy, pz], np.r_[vxy, vz], np.r_[axy, az], *K_PIE, PESO["pie"]),
                       cd.tarea_orientacion("r_sole", np.eye(3), *K_PIE, 30.0)]
        paso(tareas)
        pos_b = bola_real()
        if t_golpe is None and p.getContactPoints(robot.robot_id, bola):
            t_golpe, v_golpe = t, np.linalg.norm(cd.marco("r_sole")[2][:3])
        if gol is None and pos_b[0] > ARCO_X:
            gol = abs(pos_b[1] - ARCO_Y) < ARCO_ANCHO/2 and pos_b[2] < ARCO_ALTO
            for b in postes:
                escena.color(b, vis.VERDE if gol else vis.ROJO)
        log_paso(log, t_ini + t, fase, cd, Mb.act(L_ilqr.punto(cd.qj[PIERNA])[0]), punta_plan)
        if fase == "esperar" and "atras" not in cap:
            vision.captura("3) imagen con la pierna atras")
            cap.add("atras")
        if t_golpe is not None and t >= t_golpe + 0.02 and "golpe" not in cap:
            escena.capturar("3) golpe (iLQR)")
            cap.add("golpe")
        if gol is not None and pos_b[0] > ARCO_X + 0.1 and "gol" not in cap:
            escena.capturar("GOL" if gol else "afuera")
            vision.captura("imagen: sigue la pelota")
            cap.add("gol")
        if USE_GUI and k % 10 == 0:
            texto = {"asentar": "Doble apoyo (plan offline listo)", "peso": "Doble apoyo: pasa el peso al pie izquierdo",
                     "levantar": "Apoyo simple: lleva la pierna derecha atras", "esperar": "Apoyo simple: listo para patear",
                     "patear": "Golpe: sigue la trayectoria optima del iLQR", "frenar": "Frena la pierna",
                     "bajar": "Apoya el pie derecho", "volver": "Doble apoyo: la cabeza sigue la pelota"}[fase]
            info = (("GOL !!" if gol else "afuera") if gol is not None else
                    f"pelota a {ARCO_X - pos_b[0]:.2f} m del arco" if t_golpe else
                    f"iLQR: error del plan {1000*hist[-1, 0]:.0f} mm")
            escena.cartel(titulo, texto, info, (0, 0.55, 0) if gol else (0, 0, 0), x=BOLA[0], z=1.0)
        reloj.esperar(t_ini + t)
        k += 1
    L = {k: np.array(v) for k, v in log.items()}
    L.update(p_bola=p_bola, hist=hist, X=X, t_ilqr=t_ilqr, t_pat=t_pat and t_ini + t_pat, t_golpe=t_golpe and t_ini + t_golpe,
             v_golpe=v_golpe, gol=bool(gol), cambio=cambio, pies_ini=pies_ini)
    return L


def log_paso(log, t, fase, cd, punta, punta_plan):
    for clave, valor in zip(log, [t, fase, punta, punta_plan, bola_real(), inclinacion(), cd.c.copy()]):
        log[clave].append(valor)


# %% =========================================================================
# 7. Misión completa
# ============================================================================
video = vis.iniciar_video(os.path.join(RESULTADOS, "mision.mp4")) if GRABAR else None
escena.camara(1.7, 50, -20, [0.3, 0.0, 0.35])
reloj = Reloj()
vision = Vision()
t_real = time.time()
p_lejos, qj_cmd, t_vista, t_centrada, t_fin1 = buscar(vision, reloj)
plan, D, n_pasos, largo = planificar(p_lejos)
print(f"1) pelota vista a los {t_vista:.2f} s, centrada a los {t_centrada:.2f} s; estimada en {np.round(p_lejos, 3)} "
      f"(real {BOLA}, error {1000*np.linalg.norm(p_lejos - BOLA):.1f} mm)")
print(f"2) plan: {n_pasos} pasos de {100*largo:.1f} cm, {100*D[1]:+.1f} cm de costado, {plan.T_total:.1f} s")
Lc, qj_fin, t_fin2 = caminar(plan, qj_cmd, vision, reloj, t_fin1)
robot.update(robot.pin_q_from_state(*robot.get_pybullet_state()[:3]))
pie_r = robot.pose("r_sole").translation.copy()
ubicacion = BOLA[:2] - pie_r[:2] - BOLA_PIE                           # error de ubicación para patear
print(f"2) caminata: huellas {(Lc['aterrizajes'] < TOL_HUELLA).sum()} de {len(Lc['aterrizajes'])}; "
      f"error de ubicación respecto de la pelota {np.round(1000*ubicacion, 1)} mm")
Lp = patear(qj_fin, vision, reloj, t_fin2)
vis.detener_video(video)
if vision.ventana is not None:
    plt.close(vision.ventana)
    plt.ioff()
print(f"Tiempo de simulación: {time.time() - t_real:.0f} s")


# %% =========================================================================
# 8. Resultados
# ============================================================================
V = {k: np.array(v) for k, v in vision.log.items()}
camina = V["fase"] == "caminar"
filas = [
    ("1) busca y centra la pelota (IBVS)", f"|e| < {TOL_PX:.0f} px",
     f"la ve a los {t_vista:.2f} s, centrada a los {t_centrada:.2f} s; estimación 3D (promedio de {N_PROMEDIO} imágenes) "
     f"con error {1000*np.linalg.norm(p_lejos - BOLA):.1f} mm a {np.linalg.norm(p_lejos[:2]):.2f} m", t_centrada is not None, np.nan),
    ("2) plan de pasos con la visión", "pie derecho detrás de la pelota",
     f"{n_pasos} pasos de {100*largo:.1f} cm y {100*D[1]:+.1f} cm de costado ({plan.T_total:.1f} s)", True, np.nan),
    ("2) caminata mirando la pelota", "huellas < 1.5 cm, sin perderla",
     f"huellas {(Lc['aterrizajes'] < TOL_HUELLA).sum()} de {len(Lc['aterrizajes'])} (máx {100*Lc['aterrizajes'].max():.1f} cm); "
     f"inclinación máx {Lc['incl'].max():.1f}°; imágenes sin pelota: {np.isnan(V['e'][camina]).sum()} de {camina.sum()}",
     (Lc["aterrizajes"] < TOL_HUELLA).all() and not np.isnan(V["e"][camina]).any(), np.nan),
    ("2) ubicación final para patear", f"error < {100*ADENTRO:.0f} cm",
     f"pelota respecto del pie derecho: error ({1000*ubicacion[0]:+.0f}, {1000*ubicacion[1]:+.0f}) mm",
     np.abs(ubicacion).max() < ADENTRO, np.nan),
    ("3) cambio a control por torques", "sin perder el equilibrio",
     f"el CdM se mueve {1000*Lp['cambio']:.1f} mm al cambiar; pelota estimada de cerca con error "
     f"{1000*np.linalg.norm(Lp['p_bola'] - BOLA):.1f} mm", Lp["cambio"] < 0.01, np.nan),
    ("3) patada al arco (iLQR)", "golpear y meter GOL",
     f"plan {1000*Lp['hist'][-1, 0]:.1f} mm en {Lp['t_ilqr']:.0f} s; " +
     (f"golpe a {Lp['t_golpe'] - Lp['t_pat']:.2f} s (plan {N_ILQR*DT_ILQR:.2f}) a {Lp['v_golpe']:.2f} m/s; " if Lp["t_golpe"] else "no toca la pelota; ") +
     f"{'GOL' if Lp['gol'] else 'sin gol'}; inclinación máx {Lp['incl'].max():.1f}°", Lp["gol"], 100*max(USO)),
]
print("\n=== Resultados de la misión (medidos en la simulación) ===")
print(f"{'etapa':38s} {'qué se pide':32s} {'resultado':112s} {'cumple':>7s} {'torque máx [%]':>15s}")
for nombre, pide, res, ok, uso in filas:
    print(f"{nombre:38s} {pide:32s} {res:112s} {'SI' if ok else 'NO':>7s} {'' if np.isnan(uso) else f'{uso:.0f}':>15s}")

# Gráficas: cada panel responde una pregunta; la línea de referencia dice dónde debe quedar la curva
ETAPAS = [(0, t_fin1, "1) buscar", "0.92"), (t_fin1, t_fin2, "2) caminar", "0.85"), (t_fin2, Lp["t"][-1], "3) patear", "0.78")]
def etapas(a, texto=True):
    for t0_, t1_, nombre, col in ETAPAS:
        a.axvspan(t0_, t1_, color=col, zorder=0)
        if texto:
            a.text((t0_ + t1_)/2, 0.97, nombre, transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=8)

fig, ax = plt.subplots(3, 2, figsize=(13, 11))
ax = ax.ravel()
# a) error en la imagen
etapas(ax[0])
ax[0].plot(V["t"], V["e"], "C0", label="|e| = |s - s*| medido")
ax[0].axhline(TOL_PX, color="g", ls="--", label=f"tolerancia {TOL_PX:.0f} px")
lim = V["pitch"] >= robot.q_max[CUELLO[1]] - 0.02
ax[0].plot(V["t"][lim], V["e"][lim], "r.", ms=3, label="cuello en su límite (no puede bajar más)")
for t_o in V["t"][V["ocluida"]]:
    ax[0].axvline(t_o, color="m", lw=0.6, alpha=0.6)
ax[0].plot([], [], "m-", lw=0.6, label="pelota tapada por la pierna (imagen descartada)")
ax[0].set_ylim(0, 65)
ax[0].set_xlabel("t [s]")
ax[0].set_ylabel("error en la imagen [px]")
ax[0].set_title("¿La cámara encuentra la pelota y la mantiene centrada (IBVS)?\n"
                "Bajo la verde, salvo cuando el cuello llega a su límite", loc="left", fontsize=10)
# b) error de la estimación 3D
etapas(ax[1])
ax[1].plot(V["t"], V["err"], "C0", label="|p estimada - p real|")
ax[1].axhline(1000*ADENTRO, color="g", ls="--", label=f"tolerancia del golpe ({100*ADENTRO:.0f} cm)")
ax[1].set_ylim(0, 30)
ax[1].set_xlabel("t [s]")
ax[1].set_ylabel("error de estimación [mm]")
ax[1].set_title("¿La posición 3D de la pelota (p = Z [x, y, 1]) es correcta?\n"
                "Debe quedar bajo la verde (los pasos y el golpe se planifican con ella)", loc="left", fontsize=10)
# c) vista de arriba: huellas, pies, pelota y arco
for s, xy in Lc["huellas"]:
    ax[2].add_patch(plt.Rectangle((xy[0] - PIE_LARGO/2, xy[1] - PIE_ANCHO/2), PIE_LARGO, PIE_ANCHO, fill=False, ec="0.5"))
ax[2].plot(Lc["pies"][:, 0], Lc["pies"][:, 1], "C0", lw=1, label="pie izquierdo (medido)")
ax[2].plot(Lc["pies"][:, 2], Lc["pies"][:, 3], "C1", lw=1, label="pie derecho (medido)")
ax[2].plot(*p_lejos[:2], "bx", ms=10, mew=2, label="pelota estimada desde lejos")
ax[2].plot(Lp["bola"][:, 0], Lp["bola"][:, 1], "r-", lw=1.5, label="pelota (después del golpe)")
ax[2].add_patch(plt.Circle(BOLA[:2], RADIO_BOLA, color="r", alpha=0.4))
ax[2].plot([ARCO_X, ARCO_X], [y0, y1], "g-", lw=4, label="arco")
ax[2].plot(Lc["com_xy"][:, 0, 0], Lc["com_xy"][:, 1, 0], "k--", lw=0.8, label="CdM planificado (MPC)")
ax[2].set_aspect("equal")
ax[2].set_xlim(-0.15, ARCO_X + 0.15)
ax[2].set_xlabel("x [m]")
ax[2].set_ylabel("y [m]")
ax[2].set_title("¿Camina hasta la pelota y la mete en el arco? (vista de arriba)\n"
                "Huellas grises = plan; la línea roja debe cruzar el arco verde", loc="left", fontsize=10)
# d) ubicación final para patear
ax[3].add_patch(plt.Rectangle((-100*ADENTRO, -100*ADENTRO), 200*ADENTRO, 200*ADENTRO, color="g", alpha=0.2, label=f"tolerancia ±{100*ADENTRO:.0f} cm"))
ax[3].plot(0, 0, "k+", ms=20, mew=2, label="ubicación ideal (la de la parte 5)")
ax[3].plot(100*ubicacion[0], 100*ubicacion[1], "C3o", ms=10, label="ubicación lograda")
err_est = 100*(p_lejos[:2] - BOLA[:2])
ax[3].plot(-err_est[0], -err_est[1], "bx", ms=10, mew=2, label="error que aporta la estimación desde lejos")
ax[3].set_xlim(-3, 3)
ax[3].set_ylim(-3, 3)
ax[3].set_aspect("equal")
ax[3].set_xlabel("error en x [cm]")
ax[3].set_ylabel("error en y [cm]")
ax[3].set_title("¿Quedó bien ubicado para patear?\n"
                "El punto rojo debe caer en el cuadro verde", loc="left", fontsize=10)
# e) golpe: pie medido vs trayectoria óptima (vista lateral)
v = np.isin(Lp["fase"], ["patear", "frenar"])
ax[4].plot(100*Lp["punta_plan"][:, 0], 100*Lp["punta_plan"][:, 2], "k--", lw=1.5, label="trayectoria óptima (iLQR)")
ax[4].plot(100*Lp["punta"][v, 0], 100*Lp["punta"][v, 2], "C0", label="punta del pie, medida")
ax[4].add_patch(plt.Circle((100*BOLA[0], 100*BOLA[2]), 100*RADIO_BOLA, color="r", alpha=0.4, label="pelota"))
ax[4].axhline(100*MARGEN_PISO, color="r", ls=":", label="piso + margen")
ax[4].set_aspect("equal")
ax[4].set_xlabel("x [cm]")
ax[4].set_ylabel("z [cm]")
ax[4].set_title("¿El pie sigue la trayectoria óptima hasta la pelota?\n(vista lateral; plan hecho con la pelota estimada)", loc="left", fontsize=10)
# f) equilibrio en toda la misión
etapas(ax[5])
ax[5].plot(Lc["t"], Lc["incl"], "C0", label="inclinación del cuerpo")
ax[5].plot(Lp["t"], Lp["incl"], "C0")
ax[5].axhline(10, color="r", ls="--", label="10° (cerca de caerse)")
ax[5].set_ylim(0, 12)
ax[5].set_xlabel("t [s]")
ax[5].set_ylabel("[°]")
ax[5].set_title("¿Se mantiene en equilibrio toda la misión?\nDebe quedar lejos de la línea roja", loc="left", fontsize=10)
for a, loc in zip(ax, ["upper right", "center left", "upper right", "upper right", "upper left", "center right"]):
    a.grid(True, alpha=0.4)
    a.legend(loc=loc, fontsize=7, bbox_to_anchor=(1.0, 0.9) if a is ax[0] else None)
fig.suptitle("Misión de fútbol: ver (servocontrol visual) -> caminar (MPC + DCM) -> patear (QP por torques + iLQR)")
fig.tight_layout()
fig.savefig(os.path.join(RESULTADOS, "mision_resultados.png"), dpi=110)
escena.guardar_capturas(os.path.join(RESULTADOS, "mision_capturas.png"),
                        "Misión de fútbol: escena y lo que ve la cámara del robot", columnas=4)
print("Figuras guardadas en", RESULTADOS)
if USE_GUI:
    plt.show()
robot.desconectar()
