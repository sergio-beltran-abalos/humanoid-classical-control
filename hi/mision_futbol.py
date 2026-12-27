# =============================================================================
# Hi humanoid - Final mission: soccer
# (joins parts 3, 4, 5 and 6: perception -> planning -> control, as in RoboCup)
#
# The robot is standing and does not know where the ball is. It must:
#   1) Look for it with the head camera (lower the head and sweep) and center it in the image with
#      image-based visual servoing (IBVS, part 6).
#   2) Estimate its 3D position with the depth (p = Z [x, y, 1], as in the PBVS of part 6) and use
#      it to plan the steps: how many, how long and how far sideways, so that the right foot ends
#      just behind the ball.
#   3) Walk to it with the LIP + MPC walking pattern and the DCM balance control (part 3), looking
#      at it all the time (IBVS on the neck inside the HQP).
#   4) Switch to torque control (whole-body QP of part 4), estimate the ball again (now from close)
#      and plan the kick offline with iLQR (part 5).
#   5) Kick into the goal and follow the ball with the head.
# Markers: planned footprints gray -> green when the foot lands at < 1.5 cm; blue cross = estimated
# ball position; goal posts -> green after a GOAL. With the window, the robot camera image is also
# shown (green cross s*, yellow circle s).
#
# Run:   python mision_futbol.py             (with window)
#        python mision_futbol.py --sin-gui   (results, plots and snapshots only)
#        python mision_futbol.py --video     (also records resultados/mision.mp4)
# =============================================================================

# %% Libraries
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
# 1. Parameters
# ============================================================================
FRICCION = dict(lateralFriction=1.0, spinningFriction=0.02)

# field: the robot does not know where the ball is; the goal is 1.16 m behind the ball
RADIO_BOLA, MASA_BOLA = 0.06, 0.15
BOLA = np.array([0.62, 0.08, RADIO_BOLA])
ARCO_X, ARCO_Y, ARCO_ANCHO, ARCO_ALTO = BOLA[0] + 1.16, BOLA[1] - 0.02, 0.50, 0.30

# virtual camera in the head (pinhole model, as in part 6)
ANCHO, ALTO, FOV = 160, 120, 60.0
F = (ALTO/2)/np.tan(np.deg2rad(FOV/2))
CU, CV = ANCHO/2, ALTO/2
CERCA, LEJOS, FPS = 0.03, 5.0, 30
R_CAMARA = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
P_CAMARA = np.array([0.06, 0.0, 0.025])
LAMBDA, K_CUELLO, TOL_PX = 3.0, 50.0, 2.0
N_PROMEDIO = 10                                   # images averaged to estimate the ball

# walking (part 3): HQP kinematic control, motors in position
DT_M, N_SUB, KP_MOTOR = 0.01, 4, 0.3              # control at 100 Hz, simulation at 400 Hz
T_SS, T_DS, ALTURA_PASO, ZC, NP = 0.5, 0.2, 0.03, 0.40, 100
LARGO_MAX = 0.06                                  # longest allowed step [m]
OMEGA = np.sqrt(mc.G/ZC)
MEDIO_LARGO, MEDIO_ANCHO = 0.075, 0.022
K_PIES, K_COM_M, K_VUELO, K_ORI, K_POST_M = 20.0, 10.0, 20.0, 10.0, 1.0
K_XI, A_C = 2.0, 3.0
TOL_HUELLA = 0.015

# kick (parts 4 and 5): torque QP at 500 Hz and kick with iLQR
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
ADENTRO = 0.02                                    # the plan aims 2 cm inside the ball
T_ENDEREZAR = 1.0                                 # when switching to torques it returns to the nominal posture [s]
PUNTA = SOLE_OFFSET + [0.085, 0, 0.02]
SUELA = [SOLE_OFFSET + [0.085, 0, 0], SOLE_OFFSET + [-0.09, 0, 0]]
BOLA0_P5 = np.array([0.24, -0.03])               # where the ball was in the kick of part 5


# %% =========================================================================
# 2. Robot, camera and scene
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
datos_cam = robot.model.createData()              # for the camera Jacobian, without changing robot.data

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
BOLA_PIE = BOLA0_P5 - pies0["r"].translation[:2]  # ball relative to the right foot at the kick
R_torso0 = robot.pose("waist_yaw_link").rotation.copy()
R_PELVIS = robot.pose("base_link").rotation.copy()
COM0 = robot.com(q0)[0].copy()                    # CoM in the nominal posture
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
    """ With the window, keeps the animation in real time """
    def __init__(self):
        self.t0 = time.time()

    def esperar(self, t):
        if USE_GUI:
            falta = t - (time.time() - self.t0)
            if falta > 0:
                time.sleep(falta)


# %% =========================================================================
# 3. Vision (as in part 6)
# ============================================================================
def imagen(Mc):
    o, R = Mc.translation, Mc.rotation
    _, _, rgb, buf, _ = p.getCameraImage(ANCHO, ALTO, p.computeViewMatrix(o, o + R[:, 2], -R[:, 1]), PROYECCION, renderer=RENDER)
    rgb = np.reshape(rgb, (ALTO, ANCHO, 4))[:, :, :3].astype(np.uint8)
    return rgb, LEJOS*CERCA/(LEJOS - (LEJOS - CERCA)*np.reshape(buf, (ALTO, ANCHO)))


def detectar(rgb, Z):
    """ Centroid (u, v) of the red ball, depth of its center and number of pixels (None if it is not whole) """
    r, g, b = (rgb[:, :, i].astype(int) for i in range(3))
    m = (r > 100) & (r > 2*g) & (r > 2*b)
    if m.sum() < 5 or m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any():
        return None
    v, u = np.nonzero(m)
    return u.mean() + 0.5, v.mean() + 0.5, Z[m].min() + RADIO_BOLA, m.sum()


def ibvs(det, q):
    """ dq_neck = -lambda (L_s J_c)^+ e """
    u, v, Z, _ = det
    x, y = (u - CU)/F, (v - CV)/F
    L = np.array([[-1/Z, 0, x/Z, x*y, -(1 + x*x), y], [0, -1/Z, y/Z, 1 + y*y, -x*y, -x]])
    J = pin.computeFrameJacobian(robot.model, datos_cam, q, robot.fid["camara"], pin.LOCAL)[:, robot.pin_v_indices[CUELLO]]
    return -LAMBDA*np.linalg.pinv(L @ J) @ np.array([x, y])


def estimar(det, Mc):
    """ 3D position of the ball: p_c = Z [x, y, 1] in the camera -> world """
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
    """ 30 Hz camera: image, detection, IBVS neck velocity and 3D estimation; keeps the log """
    def __init__(self):
        self.t_cam, self.det, self.rgb, self.dq, self.p_est = 0.0, None, None, np.zeros(2), None
        self.log = {k: [] for k in ("t", "e", "err", "fase", "pitch", "ocluida")}
        self.ocluida = False
        self.ventana = None
        if USE_GUI:
            plt.ion()
            fig, ax = plt.subplots(figsize=(5.6, 4.6), num="Robot head camera")
            self.img = ax.imshow(np.zeros((ALTO, ANCHO, 3), np.uint8), extent=(0, ANCHO, ALTO, 0))
            ax.plot(CU, CV, "+", color="lime", ms=22, mew=2, label="s* (center)")
            self.s, = ax.plot([], [], "o", mfc="none", mec="yellow", ms=14, mew=2, label="s (detected ball)")
            ax.legend(loc="lower left", fontsize=7)
            ax.set_xlabel("u [px]")
            ax.set_ylabel("v [px]")
            self.texto = ax.text(2, 8, "", color="w", fontsize=9, fontweight="bold")
            self.ventana, self.t_vent = fig, 0.0

    def actualizar(self, t, q, Mc, fase, seguir=True):
        """ If a new image arrived (30 Hz): detect, compute IBVS and estimate. Returns True if there was an image """
        if t < self.t_cam - 1e-9:
            return False
        self.t_cam += 1/FPS
        self.rgb, Z = imagen(Mc)
        self.det = detectar(self.rgb, Z)
        self.ocluida = self.det is not None and self.det[3] < 0.6*np.pi*(F*RADIO_BOLA/self.det[2])**2
        if self.ocluida:                    # far fewer pixels are seen than expected at that distance:
            self.det = None                 # something covers it (the leg during the kick) and the centroid is not useful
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
            self.texto.set_text("ball covered (not used)" if self.ocluida else "looking for the ball..." if self.det is None else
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
# 4. Stage 1: find the ball and estimate its position (standing, motors in position)
# ============================================================================
def medir_m():
    bp, bq, qj, nu = robot.get_pybullet_state()
    q = robot.pin_q_from_state(bp, bq, qj)
    robot.update(q)
    return bp, bq, qj, nu, q


def buscar(vision, reloj):
    """ Lower the head; if the ball is not visible, sweep sideways. Then center it (IBVS) and average N images """
    ctl.colocar_de_pie(robot, pos0, quat0, qj0, KP_MOTOR)
    qj_cmd = qj0.copy()
    estimaciones, t_vista, t_centrada = [], None, None
    titulo = "1) Search for the ball with the head camera"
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
                escena.cartel(titulo, "lowering the head and sweeping..." if det is None else
                              "ball detected: visual servoing (IBVS) centers it in the image",
                              "" if det is None else f"image error {vision.log['e'][-1]:.1f} px  |  "
                              f"estimating its 3D position ({len(estimaciones)} of {N_PROMEDIO} images)",
                              (0, 0.55, 0) if estimaciones else (0, 0, 0), x=0.3, z=1.1)
                dibujar_estimacion(vision.p_est)
        qj_cmd[CUELLO] += DT_M*dq
        for _ in range(N_SUB):
            ctl.enviar_a_motores(robot, qj_cmd, np.zeros(robot.na), KP_MOTOR)
            p.stepSimulation()
        reloj.esperar(t)
        k += 1
    escena.capturar("1) finds and centers the ball")
    vision.captura("1) camera image")
    return np.mean(estimaciones, axis=0), qj_cmd, t_vista, t_centrada, k*DT_M


# %% =========================================================================
# 5. Stage 2: step plan to the ball and walk while looking at it (part 3)
# ============================================================================
def planificar(p_bola):
    """ Steps that leave the ball in front of the right foot as in part 5 (BOLA_PIE) """
    D = p_bola[:2] - BOLA_PIE - pies0["r"].translation[:2]       # how far the feet must move
    n = int(np.ceil(D[0]/LARGO_MAX)) + 1                          # the last step brings the feet together
    largo = D[0]/(n - 1)
    laterales = [D[1]*min(1.0, (i + 1)/(n - 1)) for i in range(n)]
    plan = mc.PlanPasos(pies0["l"].translation[:2], pies0["r"].translation[:2], n_pasos=n, T_ss=T_SS, T_ds=T_DS,
                        largos=[largo]*(n - 1) + [0.0], laterales=laterales,
                        pie_inicial="l" if D[1] > 0 else "r")      # to the left: the left foot starts
    return plan, D, n, largo


def caminar(plan, qj_ini, vision, reloj, t_ini):
    """ HQP of part 3 + DCM balance control; the neck follows the ball (IBVS) """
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
    bp, bq, qj = pos0.copy(), quat0.copy(), qj_ini.copy()            # internal model
    delta_c, p_filt, aterrizajes, i_h = np.zeros(2), None, [], 0
    log = {k: [] for k in ("t", "incl", "pies")}
    titulo = "2) Walking pattern (LIP + MPC) with balance control (DCM)"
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
        # balance control with the DCM + CoM admittance (part 3)
        kk = min(k, len(com_xy) - 1)
        z, dz = ctl.minimo_jerk(c_ini[2], ZC, t, 0.8)
        c_ref, dc_ref = np.r_[com_xy[kk, :, 0], z], np.r_[com_xy[kk, :, 1], dz]
        xi_ref = c_ref[:2] + dc_ref[:2]/OMEGA
        dxi_ref = com_xy[kk, :, 1] + com_xy[kk, :, 2]/OMEGA
        p_d = np.clip(xi - dxi_ref/OMEGA + K_XI/OMEGA*(xi - xi_ref), zmp_min[kk], zmp_max[kk])
        d_dc = A_C*(p_filt - p_d)
        delta_c += DT_M*d_dc
        # HQP: feet > CoM > swing foot > torso > neck (IBVS) > posture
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
        if i_h < len(fases_ss) and t >= fases_ss[i_h]["t1"] + 0.05:      # did it land on the footprint?
            lado, xy, h = huellas[i_h]
            aterrizajes.append(np.linalg.norm(pies_m[lado][:2] - xy))
            escena.color(h, vis.VERDE if aterrizajes[-1] < TOL_HUELLA else vis.NARANJA)
            i_h += 1
        if USE_GUI and k % 5 == 0:
            f = plan.fase(t)
            fase = "double support" if f["tipo"] == "ds" else f"step {fases_ss.index(f) + 1} of {len(fases_ss)}"
            escena.cartel(titulo, f"{fase}  |  the head follows the ball (IBVS)",
                          f"green footprints: {sum(e < TOL_HUELLA for e in aterrizajes)} of {len(aterrizajes)}  |  "
                          f"tilt {log['incl'][-1]:.1f} degrees", (0, 0, 0.6), x=c[0] + 0.2, z=1.1)
        if k % 5 == 0:                                       # the scene camera follows the robot
            escena.camara(1.7, 50, -20, [c[0] + 0.25, 0.0, 0.35])
        if abs(t - plan.T_total/2) < DT_M/2:
            escena.capturar("2) walks looking at the ball")
            vision.captura("2) image while walking")
        reloj.esperar(t_ini + t)
    _, _, qj_fin, _, _ = medir_m()
    L = {k: np.array(v) for k, v in log.items()}
    L.update(aterrizajes=np.array(aterrizajes), huellas=[(s, xy) for s, xy, _ in huellas], com_xy=com_xy)
    return L, qj_fin, t_ini + N*DT_M


# %% =========================================================================
# 6. Stage 3: torque control, offline plan of the kick (iLQR) and kick (parts 4 and 5)
# ============================================================================
def postura_prevista(cd, q_post, c_obj):
    """ Inverse kinematics (as in part 5): pelvis pose in single support, before moving """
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
    titulo = "3) Kick into the goal: torque control (whole-body QP) + optimal kick (iLQR)"
    p.setPhysicsEngineParameter(fixedTimeStep=DT)           # torque control runs at 500 Hz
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
    c_cam = cd.c.copy()                                     # CoM at the end of the walk (lower)
    c0 = np.r_[c_cam[:2], COM0[2]]                          # it rises to the height of part 5
    pies_ini = {s: cd.marco(s)[0].translation.copy() for s in ("l_sole", "r_sole")}
    c_apoyo = np.array([pies_ini["l_sole"][0], pies_ini["l_sole"][1] - 0.005, c0[2]])
    q_post = qj0.copy()
    q_post[NOMBRES.index("r_hip_roll_joint")] = ROLL_PATADA
    log = {k: [] for k in ("t", "fase", "punta", "punta_plan", "bola", "incl", "c")}
    escena.camara(2.3, 40, -22, [BOLA[0] + 0.5, BOLA[1], 0.2])     # robot, ball and goal
    # ---- a) standing with torques: it rises (posture of part 5) and estimates the ball again from close ------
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
            escena.cartel(titulo, "switch to torque control: it rises and estimates the ball again from close",
                          f"{len(estimaciones)} of {N_PROMEDIO} images", x=BOLA[0], z=1.0)
        reloj.esperar(t_ini + t)
        k += 1
    t_med = k*DT
    p_bola = np.mean(estimaciones, axis=0)
    cambio = np.linalg.norm(np.array(log["c"])[:, :2] - c0[:2], axis=1).max()
    q_pie = qj0
    # ---- b) offline plan of the kick (the robot waits standing) ----
    if USE_GUI:
        escena.cartel(titulo, "Offline planning: the kick is optimized with iLQR towards the estimated ball", "", x=BOLA[0], z=1.0)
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
    print(f"3) offline kick plan: iLQR in {t_ilqr:.1f} s, error {1000*hist[-1, 0]:.1f} mm")
    medir()
    # ---- c) kick (as in part 5) ------------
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
            vision.captura("3) image with the leg back")
            cap.add("atras")
        if t_golpe is not None and t >= t_golpe + 0.02 and "golpe" not in cap:
            escena.capturar("3) kick (iLQR)")
            cap.add("golpe")
        if gol is not None and pos_b[0] > ARCO_X + 0.1 and "gol" not in cap:
            escena.capturar("GOAL" if gol else "missed")
            vision.captura("image: follows the ball")
            cap.add("gol")
        if USE_GUI and k % 10 == 0:
            texto = {"asentar": "Double support (offline plan ready)", "peso": "Double support: shifts the weight to the left foot",
                     "levantar": "Single support: moves the right leg back", "esperar": "Single support: ready to kick",
                     "patear": "Kick: follows the optimal iLQR trajectory", "frenar": "Stops the leg",
                     "bajar": "Puts the right foot down", "volver": "Double support: the head follows the ball"}[fase]
            info = (("GOAL !!" if gol else "missed") if gol is not None else
                    f"ball at {ARCO_X - pos_b[0]:.2f} m from the goal" if t_golpe else
                    f"iLQR: plan error {1000*hist[-1, 0]:.0f} mm")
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
# 7. Full mission
# ============================================================================
video = vis.iniciar_video(os.path.join(RESULTADOS, "mision.mp4")) if GRABAR else None
escena.camara(1.7, 50, -20, [0.3, 0.0, 0.35])
reloj = Reloj()
vision = Vision()
t_real = time.time()
p_lejos, qj_cmd, t_vista, t_centrada, t_fin1 = buscar(vision, reloj)
plan, D, n_pasos, largo = planificar(p_lejos)
print(f"1) ball seen after {t_vista:.2f} s, centered after {t_centrada:.2f} s; estimated at {np.round(p_lejos, 3)} "
      f"(real {BOLA}, error {1000*np.linalg.norm(p_lejos - BOLA):.1f} mm)")
print(f"2) plan: {n_pasos} steps of {100*largo:.1f} cm, {100*D[1]:+.1f} cm sideways, {plan.T_total:.1f} s")
Lc, qj_fin, t_fin2 = caminar(plan, qj_cmd, vision, reloj, t_fin1)
robot.update(robot.pin_q_from_state(*robot.get_pybullet_state()[:3]))
pie_r = robot.pose("r_sole").translation.copy()
ubicacion = BOLA[:2] - pie_r[:2] - BOLA_PIE                           # position error for the kick
print(f"2) walk: footprints {(Lc['aterrizajes'] < TOL_HUELLA).sum()} of {len(Lc['aterrizajes'])}; "
      f"position error relative to the ball {np.round(1000*ubicacion, 1)} mm")
Lp = patear(qj_fin, vision, reloj, t_fin2)
vis.detener_video(video)
if vision.ventana is not None:
    plt.close(vision.ventana)
    plt.ioff()
print(f"Simulation time: {time.time() - t_real:.0f} s")


# %% =========================================================================
# 8. Results
# ============================================================================
V = {k: np.array(v) for k, v in vision.log.items()}
camina = V["fase"] == "caminar"
filas = [
    ("1) finds and centers the ball (IBVS)", f"|e| < {TOL_PX:.0f} px",
     f"seen after {t_vista:.2f} s, centered after {t_centrada:.2f} s; 3D estimation (mean of {N_PROMEDIO} images) "
     f"with error {1000*np.linalg.norm(p_lejos - BOLA):.1f} mm at {np.linalg.norm(p_lejos[:2]):.2f} m", t_centrada is not None, np.nan),
    ("2) step plan from vision", "right foot behind the ball",
     f"{n_pasos} steps of {100*largo:.1f} cm and {100*D[1]:+.1f} cm sideways ({plan.T_total:.1f} s)", True, np.nan),
    ("2) walk looking at the ball", "footprints < 1.5 cm, ball in view",
     f"footprints {(Lc['aterrizajes'] < TOL_HUELLA).sum()} of {len(Lc['aterrizajes'])} (max {100*Lc['aterrizajes'].max():.1f} cm); "
     f"max tilt {Lc['incl'].max():.1f}°; images without the ball: {np.isnan(V['e'][camina]).sum()} of {camina.sum()}",
     (Lc["aterrizajes"] < TOL_HUELLA).all() and not np.isnan(V["e"][camina]).any(), np.nan),
    ("2) final position for the kick", f"error < {100*ADENTRO:.0f} cm",
     f"ball relative to the right foot: error ({1000*ubicacion[0]:+.0f}, {1000*ubicacion[1]:+.0f}) mm",
     np.abs(ubicacion).max() < ADENTRO, np.nan),
    ("3) switch to torque control", "without losing balance",
     f"the CoM moves {1000*Lp['cambio']:.1f} mm at the switch; ball estimated from close with error "
     f"{1000*np.linalg.norm(Lp['p_bola'] - BOLA):.1f} mm", Lp["cambio"] < 0.01, np.nan),
    ("3) kick into the goal (iLQR)", "hit the ball and score",
     f"plan {1000*Lp['hist'][-1, 0]:.1f} mm in {Lp['t_ilqr']:.0f} s; " +
     (f"impact after {Lp['t_golpe'] - Lp['t_pat']:.2f} s (plan {N_ILQR*DT_ILQR:.2f}) at {Lp['v_golpe']:.2f} m/s; " if Lp["t_golpe"] else "does not touch the ball; ") +
     f"{'GOAL' if Lp['gol'] else 'no goal'}; max tilt {Lp['incl'].max():.1f}°", Lp["gol"], 100*max(USO)),
]
print("\n=== Mission results (measured in simulation) ===")
print(f"{'stage':38s} {'requirement':32s} {'result':112s} {'pass':>7s} {'max torque [%]':>15s}")
for nombre, pide, res, ok, uso in filas:
    print(f"{nombre:38s} {pide:32s} {res:112s} {'YES' if ok else 'NO':>7s} {'' if np.isnan(uso) else f'{uso:.0f}':>15s}")

# Plots: each panel answers one question; the reference line shows where the curve must be
ETAPAS = [(0, t_fin1, "1) search", "0.92"), (t_fin1, t_fin2, "2) walk", "0.85"), (t_fin2, Lp["t"][-1], "3) kick", "0.78")]
def etapas(a, texto=True):
    for t0_, t1_, nombre, col in ETAPAS:
        a.axvspan(t0_, t1_, color=col, zorder=0)
        if texto:
            a.text((t0_ + t1_)/2, 0.97, nombre, transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=8)

fig, ax = plt.subplots(3, 2, figsize=(13, 11))
ax = ax.ravel()
# a) image error
etapas(ax[0])
ax[0].plot(V["t"], V["e"], "C0", label="|e| = |s - s*| measured")
ax[0].axhline(TOL_PX, color="g", ls="--", label=f"tolerance {TOL_PX:.0f} px")
lim = V["pitch"] >= robot.q_max[CUELLO[1]] - 0.02
ax[0].plot(V["t"][lim], V["e"][lim], "r.", ms=3, label="neck at its limit (it cannot go lower)")
for t_o in V["t"][V["ocluida"]]:
    ax[0].axvline(t_o, color="m", lw=0.6, alpha=0.6)
ax[0].plot([], [], "m-", lw=0.6, label="ball covered by the leg (image discarded)")
ax[0].set_ylim(0, 65)
ax[0].set_xlabel("t [s]")
ax[0].set_ylabel("image error [px]")
ax[0].set_title("Does the camera find the ball and keep it centered (IBVS)?\n"
                "Below the green line, except when the neck reaches its limit", loc="left", fontsize=10)
# b) 3D estimation error
etapas(ax[1])
ax[1].plot(V["t"], V["err"], "C0", label="|estimated p - real p|")
ax[1].axhline(1000*ADENTRO, color="g", ls="--", label=f"kick tolerance ({100*ADENTRO:.0f} cm)")
ax[1].set_ylim(0, 30)
ax[1].set_xlabel("t [s]")
ax[1].set_ylabel("estimation error [mm]")
ax[1].set_title("Is the 3D position of the ball (p = Z [x, y, 1]) correct?\n"
                "It must stay below the green line (steps and kick are planned with it)", loc="left", fontsize=10)
# c) top view: footprints, feet, ball and goal
for s, xy in Lc["huellas"]:
    ax[2].add_patch(plt.Rectangle((xy[0] - PIE_LARGO/2, xy[1] - PIE_ANCHO/2), PIE_LARGO, PIE_ANCHO, fill=False, ec="0.5"))
ax[2].plot(Lc["pies"][:, 0], Lc["pies"][:, 1], "C0", lw=1, label="left foot (measured)")
ax[2].plot(Lc["pies"][:, 2], Lc["pies"][:, 3], "C1", lw=1, label="right foot (measured)")
ax[2].plot(*p_lejos[:2], "bx", ms=10, mew=2, label="ball estimated from far")
ax[2].plot(Lp["bola"][:, 0], Lp["bola"][:, 1], "r-", lw=1.5, label="ball (after the kick)")
ax[2].add_patch(plt.Circle(BOLA[:2], RADIO_BOLA, color="r", alpha=0.4))
ax[2].plot([ARCO_X, ARCO_X], [y0, y1], "g-", lw=4, label="goal")
ax[2].plot(Lc["com_xy"][:, 0, 0], Lc["com_xy"][:, 1, 0], "k--", lw=0.8, label="planned CoM (MPC)")
ax[2].set_aspect("equal")
ax[2].set_xlim(-0.15, ARCO_X + 0.15)
ax[2].set_xlabel("x [m]")
ax[2].set_ylabel("y [m]")
ax[2].set_title("Does it walk to the ball and score? (top view)\n"
                "Gray footprints = plan; the red line must cross the green goal", loc="left", fontsize=10)
# d) final position for the kick
ax[3].add_patch(plt.Rectangle((-100*ADENTRO, -100*ADENTRO), 200*ADENTRO, 200*ADENTRO, color="g", alpha=0.2, label=f"tolerance ±{100*ADENTRO:.0f} cm"))
ax[3].plot(0, 0, "k+", ms=20, mew=2, label="ideal position (that of part 5)")
ax[3].plot(100*ubicacion[0], 100*ubicacion[1], "C3o", ms=10, label="achieved position")
err_est = 100*(p_lejos[:2] - BOLA[:2])
ax[3].plot(-err_est[0], -err_est[1], "bx", ms=10, mew=2, label="error added by the estimation from far")
ax[3].set_xlim(-3, 3)
ax[3].set_ylim(-3, 3)
ax[3].set_aspect("equal")
ax[3].set_xlabel("error in x [cm]")
ax[3].set_ylabel("error in y [cm]")
ax[3].set_title("Is it well placed for the kick?\n"
                "The red dot must fall in the green square", loc="left", fontsize=10)
# e) kick: measured foot vs optimal trajectory (side view)
v = np.isin(Lp["fase"], ["patear", "frenar"])
ax[4].plot(100*Lp["punta_plan"][:, 0], 100*Lp["punta_plan"][:, 2], "k--", lw=1.5, label="optimal trajectory (iLQR)")
ax[4].plot(100*Lp["punta"][v, 0], 100*Lp["punta"][v, 2], "C0", label="toe, measured")
ax[4].add_patch(plt.Circle((100*BOLA[0], 100*BOLA[2]), 100*RADIO_BOLA, color="r", alpha=0.4, label="ball"))
ax[4].axhline(100*MARGEN_PISO, color="r", ls=":", label="ground + margin")
ax[4].set_aspect("equal")
ax[4].set_xlabel("x [cm]")
ax[4].set_ylabel("z [cm]")
ax[4].set_title("Does the foot follow the optimal trajectory to the ball?\n(side view; plan made with the estimated ball)", loc="left", fontsize=10)
# f) balance during the whole mission
etapas(ax[5])
ax[5].plot(Lc["t"], Lc["incl"], "C0", label="body tilt")
ax[5].plot(Lp["t"], Lp["incl"], "C0")
ax[5].axhline(10, color="r", ls="--", label="10° (close to falling)")
ax[5].set_ylim(0, 12)
ax[5].set_xlabel("t [s]")
ax[5].set_ylabel("[°]")
ax[5].set_title("Does it keep its balance during the whole mission?\nIt must stay far from the red line", loc="left", fontsize=10)
for a, loc in zip(ax, ["upper right", "center left", "upper right", "upper right", "upper left", "center right"]):
    a.grid(True, alpha=0.4)
    a.legend(loc=loc, fontsize=7, bbox_to_anchor=(1.0, 0.9) if a is ax[0] else None)
fig.suptitle("Soccer mission: see (visual servoing) -> walk (MPC + DCM) -> kick (torque QP + iLQR)")
fig.tight_layout()
fig.savefig(os.path.join(RESULTADOS, "mision_resultados.png"), dpi=110)
escena.guardar_capturas(os.path.join(RESULTADOS, "mision_capturas.png"),
                        "Soccer mission: scene and view of the robot camera", columnas=4)
print("Figures saved in", RESULTADOS)
if USE_GUI:
    plt.show()
robot.desconectar()
