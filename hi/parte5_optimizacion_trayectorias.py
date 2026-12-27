# =============================================================================
# Hi humanoid - Part 5: trajectory optimization
# (syllabus 6.7.1 direct transcription, 6.7.2 direct shooting, 6.7.3 direct collocation,
#  6.7.4 iLQR; simplified models 6.4.5; class 07 notes section 5)
#
# The robot makes two motions that cannot be programmed by hand: they must be optimized.
#   a) Jump in place: it squats, pushes off, lifts both feet and lands.
#      The plan of the CoM and of the ground force comes from an optimization problem with the point
#      mass model (vertical) and the variable-height pendulum VHIP (horizontal), transcribed in two
#      ways: direct collocation and direct shooting (they must give the same result).
#   b) Kick: it stands on the left foot, moves the right leg back and kicks a ball into the goal. The
#      impact (foot at the ball at 1.2 m/s) is optimized with iLQR on the nonlinear dynamics of the
#      leg, respecting the motor speed and without touching the ground.
# Both plans run with the torque-based dynamic control of part 4 (QP with floating-base dynamics,
# contacts and limits).
# Markers: the footprints turn green with the foot in the air; the impact mark turns green if the foot
# reaches the ball; the goal posts turn green after a GOAL.
#
# Run:   python parte5_optimizacion_trayectorias.py             (with window)
#        python parte5_optimizacion_trayectorias.py --sin-gui   (results, plots and snapshots only)
#        python parte5_optimizacion_trayectorias.py --video     (also records resultados/parte5.mp4)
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
import trayectorias as tr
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
G = 9.81
FRICCION = dict(lateralFriction=1.0, spinningFriction=0.02)    # feet - ground
KP_MOTOR = np.r_[[0.05]*12, [0.3]*13]                          # only to make it stand at the start

def pd(kp):
    return kp, 2*np.sqrt(kp)
K_COM, K_TORSO, K_POST, K_PIE, K_ART = pd(100.0), pd(100.0), pd(30.0), pd(400.0), pd(400.0)
PESO = dict(com=100.0, torso=10.0, postura=0.02, pie=100.0, art=100.0)

# a) jump in place
T_APOYO, T_VUELO, T_ATERRIZAJE = 0.7, 0.10, 0.7   # duration of the plan phases [s]
PESO_COM_SALTO = 3000.0                           # the CoM must follow the plan almost exactly
H_PIE = 0.03                                      # how far the feet are pulled up during flight [m]
CAMARA_LENTA = 0.1                                # with the window: the flight is shown 10 times slower
MARGEN_LENTA = (0.10, 0.15)                       # slow motion from 0.10 s before take-off to 0.15 s after the plan
REGLA = 0.03                                      # ruler next to the right foot: 0 to 3 cm, marks every 1 cm

# b) kick
ROLL_PATADA = -0.10                               # open right hip: the foot passes far from the other one
Q_ATRAS = np.array([0.3, 1.0, -0.5])              # leg back [hip pitch, knee, ankle pitch]
V_GOLPE = 1.2                                     # foot speed at impact [m/s]
N_ILQR, DT_ILQR = 40, 0.01                        # iLQR horizon: 0.4 s
DQ_ILQR = 4.5                                     # max joint velocity in the plan (motor: 5.5 rad/s)
Q_LIM = (np.array([-1.5, 0.2, -0.9]), np.array([1.5, 2.0, 0.75]))   # the knee does not get fully straight
MARGEN_PISO = 0.01                                # the sole passes at least 1 cm above the ground
RADIO_BOLA, MASA_BOLA = 0.06, 0.15
BOLA0 = np.array([0.24, -0.03, RADIO_BOLA])
ADENTRO = 0.02                                    # the plan aims 2 cm "inside" the ball (firm impact):
                                                  # with a plan error smaller than that it still hits it fully
ARCO_X, ARCO_Y, ARCO_ANCHO, ARCO_ALTO = 1.40, -0.05, 0.50, 0.30
PUNTA = SOLE_OFFSET + [0.085, 0, 0.02]            # point of the foot that hits (at the ankle)
SUELA = [SOLE_OFFSET + [0.085, 0, 0], SOLE_OFFSET + [-0.09, 0, 0]]   # toe and heel of the sole


# %% =========================================================================
# 2. Robot and controller
# ============================================================================
robot = HiRobot(use_gui=USE_GUI, gravedad=-9.81, dt_sim=DT)
escena = vis.Escena(USE_GUI)
for s in "lr":
    p.changeDynamics(robot.robot_id, robot.link_ids[f"{s}_ankle_roll_link"], **FRICCION)
cd = dyn.ControlDinamico(robot)
cd.dq_max = robot.dq_max                          # real motor limits
MASA = robot.mass

qj0 = robot.postura_nominal()
quat0 = np.array([0., 0., 0., 1.])
pos0 = robot.base_sobre_piso(qj0, quat0)
robot.update(robot.pin_q_from_state(pos0, quat0, qj0))
R_PELVIS = robot.pose("base_link").rotation.copy()
NOMBRES = robot.joint_names
PIERNA = [NOMBRES.index(n) for n in ("r_hip_pitch_joint", "r_hip_calf_joint", "r_ankle_pitch_joint")]
FIJAS = [NOMBRES.index(n) for n in ("r_hip_roll_joint", "r_hip_thigh_joint", "r_ankle_roll_joint")]
USO = []                                         # torque / maximum torque of the most loaded motor, at each step


def de_pie():
    """ Make the robot stand (position control) and switch to torque control """
    USO.clear()
    ctl.colocar_de_pie(robot, pos0, quat0, qj0, KP_MOTOR, pasos=400)
    dyn.preparar_torque(robot)
    cd.pies = ["l_sole", "r_sole"]
    medir()
    return cd.c.copy()


def medir():
    q, v = dyn.estado_medido(robot)
    cd.actualizar(q, v)


def paso(tareas):
    """ Solve the QP, send the torques and advance the simulation one step """
    tau, _ = cd.resolver(tareas)
    dyn.enviar_torques(robot, tau)
    USO.append(np.max(np.abs(tau)/robot.tau_max))
    p.stepSimulation()
    return tau


def inclinacion():
    _, bq = p.getBasePositionAndOrientation(robot.robot_id)
    return np.rad2deg(np.abs(p.getEulerFromQuaternion(bq)[:2]).max())


def contacto_pie(nombre):
    """ Normal ground force on a foot (PyBullet contacts) """
    link = robot.link_ids[nombre.replace("sole", "ankle_roll_link")]
    return sum(c[9] for c in p.getContactPoints(robot.robot_id, robot.plane_id, link))


class Reloj:
    """ With the window, keeps the animation in real time; speed < 1: slow motion (it can change on the way) """
    def __init__(self, velocidad=1.0):
        self.velocidad, self.t_sim, self.t_pared = velocidad, 0.0, time.time()

    def esperar(self, t):
        if USE_GUI:
            self.t_pared += (t - self.t_sim)/self.velocidad
            self.t_sim = t
            falta = self.t_pared - time.time()
            if falta > 0:
                time.sleep(falta)


# %% =========================================================================
# 3. a) Jump in place: optimal plan (collocation vs shooting) and execution
# ============================================================================
def prueba_salto():
    """
    Plan (trayectorias.PlanSalto): phases stance -> flight -> landing with fixed duration.
      vertical:   m z'' = f_z - m g;  f_z >= 0 in stance, f_z = 0 in flight;
                  the CoM height and its upward speed are limited by the legs and by the
                  motor speed (state constraints);
      horizontal: VHIP x'' = (f_z/(m z)) (x - p), with the CoP p inside the feet.
    Cost: smooth forces, close to the weight. Solved with collocation and with shooting.
    Execution: in stance the QP follows the CoM and the force of the plan; in flight there are no contacts
    (cd.pies = []) and the feet are pulled up; at touchdown the contacts return and the landing plan
    continues from the real contact time.
    """
    titulo = "a) Jump in place: optimal CoM trajectory (direct transcription)"
    c0 = de_pie()
    pies0 = {s: cd.marco(s)[0].translation.copy() for s in ("l_sole", "r_sole")}
    x_pie = np.mean([pies0[s][0] for s in pies0])
    plan = tr.PlanSalto(MASA, (c0[0], c0[2]), x_pie, 0.0, T_APOYO, T_VUELO, T_ATERRIZAJE)
    sol, tiempo = {}, {}
    for metodo in ("colocacion", "shooting"):
        t0 = time.perf_counter()
        sol[metodo] = plan.resolver(metodo)
        tiempo[metodo] = time.perf_counter() - t0
    dif = np.abs(sol["colocacion"]["c"] - sol["shooting"]["c"]).max()
    print(f"a) offline jump plan: direct collocation {sol['colocacion']['n_var']} variables ({1000*tiempo['colocacion']:.0f} ms), "
          f"simple direct shooting {sol['shooting']['n_var']} variables ({1000*tiempo['shooting']:.0f} ms); max difference {1000*dif:.4f} mm")
    S = sol["colocacion"]
    huellas = {s: escena.huella(pies0[s][:2], PIE_LARGO, PIE_ANCHO, vis.GRIS) for s in pies0}
    id_plan, id_com = escena.esfera(c0, 0.02, (0.55, 0.55, 0.55, 0.5)), escena.esfera(c0, 0.015, vis.AZUL)
    # ruler next to the right toe (camera side): vertical bar and marks every 1 cm
    x_regla, y_regla = pies0["r_sole"][0] + PIE_LARGO/2 + 0.03, pies0["r_sole"][1]
    regla = [escena.caja([x_regla, y_regla, REGLA/2], [0.004, 0.004, REGLA], (0.1, 0.1, 0.1, 1))]
    regla += [escena.caja([x_regla, y_regla, h], [0.02, 0.004, 0.002], (0.1, 0.1, 0.1, 1))
              for h in np.arange(0.0, REGLA + 1e-6, 0.01)]
    marca_pie = escena.caja([x_regla - 0.02, y_regla, 0.0], [0.03, 0.006, 0.003], vis.ROJO)     # current foot height
    marca_max = escena.caja([x_regla + 0.02, y_regla, 0.0], [0.03, 0.006, 0.003], vis.VERDE)    # maximum reached
    if USE_GUI:
        for h in range(int(round(100*REGLA)) + 1):
            escena.texto(f"regla{h}", f"{h} cm", [x_regla + 0.04, y_regla, h/100 - 0.002], (0.1, 0.1, 0.1), 1.0)
    h_max = 0.0
    log = {k: [] for k in ["t", "c", "c_d", "f_d", "fz", "pies_z", "aire", "incl"]}
    fase, t_desp, t_cont, p_desp = "apoyo", None, None, None
    reloj = Reloj()
    for k in range(int(2.2/DT)):
        t = k*DT
        medir()
        fz = {s: contacto_pie(s) for s in pies0}
        # ---- phases ----
        if fase == "apoyo" and t >= plan.t_despegue:
            fase, t_desp, cd.pies = "vuelo", t, []
            p_desp = {s: cd.marco(s)[0].translation.copy() for s in pies0}
        elif fase == "vuelo" and t > t_desp + 0.03 and sum(fz.values()) > 20.0:
            fase, t_cont, cd.pies = "aterrizaje", t, ["l_sole", "r_sole"]
        tareas = [cd.tarea_orientacion("base_link", R_PELVIS, *K_TORSO, PESO["torso"]),
                  cd.tarea_postura(qj0, *K_POST, PESO["postura"])]
        tp = t if fase != "aterrizaje" else min(plan.t_contacto + (t - t_cont), plan.t[-1])
        c_xz, dc_xz, ddc_xz, f = tr.PlanSalto.interpolar(S, tp)
        c_d = np.array([c_xz[0], c0[1], c_xz[1]])
        if fase != "vuelo":
            tareas += [cd.tarea_com(c_d, np.array([dc_xz[0], 0, dc_xz[1]]), np.array([ddc_xz[0], 0, ddc_xz[1]]),
                                    *K_COM, PESO_COM_SALTO),
                       cd.tarea_fuerza_pies([f[0], 0, f[1]], 1e-4)]
        else:                                     # in the air: pull the feet up and stretch them to land
            s_, T = t - t_desp, plan.t_contacto - plan.t_despegue
            for sn in pies0:
                z0, z1 = p_desp[sn][2], pies0[sn][2]
                if s_ < T/2:
                    pz, vz, az = dyn.minimo_jerk_pva(z0, z1 + H_PIE, s_, T/2)
                else:
                    pz, vz, az = dyn.minimo_jerk_pva(z1 + H_PIE, z1 - 0.005, s_ - T/2, T/2)
                tareas += [cd.tarea_posicion(sn, np.array([p_desp[sn][0], p_desp[sn][1], pz]), np.array([0, 0, vz]),
                                             np.array([0, 0, az]), *K_PIE, PESO["pie"]),
                           cd.tarea_orientacion(sn, np.eye(3), *K_PIE, 30.0)]
        paso(tareas)
        pies_z = [cd.marco(s)[0].translation[2] - pies0[s][2] for s in pies0]
        aire = all(v < 1.0 for v in fz.values())
        h_pies = max(min(pies_z), 0.0)                    # height of the lowest foot above the ground
        if aire:
            h_max = max(h_max, h_pies)
        for clave, valor in zip(log, [t, cd.c.copy(), c_d, f[1], sum(fz.values()), pies_z, aire, inclinacion()]):
            log[clave].append(valor)
        # ---- display ----------
        if k % 5 == 0:
            for sn in pies0:
                escena.color(huellas[sn], vis.VERDE if fz[sn] < 1.0 else vis.GRIS)
            escena.mover(id_plan, c_d)
            escena.mover(id_com, cd.c)
            escena.mover(marca_pie, [x_regla - 0.02, y_regla, h_pies])
            escena.mover(marca_max, [x_regla + 0.02, y_regla, h_max])
            escena.color(marca_pie, vis.VERDE if aire else vis.ROJO)
            lenta = plan.t_despegue - MARGEN_LENTA[0] <= t <= plan.t_contacto + MARGEN_LENTA[1]
            reloj.velocidad = CAMARA_LENTA if lenta else 1.0
            if USE_GUI:
                texto = {"apoyo": "Stance phase: squats and pushes off (follows the optimal CoM trajectory)",
                         "vuelo": "Flight phase: no contacts (green footprints), pulls the feet up",
                         "aterrizaje": "Landing phase: follows the plan from the real contact"}[fase]
                escena.cartel(titulo, texto, f"feet at {100*h_pies:.1f} cm from the ground (max {100*h_max:.1f} cm)  |  "
                              f"vertical contact force {sum(fz.values()):4.0f} N" +
                              (f"  |  SLOW MOTION x{1/CAMARA_LENTA:.0f}" if lenta else ""),
                              (0, 0.55, 0) if aire else (0, 0, 0), x=0.0, z=0.32)
            reloj.esperar(t)
        for t_cap, etq in [(0.55, "a) squats and pushes off"), (None, "a) in the air"), (1.3, "a) landed")]:
            if (t_cap is not None and abs(t - t_cap) < DT/2) or (t_cap is None and aire and t_desp and
                                                                  abs(t - t_desp - 0.04) < DT/2):           # highest point of the flight
                escena.capturar(etq)
    escena.esperar(1.0)
    escena.borrar()
    for b in list(huellas.values()) + [id_plan, id_com, marca_pie, marca_max] + regla:
        p.removeBody(b)
    L = {k: np.array(v) for k, v in log.items()}
    L.update(sol=sol, tiempo=tiempo, dif=dif, plan=plan, t_cont=t_cont, uso=100*max(USO),
             pies_fin=max(np.linalg.norm(cd.marco(s)[0].translation - pies0[s]) for s in pies0))
    return L


# %% =========================================================================
# 4. b) Ball kick: impact optimized with iLQR
# ============================================================================
def pierna_ilqr():
    """ Model of the right leg (fixed pelvis, open hip ROLL_PATADA) for iLQR """
    modelo = pin.buildModelFromUrdf(URDF_PATH)
    q_resto = pin.neutral(modelo)
    q_post = qj0.copy()
    q_post[NOMBRES.index("r_hip_roll_joint")] = ROLL_PATADA
    for i, n in enumerate(NOMBRES):
        q_resto[modelo.idx_qs[modelo.getJointId(n)]] = q_post[i]
    return tr.PiernaILQR(URDF_PATH, [NOMBRES[i] for i in PIERNA], q_resto, "r_ankle_roll_link", PUNTA,
                         suela=SUELA, dt=DT_ILQR), q_post


def postura_prevista(q_post, c_obj):
    """
    Model-based inverse kinematics, before moving: the single support posture where the control will take
    the robot (right leg back, upright pelvis, left sole where it is and CoM over the left foot).
    Unknowns: pelvis position and left leg (9); equations: left sole pose (6) and CoM (3). Gauss-Newton.
    """
    m, d = robot.model, robot.data
    fid = robot.fid["l_sole"]
    pin.framesForwardKinematics(m, d, cd.q)
    M_pie = d.oMf[fid].copy()
    q = cd.q.copy()
    q[robot.pin_q_indices] = q_post
    q[robot.pin_q_indices[PIERNA]] = Q_ATRAS
    col = np.r_[0:3, robot.pin_v_indices[:6]]          # pelvis translation and left leg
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


def crear_arco():
    """ Posts and crossbar (visual only) and a net at the back (solid, to stop the ball) """
    y0, y1 = ARCO_Y - ARCO_ANCHO/2, ARCO_Y + ARCO_ANCHO/2
    partes = [escena.caja([ARCO_X, y, ARCO_ALTO/2], [0.03, 0.03, ARCO_ALTO], vis.GRIS) for y in (y0, y1)]
    partes.append(escena.caja([ARCO_X, ARCO_Y, ARCO_ALTO], [0.03, ARCO_ANCHO + 0.03, 0.03], vis.GRIS))
    red = escena.caja([ARCO_X + 0.25, ARCO_Y, ARCO_ALTO/2], [0.02, ARCO_ANCHO + 0.2, ARCO_ALTO],
                      (0.85, 0.85, 0.9, 0.5), solida=True)
    linea = escena.caja([ARCO_X, ARCO_Y, 0.001], [0.01, ARCO_ANCHO, 0.002], (1, 1, 1, 1))
    return partes, [red, linea]


def prueba_patada():
    """
    Offline planning + online tracking (like the jump): the kick is optimized before moving and then
    everything runs without pauses.
    0) Offline plan, with the robot standing still:
       - model-based inverse kinematics: where the pelvis will be in single support (iLQR uses a reduced
         model: the leg with a fixed pelvis);
       - iLQR (syllabus 6.7.4): from the still leg at the back, the impact point must reach the ball with
         forward speed V_GOLPE in 0.4 s. Soft costs: torques, motor speed, joint limits and height of
         the sole above the ground;
       - during the kick the CoM stays over the foot: the pelvis moves back as much as the leg moves the
         CoM forward. That shift is computed with the plan and the target is corrected (second iLQR
         pass, starting from the first solution).
    1) Double support: shifts the weight to the left foot (CoM over the foot, minimum jerk).
    2) Single support (cd.pies = ["l_sole"]): moves the right leg back (Q_ATRAS).
    3) Kick: the QP follows the optimal trajectory with a joint task (feedback)
       a* = q''_plan + Kd (q'_plan - q') + Kp (q_plan - q).
    4) Stops the leg, puts the right foot down and the CoM returns to the center.
    """
    titulo = "b) Kick: optimal trajectory with iLQR"
    c0 = de_pie()
    L_ilqr, q_post = pierna_ilqr()
    pies0 = {s: cd.marco(s)[0].translation.copy() for s in ("l_sole", "r_sole")}
    c_apoyo = np.array([pies0["l_sole"][0], pies0["l_sole"][1] - 0.005, c0[2]])
    col = p.createCollisionShape(p.GEOM_SPHERE, radius=RADIO_BOLA)
    vis_b = p.createVisualShape(p.GEOM_SPHERE, radius=RADIO_BOLA, rgbaColor=[1, 1, 1, 1])
    bola = p.createMultiBody(MASA_BOLA, col, vis_b, basePosition=list(BOLA0))
    p.changeDynamics(bola, -1, lateralFriction=0.5, rollingFriction=0.0005, spinningFriction=0.0005, restitution=0.5)
    marca = escena.esfera(BOLA0 - [RADIO_BOLA, 0, 0], 0.012, vis.ROJO)
    postes, otros = crear_arco()
    huella = escena.huella(pies0["l_sole"][:2], PIE_LARGO, PIE_ANCHO, (0.15, 0.35, 0.9, 0.5))
    # ---- 0) offline plan: the robot stands still during the optimization --------
    if USE_GUI:
        escena.cartel(titulo, "Offline planning: the robot waits standing while the kick is optimized (iLQR)",
                      "", x=0.3)
    t0 = time.perf_counter()
    q_prev, pelvis_prev = postura_prevista(q_post, c_apoyo)
    golpe = BOLA0 - [RADIO_BOLA - ADENTRO, 0, 0]
    corrimiento, U = np.zeros(3), None
    for pasada in range(2):
        p_obj = R_PELVIS.T @ (golpe - pelvis_prev - corrimiento)
        p_obj[1] = L_ilqr.punto(Q_ATRAS)[0][1]                # the leg (3 DoF) moves in its plane
        X, U, hist = L_ilqr.resolver(Q_ATRAS, p_obj, np.array([V_GOLPE, 0, 0]), N_ILQR, dq_max=DQ_ILQR,
                                     q_lim=Q_LIM, z_min=-pelvis_prev[2] + MARGEN_PISO, U_inicial=U)
        historia = hist if pasada == 0 else np.vstack([historia, hist[1:]])
        if pasada == 0:
            it_2da = len(hist) - 1
        q_fin = q_prev.copy()
        q_fin[robot.pin_q_indices[PIERNA]] = X[-1, :3]
        corrimiento = -(pin.centerOfMass(robot.model, robot.data, q_fin) - pin.centerOfMass(robot.model, robot.data, q_prev))
        corrimiento[2] = 0.0
    t_ilqr = time.perf_counter() - t0
    print(f"b) offline plan: predicted pelvis {np.round(pelvis_prev, 3)}; iLQR {len(historia) - 1} iterations in "
          f"{t_ilqr:.1f} s; impact error {1000*historia[-1, 0]:.1f} mm and {historia[-1, 1]:.2f} m/s; "
          f"pelvis shift during the kick {100*corrimiento[0]:.1f} cm")
    medir()
    T_ASENT, T_PESO, T_LEV, T_ESP, T_FRENO, T_BAJA, T_VUELTA = 0.3, 1.2, 0.8, 0.3, 0.4, 1.0, 1.0
    t_lev = T_ASENT + T_PESO
    log = {k: [] for k in ["t", "fase", "punta", "punta_plan", "bola", "c", "c_d", "pie_apoyo", "incl"]}
    fase, t_pat, t_golpe, v_golpe, gol = "asentar", None, None, None, None
    reloj, cap_gol = Reloj(), False
    k = 0
    while True:
        t = k*DT
        medir()
        Mb = cd.marco("base_link")[0]
        # ---- phases ----
        if fase == "asentar" and t >= T_ASENT:
            fase = "peso"
        elif fase == "peso" and t >= t_lev:
            fase, cd.pies, q_ini = "levantar", ["l_sole"], cd.qj[PIERNA].copy()
        elif fase == "levantar" and t >= t_lev + T_LEV:
            fase = "esperar"
        elif fase == "esperar" and t >= t_lev + T_LEV + T_ESP:
            fase, t_pat = "patear", t
            err_pelvis = Mb.translation - pelvis_prev           # was the prediction of the offline plan right?
        elif fase == "patear" and t >= t_pat + N_ILQR*DT_ILQR:
            fase, t_fr = "frenar", t
        elif fase == "frenar" and t >= t_fr + T_FRENO:
            fase, t_baja, p_baja = "bajar", t, cd.marco("r_sole")[0].translation.copy()
        elif fase == "bajar" and t >= t_baja + T_BAJA:
            fase, t_vuelta, cd.pies = "volver", t, ["l_sole", "r_sole"]
        elif fase == "volver" and t >= t_vuelta + T_VUELTA + 1.5:
            break
        # ---- tasks -----
        tareas = [cd.tarea_orientacion("base_link", R_PELVIS, *K_TORSO, PESO["torso"]),
                  cd.tarea_postura(qj0 if fase in ("asentar", "volver") else q_post, *K_POST, PESO["postura"])]
        if fase == "peso":
            c_d, dc_d, ddc_d = dyn.minimo_jerk_pva(c0, c_apoyo, t - T_ASENT, T_PESO)
        elif fase == "volver":
            c_d, dc_d, ddc_d = dyn.minimo_jerk_pva(c_apoyo, c0, t - t_vuelta, T_VUELTA)
        else:
            c_d, dc_d, ddc_d = (c0 if fase == "asentar" else c_apoyo), np.zeros(3), np.zeros(3)
        tareas.append(cd.tarea_com(c_d, dc_d, ddc_d, *K_COM, PESO["com"]))
        if fase in ("levantar", "esperar", "patear", "frenar"):     # open hip, without rotating the foot
            tareas.append(cd.tarea_articulaciones(FIJAS, K_ART[0]*(q_post[FIJAS] - cd.qj[FIJAS]) - K_ART[1]*cd.dqj[FIJAS],
                                                  PESO["art"]))
        punta_plan = np.full(3, np.nan)
        if fase in ("levantar", "esperar"):
            q_d, dq_d, ddq_d = dyn.minimo_jerk_pva(q_ini, Q_ATRAS, t - t_lev, T_LEV)
            tareas.append(cd.tarea_articulaciones(PIERNA, ddq_d + K_ART[0]*(q_d - cd.qj[PIERNA]) + K_ART[1]*(dq_d - cd.dqj[PIERNA]),
                                                  PESO["art"]))
        elif fase == "patear":
            i = min(int((t - t_pat)/DT_ILQR), N_ILQR - 1)
            s_ = (t - t_pat)/DT_ILQR - i
            x_r = (1 - s_)*X[i] + s_*X[i + 1]
            ddq_r = (X[i + 1, 3:] - X[i, 3:])/DT_ILQR
            tareas.append(cd.tarea_articulaciones(PIERNA, ddq_r + K_ART[0]*(x_r[:3] - cd.qj[PIERNA]) + K_ART[1]*(x_r[3:] - cd.dqj[PIERNA]),
                                                  PESO["art"]))
            punta_plan = Mb.act(L_ilqr.punto(x_r[:3])[0])
        elif fase == "frenar":                        # 50 ms without braking (follow-through), then it brakes
            tareas.append(cd.tarea_articulaciones(PIERNA, np.zeros(3) if t < t_fr + 0.05 else -15.0*cd.dqj[PIERNA],
                                                  PESO["art"]))
        elif fase == "bajar":                         # 4 cm arc to its footprint
            s_, meta = t - t_baja, pies0["r_sole"]
            pxy, vxy, axy = dyn.minimo_jerk_pva(p_baja[:2], meta[:2], s_, T_BAJA)
            if s_ < T_BAJA/2:
                pz, vz, az = dyn.minimo_jerk_pva(p_baja[2], 0.04, s_, T_BAJA/2)
            else:
                pz, vz, az = dyn.minimo_jerk_pva(0.04, meta[2] - 0.003, s_ - T_BAJA/2, T_BAJA/2)
            tareas += [cd.tarea_posicion("r_sole", np.r_[pxy, pz], np.r_[vxy, vz], np.r_[axy, az], *K_PIE, PESO["pie"]),
                       cd.tarea_orientacion("r_sole", np.eye(3), *K_PIE, 30.0)]
        paso(tareas)
        # ---- measurement ----
        punta = Mb.act(L_ilqr.punto(cd.qj[PIERNA])[0])
        pos_b = np.array(p.getBasePositionAndOrientation(bola)[0])
        if t_golpe is None and p.getContactPoints(robot.robot_id, bola):
            t_golpe = t
            v_golpe = np.linalg.norm(cd.marco("r_sole")[2][:3])
            escena.color(marca, vis.VERDE)
        if gol is None and pos_b[0] > ARCO_X:
            gol = abs(pos_b[1] - ARCO_Y) < ARCO_ANCHO/2 and pos_b[2] < ARCO_ALTO
            for b in postes:
                escena.color(b, vis.VERDE if gol else vis.ROJO)
        for clave, valor in zip(log, [t, fase, punta, punta_plan, pos_b, cd.c.copy(), c_d,
                                      np.linalg.norm(cd.marco("l_sole")[0].translation - pies0["l_sole"]), inclinacion()]):
            log[clave].append(valor)
        # ---- display ----------
        if k % 10 == 0:
            if USE_GUI:
                texto = {"asentar": "Double support (offline plan ready)",
                         "peso": "Double support: shifts the weight to the left foot (blue line: CoM)",
                         "levantar": "Single support: moves the right leg back",
                         "esperar": "Single support: ready to kick",
                         "patear": f"Kick: follows the optimal iLQR trajectory (foot at {V_GOLPE} m/s)",
                         "frenar": "Stops the leg", "bajar": "Puts the right foot down",
                         "volver": "Double support: the CoM returns to the center"}[fase]
                info = ("GOAL" if gol else "missed") if gol is not None else (
                    f"ball at {ARCO_X - pos_b[0]:.2f} m from the goal" if t_golpe else
                    f"iLQR: {len(historia) - 1} iterations, plan error {1000*historia[-1, 0]:.0f} mm")
                escena.cartel(titulo, texto, info, (0, 0.55, 0) if gol else (0, 0, 0), x=0.3)
                escena.linea("cdm", [cd.c[0], cd.c[1], 0.002], [cd.c[0], cd.c[1], 0.03], (0.15, 0.35, 0.9), 6)
            reloj.esperar(t)
        if fase == "esperar" and abs(t - (t_lev + T_LEV + 0.2)) < DT/2:
            escena.capturar("b) leg back")
        if t_golpe is not None and abs(t - t_golpe - 0.02) < DT/2:
            escena.capturar("b) kick")
        if gol is not None and not cap_gol and pos_b[0] > ARCO_X + 0.1:
            escena.capturar("b) GOAL" if gol else "b) missed")
            cap_gol = True
        k += 1
    escena.esperar(1.0)
    escena.borrar()
    for b in postes + otros + [bola, marca, huella]:
        p.removeBody(b)
    L = {k: np.array(v) for k, v in log.items()}
    L.update(X=X, historia=historia, it_2da=it_2da, err_pelvis=err_pelvis, t_pat=t_pat, t_golpe=t_golpe, v_golpe=v_golpe, gol=bool(gol), t_ilqr=t_ilqr,
             uso=100*max(USO), dq_plan=np.abs(X[:, 3:]).max(), hundimiento=max(L_ilqr.hundimiento(x[:3])[0].max() for x in X))
    return L


# %% =========================================================================
# 5. Run the tests
# ============================================================================
video = vis.iniciar_video(os.path.join(RESULTADOS, "parte5.mp4")) if GRABAR else None
t0 = time.time()
R = {}
if "a" in SOLO:
    escena.camara(0.55, 0, -2, [0.05, 0.0, 0.08])            # from the side, at foot height
    R["a"] = prueba_salto()
if "b" in SOLO:
    escena.camara(1.9, 35, -20, [0.6, 0.0, 0.25])
    R["b"] = prueba_patada()
vis.detener_video(video)
print(f"Simulation time: {time.time() - t0:.0f} s")


# %% =========================================================================
# 6. Results
# ============================================================================
filas = []
if "a" in R:
    L = R["a"]
    sol = L["sol"]
    filas.append(("a) collocation vs simple shooting", "same solution",
                  f"{sol['colocacion']['n_var']} vs {sol['shooting']['n_var']} variables; "
                  f"{1000*L['tiempo']['colocacion']:.0f} vs {1000*L['tiempo']['shooting']:.0f} ms; max diff. {1000*L['dif']:.4f} mm",
                  L["dif"] < 1e-4, np.nan))
    aire = L["t"][L["aire"]]
    t_aire = DT*L["aire"].sum()
    h_pies = L["pies_z"][L["aire"]].min(axis=1).max() if len(aire) else 0.0
    filas.append(("a) jump in place", "lift both feet and land",
                  f"{1000*t_aire:.0f} ms in the air (plan {1000*T_VUELO:.0f}); feet at {100*h_pies:.1f} cm; "
                  f"max tilt {L['incl'].max():.1f}°; feet moved {100*L['pies_fin']:.1f} cm",
                  t_aire > 0.04 and L["incl"].max() < 10, L["uso"]))
if "b" in R:
    L = R["b"]
    filas.append(("b) offline kick plan (iLQR)", f"foot at the ball at {V_GOLPE} m/s (±{100*ADENTRO:.0f} cm)",
                  f"error {1000*L['historia'][-1, 0]:.1f} mm, {L['historia'][-1, 1]:.2f} m/s; max motor speed "
                  f"{L['dq_plan']:.1f} rad/s; sole below the margin {1000*L['hundimiento']:.1f} mm; {L['t_ilqr']:.0f} s; "
                  f"predicted vs measured pelvis {1000*L['err_pelvis'][0]:+.0f} mm in x",
                  L["historia"][-1, 0] < ADENTRO and abs(L["err_pelvis"][0]) < ADENTRO, np.nan))
    pie = L["pie_apoyo"].max()
    filas.append(("b) kick in the simulator", "hit the ball and score",
                  (f"impact after {L['t_golpe'] - L['t_pat']:.2f} s (plan {N_ILQR*DT_ILQR:.2f}) at {L['v_golpe']:.2f} m/s; "
                   if L["t_golpe"] else "does not touch the ball; ") +
                  f"{'GOAL' if L['gol'] else 'no goal'}; the stance foot moves {1000*pie:.1f} mm; max tilt {L['incl'].max():.1f}°",
                  L["gol"] and pie < 0.005, L["uso"]))

print("\n=== Results (measured in the simulation) ===")
print(f"{'test':34s} {'requirement':32s} {'result':100s} {'pass':>7s} {'max torque [%]':>15s}")
for nombre, pide, res, ok, uso in filas:
    print(f"{nombre:34s} {pide:32s} {res:100s} {'YES' if ok else 'NO':>7s} {'' if np.isnan(uso) else f'{uso:.0f}':>15s}")

# Plots: each panel answers one question; the reference line shows where the curve must be
if set("ab") <= set(SOLO):
    fig, ax = plt.subplots(3, 2, figsize=(13, 10.5))
    ax = ax.ravel()
    # a) CoM: plan vs real
    L = R["a"]
    plan = L["plan"]
    for a in ax[:3]:
        a.axvspan(plan.t_despegue, plan.t_contacto, color="0.85", label="planned flight")
    ax[0].plot(L["t"], 100*L["c_d"][:, 2], "k--", lw=1, label="plan (direct collocation)")
    ax[0].plot(L["t"], 100*L["c"][:, 2], "C0", label="measured")
    ax[0].set_ylabel("CoM height [cm]")
    ax[0].set_title("a) Does the CoM follow the optimal trajectory?  The blue curve must lie on the black line", loc="left", fontsize=10)
    # a) feet in the air
    pz = 100*L["pies_z"]
    ax[1].plot(L["t"], pz[:, 0], "C0", label="left foot")
    ax[1].plot(L["t"], pz[:, 1], "C1", label="right foot")
    ax[1].fill_between(L["t"], 0, 1.05*pz.max(), where=L["aire"], color="g", alpha=0.25, label="both feet without contact")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_ylabel("foot height [cm]")
    ax[1].set_xlim(0.4, 1.4)
    ax[1].set_title("a) Is there a flight phase (both feet without contact)?  There must be a green band", loc="left", fontsize=10)
    # a) collocation vs shooting (ground force of the plan)
    for metodo, nombre, est in [("colocacion", "direct collocation", "C0"), ("shooting", "simple direct shooting", "C3--")]:
        S = L["sol"][metodo]
        ax[2].plot(S["t"], S["f"][:, 1], est, label=f"{nombre} ({S['n_var']} variables)")
    ax[2].plot(L["t"], L["fz"], "0.5", lw=0.8, label="measured in the simulator")
    ax[2].axhline(MASA*G, color="k", ls=":", lw=1, label="weight m g")
    ax[2].set_ylabel("vertical contact force [N]")
    ax[2].set_xlim(0, 1.5)
    ax[2].set_title("a) Do direct collocation and direct shooting give the same solution?  They must match", loc="left", fontsize=10)
    # b) iLQR convergence
    L = R["b"]
    h = L["historia"]
    ax[3].semilogy(1000*h[:, 0], "C0", label="foot position error [mm]")
    ax[3].semilogy(1000*h[:, 1], "C1", label="foot velocity error [mm/s]")
    ax[3].axhline(1000*ADENTRO, color="g", ls="--", label=f"position tolerance ({100*ADENTRO:.0f} cm)")
    ax[3].axvline(L["it_2da"], color="0.4", ls=":", label="2nd pass: corrected target (the pelvis moves back during the kick)")
    ax[3].set_xlabel("iLQR iteration")
    ax[3].set_title("b) Does iLQR converge?  The position error must end below the green line", loc="left", fontsize=10)
    # b) toe path: plan vs real
    v = (L["fase"] == "patear") | (L["fase"] == "frenar")
    ax[4].plot(100*L["punta_plan"][:, 0], 100*L["punta_plan"][:, 2], "k--", lw=1.5, label="optimal trajectory (iLQR)")
    ax[4].plot(100*L["punta"][v, 0], 100*L["punta"][v, 2], "C0", label="toe, measured")
    ax[4].add_patch(plt.Circle((100*BOLA0[0], 100*BOLA0[2]), 100*RADIO_BOLA, color="0.6", alpha=0.5, label="ball"))
    ax[4].axhline(100*MARGEN_PISO, color="r", ls=":", label="ground + margin (sole)")
    ax[4].axhline(0, color="k", lw=1)
    ax[4].set_aspect("equal")
    ax[4].set_xlabel("x [cm]"); ax[4].set_ylabel("z [cm]")
    ax[4].set_title("b) Does the foot follow the optimal trajectory to the ball?  (side view)", loc="left", fontsize=10)
    # b) ball to the goal
    ax[5].plot(L["t"], L["bola"][:, 0], "C0", label="x of the ball")
    ax[5].axhline(ARCO_X, color="g", ls="--", label="goal line")
    if L["t_golpe"]:
        ax[5].axvline(L["t_golpe"], color="r", lw=0.8, ls=":", label="kick")
    ax[5].set_ylabel("[m]")
    ax[5].set_title("b) Does the ball reach the goal?  It must cross the green line", loc="left", fontsize=10)
    for a in ax:
        a.grid(True, alpha=0.4)
        a.legend(loc="best", fontsize=8)
    for a in (ax[0], ax[1], ax[2], ax[5]):
        a.set_xlabel("t [s]")
    fig.suptitle("Part 5: trajectory optimization (offline planning + tracking with whole-body control)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTADOS, "parte5_resultados.png"), dpi=110)
    escena.guardar_capturas(os.path.join(RESULTADOS, "parte5_capturas.png"), "Part 5: trajectory optimization",
                            columnas=3)
    print("Figures saved in", RESULTADOS)
    if USE_GUI:
        plt.show()
robot.desconectar()
