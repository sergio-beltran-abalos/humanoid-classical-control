# =============================================================================
# Hi humanoid - Part 2: whole-body control with HQP  (topic 6.5)
#
# The robot (with gravity and real contacts in PyBullet) completes a sequence of targets
# visible in the scene:
#   1) The right hand touches the red sphere.
#   2) The left hand touches the upper red sphere (the right one gets ready in front of the chest).
#   3) Turns the waist to the pedestal (left) and takes the box with both hands.
#   4) Lifts the box and takes it to the table (right) by turning the waist.
#   5) Squats and leaves the box on the low table.
#   6) Releases the box: the hands go back to the chest (so the arms do not sweep the pedestal).
#   7) Turns the waist to the front with the hands at the chest.
#   8) Lowers the arms (initial posture).
# Each object turns green when the hand arrives (error < 2 cm, measured in the simulation).
# Stability, on the ground: support polygon (translucent green rectangle under the feet), center of
# mass projection (blue) and ZMP measured with the contact forces (purple). With slow motions the
# ZMP almost matches the CoM projection; the robot does not fall while both stay inside the polygon
# (the rectangle turns red if they leave it).
# Waist turn: disk on the ground with a gray needle (requested) and a green/orange one (measured).
# The pedestal and the table turn red if the robot or the box go through them.
#
# Control (class 06): at each step (100 Hz) an HQP is solved with ProxQP
#   T1 fixed feet (12)  >  T2 CoM over the feet (2)  >  T3 both hands (6)
#   > T4 body: pelvis height, pelvis without roll/yaw, waist turn (4)
#   > T5 the head looks at the target (2)  >  T6 posture (25)
# with joint position and velocity limits at all levels. The solution nu is integrated (internal
# model) and the joint positions are sent as references to the motors (PyBullet position PD).
#
# Run:   python parte2_control_cuerpo_completo.py             (with window)
#        python parte2_control_cuerpo_completo.py --sin-gui   (results, plots and snapshots only)
#        python parte2_control_cuerpo_completo.py --video     (also records resultados/parte2.mp4)
# =============================================================================

# %% Libraries
import os
import sys
import numpy as np
import pinocchio as pin
import pybullet as p

from hi_robot import HiRobot, SOLE_CORNERS
import control as ctl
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
DT = 0.01               # control period [s] (100 Hz)
N_SUB = 4               # simulation steps per control step (PyBullet at 400 Hz)
# Position gains of the PyBullet motors: soft legs (with both feet on the ground the legs form a
# closed chain and very stiff motors "push" each other)
KP_MOTOR = np.r_[[0.05]*12, [0.3]*13]
DQ_MAX = 2.0            # maximum joint velocity allowed to the HQP [rad/s]

# Gains K of each task (v = dx_d + K e); time constant 1/K
K_PIES, K_COM, K_MANO, K_CUERPO, K_MIRAR, K_POST = 20.0, 10.0, 10.0, 5.0, 4.0, 1.0
TOL_OBJETIVO = 0.02     # error to consider a target reached [m]

# Scene (positions in the world [m]; the robot looks towards +x, its right is -y)
ESFERA_1 = np.array([0.20, -0.17, 0.62])     # for the right hand
ESFERA_2 = np.array([0.15, 0.25, 0.78])      # for the left hand (up)
CAJA = np.array([0.12, 0.26, 0.08])          # box size (depth, width, height): the hands hold it
                                              # by the sides, almost at shoulder height (straight arms)
ALTO_CAJA = 0.50                              # height of the box center on the pedestal
DIST_PEDESTAL, DIST_MESA = 0.22, 0.22         # horizontal distance from the waist axis [m]
GIRO_TOMA = np.deg2rad(40)                    # the pedestal is on the left: the waist turns 40° to take the box
GIRO_CAJA = np.deg2rad(-40)                   # the table is on the right: the waist turns -40° to leave it
                                              # (~7 cm apart counting the hands, which stick out of the box)
SUBIR_CAJA = 0.03                             # the box is lifted 3 cm above the pedestal when moving it
ALTO_MESA = 0.44                              # low table
BAJAR_PELVIS = 0.05                           # how far it squats (bending the knees) [m]
MIRAR_FRENTE = np.array([1.0, 0.0, 0.75])    # point where the head looks without a target
FRICCION = dict(lateralFriction=1.0, spinningFriction=0.02)    # feet - ground
CAMARA = (1.8, 30, -30, [0.08, -0.02, 0.48])  # distance, yaw, pitch, target (front right, from above)


# %% =========================================================================
# 2. Robot, scene and initial state
# ============================================================================
robot = HiRobot(use_gui=USE_GUI, gravedad=-9.81, dt_sim=DT/N_SUB)
escena = vis.Escena(USE_GUI)
for s in "lr":
    p.changeDynamics(robot.robot_id, robot.link_ids[f"{s}_ankle_roll_link"], **FRICCION)

qj0 = robot.postura_nominal()
quat0 = np.array([0., 0., 0., 1.])
pos0 = robot.base_sobre_piso(qj0, quat0)
q0 = robot.pin_q_from_state(pos0, quat0, qj0)
robot.update(q0)
PIES = {"l": "l_sole", "r": "r_sole"}
MANOS = {"l": "l_hand", "r": "r_hand"}
pies_ref = {s: robot.pose(f).copy() for s, f in PIES.items()}
manos0 = {s: robot.pose(f).translation.copy() for s, f in MANOS.items()}
com0, _ = robot.com(q0)
z_pelvis0 = robot.pose("base_link").translation[2]
centro_cintura = robot.pose("waist_yaw_link").translation.copy()

# Support polygon: with aligned feet it is the rectangle around both soles
esquinas = np.vstack([pies_ref[s].act(c)[:2] for s in "lr" for c in SOLE_CORNERS])
x_lim = (esquinas[:, 0].min(), esquinas[:, 0].max())
y_lim = (esquinas[:, 1].min(), esquinas[:, 1].max())

def dentro_del_poligono(xy):
    return x_lim[0] <= xy[0] <= x_lim[1] and y_lim[0] <= xy[1] <= y_lim[1]

# Joint limits (URDF)
q_min, q_max = robot.q_min.copy(), robot.q_max.copy()
dq_max = np.minimum(robot.dq_max, DQ_MAX)
for s in "lr":
    q_min[robot.idx[f"{s}_hip_calf_joint"]] = 0.2        # knee not fully straight


# %% =========================================================================
# 3. Scene objects and sequence of targets (stages)
# ============================================================================
def girar_alrededor_cintura(punto, giro):
    """ Rotate a point about the vertical axis of the waist """
    r = punto - centro_cintura
    c, s = np.cos(giro), np.sin(giro)
    return centro_cintura + np.array([c*r[0] - s*r[1], s*r[0] + c*r[1], r[2]])

def puntos_agarre(centro, giro):
    """ The hands go to the sides of the box (according to its turn) """
    lado = np.array([-np.sin(giro), np.cos(giro), 0.0])*(CAJA[1]/2 + 0.005)
    return {"l": centro + lado, "r": centro - lado}

caja_inicio = girar_alrededor_cintura(np.array([DIST_PEDESTAL, 0, ALTO_CAJA]), GIRO_TOMA)                       # on the pedestal
caja_girada = girar_alrededor_cintura(np.array([DIST_MESA, 0, ALTO_CAJA + SUBIR_CAJA]), GIRO_CAJA)  # above the table, in the air
caja_en_mesa = np.r_[caja_girada[:2], ALTO_MESA + CAJA[2]/2]
# when releasing the box, the hands go back to the chest (turned with the waist), a bit outside the box
PECHO = {"l": np.array([0.20, 0.17, 0.58]), "r": np.array([0.20, -0.17, 0.58])}   # arms half stretched, elbows above the pedestal
manos_pecho = {s: girar_alrededor_cintura(x, GIRO_CAJA) for s, x in PECHO.items()}
manos_pecho_frente = PECHO

# Scene objects. The pedestal (left) and the table (right) are narrow and the box sticks out at the
# sides. They do not collide with anything (they do not change the simulation), but they have a
# collision shape to measure the distance from the whole robot and the box to each one at every step
# (PyBullet getClosestPoints): if something goes through it, it turns red.
alto_pedestal = caja_inicio[2] - CAJA[2]/2
MUEBLES = {"pedestal": (np.r_[caja_inicio[:2], alto_pedestal/2], [0.06, 0.06, alto_pedestal], GIRO_TOMA, vis.GRIS),
           "table": (np.r_[caja_en_mesa[:2], ALTO_MESA/2], [0.06, 0.08, ALTO_MESA], GIRO_CAJA, (0.6, 0.45, 0.3, 1))}
id_mueble = {n: escena.caja(c, m, color, yaw=g, medible=True) for n, (c, m, g, color) in MUEBLES.items()}
id_esfera1 = escena.esfera(ESFERA_1, 0.03, vis.ROJO)
id_esfera2 = escena.esfera(ESFERA_2, 0.03, vis.ROJO)
id_caja = escena.caja(caja_inicio, CAJA, vis.ROJO, yaw=GIRO_TOMA, medible=True)

# Stability: support polygon (translucent green; red if the CoM or the ZMP leave it), CoM projection
# on the ground (blue) and ZMP measured with the contact forces (purple).
# With slow motions the ZMP almost matches the CoM projection; both must stay inside.
id_soporte = escena.caja([np.mean(x_lim), np.mean(y_lim), 0.001], [x_lim[1] - x_lim[0], y_lim[1] - y_lim[0], 0.002],
                         (0.15, 0.75, 0.2, 0.35))
id_com = escena.esfera([com0[0], com0[1], 0.006], 0.016, vis.AZUL)
id_zmp = escena.esfera([com0[0], com0[1], 0.006], 0.012, vis.MORADO)

# Waist turn indicator: a "clock" on the ground, on the right side of the robot (away from the text
# and the table). Gray needle = requested turn; orange needle = where the torso points (measured),
# it turns green on arrival (error < 3°). Both point like the torso: 0° = forward (+x).
DIAL, LARGO_AGUJA = np.array([-0.05, -0.42]), 0.12
escena.disco([DIAL[0], DIAL[1], 0.002], LARGO_AGUJA + 0.02, color=(0.85, 0.85, 0.85, 1))
escena.caja([DIAL[0] + LARGO_AGUJA + 0.01, DIAL[1], 0.005], [0.02, 0.01, 0.004], (0.2, 0.2, 0.2, 1))   # 0° mark
id_aguja_ref = escena.caja([0, 0, 0.007], [LARGO_AGUJA, 0.02, 0.008], (0.3, 0.3, 0.3, 1))
id_aguja_med = escena.caja([0, 0, 0.013], [LARGO_AGUJA, 0.03, 0.01], vis.VERDE)

def mover_aguja(cuerpo, giro, z):
    """ The needle starts at the center of the indicator and points along 'giro' """
    escena.mover(cuerpo, [DIAL[0] + LARGO_AGUJA/2*np.cos(giro), DIAL[1] + LARGO_AGUJA/2*np.sin(giro), z], giro)

mover_aguja(id_aguja_ref, 0.0, 0.007)
mover_aguja(id_aguja_med, 0.0, 0.013)

# Each stage takes the references from their value at its start to their final value (minimum jerk in
# T seconds) and then holds them during "espera" seconds. What a stage does not mention returns to
# its rest value (hands at their initial position, pelvis at its height, waist without turn, head to
# the front).
#   manos: {"r": point, "l": point}       caja: (center, turn) if both hands hold the box
#   evaluar: hands whose error decides if the target was reached
ETAPAS = [
    dict(titulo="Initial posture", detalle="Standing, both feet fixed", T=1.0, espera=0.5),
    dict(titulo="1) Right hand -> red sphere", detalle="The head looks at the target",
         T=2.0, espera=1.0, manos={"r": ESFERA_1}, mirar=ESFERA_1, objeto=id_esfera1, evaluar="r"),
    dict(titulo="2) Left hand -> upper red sphere", detalle="The right hand gets ready in front of the chest",
         T=2.0, espera=1.0, manos={"l": ESFERA_2, "r": PECHO["r"]}, mirar=ESFERA_2, objeto=id_esfera2, evaluar="l"),
    dict(titulo="3) Take the box with both hands", detalle="Turns the waist to the pedestal; one hand on each side",
         T=2.5, espera=0.5, caja=(caja_inicio, GIRO_TOMA), cintura=GIRO_TOMA, mirar=caja_inicio, objeto=id_caja,
         evaluar="lr"),
    dict(titulo="4) Take the box to the table", detalle="Lifts it and turns the waist from left to right",
         T=5.0, espera=0.5, caja=(caja_girada, GIRO_CAJA), lleva_caja=True, apoyo="pedestal", cintura=GIRO_CAJA,
         mirar=caja_girada, objeto=id_caja, evaluar="lr"),
    dict(titulo="5) Squat and leave the box on the table", detalle=f"The pelvis goes down {100*BAJAR_PELVIS:.0f} cm",
         T=3.0, espera=1.0, caja=(caja_en_mesa, GIRO_CAJA), lleva_caja=True, apoyo="table", cintura=GIRO_CAJA,
         pelvis=z_pelvis0 - BAJAR_PELVIS, mirar=caja_en_mesa, objeto=id_caja, evaluar="lr"),
    dict(titulo="6) Release the box", detalle="The hands go back to the chest (without turning yet)",
         T=2.0, espera=0.3, manos=manos_pecho, cintura=GIRO_CAJA, mirar=caja_en_mesa),
    dict(titulo="7) Turn to the front", detalle="With the hands at the chest, the waist returns to 0 degrees",
         T=3.0, espera=0.3, manos=manos_pecho_frente),
    dict(titulo="8) Lower the arms", detalle="Returns to the initial posture",
         T=2.0, espera=1.0),
]

def valores_finales(et):
    """ Values of the references at the end of the stage """
    fin = dict(pelvis=et.get("pelvis", z_pelvis0), cintura=et.get("cintura", 0.0),
               mirar=et.get("mirar", MIRAR_FRENTE), caja=et.get("caja"))
    fin["manos"] = puntos_agarre(*et["caja"]) if "caja" in et else {s: et.get("manos", {}).get(s, manos0[s]) for s in "lr"}
    return fin


# %% =========================================================================
# 4. Control loop
# ============================================================================
escena.camara(*CAMARA)
ctl.colocar_de_pie(robot, pos0, quat0, qj0, KP_MOTOR)
bp, bq, qj = pos0.copy(), quat0.copy(), qj0.copy()     # internal model (reference)
actual = dict(pelvis=z_pelvis0, cintura=0.0, mirar=MIRAR_FRENTE, caja=(caja_inicio, GIRO_TOMA), manos=dict(manos0))
# Feet in the internal model: they follow the measured (x, y) position and yaw of each foot. With both
# feet on the ground the chain is closed: if a foot slides 1 mm and the legs insist on the original
# distance, the motors (very stiff position control) "fight" and the hip torque reaches its limit.
pies_obj = dict(pies_ref)
log = {k: [] for k in ["t", "etapa", "err", "com", "zmp", "pies", "tau", "q_cmd", "q_med", "holgura"]}
zmp_f = com0[:2].copy()                                 # measured ZMP, filtered (low-pass)
resumen = []
video = vis.iniciar_video(os.path.join(RESULTADOS, "parte2.mp4")) if GRABAR else None

escena.cartel("Part 2: whole-body control (HQP)", "Targets: red spheres and red box (they turn GREEN when reached)",
              "On the ground: support (green), CoM (blue) and ZMP (purple)", (0, 0, 0))
escena.esperar(3.0)
escena.capturar("start")

for i_et, et in enumerate(ETAPAS):
    ini, fin = actual, valores_finales(et)
    robot.update(robot.pin_q_from_state(bp, bq, qj))
    hombros = {s: robot.data.oMi[robot.model.getJointId(f"{s}_shoulder_pitch_joint")].translation.copy() for s in "lr"}
    holgura_min, choque = np.inf, None
    for k in range(int(round((et["T"] + et["espera"])/DT))):
        t = k*DT
        # ---- stage references (minimum jerk between start and end) ---------------
        z_p, dz_p = ctl.minimo_jerk(ini["pelvis"], fin["pelvis"], t, et["T"])
        yaw_c, _ = ctl.minimo_jerk(ini["cintura"], fin["cintura"], t, et["T"])
        mirar, _ = ctl.minimo_jerk(ini["mirar"], fin["mirar"], t, et["T"])
        if et.get("lleva_caja"):
            # The hands carry the box: their references come from the box trajectory
            c0, c1 = (ini["caja"][0], ini["caja"][1]), (fin["caja"][0], fin["caja"][1])
            agarre = lambda tt: puntos_agarre(ctl.minimo_jerk(c0[0], c1[0], tt, et["T"])[0],
                                              float(ctl.minimo_jerk(c0[1], c1[1], tt, et["T"])[0]))
            manos_ref, siguiente = agarre(t), agarre(t + DT)
            manos_vel = {s: (siguiente[s] - manos_ref[s])/DT for s in "lr"}
        else:
            # Each hand moves along an arc around its shoulder (like a real arm)
            mj = {s: ctl.arco_mano(ini["manos"][s], fin["manos"][s], hombros[s], t, et["T"]) for s in "lr"}
            manos_ref, manos_vel = {s: mj[s][0] for s in "lr"}, {s: mj[s][1] for s in "lr"}

        # ---- tasks on the internal model and HQP -----
        q = robot.pin_q_from_state(bp, bq, qj)
        robot.update(q)
        S = robot.S_world(q)
        J1, v1 = zip(*[ctl.tarea_pie(robot, PIES[s], q, S, pies_obj[s], K_PIES) for s in "lr"])
        J3, v3 = zip(*[ctl.tarea_posicion(robot, MANOS[s], q, S, manos_ref[s], manos_vel[s], K_MANO) for s in "lr"])
        J4a, v4a = ctl.tarea_altura(robot, "base_link", q, S, z_p, dz_p, K_CUERPO)
        # pelvis without roll or yaw; the pitch is free (the robot leans as needed to reach).
        # (fixing the pitch too leaves the legs without free DoF and the HQP oscillates)
        J4b, v4b = ctl.tarea_orientacion(robot, "base_link", q, S, np.eye(3), K_CUERPO, ejes=(0, 2))
        J4c, v4c = ctl.tarea_orientacion(robot, "waist_yaw_link", q, S, pin.utils.rpyToMatrix(0, 0, float(yaw_c)),
                                         K_CUERPO, ejes=(2,))
        tareas = [(np.vstack(J1), np.concatenate(v1)),                                     # T1 feet
                  ctl.tarea_com(robot, q, S, com0, np.zeros(3), K_COM, ejes=(0, 1)),        # T2 CoM
                  (np.vstack(J3), np.concatenate(v3)),                                     # T3 hands
                  (np.vstack([J4a, J4b, J4c]), np.r_[v4a, v4b, v4c]),                      # T4 body
                  ctl.tarea_mirar(robot, "head_pitch_link", q, S, mirar, K_MIRAR),          # T5 head
                  ctl.tarea_postura(robot, qj, qj0, K_POST)]                                # T6 posture
        nu = ctl.resolver_hqp(tareas, *ctl.limites(qj, q_min, q_max, dq_max))
        bp, bq, qj = robot.integrate_state(bp, bq, qj, nu, DT)

        # ---- motors and simulation ----
        for i in range(N_SUB):
            ctl.enviar_a_motores(robot, qj - (N_SUB - 1 - i)/N_SUB*DT*nu[6:], nu[6:], KP_MOTOR)
            p.stepSimulation()

        # ---- measurement on the simulated robot ----
        bpm, bqm, qjm, _ = robot.get_pybullet_state()
        qm = robot.pin_q_from_state(bpm, bqm, qjm)
        robot.update(qm)
        com_m, _ = robot.com(qm)
        manos_m = {s: robot.pose(f).translation.copy() for s, f in MANOS.items()}
        err = max((np.linalg.norm(manos_m[s] - fin["manos"][s]) for s in et.get("evaluar", "")), default=np.nan)
        desliz = max(np.linalg.norm(robot.pose(f).translation - pies_ref[s].translation) for s, f in PIES.items())
        for s, f in PIES.items():
            M = robot.pose(f)
            giro = np.arctan2(M.rotation[1, 0], M.rotation[0, 0]) - np.arctan2(pies_ref[s].rotation[1, 0], pies_ref[s].rotation[0, 0])
            pies_obj[s] = pin.SE3(pin.utils.rpyToMatrix(0, 0, giro) @ pies_ref[s].rotation,
                                  np.r_[M.translation[:2], pies_ref[s].translation[2]])
        zmp, _ = ctl.zmp_medido(robot)
        if zmp is not None:
            zmp_f = 0.8*zmp_f + 0.2*zmp
        tau = np.array([st[3] for st in p.getJointStates(robot.robot_id, robot.motor_ids)])
        for clave, valor in zip(log, [len(log["t"])*DT, i_et, err, com_m, zmp_f.copy(), desliz, tau, qj.copy(), qjm]):
            log[clave].append(valor)

        # ---- display ----------
        if et.get("lleva_caja"):                     # the box goes between the hands
            d = manos_m["l"] - manos_m["r"]
            escena.mover(id_caja, 0.5*(manos_m["l"] + manos_m["r"]), np.arctan2(-d[0], d[1]))
        # clearance to the furniture: the whole robot and the box it carries (except with the one it leaves
        # or rests on)
        h_paso = np.inf
        for n in MUEBLES:
            holgura, link = vis.Escena.distancia(robot.robot_id, id_mueble[n])
            parte = "-" if link is None else ("base_link" if link < 0 else p.getJointInfo(robot.robot_id, link)[12].decode())
            if et.get("lleva_caja") and n != et["apoyo"]:
                d_caja = vis.Escena.distancia(id_caja, id_mueble[n])[0]
                if d_caja < holgura:
                    holgura, parte = d_caja, "box"
            if holgura < holgura_min:
                holgura_min, choque = holgura, f"{parte} - {n}"
            escena.color(id_mueble[n], MUEBLES[n][3] if holgura > 0 else vis.ROJO)
            h_paso = min(h_paso, holgura)
        log["holgura"].append(h_paso)
        cumplido = err < TOL_OBJETIVO
        dentro = dentro_del_poligono(com_m[:2]) and dentro_del_poligono(zmp_f)
        escena.mover(id_com, [com_m[0], com_m[1], 0.006])
        escena.mover(id_zmp, [zmp_f[0], zmp_f[1], 0.006])
        # measured waist turn (relative to the world): pelvis heading + joint angle.
        # (the heading of the torso x axis does not work: its projection is distorted when leaning forward)
        giro_med = p.getEulerFromQuaternion(bqm)[2] + qjm[robot.idx["waist_yaw_joint"]]
        mover_aguja(id_aguja_ref, fin["cintura"], 0.007)
        mover_aguja(id_aguja_med, giro_med, 0.013)
        escena.color(id_aguja_med, vis.VERDE if abs(giro_med - fin["cintura"]) < np.deg2rad(3) else vis.NARANJA)
        escena.color(id_soporte, (0.15, 0.75, 0.2, 0.35) if dentro else (0.9, 0.1, 0.1, 0.5))
        if "objeto" in et:
            escena.color(et["objeto"], vis.VERDE if cumplido else vis.ROJO)
        if k % 5 == 0:
            escena.linea("com_vertical", com_m, [com_m[0], com_m[1], 0.006], (0.15, 0.35, 0.9), 2)
            escena.texto("com_txt", "CoM", [com_m[0] - 0.02, com_m[1] - 0.12, 0.03], (0.15, 0.35, 0.9), 1.1)
            escena.texto("zmp_txt", "ZMP", [zmp_f[0] - 0.02, zmp_f[1] + 0.06, 0.03], (0.55, 0.2, 0.8), 1.1)
            escena.texto("cintura_txt", f"waist turn: {np.rad2deg(giro_med):+4.0f} (requested {np.rad2deg(fin['cintura']):+.0f}) degrees",
                         [DIAL[0], DIAL[1] - 0.05, 0.06], (0.8, 0.4, 0), 1.1)
            estado = "" if np.isnan(err) else f"hand-target error: {100*err:4.1f} cm -> {'REACHED' if cumplido else 'on the way'}   |   "
            escena.cartel(et["titulo"], et["detalle"], estado + f"CoM and ZMP inside the support: {'YES' if dentro else 'NO'}",
                          (0, 0.55, 0) if cumplido else (0.1, 0.1, 0.6))
        escena.esperar(DT)

    escena.capturar(et["titulo"].split(" ->")[0][:32])
    resumen.append(dict(etapa=et["titulo"], err=err, com_dentro=dentro, desliz=desliz, holgura=holgura_min, choque=choque))
    actual = dict(fin)
    actual["manos"] = {s: manos_ref[s] for s in "lr"}
    if fin["caja"] is None:
        actual["caja"] = ini["caja"]

escena.cartel("Part 2 FINISHED", "Targets reached: " +
              f"{sum(r['err'] < TOL_OBJETIVO for r in resumen)} of {sum(not np.isnan(r['err']) for r in resumen)}", "",
              (0, 0.55, 0))
escena.esperar(3.0)
vis.detener_video(video)


# %% =========================================================================
# 5. Results
# ============================================================================
L = {k: np.array(v) for k, v in log.items()}
print("\n=== Results per stage (measured in the simulation, at the end of each stage) ===")
print(f"{'stage':48s} {'hand error [cm]':>16s} {'reached':>9s} {'CoM/ZMP inside':>15s} {'feet slip [mm]':>18s} "
      f"{'gap to furniture [cm]':>23s}  {'closest part'}")
for r in resumen:
    error = "-" if np.isnan(r["err"]) else f"{100*r['err']:.2f}"
    cumplido = "-" if np.isnan(r["err"]) else ("YES" if r["err"] < TOL_OBJETIVO else "NO")
    print(f"{r['etapa']:48s} {error:>16s} {cumplido:>9s} {'YES' if r['com_dentro'] else 'NO':>15s} {1e3*r['desliz']:>18.2f} {100*r['holgura']:>23.1f}  {r['choque']}")
ddq = np.diff(L["q_cmd"], 2, axis=0)/DT**2
k_dd, j_dd = np.unravel_index(np.abs(ddq).argmax(), ddq.shape)
print(f"\nMaximum joint acceleration of the references: {np.abs(ddq).max():.1f} rad/s^2 at {robot.joint_names[j_dd]} "
      f"at t = {L['t'][k_dd + 1]:.2f} s (smoothness of the motion)")
print(f"Maximum joint tracking error (reference vs measured): {np.abs(L['q_cmd'] - L['q_med']).max():.3f} rad")
k_tau, j_tau = np.unravel_index(np.abs(L["tau"]).argmax(), L["tau"].shape)
print(f"Maximum torque: {np.abs(L['tau']).max():.1f} Nm at {robot.joint_names[j_tau]} at t = {L['t'][k_tau]:.2f} s "
      f"(limit of that motor: {robot.tau_max[j_tau]:.1f} Nm)")

t = L["t"]

def margen(xy):
    """ Distance from a point to the edge of the support polygon [m]: > 0 inside, < 0 outside """
    return np.minimum.reduce([xy[:, 0] - x_lim[0], x_lim[1] - xy[:, 0], xy[:, 1] - y_lim[0], y_lim[1] - xy[:, 1]])

# Each plot answers one question; the reference line shows on which side the curve must be
fig, ax = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
ax[0].plot(t, 100*L["err"], "m", label="measured error")
ax[0].axhline(100*TOL_OBJETIVO, color="g", ls="--", label="tolerance: 2 cm")
ax[0].set_ylim(0, 40); ax[0].set_ylabel("[cm]")
ax[0].set_title("a) Does the hand reach the target?  The target is far when each stage starts; "
                "the curve must go below the green line", fontsize=10, loc="left")
ax[1].plot(t, 100*margen(L["com"][:, :2]), "C0", label="CoM")
ax[1].plot(t, 100*margen(L["zmp"]), color="purple", lw=0.8, label="ZMP")
ax[1].axhline(0, color="r", ls="--", label="support edge (it falls)")
ax[1].set_ylim(-1, 10); ax[1].set_ylabel("[cm]")
ax[1].set_title("b) Is it stable?  Distance from the CoM and the ZMP to the edge of the support polygon: "
                "it must be > 0", fontsize=10, loc="left")
ax[2].plot(t, 100*np.max(np.abs(L["tau"])/robot.tau_max, axis=1), "k", lw=0.8, label="most loaded motor")
ax[2].axhline(100, color="r", ls="--", label="maximum motor torque")
ax[2].set_ylim(0, 110); ax[2].set_ylabel("[%]")
ax[2].set_title("c) Can the motors hold?  Torque / maximum torque of the most loaded motor: "
                "it must be < 100 %", fontsize=10, loc="left")
ax[3].plot(t, 100*np.minimum(L["holgura"], 0.2), "C2", label="minimum distance")
ax[3].axhline(0, color="r", ls="--", label="contacto")
ax[3].set_ylim(-5, 20); ax[3].set_ylabel("[cm]"); ax[3].set_xlabel("t [s]")
ax[3].set_title("d) Does it go through the furniture?  Distance from the robot and the box to the pedestal and table: "
                "it must be > 0", fontsize=10, loc="left")
cambios = np.r_[0, np.where(np.diff(L["etapa"]))[0] + 1]
for a in ax:
    for c_ in cambios:
        a.axvline(t[c_], color="gray", lw=0.6)
    a.grid(True, alpha=0.4)
    a.legend(loc="upper right", fontsize=8)
for c_, et in zip(cambios[1:], ETAPAS[1:]):
    ax[0].text(t[c_] + 0.1, 36, et["titulo"][:2], fontsize=10)
fig.suptitle("Part 2: whole-body control (gray lines = stage change)")
fig.tight_layout()
fig.savefig(os.path.join(RESULTADOS, "parte2_resultados.png"), dpi=110)
escena.guardar_capturas(os.path.join(RESULTADOS, "parte2_capturas.png"), "Part 2: end of each stage")
print("Plots saved in the folder 'resultados'")
if USE_GUI:
    plt.show()
robot.desconectar()
