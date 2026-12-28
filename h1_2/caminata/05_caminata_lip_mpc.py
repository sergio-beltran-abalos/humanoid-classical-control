"""
Phase 4 (H1-2): dynamic walking with the Linear Inverted Pendulum (LIP), model predictive
control (MPC) and whole-body control with HQP. Basis for carrying boxes between tables.

Same structure as the Atom01 walk, class 07:
  Stage 1 - simplified model (LIP + MPC, section 7.1 of the notes):
      Known footsteps and single / double support times. The support region is the stance
      foot (single support) or the hull of both feet (double support). Every 50 ms the MPC
      solves (1.6 s horizon, input = CoM jerk):
          min 1/2|Z-Zref|²_Qz + 1/2|U|²_R   s.t.  predicted ZMP inside the support region
      Only the first jerk is applied (receding horizon).
  Stage 2 - whole body (HQP, class 06) on a Pinocchio reference model:
          double support:  Support (6D x 2) > CoM (xyz) > Pelvis > Ang. momentum > Posture
          single support:  Support (6D x 1) > CoM (xyz) > Swing foot (position) > Pelvis
                           > Swing foot (orientation) > Ang. momentum > Posture
      Swing foot: xy with sigma(s) = 10s³-15s⁴+6s⁵ and z = h sin²(pi s) (notes, 7.1).

Same as in the Atom01:
  - LIP state estimated with the measured CoM (BETA = 0.2), moved to the plan frame:
    delta = planned stance foot - measured stance foot (phases 5 and 6: without it the
    accumulated foot slip shifts the CoM with respect to the plan).
  - Reference ZMP moved inwards (towards the other foot).
Differences of the H1-2: 25.9 x 8.5 cm foot (Atom01 15.8 x 5.8), 67 kg, 0.8 m legs
-> longer and higher steps; ankle kp 0.3 (from the H1-2 Phase 2).

Settings specific to the H1-2:
  - Lateral ZMP margin of only 0.5 cm (1.2 cm in the Atom01). It caused almost all the
    falls: in single support the real CoM stays a few millimeters further inwards than the
    LIP one, and the estimation (BETA) pulls the LIP there. If the inner edge of the ZMP
    region is less than 1 cm from the reference ZMP, the MPC can no longer stop it: the LIP
    diverges towards the other foot (e^(omega t), omega = 3.35 1/s), the CoM passes over
    the stance foot and the ankle reaches its roll limit (±15° in the H1-2).
  - Slow steps: single support 1.0 s and double support 0.4 s. Faster (0.4-0.6 s), the legs
    (46 % of the mass) create a lot of angular momentum and the real CoP moves 4-8 cm away
    from the LIP ZMP; the ankle (60 Nm, CoP at most ~9 cm from the ankle) is not enough.
  - Centroidal angular momentum task (Kajita, "resolved momentum control"): L -> 0,
    weighted together with the arm and waist posture; the arms compensate the rotation
    caused by the swing leg. It improves the CoP margin (0.4 -> 0.6 cm).
  - If the MPC QP has no solution the previous plan is used, shifted (ProxQP returns huge
    jerks when infeasible, and the LIP diverged).
Robustness (10 steps of 12 cm): it finishes with ankle kp 0.3/0.5, ZMP inwards 1/1.5 cm, CoM
lowered 5/8 cm, with or without angular momentum, and with 14 steps of 10 cm.
It fails with BETA 0.15 and with 15 cm steps (after 7 steps).

Turning in place with steps (--giro, to turn with the box without twisting the waist):
  - Pairs of footsteps rotate both feet around the CoM projection: first the foot on the
    side of the turn opens the angle (20° by default), then the other one closes it.
    80° = 4 pairs = 8 steps (13.8 s). Footsteps = absolute poses {"pos", "R"} (PlanMarcha).
  - Swing foot: orientation along the geodesic R0 exp(sigma log(R0^T R1)), with its angular
    velocity as feedforward (foot orientation task).
  - Pelvis: yaw = mean of the stance and swing feet (double support: of both feet). Each hip
    then turns ~10° of the ±24.6° allowed by the H1-2 hip yaw. With the pelvis fixed
    (--pelvis-fija) it falls at the third step.
  - The CoM velocity is J_com @ [v_b, w_b, dqa], with the base in the world. If the matrix S
    is applied twice, the walk falls with the robot turned 20°.
  Robustness: 80°, -80°, 90° (22.5° per pair), 180° (18 steps), 15 and 25° per pair, without
  angular momentum, ankle kp 0.5 and turning around the midpoint of the ankles: all finish.

Usage (pibot environment, from this folder):
  python 05_caminata_lip_mpc.py
  python 05_caminata_lip_mpc.py --sin-gui --largo 0.10 --pasos 14
  python 05_caminata_lip_mpc.py --sin-momento      # without the angular momentum task
  python 05_caminata_lip_mpc.py --giro 80 --sufijo _giro80     # 80° turn to the left
  python 05_caminata_lip_mpc.py --giro -180 --giro-paso 22.5   # half turn to the right
"""
import argparse
import os
import time

import numpy as np
import pinocchio as pin
import pybullet as p

from humanoide import Robot, Pin, postura_nominal
from humanoide.config import CARPETA_PROYECTO, BASE_FRAME, SOLE_FRAMES
from humanoide.control import Task, Controlador, interpolate_vec
from humanoide.modelo import margen_en_poligono, rectangulo_pie
from humanoide.marcha import PlanMarcha
from humanoide.lip_mpc import MPCLIP, integrar_lip
from humanoide import visual as vis
from humanoide import graficas as gr

np.set_printoptions(precision=4, suppress=True)

SIM_DT = 0.002            # physics simulation step [s]
CONTROL_DT = 0.01         # controller period (HQP) [s]
N_SUBSTEPS = int(round(CONTROL_DT / SIM_DT))
G = 9.81

# HQP task gains
K_APOYO, K_COM, K_LIBRE, K_PELVIS, K_ORI_PIE, K_POSTURA = 5.0, 10.0, 10.0, 5.0, 5.0, 2.0

# Walking (default values; they can be changed from the command line)
BAJADA_COM = 0.05         # the CoM goes down (more knee bend) and then stays at constant height
ALTURA_PASO = 0.05        # maximum swing foot height [m]
LARGO_PASO = 0.12         # x distance between front and rear foot [m]
N_PASOS = 10              # the last step brings the feet together
T_INICIO, T_SS, T_DS, T_FINAL = 1.0, 1.0, 0.4, 2.0   # duration of the support phases [s]

# LIP MPC (class 07 notes, section 7.1)
MPC_DT, MPC_N = 0.05, 32  # period and number of intervals (1.6 s horizon)
Q_Z, Q_V, R_JERK = 1.0, 0.0, 1e-6
MARGEN_ZMP = (0.04, 0.005)  # foot reduced by 4 cm (length) and 0.5 cm (width) for the ZMP.
                            # With 1-2 cm of width the MPC cannot stop the CoM (see above)
# LIP state estimation from the robot (class 07: the reduced model state must be estimated
# with the robot sensors). Before each QP:
#     (x, xdot)_LIP <- (1 - BETA) (x, xdot)_LIP + BETA (x, xdot)_CoM measured
# BETA = 0 is open loop (pattern only): small details decide whether the robot falls.
# With BETA ≈ 0.2 the MPC replans from where the CoM really is; with 0.3 or more the
# feedback is too strong for the servo delay and it oscillates.
BETA_MPC = 0.2
BETA_V = 0.2
# Reference ZMP 1.5 cm inwards from the center of the stance foot: the CoM sways less
# (with 0 or 3 cm the H1-2 falls).
ZMP_ADENTRO = 0.015
FRACCION_VUELO = 1.0      # fraction of single support with the foot in the air
KP_TOBILLO = 0.3          # stiff ankles (H1-2 Phase 2): the ankle moves the CoP
CORREGIR_DERIVA = True    # measured CoM in the plan frame (foot shift, phases 5-6)
SUFIJO = ""

TAREAS = ("Support", "CoM", "Swing foot", "Pelvis", "Foot ori.", "Ang. momentum", "Posture")
DQ_MAX = 4.0              # maximum joint speed [rad/s]
NOMBRE_PIE = {"L": "left", "R": "right"}
COLOR_PIE = {"L": [0.55, 0.1, 0.7], "R": [0.0, 0.65, 0.8]}
VIOLETA = [0.6, 0.3, 0.9]
MORADO = [0.45, 0.0, 0.55]
CARPETA_RES = os.path.join(CARPETA_PROYECTO, "resultados")


NOMBRE_ETAPA = {"inicio": "start", "agacharse": "squat", "caminar": "walk", "subir": "rise",
                "final": "end"}


def lista_pasos(n, largo):
    """Alternating footsteps (right foot first); the last step brings the feet together."""
    return [("R" if k % 2 else "L", min(k, n - 1) * largo) for k in range(1, n + 1)]


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def yaw_de(R):
    return float(np.arctan2(R[1][0], R[0][0]))


def angulo_medio(a, b):
    """Mean of two angles (along the short side)."""
    return a + 0.5 * np.arctan2(np.sin(b - a), np.cos(b - a))


def lista_giro(pies0, giro, delta, centro=None):
    """
    Turn in place with steps: pairs of footsteps that rotate both feet around their midpoint.
    First the foot on the side of the turn moves (left if giro > 0) and opens the angle between
    the feet (delta); then the other foot closes it. Each footstep is an absolute pose
    {"pos", "R"}. delta < 24.6° (hip yaw limit of the H1-2); with the pelvis in the middle each
    hip turns ~delta/2.
    """
    c = 0.5 * (np.asarray(pies0["L"][0]) + np.asarray(pies0["R"][0]))
    if centro is not None:                    # e.g. the CoM projection
        c[:2] = np.asarray(centro)[:2]
    n = int(np.ceil(abs(giro) / delta - 1e-9))
    signo = np.sign(giro)
    orden = ("L", "R") if giro > 0 else ("R", "L")
    pasos = []
    for k in range(1, n + 1):
        a = signo * min(k * delta, abs(giro))
        Rz = rot_z(a)
        for f in orden:
            p0, R0 = np.asarray(pies0[f][0]), np.asarray(pies0[f][1])
            pasos.append((f, {"pos": c + Rz @ (p0 - c), "R": Rz @ R0}))
    return pasos


# ============================================================================
# Main program
# ============================================================================
def main():
    global MARGEN_ZMP, LARGO_PASO, ALTURA_PASO, T_SS, T_DS, N_PASOS, BAJADA_COM, KP_TOBILLO, BETA_MPC, \
        BETA_V, ZMP_ADENTRO, CORREGIR_DERIVA, SUFIJO
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-gui", action="store_true")
    ap.add_argument("--largo", type=float, default=LARGO_PASO, help="step length [m]")
    ap.add_argument("--altura", type=float, default=ALTURA_PASO, help="foot height [m]")
    ap.add_argument("--tss", type=float, default=T_SS, help="single support [s]")
    ap.add_argument("--tds", type=float, default=T_DS, help="double support [s]")
    ap.add_argument("--pasos", type=int, default=N_PASOS)
    ap.add_argument("--bajada", type=float, default=BAJADA_COM, help="how far the CoM goes down [m]")
    ap.add_argument("--kp-tobillo", type=float, default=KP_TOBILLO)
    ap.add_argument("--beta", type=float, default=BETA_MPC)
    ap.add_argument("--adentro", type=float, default=ZMP_ADENTRO)
    ap.add_argument("--sin-deriva", action="store_true", help="without delta correction")
    ap.add_argument("--sufijo", default="")
    ap.add_argument("--contacto", type=float, default=None,
                    help="foot-ground contact stiffness [N/m] (damping = k/100)")
    ap.add_argument("--kp-piernas", type=float, default=None, help="servo kp (legs)")
    ap.add_argument("--kd-piernas", type=float, default=None, help="servo kd (legs)")
    ap.add_argument("--sin-momento", action="store_true", help="without the angular momentum task")
    ap.add_argument("--margen", type=float, nargs="+", default=MARGEN_ZMP,
                    help="foot reduction for the MPC ZMP: length and width [m], or back, "
                         "forward and wide")
    ap.add_argument("--peso-momento", type=float, default=0.3,
                    help="weight of the angular momentum against the arm posture")
    ap.add_argument("--giro", type=float, default=0.0,
                    help="turn in place with steps [degrees, + = left] (0 = walk forward)")
    ap.add_argument("--giro-paso", type=float, default=20.0,
                    help="turn of each pair of steps [degrees] (hip: yaw ±24.6°)")
    ap.add_argument("--centro-giro", choices=("com", "tobillos"), default="com",
                    help="vertical axis of the turn: CoM projection or midpoint of the ankles")
    ap.add_argument("--pelvis-fija", action="store_true", help="the pelvis does not follow the turn")
    ap.add_argument("--yaw-inicial", type=float, default=0.0, help="(diagnostics) initial yaw [°]")
    args = ap.parse_args()
    LARGO_PASO, ALTURA_PASO, T_SS, T_DS = args.largo, args.altura, args.tss, args.tds
    N_PASOS, BAJADA_COM, KP_TOBILLO = args.pasos, args.bajada, args.kp_tobillo
    BETA_MPC = BETA_V = args.beta
    ZMP_ADENTRO, CORREGIR_DERIVA, SUFIJO = args.adentro, not args.sin_deriva, args.sufijo
    MARGEN_ZMP = tuple(args.margen)
    gui = not args.sin_gui

    # ------------------------------------------------------------ initialization
    robot = Robot(gui=gui, sim_dt=SIM_DT, kp_tobillo=KP_TOBILLO)
    if args.contacto is not None:
        for pie_id in robot.foot_link_ids.values():
            p.changeDynamics(robot.body_id, pie_id, contactStiffness=args.contacto,
                             contactDamping=args.contacto / 100, physicsClientId=robot.client)
    piernas = np.array([any(s in n for s in ("hip", "knee", "ankle"))
                        for n in robot.motor_names])
    tobillos = np.array(["ankle" in n for n in robot.motor_names])
    if args.kp_piernas is not None:
        robot.kp[piernas & ~tobillos] = args.kp_piernas
    if args.kd_piernas is not None:
        robot.kd[piernas] = args.kd_piernas
    modelo = Pin(robot.motor_names)        # reference model (inner loop)
    medido = Pin(robot.motor_names)        # model with the state measured in PyBullet
    qa0 = postura_nominal(robot.motor_names)
    if gui:
        p.resetDebugVisualizerCamera(3.0, -110, -18, [0.5, 0.0, 0.75],
                                     physicsClientId=robot.client)
    hud = vis.Overlay(robot.client, activo=gui, leyenda=(
        "Red: CoM   Green: LIP CoM   Purple: MPC ZMP (line = 1.6 s prediction)   "
        "Yellow: CoP   Blue: support polygon   Violet: planned footsteps"))

    modelo.update([0, 0, 0], [0, 0, 0, 1], qa0)
    z_planta = min(modelo.pose(f)[0][2] for f in SOLE_FRAMES.values())
    robot.set_initial([0, 0, -z_planta + 0.002],
                      p.getQuaternionFromEuler([0, 0, np.deg2rad(args.yaw_inicial)]), qa0)
    for _ in range(int(0.5 / SIM_DT)):           # settling
        robot.set_joints(qa0)
        robot.step()

    st = robot.get_state()
    modelo.update(st["xb"], st["quat_b"], qa0)   # reference = settled state
    pies0 = modelo.feet()
    com0 = modelo.com()[0]
    peso = modelo.mass * G
    z_suelo = 0.5 * (pies0["L"][0][2] + pies0["R"][0][2])
    com_abajo = com0 - [0, 0, BAJADA_COM]
    z_c = com_abajo[2] - z_suelo                  # pendulum height (LIP)
    omega = np.sqrt(G / z_c)
    print(f"Initial CoM: {com0}  |  z_c (LIP) = {z_c:.3f} m  |  omega = {omega:.2f} 1/s")

    # ------------------------------------------------------------ plan and MPC
    GIRO = np.deg2rad(args.giro)
    if GIRO != 0.0:
        pasos = lista_giro(pies0, GIRO, np.deg2rad(args.giro_paso),
                           centro=com_abajo if args.centro_giro == "com" else None)
        print(f"Turn in place of {args.giro:.0f}° in {len(pasos)} steps "
              f"({args.giro_paso:.0f}° per pair of steps)")
    else:
        pasos = lista_pasos(N_PASOS, LARGO_PASO)
    plan = PlanMarcha(pies0, pasos, T_INICIO, T_SS, T_DS, T_FINAL, ALTURA_PASO, MARGEN_ZMP,
                      zmp_adentro=ZMP_ADENTRO, fraccion_vuelo=FRACCION_VUELO)
    mpc = MPCLIP(z_c, MPC_DT, MPC_N, q_z=Q_Z, q_v=Q_V, r=R_JERK)
    n_mpc = int(round(MPC_DT / CONTROL_DT))

    # ------------------------------------------------------------ tasks
    tarea_apoyo = Task("Support", "soporte", K_APOYO).set_support(["L", "R"], pies0)
    tarea_com = Task("CoM", "com", K_COM, ejes="xyz").set_reference(com0)
    tarea_libre = Task("Swing foot", "posicion", K_LIBRE, frame=SOLE_FRAMES["R"])
    tarea_ori_pie = Task("Foot ori.", "orientacion", K_ORI_PIE, frame=SOLE_FRAMES["R"])
    tarea_pelvis = Task("Pelvis", "orientacion", K_PELVIS, frame=BASE_FRAME)
    R_pelvis0 = modelo.pose(BASE_FRAME)[1]
    tarea_pelvis.set_reference(R_pelvis0)
    # the pelvis follows the mean yaw of the feet (turn): reference = Rz(yaw - yaw0) R_pelvis0
    yaw_pies0 = angulo_medio(yaw_de(pies0["L"][1]), yaw_de(pies0["R"][1]))
    tarea_postura = Task("Posture", "postura", K_POSTURA).set_reference(qa0)

    ctrl = Controlador(modelo.nv, dt=CONTROL_DT)
    ctrl.add_limits(robot.q_min, robot.q_max, dq_max=np.full(len(qa0), DQ_MAX))
    # Centroidal angular momentum -> 0 (weighted) together with the arm and waist posture:
    # the arms and the waist compensate the angular momentum of the swing leg
    idx_bc = [i for i, n in enumerate(robot.motor_names)
              if any(s in n for s in ("shoulder", "elbow", "wrist", "torso"))]
    tarea_momento = Task("Ang. momentum", "momento", K_POSTURA, peso=args.peso_momento,
                         articulaciones=idx_bc).set_reference(qa0[idx_bc])
    tareas_base = [tarea_apoyo, tarea_com, tarea_pelvis] + ([] if args.sin_momento else [tarea_momento]) + [tarea_postura]
    for t in tareas_base:
        ctrl.add_task(t)

    # Stages: preparation -> walking (LIP + MPC) -> closing
    etapas = [("inicio", 1.0), ("agacharse", 1.5), ("caminar", plan.duracion),
              ("subir", 1.5), ("final", 1.0)]

    log = {k: [] for k in ["t", "etapa", "apoyo", "paso", "com", "com_des", "cop", "zmp_ref",
                           "zmp_plan", "jerk", "mpc_ms", "error_CoM_xy", "error_CoM_z",
                           "error_soporte", "error_pie_libre", "error_ori_pie", "margen_CoM",
                           "margen_CoP", "margen_ZMP", "roll", "pitch", "lock_max",
                           "joint_margin", "q_cmd_viol", "q_real_viol", "z_L", "z_R",
                           "z_des_L", "z_des_R", "fz_L", "fz_R", "xy_L", "xy_R", "tau_rel",
                           "vcom", "vcom_des", "qa_ref", "qa_med", "yaw", "yaw_L", "yaw_R"]
           + ["w_" + n for n in TAREAS]}
    predicciones = []         # (t, t_plan, predicted zmp, predicted com) of each MPC QP
    pisadas = []              # footsteps made: dict(foot, step, pose, target, fz)
    capturas = []
    t_global, caido = 0.0, False
    lip_x = lip_y = None
    jerk = np.zeros(2)
    i_seg_actual = -1
    sg = None

    for i_et, (etapa, T_et) in enumerate(etapas, start=1):
        print(f"[{i_et}/{len(etapas)}] {NOMBRE_ETAPA[etapa]}")
        N = int(round(T_et / CONTROL_DT))
        if etapa == "caminar":
            lip_x = np.array([com_abajo[0], 0.0, 0.0])
            lip_y = np.array([com_abajo[1], 0.0, 0.0])
            for f in "LR":
                hud.huella(f"plan_{f}0", rectangulo_pie(*pies0[f]), [0.6, 0.6, 0.6])
            for sgi in plan.segmentos:
                if sgi["tipo"] == "SS":
                    hud.huella(f"plan_{sgi['paso']}", rectangulo_pie(*sgi["destino"]), VIOLETA)
        elif etapa in ("inicio", "agacharse", "subir", "final"):
            codigo_apoyo = 0
            textos = {
                "inicio": ("Start: double support", "The HQP holds the CoM and the posture"),
                "agacharse": (f"Lower the CoM {100*BAJADA_COM:.0f} cm",
                              f"Height of the linear inverted pendulum: z_c = {100*z_c:.1f} cm"),
                "subir": ("Raise the CoM to the initial height", "End of the dynamic walk"),
                "final": ("FINISHED", f"{plan.n_pasos} dynamic steps (LIP + MPC) without falling"
                          + (f", turn of {args.giro:.0f} degrees" if GIRO else "")),
            }[etapa]
            col = vis.VERDE if etapa == "final" else vis.GRIS
            hud.texto(0, f"Phase 4 - {textos[0]}", col, 1.5)
            hud.texto(1, textos[1], vis.GRIS, 1.15)
            hud.texto(4, "HQP (class 06), priorities: " + "  >  ".join(
                f"{i+1}) {n}" for i, n in enumerate(ctrl.task_names())), vis.GRIS, 1.05)
            if etapa == "subir":
                com_ini_subir = np.r_[lip_x[0], lip_y[0], com_abajo[2]]
                com_fin = np.r_[lip_x[0], lip_y[0], com0[2]]

        for k in range(N):
            t0_wall = time.perf_counter()
            zmp_ref = zmp_plan = np.full(2, np.nan)
            pie_des = None
            # ---------------------------------------------------- 1. references
            if etapa == "inicio":
                com_des, dcom_des = com0, np.zeros(3)
            elif etapa == "agacharse":
                com_des, dcom_des = interpolate_vec(com0, com_abajo, k / (N - 1), T_et)
            elif etapa == "subir":
                com_des, dcom_des = interpolate_vec(com_ini_subir, com_fin, k / (N - 1), T_et)
            elif etapa == "final":
                com_des, dcom_des = com_fin, np.zeros(3)
            else:                                          # walk
                tp = k * CONTROL_DT
                i_seg = next(i for i, s in enumerate(plan.segmentos) if tp < s["t1"]) \
                    if tp < plan.duracion else len(plan.segmentos) - 1
                if i_seg != i_seg_actual:                  # support phase change
                    sg_ant = sg
                    sg = plan.segmentos[i_seg]
                    i_seg_actual = i_seg
                    if sg_ant is not None and sg_ant["tipo"] == "SS":
                        aterrizaje(sg_ant, plan, modelo, robot, hud, pisadas, fz_pie)
                    configurar_segmento(sg, plan, tarea_apoyo, tarea_libre, tarea_ori_pie,
                                        ctrl, hud)
                    codigo_apoyo = 0 if sg["tipo"] == "DS" else (1 if sg["apoyo"][0] == "L"
                                                                 else 2)
                # MPC: every MPC_DT the QP is solved with the current LIP state
                if k % n_mpc == 0:
                    if BETA_MPC > 0:          # LIP state estimated with the measured CoM
                        # Measured CoM in the plan frame: delta = planned stance foot
                        # - measured stance foot (corrects the accumulated slip)
                        delta = (np.mean([sg["plan"][f][0][:2] - pies[f][0][:2]
                                          for f in sg["apoyo"]], axis=0)
                                 if CORREGIR_DERIVA else np.zeros(2))
                        b = np.array([BETA_MPC, BETA_V])
                        lip_x[:2] += b * (np.r_[com[0] + delta[0], vcom[0]] - lip_x[:2])
                        lip_y[:2] += b * (np.r_[com[1] + delta[1], vcom[1]] - lip_y[:2])
                    ts = tp + MPC_DT * np.arange(1, MPC_N + 1)
                    zr = np.array([plan.zmp_ref(s) for s in ts])
                    regiones = [plan.region(s) for s in ts]
                    t_qp = time.perf_counter()
                    jerk = np.array(mpc.resolver(lip_x, lip_y, zr, np.zeros((MPC_N, 2)),
                                                 regiones))
                    mpc_ms = 1000 * (time.perf_counter() - t_qp)
                    if "SOLVED" not in mpc.ultimo["status"].upper():
                        print(f"   MPC QP without a solution at t = {t_global:.2f} s "
                              f"({mpc.ultimo['status']}): the previous plan is used")
                    predicciones.append((t_global, tp, mpc.ultimo["zmp"].copy(),
                                         mpc.ultimo["com"].copy(), zr))
                    hud.linea("prediccion", mpc.ultimo["zmp"], MORADO, ancho=3)
                lip_x = integrar_lip(lip_x, jerk[0], CONTROL_DT)
                lip_y = integrar_lip(lip_y, jerk[1], CONTROL_DT)
                com_des = np.r_[lip_x[0], lip_y[0], com_abajo[2]]
                dcom_des = np.r_[lip_x[1], lip_y[1], 0.0]
                zmp_plan = np.r_[lip_x[0] - z_c / G * lip_x[2], lip_y[0] - z_c / G * lip_y[2]]
                zmp_ref = plan.zmp_ref(tp)
                if sg["tipo"] == "SS":
                    # swing foot orientation along the geodesic (turn) + angular velocity
                    pos, vel, R_libre, w_libre = plan.pie_libre(tp, con_giro=True)
                    pie_des = (pos, R_libre)
                    tarea_libre.set_reference(pos, vel)
                    tarea_ori_pie.set_reference(R_libre, w_libre)
                    ya, yb = yaw_de(sg["plan"][sg["apoyo"][0]][1]), yaw_de(R_libre)
                    wz = 0.5 * w_libre[2]
                else:
                    ya, yb = yaw_de(sg["plan"]["L"][1]), yaw_de(sg["plan"]["R"][1])
                    wz = 0.0
                # pelvis: mean yaw of the stance and swing feet (or of both feet)
                if not args.pelvis_fija:
                    tarea_pelvis.set_reference(rot_z(angulo_medio(ya, yb) - yaw_pies0) @ R_pelvis0,
                                               [0.0, 0.0, wz])
            tarea_com.set_reference(com_des, dcom_des)

            # ---------------------------------------------------- 2. HQP + integration
            dq = ctrl.get_control(modelo)
            modelo.integrate(dq, CONTROL_DT)

            # ---------------------------------------------------- 3. servos and simulation
            robot.set_joints(modelo.qa, dq[6:])
            cop, fz, fz_pie = robot.step_medir(N_SUBSTEPS)

            # ---------------------------------------------------- 4. measurement and metrics
            st = robot.get_state()
            medido.update(st["xb"], st["quat_b"], st["qa"])
            com, J_com = medido.com()
            # J_com already uses the class dq convention (it includes S): do not use v_pin here
            # (applying S twice rotates the measured velocity with the yaw: facing +x, S = I and
            # it does not show, but when turning the LIP was estimated with a rotated velocity)
            vcom = J_com @ np.r_[st["vb"], st["wb"], st["dqa"]]
            pies = medido.feet()
            apoyo_plan = sg["apoyo"] if (etapa == "caminar") else ["L", "R"]
            en_piso = [f for f in "LR" if fz_pie[f] > 0.02 * peso] or apoyo_plan
            poligono = medido.support_polygon(en_piso)
            rpy = np.array(p.getEulerFromQuaternion(st["quat_b"].tolist()))
            margen_com = margen_en_poligono(com[:2], poligono)
            margen_cop = margen_en_poligono(cop, poligono) if cop is not None else np.nan
            margen_zmp = (margen_en_poligono(zmp_plan, medido.support_polygon(apoyo_plan))
                          if etapa == "caminar" else np.nan)
            # desired stance feet: those of the current segment (after walking, the final ones)
            plan_pies = sg["plan"] if sg is not None else pies0

            log["t"].append(t_global); log["etapa"].append(i_et)
            log["apoyo"].append(codigo_apoyo)
            log["paso"].append(sg["paso"] if etapa == "caminar" else 0)
            log["com"].append(com); log["com_des"].append(com_des)
            log["vcom"].append(vcom); log["vcom_des"].append(dcom_des)
            log["cop"].append(cop if cop is not None else [np.nan, np.nan])
            log["zmp_ref"].append(zmp_ref); log["zmp_plan"].append(zmp_plan)
            log["jerk"].append(jerk if etapa == "caminar" else [np.nan, np.nan])
            log["mpc_ms"].append(mpc_ms if (etapa == "caminar" and k % n_mpc == 0) else np.nan)
            log["error_CoM_xy"].append(np.linalg.norm(com[:2] - com_des[:2]))
            log["error_CoM_z"].append(abs(com[2] - com_des[2]))
            log["error_soporte"].append(max(np.linalg.norm(pies[f][0] - plan_pies[f][0])
                                            for f in apoyo_plan))
            libre = sg["libre"] if (etapa == "caminar" and pie_des is not None) else None
            log["error_pie_libre"].append(np.linalg.norm(pies[libre][0] - pie_des[0])
                                          if libre else np.nan)
            log["error_ori_pie"].append(np.linalg.norm(pin.log3(pies[libre][1] @ pie_des[1].T))
                                        if libre else np.nan)
            log["margen_CoM"].append(margen_com); log["margen_CoP"].append(margen_cop)
            log["margen_ZMP"].append(margen_zmp)
            log["roll"].append(rpy[0]); log["pitch"].append(rpy[1])
            log["yaw"].append(rpy[2])
            log["yaw_L"].append(yaw_de(pies["L"][1])); log["yaw_R"].append(yaw_de(pies["R"][1]))
            for n in TAREAS:
                log["w_" + n].append(ctrl.report[n]["norma_w"] if n in ctrl.report
                                     else np.nan)
            log["lock_max"].append(max(r["lock_error"] for r in ctrl.report.values()))
            log["joint_margin"].append(np.min(np.minimum(st["qa"] - robot.q_min,
                                                         robot.q_max - st["qa"])))
            log["q_cmd_viol"].append(max(0.0, np.max(robot.q_min - modelo.qa),
                                         np.max(modelo.qa - robot.q_max)))
            log["q_real_viol"].append(max(0.0, np.max(robot.q_min - st["qa"]),
                                          np.max(st["qa"] - robot.q_max)))
            for f in "LR":
                log["z_" + f].append(pies[f][0][2])
                log["xy_" + f].append(pies[f][0][:2])
                log["fz_" + f].append(fz_pie[f])
                log["z_des_" + f].append(pie_des[0][2] if libre == f else plan_pies[f][0][2])
            log["tau_rel"].append(np.abs(st["tau"]) / robot.tau_max)
            log["qa_ref"].append(modelo.qa.copy()); log["qa_med"].append(st["qa"].copy())
            t_global += CONTROL_DT

            # ---------------------------------------------------- 5. PyBullet
            robot.dibujar_soporte(poligono, com)
            hud.marcadores(com, com_des, cop)
            if etapa == "caminar":
                hud.punto("zmp", zmp_plan, MORADO)
            if k % 5 == 0:
                hud.traza("com", [com[0], com[1], 0.003], vis.ROJO)
                if etapa == "caminar":
                    hud.traza("zmp", [zmp_plan[0], zmp_plan[1], 0.002], MORADO)
                if libre:
                    hud.traza(f"pie_{libre}{sg['paso']}", pies[libre][0], COLOR_PIE[libre])
            if k % 10 == 0:
                hud.refrescar()
                hud.texto(2, f"t = {t_global:4.1f} s   CoM xy error = "
                             f"{100*log['error_CoM_xy'][-1]:.2f} cm   "
                          + (f"ZMP plan - CoM = {100*np.linalg.norm(zmp_plan - com_des[:2]):.1f}"
                             f" cm   MPC QP: {mpc_ms:.1f} ms" if etapa == "caminar" else ""),
                          vis.AZUL, 1.15)
                color_bal = vis.VERDE if margen_cop > 0.005 else (
                    vis.NARANJA if margen_cop > 0 else vis.ROJO)
                hud.texto(3, f"{gr.NOMBRE_APOYO[codigo_apoyo].capitalize()}:  CoP margin = "
                             f"{100*margen_cop:.1f} cm   planned ZMP margin = "
                             f"{100*margen_zmp:.1f} cm   CoM margin = {100*margen_com:.1f} cm"
                             f"   weight L/R = {100*fz_pie['L']/peso:.0f}% / "
                             f"{100*fz_pie['R']/peso:.0f}%", color_bal, 1.15)
                hud.texto(5, "Slacks w (0 = achieved): " + "   ".join(
                    f"{n} {ctrl.report[n]['norma_w']:.0e}" for n in ctrl.task_names())
                    + f"   lock {log['lock_max'][-1]:.0e}", vis.GRIS, 1.05)

            if st["xb"][2] < 0.6 or np.any(np.abs(rpy[:2]) > np.deg2rad(40)):
                print(f"Possible fall at t = {t_global:.2f} s! The sequence stops.")
                hud.texto(0, "FALL DETECTED", vis.ROJO, 1.6)
                caido = True
                break
            if gui:
                time.sleep(max(0.0, CONTROL_DT - (time.perf_counter() - t0_wall)))
            # snapshots in the middle of some single supports and at the end of each stage
            if etapa == "caminar" and sg["tipo"] == "SS" and \
                    abs(tp - 0.5 * (sg["t0"] + sg["t1"])) < CONTROL_DT / 2 and sg["paso"] in (1, 2, 4, 6, 8):
                capturas.append((f"step {sg['paso']} ({NOMBRE_PIE[sg['libre']]} foot in the air)"
                                 f"  t={t_global:.1f} s", captura(robot, com, gui)))
        if caido:
            break
        if etapa in ("inicio", "final"):
            capturas.append((f"{etapa}  t={t_global:.1f} s", captura(robot, com, gui)))

    # ------------------------------------------------------------ results
    for k in log:
        log[k] = np.asarray(log[k], dtype=float)
    os.makedirs(CARPETA_RES, exist_ok=True)
    np.savez(os.path.join(CARPETA_RES, f"fase4_log{SUFIJO}.npz"), motor_names=robot.motor_names,
             q_min=robot.q_min, q_max=robot.q_max, z_c=z_c, **log)
    imprimir_resumen(log, caido, plan, ctrl, mpc, pisadas, z_c, peso, robot.motor_names)
    rutas = graficas(log, plan, predicciones, pisadas, capturas, pies0, z_c, peso, mostrar=gui)
    print("Plots saved in:", CARPETA_RES)
    for r in rutas:
        print("   ", os.path.basename(r))

    if gui:
        import matplotlib.pyplot as plt
        print("\nClose the plot windows and then the PyBullet window to finish.")
        plt.show()
        try:
            while p.isConnected(robot.client):
                robot.set_joints(modelo.qa)
                robot.step(N_SUBSTEPS)
                hud.refrescar()
                time.sleep(CONTROL_DT)
        except p.error:
            pass
    robot.close()


def captura(robot, com, gui):
    return vis.capturar(robot.client, objetivo=(com[0], 0, 0.75), distancia=2.6, yaw=-115,
                        pitch=-12, gui=gui)


def configurar_segmento(sg, plan, tarea_apoyo, tarea_libre, tarea_ori_pie, ctrl, hud):
    """Support phase change: stance feet, swing foot task and texts."""
    tarea_apoyo.set_support(sg["apoyo"], sg["plan"])
    n = plan.n_pasos
    if sg["tipo"] == "SS":
        f = sg["libre"]
        s = sg["apoyo"][0]
        tarea_libre.frame = tarea_ori_pie.frame = SOLE_FRAMES[f]
        if "Swing foot" not in ctrl.task_names():
            ctrl.add_task(tarea_libre, index=2)          # below the CoM
            ctrl.add_task(tarea_ori_pie, index=4)        # below the pelvis
        titulo = f"Step {sg['paso']}/{n}: single support on the {NOMBRE_PIE[s]} foot"
        giro = np.rad2deg(yaw_de(sg["destino"][1]) - yaw_de(sg["plan"][f][1]))
        mov = (f"turns {giro:+.0f} degrees" if abs(giro) > 0.5 else
               f"advances {100*(sg['destino'][0][0]-sg['plan'][f][0][0]):.0f} cm")
        texto = (f"The {NOMBRE_PIE[f]} foot {mov} in {plan.t_ss:.1f} s. The MPC keeps the ZMP "
                 f"inside the {NOMBRE_PIE[s]} foot; the CoM does NOT need to be over it")
        color = COLOR_PIE[s]
        hud.huella("destino", rectangulo_pie(*sg["destino"]), VIOLETA, ancho=4)
    else:
        if "Swing foot" in ctrl.task_names():
            ctrl.remove_task("Swing foot")
            ctrl.remove_task("Foot ori.")
        if sg["paso"] == 0:
            titulo, texto = ("Start of the walk: double support",
                             "The MPC moves the ZMP to the left foot; for that the CoM first "
                             "accelerates to that side")
        elif sg["paso"] == n:
            titulo, texto = "Last double support: the ZMP returns to the center", \
                "The MPC stops the CoM between the feet"
        else:
            titulo, texto = (f"Step {sg['paso']}/{n}: double support",
                             "The ZMP moves from one foot to the other (region = hull of both feet)")
        color = vis.GRIS
    hud.texto(0, "Phase 4 (LIP + MPC) - " + titulo, color, 1.5)
    hud.texto(1, texto, vis.GRIS, 1.15)
    hud.texto(4, "HQP (class 06), priorities: " + "  >  ".join(
        f"{i+1}) {nm}" for i, nm in enumerate(ctrl.task_names())), vis.GRIS, 1.05)


def aterrizaje(sg, plan, modelo, robot, hud, pisadas, fz_pie):
    """The swing foot touched the ground: its pose (reference model) is the new support."""
    f = sg["libre"]
    pose = modelo.pose(SOLE_FRAMES[f])
    for sgi in plan.segmentos:
        if sgi["t0"] >= sg["t1"] - 1e-9:
            sgi["plan"][f] = (pose[0].copy(), pose[1].copy())
    pisadas.append(dict(pie=f, paso=sg["paso"], pose=pose, destino=sg["destino"],
                        fz=fz_pie[f]))
    hud.borrar_huella("destino")
    hud.borrar_huella(f"plan_{sg['paso']}")
    hud.huella(f"pisada_{sg['paso']}", rectangulo_pie(*pose), COLOR_PIE[f], ancho=3)


# ============================================================================
# Summary and plots
# ============================================================================
def imprimir_resumen(log, caido, plan, ctrl, mpc, pisadas, z_c, peso, nombres=None):
    cam = log["etapa"] == 3
    simple = log["apoyo"] > 0
    zmp_med = gr.zmp_lip(log["t"], log["com"])
    print("\n" + "=" * 72)
    print("RESULTS - Phase 4: dynamic walking with LIP + MPC and HQP")
    print("=" * 72)
    print(f"Full sequence (no fall)                 : {'yes' if not caido else 'NO'}")
    avance = log["com"][-1, 0] - log["com"][0, 0]
    t_cam = CONTROL_DT * cam.sum()
    print(f"Steps / CoM advance / walking time      : {len(pisadas)} / {100*avance:.1f} cm / "
          f"{t_cam:.1f} s  (mean speed {100*avance/max(t_cam, 1e-9):.1f} cm/s)")
    g = lambda a: np.rad2deg(np.arctan2(np.sin(a), np.cos(a)))
    print(f"Final yaw: pelvis / left foot / right foot: {g(log['yaw'][-1]):.1f}° / "
          f"{g(log['yaw_L'][-1]):.1f}° / {g(log['yaw_R'][-1]):.1f}°")
    print(f"Footsteps: load at touchdown (%weight): "
          f"{', '.join('%.0f' % (100 * d['fz'] / peso) for d in pisadas)}")
    print("-- LIP MPC (class 07) --")
    print(f"MPC QP: mean / max time : {np.nanmean(log['mpc_ms']):.1f} / "
          f"{np.nanmax(log['mpc_ms']):.1f} ms   failures: {mpc.fallos}")
    print(f"Min planned ZMP margin (real foot)      : {100*np.nanmin(log['margen_ZMP'][cam]):.2f} cm")
    e_zmp = np.linalg.norm(log["zmp_plan"] - log["zmp_ref"], axis=1)
    print(f"Max |planned ZMP - reference ZMP|       : {100*np.nanmax(e_zmp[cam]):.2f} cm")
    d = np.linalg.norm(log["zmp_plan"] - log["com_des"][:, :2], axis=1)
    print(f"Max |planned ZMP - planned CoM|         : {100*np.nanmax(d[cam]):.2f} cm "
          f"(dynamic term; in a static walk it would be ≈ 0)")
    print("-- Tracking on the robot --")
    print(f"Max CoM xy error (CoM task)             : {100*log['error_CoM_xy'].max():.2f} cm")
    print(f"Max stance foot error (Support task)    : {1000*log['error_soporte'].max():.2f} mm")
    print(f"Max swing foot error (Swing foot)       : "
          f"{1000*np.nanmax(log['error_pie_libre']):.1f} mm")
    print(f"Max pelvis tilt (roll / pitch)          : {np.rad2deg(np.abs(log['roll']).max()):.2f}"
          f"° / {np.rad2deg(np.abs(log['pitch']).max()):.2f}°")
    for n in TAREAS:
        print(f"Max slack w_{n:<10s} : {np.nanmax(log['w_' + n]):.2e}")
    print(f"Max HQP lock error                      : {log['lock_max'].max():.1e}")
    print("-- Balance (class 07) --")
    m_cop = gr.filtrar(log["margen_CoP"])
    print(f"Min filtered CoP margin (all / single)  : {100*np.nanmin(m_cop):.2f} / "
          f"{100*np.nanmin(m_cop[simple]):.2f} cm   (raw CoP at the edge: "
          f"{100*np.mean(log['margen_CoP'][simple] < 0.003):.0f}% of single support)")
    print(f"Min CoM margin (single support)         : {100*np.nanmin(log['margen_CoM'][simple]):.2f}"
          f" cm  (negative = CoM outside the foot: normal in dynamic walking)")
    e_zm = np.linalg.norm(zmp_med - log["zmp_plan"], axis=1)
    print(f"|measured ZMP - planned ZMP| mean / max : {100*np.nanmean(e_zm[cam]):.2f} / "
          f"{100*np.nanmax(e_zm[cam]):.2f} cm")
    print("-- Joints --")
    print(f"Min joint margin                        : {np.rad2deg(log['joint_margin'].min()):.1f}°")
    sat = (log["tau_rel"] > 0.95).any(axis=1)
    print(f"Max torque relative to the limit        : {100*log['tau_rel'].max():.0f}%  "
          f"(> 95% during {100*sat.mean():.2f}% of the time)")
    if nombres is not None:
        filt = gr.filtrar(log["tau_rel"], int(round(0.1 / CONTROL_DT)))
        print("   joint                      inst. peak / 0.1 s mean / time > 95%")
        for j in np.argsort(-filt.max(0))[:6]:
            print(f"   {nombres[j]:26s} {100*log['tau_rel'][:, j].max():5.0f}% / "
                  f"{100*filt[:, j].max():5.0f}% / {100*(log['tau_rel'][:, j] > 0.95).mean():4.1f}%")
        print("   (hip roll: holds the trunk sideways in single support; ankle pitch: "
              "60 Nm = CoP at ~9 cm from the ankle)")
    print(f"HQP numerical failures                  : {getattr(ctrl, 'fallos', 0)} "
          f"{getattr(ctrl, 'fallos_por_tarea', '')}")
    print("=" * 72)


def graficas(log, plan, predicciones, pisadas, capturas, pies0, z_c, peso, mostrar):
    plt = gr.preparar_matplotlib(mostrar)
    t, apoyo = log["t"], log["apoyo"]
    cam = log["etapa"] == 3
    t_ini = t[cam][0] if cam.any() else 0.0
    rutas = []
    C = gr.COLORES
    col_pie = {"L": C["pie_L"], "R": C["pie_R"]}
    C_ZMP, C_REF = "tab:purple", "k"
    omega = np.sqrt(G / z_c)
    cop_f = gr.filtrar(log["cop"], 9)

    def sombrear(axs):
        for i, ax in enumerate(axs):
            gr.sombrear_apoyo(ax, t, apoyo, etiquetas=(i == 0))

    # Support region used by the MPC (reduced feet) at each instant of the walk
    cotas = np.full((len(t), 4), np.nan)              # x_min, x_max, y_min, y_max
    for i in np.where(cam)[0]:
        reg = plan.region(t[i] - t_ini)
        cotas[i] = [reg[:, 0].min(), reg[:, 0].max(), reg[:, 1].min(), reg[:, 1].max()]

    # 1. Top view --------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 5.2))
    for f in "LR":
        r = gr.rectangulo_cerrado(rectangulo_pie(*pies0[f]))
        ax.plot(r[:, 0], r[:, 1], "--", color="0.6", lw=1)
    for sg in plan.segmentos:
        if sg["tipo"] == "SS":
            r = gr.rectangulo_cerrado(rectangulo_pie(*sg["destino"]))
            ax.plot(r[:, 0], r[:, 1], ":", color="tab:purple", lw=1)
    for d in pisadas:
        r = gr.rectangulo_cerrado(rectangulo_pie(*d["pose"]))
        ax.fill(r[:, 0], r[:, 1], color=col_pie[d["pie"]], alpha=0.25)
        ax.plot(r[:, 0], r[:, 1], color=col_pie[d["pie"]], lw=1.8)
        c = r[:4].mean(0)
        ax.text(c[0], c[1], str(d["paso"]), ha="center", va="center", fontsize=10,
                weight="bold", color=col_pie[d["pie"]])
    ax.plot(log["zmp_ref"][:, 0], log["zmp_ref"][:, 1], "--", color=C_REF, lw=1,
            label="reference ZMP (stance foot, 1.5 cm inwards)")
    ax.plot(log["zmp_plan"][:, 0], log["zmp_plan"][:, 1], color=C_ZMP, lw=1.5,
            label="ZMP planned by the MPC")
    ax.plot(log["com_des"][:, 0], log["com_des"][:, 1], "--", color=C["com_des"],
            label="LIP CoM (desired)")
    ax.plot(log["com"][:, 0], log["com"][:, 1], color=C["com"], label="measured CoM")
    ax.plot(cop_f[cam, 0], cop_f[cam, 1], color=C["cop"], lw=0.8, alpha=0.8,
            label="measured CoP (filtered)")
    ax.plot([], [], color=col_pie["L"], lw=2, label="left footsteps")
    ax.plot([], [], color=col_pie["R"], lw=2, label="right footsteps")
    ax.plot([], [], ":", color="tab:purple", label="planned footsteps")
    ax.set_aspect("equal")
    ax.set_xlabel("x [m] (forward)"); ax.set_ylabel("y [m]")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    ax.set_title("Top view: the ZMP jumps from foot to foot and the CoM passes between the feet "
                 "(not over them)")
    fig.tight_layout()
    rutas.append(gr.guardar(fig, CARPETA_RES, f"fase4_1_vista_superior{SUFIJO}.png"))

    # 2. LIP + MPC: ZMP and CoM over time -----------------------------------------
    zmp_med = gr.zmp_lip(t, log["com"])
    fig, axs = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for i, (ax, eje) in enumerate(zip(axs[:2], "xy")):
        ax.fill_between(t, cotas[:, 2 * i], cotas[:, 2 * i + 1], color="0.85",
                        label="MPC support region (reduced feet)")
        ax.plot(t, log["zmp_ref"][:, i], "--", color=C_REF, lw=1, label="reference ZMP")
        ax.plot(t, log["zmp_plan"][:, i], color=C_ZMP, lw=1.6, label="planned ZMP (MPC)")
        ax.plot(t, log["com_des"][:, i], "--", color=C["com_des"], label="LIP CoM")
        ax.plot(t, log["com"][:, i], color=C["com"], label="measured CoM")
        ax.plot(t, cop_f[:, i], color=C["cop"], lw=0.9, label="measured CoP (filtered)")
        ax.set_ylabel(f"{eje} [m]"); ax.legend(loc="upper left", ncol=3, fontsize=7)
    axs[0].set_title(r"LIP + MPC (class 07, 7.1): the QP chooses the jerk so that the ZMP "
                     r"$x_z = x_{cm} - \frac{z_c}{g}\ddot x_{cm}$ stays in the support region",
                     pad=16)
    d_plan = np.linalg.norm(log["zmp_plan"] - log["com_des"][:, :2], axis=1)
    axs[2].plot(t, 100 * d_plan, color=C_ZMP, label="|ZMP − CoM| planned (LIP)")
    axs[2].plot(t, 100 * np.linalg.norm(zmp_med - log["com"][:, :2], axis=1), color="0.5",
                lw=0.8, label="|ZMP − CoM| measured (from the measured CoM)")
    axs[2].set_ylabel("[cm]"); axs[2].set_xlabel("time [s]")
    axs[2].legend(loc="upper left", fontsize=8)
    axs[2].set_title("Dynamic term (z_c/g)·acceleration: in a static walk it would be ≈ 0; here it is what "
                     "allows the CoM NOT to be over the foot", fontsize=9)
    sombrear(axs); gr.leyenda_apoyo(fig)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    rutas.append(gr.guardar(fig, CARPETA_RES, f"fase4_2_lip_mpc{SUFIJO}.png"))

    # 3. Receding horizon of the MPC ----------------------------------------------
    if predicciones:
        tps = np.array([pr[1] for pr in predicciones])
        ss = [sg for sg in plan.segmentos if sg["tipo"] == "SS"]
        instantes = [0.0, ss[min(1, len(ss) - 1)]["t0"] + 0.05,
                     ss[min(4, len(ss) - 1)]["t1"] + 0.1]
        fig, axs = plt.subplots(2, 3, figsize=(14, 7), sharey="row")
        for j, ti in enumerate(instantes):
            tg, tp, zp, cp, zr = predicciones[int(np.argmin(np.abs(tps - ti)))]
            th = tp + MPC_DT * np.arange(1, MPC_N + 1)
            regs = [plan.region(s) for s in th]
            for i, eje in enumerate("xy"):
                ax = axs[i, j]
                lo = [r[:, i].min() for r in regs]
                hi = [r[:, i].max() for r in regs]
                ax.fill_between(th, lo, hi, color="0.85", step="mid",
                                label="planned support region")
                ax.plot(th, zr[:, i], "--", color=C_REF, lw=1, label="reference ZMP")
                ax.plot(th, zp[:, i], "o-", ms=3, color=C_ZMP, label="predicted ZMP")
                ax.plot(th, cp[:, i], "o-", ms=3, color=C["com_des"], label="predicted CoM")
                sel = cam & (t - t_ini >= tp) & (t - t_ini <= th[-1])
                ax.plot(t[sel] - t_ini, log["com"][sel, i], color=C["com"], lw=1,
                        label="measured CoM (what happened)")
                ax.axvline(tp, color="k", lw=0.8)
                ax.set_ylabel(f"{eje} [m]")
                if i == 1:
                    ax.set_xlabel("time since the start of the walk [s]")
            axs[0, j].set_title(f"QP solved at t = {tp:.2f} s (horizon {MPC_N*MPC_DT:.1f} s)",
                                fontsize=10)
        axs[0, 0].legend(loc="upper left", fontsize=7)
        fig.suptitle("Receding horizon MPC: at each instant the ZMP and CoM are predicted "
                     f"{MPC_N} intervals ahead and only the first jerk is applied")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        rutas.append(gr.guardar(fig, CARPETA_RES, f"fase4_3_horizonte_mpc{SUFIJO}.png"))

    # 4. Feet ---------------------------------------------------------------------
    fig, axs = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for f in "LR":
        axs[0].plot(t, 100 * log["z_des_" + f], "--", color=col_pie[f], lw=1,
                    label=f"{NOMBRE_PIE[f]} foot, desired")
        axs[0].plot(t, 100 * log["z_" + f], color=col_pie[f], label=f"{NOMBRE_PIE[f]} foot, measured")
    axs[0].set_ylabel("sole height [cm]"); axs[0].legend(loc="upper right", ncol=2)
    axs[0].set_title(r"Feet: $z = z_{ground} + h\,\sin^2(\pi s)$ (notes 7.1), load sharing and "
                     "contacts", pad=16)
    for f in "LR":
        axs[1].plot(t, 100 * gr.filtrar(log["fz_" + f], 5) / peso, color=col_pie[f],
                    label=f"normal force, {NOMBRE_PIE[f]} foot")
    axs[1].set_ylabel("% of weight"); axs[1].legend(loc="upper right", ncol=2)
    for j, f in enumerate("LR"):
        en_contacto = log["fz_" + f] > 0.02 * peso
        axs[2].fill_between(t, j - 0.35, j + 0.35, where=en_contacto, color=col_pie[f],
                            step="mid", label=f"{NOMBRE_PIE[f]} foot in contact")
    axs[2].set_yticks([0, 1]); axs[2].set_yticklabels(["left foot", "right foot"])
    axs[2].set_ylim(-0.6, 1.6); axs[2].set_xlabel("time [s]"); axs[2].set_ylabel("contacto")
    sombrear(axs); gr.leyenda_apoyo(fig)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    rutas.append(gr.guardar(fig, CARPETA_RES, f"fase4_4_pies{SUFIJO}.png"))

    # 5. HQP tasks ------------------------------------------------------------------
    fig, axs = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    axs[0].plot(t, 100 * log["error_CoM_xy"], label=r"CoM: $\|x_{cm,xy}-x_{cm,xy,d}\|$ [cm]")
    axs[0].plot(t, 100 * log["error_CoM_z"], label=r"CoM: $|z_{cm}-z_{cm,d}|$ [cm]")
    axs[0].plot(t, 100 * log["error_pie_libre"], color="tab:purple",
                label="swing foot: position error [cm]")
    axs[0].set_ylabel("error [cm]"); axs[0].legend(loc="upper right", fontsize=7)
    axs[0].set_title("HQP tasks (class 06): errors measured on the robot and optimal slacks",
                     pad=16)
    axs[1].plot(t, 1000 * log["error_soporte"], color="k", label="stance feet (task 1)")
    axs[1].set_ylabel("support error [mm]"); axs[1].legend(loc="upper right")
    for n in TAREAS:
        axs[2].plot(t, log["w_" + n], label=f"$w$ {n}")
    axs[2].set_yscale("symlog", linthresh=1e-6)
    axs[2].set_ylabel(r"slack $\|w_i^*\|$")
    axs[2].legend(loc="upper right", ncol=6, fontsize=7)
    axs[3].semilogy(t, np.maximum(log["lock_max"], 1e-14), color="tab:gray")
    axs[3].set_ylabel(r"$\|J_i\dot q-(\dot e_i^*-w_i^*)\|$"); axs[3].set_xlabel("time [s]")
    sombrear(axs); gr.leyenda_apoyo(fig)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    rutas.append(gr.guardar(fig, CARPETA_RES, f"fase4_5_tareas_hqp{SUFIJO}.png"))

    # 6. Dynamic balance --------------------------------------------------------------
    fig, axs = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
    axs[0].plot(t, 100 * log["margen_ZMP"], color=C_ZMP, label="planned ZMP margin")
    axs[0].plot(t, 100 * gr.filtrar(log["margen_CoP"]), color=C["cop"],
                label="measured CoP margin (filtered)")
    axs[0].plot(t, 100 * log["margen_CoM"], color=C["com"], lw=1,
                label="CoM margin (can be < 0)")
    axs[0].axhline(0, color="k", lw=1, ls="--")
    axs[0].set_ylabel("margin [cm]"); axs[0].legend(loc="lower right", fontsize=8)
    axs[0].set_title("Dynamic balance: the criterion is the ZMP/CoP inside the support "
                     "polygon, not the CoM", pad=16)
    dcm_plan = log["com_des"][:, :2] + log["vcom_des"][:, :2] / omega
    dcm_med = log["com"][:, :2] + gr.filtrar(log["vcom"][:, :2], 5) / omega
    axs[1].plot(t, dcm_plan[:, 1], "--", color=C["com_des"], label=r"LIP DCM $\xi$")
    axs[1].plot(t, dcm_med[:, 1], color=C["com"], label=r"measured DCM $\xi = c + \dot c/\omega$")
    axs[1].plot(t, log["zmp_plan"][:, 1], color=C_ZMP, lw=1, label="planned ZMP")
    axs[1].set_ylabel("y [m]"); axs[1].legend(loc="upper right", fontsize=8, ncol=3)
    axs[1].set_title(r"Divergent component (DCM, class 07 sec. 4): "
                     r"$\dot\xi = \omega(\xi - x_z)$, the ZMP 'pushes' it back",
                     fontsize=9)
    axs[2].plot(t, np.rad2deg(log["roll"]), label="roll")
    axs[2].plot(t, np.rad2deg(log["pitch"]), label="pitch")
    axs[2].set_ylabel("pelvis [°]"); axs[2].legend(loc="upper right")
    axs[3].plot(t, log["mpc_ms"], ".", ms=3, color="tab:brown", label="MPC QP time")
    axs[3].axhline(1000 * MPC_DT, color="k", ls="--", lw=1,
                   label=f"MPC period ({1000*MPC_DT:.0f} ms)")
    axs[3].set_ylabel("[ms]"); axs[3].legend(loc="upper right"); axs[3].set_xlabel("time [s]")
    sombrear(axs); gr.leyenda_apoyo(fig)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    rutas.append(gr.guardar(fig, CARPETA_RES, f"fase4_6_balance{SUFIJO}.png"))

    # 7. Snapshots --------------------------------------------------------------------
    if capturas:
        cols = 4
        filas = int(np.ceil(len(capturas) / cols))
        fig, axs = plt.subplots(filas, cols, figsize=(3.4 * cols, 2.8 * filas))
        for ax in np.ravel(axs):
            ax.axis("off")
        for ax, (titulo, img) in zip(np.ravel(axs), capturas):
            ax.imshow(img); ax.set_title(titulo, fontsize=8)
        fig.suptitle("Phase 4: dynamic walking (LIP + MPC)")
        fig.tight_layout()
        rutas.append(gr.guardar(fig, CARPETA_RES, f"fase4_7_capturas{SUFIJO}.png"))
    return rutas


if __name__ == "__main__":
    main()
