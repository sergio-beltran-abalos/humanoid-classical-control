"""
Phase 4: dynamic walking with the Linear Inverted Pendulum (LIP), model predictive control
(MPC) and whole-body control with HQP.

Two stages (class 07, integration in a control system):
  Stage 1 - simplified model (LIP + MPC, section 7.1 of the notes):
      Footsteps and single / double support times are planned. The support region is the
      stance foot (single support) or the hull of both feet (double support), and the
      reference ZMP goes to the center of the stance foot. Every 50 ms the MPC solves
      (1.6 s horizon, input = CoM jerk):
          min 1/2|Z-Zref|²_Qz + 1/2|U|²_R   s.t.  predicted ZMP inside the support region
      Only the first jerk is applied (receding horizon) and the LIP gives the CoM path.
      The initial state of each QP mixes the LIP with the measured CoM of the robot.
  Stage 2 - whole body (HQP, class 06): as in Phase 3, on a Pinocchio reference model
      integrated with dq. Tasks from highest to lowest priority:
          double support:  Support (6D x 2) > CoM (xyz) > Pelvis > Posture
          single support:  Support (6D x 1) > CoM (xyz) > Swing foot (position) > Pelvis
                           > Swing foot (orientation) > Posture
      The CoM follows the LIP path (position + velocity feedforward) and the swing foot
      follows x,y with sigma(s) = 10s³-15s⁴+6s⁵ and z = h sin²(pi s) (notes, 7.1).

Difference with Phase 3 (static walking): there the CoM had to stay over the stance foot
and the motion was slow (ZMP ≈ CoM). Here the balance criterion is the ZMP:
    ZMP = CoM - (z_c/g) * CoM acceleration
The CoM does not need to be over the foot: it speeds up and slows down so that the ZMP
stays inside. Each step takes 1 s instead of ~6 s and the CoM sways less.

Settings that were needed:
  - LIP state estimation with the measured CoM (BETA_MPC = 0.2): with the pattern alone
    (open loop) the error between the LIP and the robot builds up step after step and
    small details decide whether it falls. With 0.3 or more it oscillates.
  - Stiff ankles (kp 0.25, works from 0.15 to 0.6): the ankle torque sets the CoP.
    Phase 3 was the opposite (soft ankles, kp 0.1).
  - Reference ZMP 1 cm inwards from the foot center: less lateral sway and more margin at
    the outer edge.
Robustness: it finishes the walk with other values of T_SS (0.6/0.8 s), T_DS (0.2/0.4 s),
LARGO_PASO (4/8 cm), ALTURA_PASO (2.5/4 cm), ankle kp (0.15-0.6), BETA (0.15-0.25),
horizon (1.6/2.0 s) and with 14 or 20 steps. It fails with a 1.2 s horizon (it does not
see the next step) and with the other joints much stiffer (kp 0.4).

In PyBullet:
  - Top: current step, explanation, live metrics, HQP hierarchy and slacks.
  - Red sphere + line: measured CoM. Green: LIP CoM (desired). Yellow: measured CoP.
    Purple: ZMP planned by the MPC. Purple line on the ground: ZMP predicted over the
    horizon (1.6 s ahead). Blue: support polygon.
  - Violet rectangles: planned footsteps. Colored footprints: footsteps made.

Usage (pibot environment):
  python 05_caminata_lip_mpc.py
  python 05_caminata_lip_mpc.py --sin-gui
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

# Walking
BAJADA_COM = 0.02         # the CoM goes down (more knee bend) and then stays at constant height
ALTURA_PASO = 0.03        # maximum swing foot height [m]
LARGO_PASO = 0.06         # x distance between front and rear foot [m]
N_PASOS = 8               # the last step brings the feet together
T_INICIO, T_SS, T_DS, T_FINAL = 1.0, 0.7, 0.3, 2.0   # duration of the support phases [s]

# LIP MPC (class 07 notes, section 7.1)
MPC_DT, MPC_N = 0.05, 32  # period and number of intervals (1.6 s horizon)
Q_Z, Q_V, R_JERK = 1.0, 0.0, 1e-6
MARGEN_ZMP = (0.02, 0.012)  # the ZMP is limited to the foot reduced by 2 cm (length) and 1.2 cm (width)
# LIP state estimation from the robot (class 07: the reduced model state must be estimated
# with the robot sensors). Before each QP:
#     (x, xdot)_LIP <- (1 - BETA) (x, xdot)_LIP + BETA (x, xdot)_CoM measured
# BETA = 0 is open loop (pattern only): small details decide whether the robot falls.
# With BETA ≈ 0.2 the MPC replans from where the CoM really is; with 0.3 or more the
# feedback is too strong for the servo delay and it oscillates.
BETA_MPC = 0.2
BETA_V = 0.2
# Reference ZMP 1 cm inwards from the center of the stance foot: the CoM sways less and
# there is more margin at the outer edge of the foot, which is where the robot used to fall.
ZMP_ADENTRO = 0.01
FRACCION_VUELO = 1.0      # fraction of single support with the foot in the air
KP_TOBILLO = 0.25         # stiff ankles: the ankle torque is what moves the CoP

TAREAS = ("Support", "CoM", "Swing foot", "Pelvis", "Foot ori.", "Posture")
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


# ============================================================================
# Main program
# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-gui", action="store_true")
    args = ap.parse_args()
    gui = not args.sin_gui

    # ------------------------------------------------------------ initialization
    robot = Robot(gui=gui, sim_dt=SIM_DT, kp_tobillo=KP_TOBILLO)
    modelo = Pin(robot.motor_names)        # reference model (inner loop)
    medido = Pin(robot.motor_names)        # model with the state measured in PyBullet
    qa0 = postura_nominal(robot.motor_names)
    if gui:
        p.resetDebugVisualizerCamera(1.8, -110, -22, [0.2, 0.0, 0.40],
                                     physicsClientId=robot.client)
    hud = vis.Overlay(robot.client, activo=gui, leyenda=(
        "Red: CoM   Green: LIP CoM   Purple: MPC ZMP (line = 1.6 s prediction)   "
        "Yellow: CoP   Blue: support polygon   Violet: planned footsteps"))

    modelo.update([0, 0, 0], [0, 0, 0, 1], qa0)
    z_planta = min(modelo.pose(f)[0][2] for f in SOLE_FRAMES.values())
    robot.set_initial([0, 0, -z_planta + 0.002], [0, 0, 0, 1], qa0)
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
    tarea_pelvis.set_reference(modelo.pose(BASE_FRAME)[1])
    tarea_postura = Task("Posture", "postura", K_POSTURA).set_reference(qa0)

    ctrl = Controlador(modelo.nv, dt=CONTROL_DT)
    ctrl.add_limits(robot.q_min, robot.q_max, dq_max=np.full(len(qa0), DQ_MAX))
    for t in (tarea_apoyo, tarea_com, tarea_pelvis, tarea_postura):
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
                           "vcom", "vcom_des"]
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
                "final": ("FINISHED", f"{N_PASOS} dynamic steps (LIP + MPC) without falling"),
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
                        b = np.array([BETA_MPC, BETA_V])
                        lip_x[:2] += b * (np.r_[com[0], vcom[0]] - lip_x[:2])
                        lip_y[:2] += b * (np.r_[com[1], vcom[1]] - lip_y[:2])
                    ts = tp + MPC_DT * np.arange(1, MPC_N + 1)
                    zr = np.array([plan.zmp_ref(s) for s in ts])
                    regiones = [plan.region(s) for s in ts]
                    t_qp = time.perf_counter()
                    jerk = np.array(mpc.resolver(lip_x, lip_y, zr, np.zeros((MPC_N, 2)),
                                                 regiones))
                    mpc_ms = 1000 * (time.perf_counter() - t_qp)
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
                    pos, vel, R0 = plan.pie_libre(tp)
                    pie_des = (pos, R0)
                    tarea_libre.set_reference(pos, vel)
                    tarea_ori_pie.set_reference(R0)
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
            # get_state already gives vb in world axes, as J_com expects: do not use v_pin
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

            if st["xb"][2] < 0.4 or np.any(np.abs(rpy[:2]) > np.deg2rad(40)):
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
    np.savez(os.path.join(CARPETA_RES, "fase4_log.npz"), motor_names=robot.motor_names,
             q_min=robot.q_min, q_max=robot.q_max, z_c=z_c, **log)
    imprimir_resumen(log, caido, plan, ctrl, mpc, pisadas, z_c, peso)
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
    return vis.capturar(robot.client, objetivo=(com[0], 0, 0.42), distancia=1.6, yaw=-115,
                        pitch=-15, gui=gui)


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
        texto = (f"The {NOMBRE_PIE[f]} foot advances {100*(sg['destino'][0][0]-sg['plan'][f][0][0]):.0f}"
                 f" cm in {plan.t_ss:.1f} s. The MPC keeps the ZMP inside the stance foot ( "
                 f"{NOMBRE_PIE[s]}); the CoM does NOT need to be over it")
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
def imprimir_resumen(log, caido, plan, ctrl, mpc, pisadas, z_c, peso):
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
          f"(dynamic term; in Phase 3 it was ≈ 0)")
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
          f"(> 95% during {100*sat.mean():.2f}% of the time: footstep impacts)")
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
            label="reference ZMP (stance foot, 1 cm inwards)")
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
                 "(not over them, unlike Phase 3)")
    fig.tight_layout()
    rutas.append(gr.guardar(fig, CARPETA_RES, "fase4_1_vista_superior.png"))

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
    axs[2].set_title("Dynamic term (z_c/g)·acceleration: in Phase 3 it was ≈ 0; here it is what "
                     "allows the CoM NOT to be over the foot", fontsize=9)
    sombrear(axs); gr.leyenda_apoyo(fig)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    rutas.append(gr.guardar(fig, CARPETA_RES, "fase4_2_lip_mpc.png"))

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
        rutas.append(gr.guardar(fig, CARPETA_RES, "fase4_3_horizonte_mpc.png"))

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
    rutas.append(gr.guardar(fig, CARPETA_RES, "fase4_4_pies.png"))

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
    rutas.append(gr.guardar(fig, CARPETA_RES, "fase4_5_tareas_hqp.png"))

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
    rutas.append(gr.guardar(fig, CARPETA_RES, "fase4_6_balance.png"))

    # 7. Comparison with Phase 3 (static) -----------------------------------------
    ruta3 = os.path.join(CARPETA_RES, "fase3_log.npz")
    if os.path.exists(ruta3):
        d3 = np.load(ruta3)
        fig, axs = plt.subplots(1, 2, figsize=(14, 4.8))
        for d, nombre, col in ((d3, "Phase 3: static", "tab:blue"),
                               ({k: log[k] for k in log}, "Phase 4: LIP + MPC", "tab:red")):
            sel = d["apoyo"] >= 0
            axs[0].plot(d["com"][sel, 0], d["com"][sel, 1], color=col, label=nombre)
            axs[1].plot(d["t"] - d["t"][0], d["com"][:, 0] - d["com"][0, 0], color=col,
                        label=nombre)
        axs[0].set_aspect("equal"); axs[0].set_xlabel("x [m]"); axs[0].set_ylabel("y [m]")
        axs[0].set_title("CoM path: in the static walk it goes from foot to foot; in the dynamic one it "
                         "sways less", fontsize=9)
        axs[0].legend()
        axs[1].set_xlabel("time [s]"); axs[1].set_ylabel("CoM advance [m]")
        axs[1].set_title("Advance over time", fontsize=9); axs[1].legend()
        fig.suptitle("Static walking (CoM over the foot) vs dynamic walking (ZMP inside the foot)")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        rutas.append(gr.guardar(fig, CARPETA_RES, "fase4_7_estatica_vs_dinamica.png"))

    # 8. Snapshots --------------------------------------------------------------------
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
        rutas.append(gr.guardar(fig, CARPETA_RES, "fase4_8_capturas.png"))
    return rutas


if __name__ == "__main__":
    main()
