"""
Phase 3: static walking with hierarchical kinematic control (HQP).

Idea (class 07, balance measures): in static walking the robot moves so slowly that
accelerations are negligible. The ZMP then matches the CoM projection, and the robot is
balanced if the projected CoM stays inside the support polygon at all times. So each
step has four parts:

  a) Double support: move the CoM over the center of the foot that stays on the ground.
  b) Lift the swing foot (single support: the polygon is only the stance foot).
  c) Move the swing foot through the air to the planned footstep.
  d) Put the swing foot down. Double support again, and the next step starts.

Task hierarchy (class 06), highest to lowest priority:
  double support:  1) Support (6D x 2) > 2) CoM (xyz) > 3) Pelvis > 4) Posture
  single support:  1) Support (6D x 1) > 2) CoM (xyz) > 3) Swing foot (position)
                   > 4) Pelvis > 5) Swing foot (orientation) > 6) Posture
The swing foot goes below the CoM: if they conflict, balance comes first.
Its orientation is separate and lower: when the rear foot lifts, its ankle reaches the
joint limit (-34°). The HQP then gives up some foot orientation (it tilts, as in toe-off)
instead of moving the pelvis or the CoM. With a single 6D task the robot fell there.

Control: like the inner loop of Phase 2 (03_equilibrio_hqp.py). The HQP is solved on a
Pinocchio reference model integrated with dq, and its angles (and dq) go to the servos.
Differences with Phase 2 (all tested):
  - No outer CoM loop: in single support the foot is only 5.8 cm wide and the CoM
    correction (integral or proportional) excites a lateral sway that tips the robot over.
    To move the CoM to one side the CoP must first go to the other
    (ZMP = CoM - z/g * acceleration), and it is already near the edge.
  - Compliant ankles (lower kp in humanoide/robot.py): the foot adapts to the ground
    instead of pushing the CoP against its edge.
  - Landing by contact: if the foot does not carry at least 10% of the weight at the end
    of the descent, it keeps going down slowly; that pose becomes the new support.
Robustness: the 4 steps also finish with other values of T_PESO (2.1 and 2.4 s),
ALTURA_PASO (3.5 and 4.5 cm), BAJADA_COM (1.5 and 2.5 cm) and T_AVANZAR (1.5 s).

In PyBullet:
  - Top: step and part of the step, explanation, live metrics, support type,
    current HQP hierarchy and slacks.
  - Red sphere + line: measured CoM. Green: desired CoM. Yellow: measured CoP.
  - Blue: support polygon (changes between double and single support).
  - Violet rectangle: planned footstep. Colored footprints: footsteps already made
    (purple = left foot, light blue = right). Traces: CoM and swing foot.

Usage (pibot environment):
  python 04_paso_estatico.py
  python 04_paso_estatico.py --sin-gui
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
from humanoide import visual as vis
from humanoide import graficas as gr

np.set_printoptions(precision=4, suppress=True)

SIM_DT = 0.002            # physics simulation step [s]
CONTROL_DT = 0.01         # controller period [s]
N_SUBSTEPS = int(round(CONTROL_DT / SIM_DT))
G = 9.81

# HQP task gains
K_APOYO, K_COM, K_LIBRE, K_PELVIS, K_ORI_PIE, K_POSTURA = 5.0, 10.0, 10.0, 5.0, 5.0, 2.0

# Walking parameters
BAJADA_COM = 0.02         # the CoM goes down a little: more knee bend = more reach
ALTURA_PASO = 0.04        # swing foot height [m]
OFF_X = 0.025             # sole center relative to the ankle (foot from x=-5.4 to 10.4 cm)
# Planned footsteps: (swing foot, x advance of that foot from its initial position)
PASOS = [("R", 0.08), ("L", 0.16), ("R", 0.24), ("L", 0.24)]
T_PESO, T_LEVANTAR, T_AVANZAR, T_APOYAR, T_CARGAR = 2.0, 0.8, 1.2, 1.5, 0.5
# Landing by contact: if the foot is not loaded when the trajectory ends, it keeps going
# down at V_CONTACTO until it carries FZ_CONTACTO of the weight (at most T_CONTACTO_MAX)
V_CONTACTO, FZ_CONTACTO, T_CONTACTO_MAX = 0.01, 0.10, 2.0

TAREAS = ("Support", "CoM", "Swing foot", "Pelvis", "Foot ori.", "Posture")
DQ_MAX = 3.0              # maximum joint speed [rad/s] (avoids sudden motions)
NOMBRE_PIE = {"L": "left", "R": "right"}
COLOR_PIE = {"L": [0.55, 0.1, 0.7], "R": [0.0, 0.65, 0.8]}
VIOLETA = [0.6, 0.3, 0.9]
CARPETA_RES = os.path.join(CARPETA_PROYECTO, "resultados")


# ============================================================================
# Walking plan
# ============================================================================
def centro_pie(pos, R):
    """Sole center (on the ground) from the pose of the sole frame."""
    return np.asarray(pos) + np.asarray(R) @ [OFF_X, 0.0, 0.0]


def construir_fases(com0, pies0):
    """
    List of phases. Each one: name, label (plots), title and text (PyBullet),
    color, T, apoyo (feet on the ground), libre (foot in the air or None), plan
    (desired foot poses), destino (footstep of the swing foot) and
    ref(s, T) -> (com_des, dcom_des, pie_des (pos, R) or None, dpie_des (6,) or None).
    """
    plan = {f: (pies0[f][0].copy(), pies0[f][1].copy()) for f in "LR"}
    z_com = com0[2] - BAJADA_COM
    F = []

    def fase(nombre, etiqueta, titulo, texto, color, T, ref, apoyo=("L", "R"), libre=None,
             destino=None, paso=0):
        F.append(dict(nombre=nombre, etiqueta=etiqueta, titulo=titulo, texto=texto,
                      color=color, T=T, ref=ref, apoyo=list(apoyo), libre=libre,
                      destino=destino, paso=paso,
                      plan={f: (v[0].copy(), v[1].copy()) for f, v in plan.items()}))

    def mover_com(a, b):
        return lambda s, T: (*interpolate_vec(a, b, s, T), None, None)

    def quieto(a):
        return lambda s, T: (a, np.zeros(3), None, None)

    def mover_pie(com, a, b, R):
        def ref(s, T):
            if s > 1.0:          # landing by contact: keep going down slowly
                te = (s - 1.0) * T
                return (com, np.zeros(3), (b - [0, 0, V_CONTACTO * te], R),
                        np.r_[0.0, 0.0, -V_CONTACTO, 0.0, 0.0, 0.0])
            pos, vel = interpolate_vec(a, b, s, T)
            return com, np.zeros(3), (pos, R), np.r_[vel, 0.0, 0.0, 0.0]
        return ref

    GR, AZ, VE = vis.GRIS, vis.AZUL, vis.VERDE
    fase("inicio", "start", "Start: double support", "The HQP holds the CoM and the posture",
         GR, 1.0, quieto(com0))
    com_abajo = com0 - [0, 0, BAJADA_COM]
    fase("agacharse", "squat", f"Lower the CoM {100*BAJADA_COM:.0f} cm",
         "More knee bend: the leg reaches farther", AZ, 1.5,
         mover_com(com0, com_abajo))
    com_actual = com_abajo

    n = len(PASOS)
    for k, (f, avance) in enumerate(PASOS, start=1):
        s = "L" if f == "R" else "R"
        col = COLOR_PIE[s]
        # a) CoM over the stance foot (double support)
        com_obj = np.r_[centro_pie(*plan[s])[:2], z_com]
        fase(f"peso_{k}", f"S{k} CoM->{NOMBRE_PIE[s]}",
             f"Step {k}/{n} (a): CoM over the {NOMBRE_PIE[s]} foot",
             f"Double support. The CoM moves to the center of the {NOMBRE_PIE[s]} foot before lifting "
             f"the {NOMBRE_PIE[f]} foot", col, T_PESO, mover_com(com_actual, com_obj), paso=k)
        com_actual = com_obj

        p0, R0 = plan[f]
        p1 = p0.copy()
        p1[0] = pies0[f][0][0] + avance
        a0, a1 = p0 + [0, 0, ALTURA_PASO], p1 + [0, 0, ALTURA_PASO]
        destino = (p1, R0)
        comun = dict(apoyo=[s], libre=f, destino=destino, paso=k)
        # b), c), d) single support
        fase(f"levantar_{k}", f"S{k} lift", f"Step {k}/{n} (b): lift the "
             f"{NOMBRE_PIE[f]} foot {100*ALTURA_PASO:.0f} cm",
             f"Single support: the support polygon is only the {NOMBRE_PIE[s]} foot", col,
             T_LEVANTAR, mover_pie(com_obj, p0, a0, R0), **comun)
        fase(f"avanzar_{k}", f"S{k} forward", f"Step {k}/{n} (c): advance the "
             f"{NOMBRE_PIE[f]} foot {100*(p1[0]-p0[0]):.0f} cm",
             "Task 3 (swing foot) follows the trajectory; the CoM (task 2) does not move", col,
             T_AVANZAR, mover_pie(com_obj, a0, a1, R0), **comun)
        fase(f"apoyar_{k}", f"S{k} down", f"Step {k}/{n} (d): put the "
             f"{NOMBRE_PIE[f]} foot down at the planned footstep",
             "On contact the foot moves to task 1 (support): double support again", col,
             T_APOYAR, mover_pie(com_obj, a1, p1, R0), **comun)
        plan[f] = (p1, R0)
        if T_CARGAR > 0:
            fase(f"cargar_{k}", f"S{k} load", f"Step {k}/{n}: double support",
                 "Both feet on the ground before moving the CoM", col, T_CARGAR,
                 quieto(com_obj), paso=k)

    # Closing: CoM to the center of the feet and back to the initial height
    medio = 0.5 * (centro_pie(*plan["L"]) + centro_pie(*plan["R"]))
    com_medio = np.r_[medio[:2], z_com]
    fase("centro", "CoM->center", "CoM to the center of both feet",
         "Double support with the feet together again", GR, T_PESO,
         mover_com(com_actual, com_medio))
    com_fin = np.r_[medio[:2], com0[2]]
    fase("subir", "rise", "Raise the CoM to the initial height", "End of the static walk",
         AZ, 1.5, mover_com(com_medio, com_fin))
    fase("final", "end", "FINISHED",
         f"{n} static steps without falling; total advance {100*PASOS[-1][1]:.0f} cm", VE, 1.0,
         quieto(com_fin))
    return F


# ============================================================================
# Main program
# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-gui", action="store_true")
    args = ap.parse_args()
    gui = not args.sin_gui

    # ------------------------------------------------------------ initialization
    robot = Robot(gui=gui, sim_dt=SIM_DT)
    modelo = Pin(robot.motor_names)        # reference model (inner loop)
    medido = Pin(robot.motor_names)        # model with the state measured in PyBullet
    qa0 = postura_nominal(robot.motor_names)
    if gui:
        p.resetDebugVisualizerCamera(1.6, -115, -20, [0.12, 0.0, 0.42],
                                     physicsClientId=robot.client)
    hud = vis.Overlay(robot.client, activo=gui, leyenda=(
        "Red: CoM   Green: desired CoM   Yellow: CoP   Blue: support polygon   "
        "Violet: planned footstep   Footprints: purple = left foot, light blue = right"))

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
    print(f"Initial CoM: {com0}  |  foot L: {pies0['L'][0]}  |  foot R: {pies0['R'][0]}")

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

    # ------------------------------------------------------------ control loop
    fases = construir_fases(com0, pies0)
    log = {k: [] for k in ["t", "fase", "apoyo", "com", "com_des", "cop",
                           "error_CoM_xy", "error_CoM_z", "error_soporte", "error_pie_libre",
                           "margen_CoM", "margen_CoP", "roll", "pitch", "lock_max",
                           "joint_margin", "q_cmd_viol", "q_real_viol", "z_L", "z_R",
                           "z_des_L", "z_des_R", "fz_L", "fz_R", "xy_L", "xy_R",
                           "qa", "qa_cmd", "tau_rel", "error_ori_pie", "incl_L", "incl_R"]
           + ["w_" + n for n in TAREAS]}
    vistas, capturas = {}, []
    t_global, caido = 0.0, False
    n_huella = 0
    descensos = []            # extra descent of each footstep until contact is detected [mm]

    for i_fase, F in enumerate(fases, start=1):
        print(f"[{i_fase:2d}/{len(fases)}] {F['titulo']}")
        # --- Phase change: stance feet, swing foot task and hierarchy
        tarea_apoyo.set_support(F["apoyo"], F["plan"])
        if F["libre"] is not None:
            tarea_libre.frame = tarea_ori_pie.frame = SOLE_FRAMES[F["libre"]]
            if "Swing foot" not in ctrl.task_names():
                ctrl.add_task(tarea_libre, index=2)          # below the CoM
                ctrl.add_task(tarea_ori_pie, index=4)        # below the pelvis
        elif "Swing foot" in ctrl.task_names():
            ctrl.remove_task("Swing foot")
            ctrl.remove_task("Foot ori.")
        codigo_apoyo = 0 if len(F["apoyo"]) == 2 else (1 if F["apoyo"][0] == "L" else 2)

        jerarquia = "  >  ".join(f"{i+1}) {n}" for i, n in enumerate(ctrl.task_names()))
        hud.texto(0, f"Phase 3 - {i_fase}/{len(fases)}: {F['titulo']}", F["color"], 1.5)
        hud.texto(1, F["texto"], vis.GRIS, 1.15)
        hud.texto(4, "HQP (class 06), priorities: " + jerarquia, vis.GRIS, 1.05)
        if F["destino"] is not None and F["nombre"].startswith("levantar"):
            hud.huella("destino", rectangulo_pie(*F["destino"]), VIOLETA, ancho=3)

        N = int(round(F["T"] / CONTROL_DT))
        aterrizar = F["nombre"].startswith("apoyar")
        N_max = N + (int(T_CONTACTO_MAX / CONTROL_DT) if aterrizar else 0)
        for k in range(N_max):
            if k >= N and (not aterrizar or fz_pie[F["libre"]] > FZ_CONTACTO * peso):
                break
            t0 = time.perf_counter()

            # 1. Phase references
            com_des, dcom_des, pie_des, dpie_des = F["ref"](k / max(N - 1, 1), F["T"])
            if k == N:
                print(f"     the foot is not loaded: it keeps going down until contact")
            tarea_com.set_reference(com_des, dcom_des)
            if pie_des is not None:
                tarea_libre.set_reference(pie_des[0], dpie_des[:3])
                tarea_ori_pie.set_reference(pie_des[1], dpie_des[3:])

            # 2. HQP on the reference model and kinematic integration
            dq = ctrl.get_control(modelo)
            modelo.integrate(dq, CONTROL_DT)

            # 3. Servos and simulation
            robot.set_joints(modelo.qa, dq[6:])
            cop, fz, fz_pie = robot.step_medir(N_SUBSTEPS)

            # 4. Measurement and metrics
            st = robot.get_state()
            medido.update(st["xb"], st["quat_b"], st["qa"])
            com = medido.com()[0]
            pies = medido.feet()
            # Support polygon = hull of the feet that really touch the ground
            en_piso = [f for f in "LR" if fz_pie[f] > 0.02 * peso] or F["apoyo"]
            poligono = medido.support_polygon(en_piso)
            rpy = np.array(p.getEulerFromQuaternion(st["quat_b"].tolist()))
            margen_com = margen_en_poligono(com[:2], poligono)
            margen_cop = margen_en_poligono(cop, poligono) if cop is not None else np.nan

            log["t"].append(t_global); log["fase"].append(i_fase)
            log["apoyo"].append(codigo_apoyo)
            log["com"].append(com); log["com_des"].append(com_des)
            log["cop"].append(cop if cop is not None else [np.nan, np.nan])
            log["error_CoM_xy"].append(np.linalg.norm(com[:2] - com_des[:2]))
            log["error_CoM_z"].append(abs(com[2] - com_des[2]))
            log["error_soporte"].append(max(np.linalg.norm(pies[f][0] - F["plan"][f][0])
                                            for f in F["apoyo"]))
            log["error_pie_libre"].append(
                np.linalg.norm(pies[F["libre"]][0] - pie_des[0]) if pie_des is not None
                else np.nan)
            log["error_ori_pie"].append(
                np.linalg.norm(pin.log3(pies[F["libre"]][1] @ pie_des[1].T))
                if pie_des is not None else np.nan)
            log["margen_CoM"].append(margen_com); log["margen_CoP"].append(margen_cop)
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
                # measured sole tilt: (roll, pitch) of the foot relative to the ground
                Rf = pies[f][1]
                log["incl_" + f].append([np.arctan2(Rf[2, 1], Rf[2, 2]), -np.arcsin(Rf[2, 0])])
                z_des = (pie_des[0][2] if (pie_des is not None and F["libre"] == f)
                         else F["plan"][f][0][2])
                log["z_des_" + f].append(z_des)
            log["qa"].append(st["qa"]); log["qa_cmd"].append(modelo.qa.copy())
            log["tau_rel"].append(np.abs(st["tau"]) / robot.tau_max)
            t_global += CONTROL_DT

            # 5. PyBullet display
            robot.dibujar_soporte(poligono, com)
            hud.marcadores(com, com_des, cop)
            if k % 5 == 0:
                hud.traza("com", [com[0], com[1], 0.003], vis.ROJO)
                if F["libre"] is not None:
                    hud.traza("pie_" + F["libre"] + str(F["paso"]), pies[F["libre"]][0],
                              COLOR_PIE[F["libre"]])
            if k % 10 == 0:
                hud.refrescar()
                txt_libre = (f"   swing foot error = {1000*log['error_pie_libre'][-1]:.1f} mm"
                             f"   swing foot height = {100*pies[F['libre']][0][2]:.1f} cm"
                             if F["libre"] else "")
                hud.texto(2, f"t = {t_global:4.1f} s   CoM xy error = "
                             f"{100*log['error_CoM_xy'][-1]:.2f} cm" + txt_libre,
                          vis.AZUL, 1.15)
                color_bal = vis.VERDE if margen_com > 0.01 else (
                    vis.NARANJA if margen_com > 0 else vis.ROJO)
                hud.texto(3, f"{gr.NOMBRE_APOYO[codigo_apoyo].capitalize()}:  CoM margin = "
                             f"{100*margen_com:.1f} cm   CoP margin = {100*margen_cop:.1f} cm"
                             f"   weight L/R = {100*fz_pie['L']/peso:.0f}% / "
                             f"{100*fz_pie['R']/peso:.0f}%", color_bal, 1.15)
                hud.texto(5, "Slacks w (0 = achieved): " + "   ".join(
                    f"{n} {ctrl.report[n]['norma_w']:.0e}" for n in ctrl.task_names())
                    + f"   lock {log['lock_max'][-1]:.0e}", vis.GRIS, 1.05)

            if st["xb"][2] < 0.4 or np.any(np.abs(rpy[:2]) > np.deg2rad(40)):
                print("Possible fall! The sequence stops.")
                hud.texto(0, "FALL DETECTED", vis.ROJO, 1.6)
                caido = True
                break
            if gui:
                time.sleep(max(0.0, CONTROL_DT - (time.perf_counter() - t0)))
        if caido:
            break

        # End of phase: footprints, top view and snapshot
        if aterrizar:
            # The real footstep (in the reference model) is the new support of that foot
            pose = modelo.pose(SOLE_FRAMES[F["libre"]])
            bajada = 1000 * (F["destino"][0][2] - pose[0][2])
            descensos.append(bajada)
            d_pos = 1000 * (pose[0] - F["destino"][0])
            d_ang = np.rad2deg(pin.log3(pose[1] @ F["destino"][1].T))
            print(f"     footstep: extra descent until contact = {bajada:.1f} mm | model - "
                  f"plan: {np.round(d_pos, 1)} mm, {np.round(d_ang, 2)} degrees")
            for F_sig in fases[i_fase:]:
                F_sig["plan"][F["libre"]] = (pose[0].copy(), pose[1].copy())
            n_huella += 1
            hud.borrar_huella("destino")
            hud.huella(f"pisada_{n_huella}", rectangulo_pie(*pies[F["libre"]]),
                       COLOR_PIE[F["libre"]], ancho=3)
        vistas[F["nombre"]] = dict(poligono=poligono, com=com, cop=cop, apoyo=F["apoyo"],
                                   rect={f: rectangulo_pie(*pies[f]) for f in pies},
                                   destino=F["destino"])
        capturas.append((f"{i_fase}) {F['etiqueta']}  t={t_global:.1f} s",
                         vis.capturar(robot.client, objetivo=(0.12, 0, 0.42), distancia=1.6,
                                      yaw=-115, pitch=-15, gui=gui)))

    # ------------------------------------------------------------ results
    for k in log:
        log[k] = np.asarray(log[k], dtype=float)
    np.savez(os.path.join(CARPETA_RES, "fase3_log.npz"), motor_names=robot.motor_names,
             q_min=robot.q_min, q_max=robot.q_max, **log)
    imprimir_resumen(log, caido, fases, ctrl, peso, descensos)
    rutas = graficas(log, fases, vistas, capturas, pies0, peso, mostrar=gui)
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


# ============================================================================
# Summary and plots
# ============================================================================
def imprimir_resumen(log, caido, fases, ctrl, peso, descensos):
    simple = log["apoyo"] > 0
    zmp = gr.zmp_lip(log["t"], log["com"])
    d_zmp = np.linalg.norm(zmp - log["com"][:, :2], axis=1)
    pasos = sum(1 for F in fases if F["nombre"].startswith("apoyar"))
    print("\n" + "=" * 70)
    print("RESULTS - Phase 3: static walking with HQP")
    print("=" * 70)
    print(f"Full sequence (no fall)                 : {'yes' if not caido else 'NO'}")
    print(f"Steps / total advance                   : {pasos} / {100*PASOS[-1][1]:.0f} cm")
    print(f"Simulated time (single support)         : {log['t'][-1]:.1f} s "
          f"({CONTROL_DT*simple.sum():.1f} s)")
    print(f"Extra descent until contact             : "
          f"{', '.join(f'{d:.1f}' for d in descensos)} mm")
    print("-- HQP tasks --")
    print(f"Max CoM xy error (CoM task)             : {100*log['error_CoM_xy'].max():.2f} cm")
    print(f"Max stance foot error (Support task)    : {1000*log['error_soporte'].max():.2f} mm")
    print(f"Max swing foot error (Swing foot)       : "
          f"{1000*np.nanmax(log['error_pie_libre']):.1f} mm")
    print(f"Max pelvis tilt (Pelvis task)           : "
          f"{np.rad2deg(max(np.abs(log['roll']).max(), np.abs(log['pitch']).max())):.2f}°")
    for n in TAREAS:
        print(f"Max slack w_{n:<10s} : {np.nanmax(log['w_' + n]):.2e}")
    print(f"Max HQP lock error                      : {log['lock_max'].max():.1e}")
    print("-- Static balance (class 07) --")
    print(f"Min CoM margin (all / single support)   : {100*np.nanmin(log['margen_CoM']):.2f} / "
          f"{100*np.nanmin(log['margen_CoM'][simple]):.2f} cm")
    m_cop = gr.filtrar(log["margen_CoP"])
    print(f"Min filtered CoP margin (all / single)  : {100*np.nanmin(m_cop):.2f} / "
          f"{100*np.nanmin(m_cop[simple]):.2f} cm   (raw CoP at the edge: "
          f"{100*np.mean(log['margen_CoP'][simple] < 0.003):.0f}% of single support)")
    print(f"Max distance ZMP(LIP) - projected CoM   : {100*d_zmp.max():.2f} cm "
          f"(~0 => quasi-static motion)")
    print("-- Joints --")
    print(f"Min joint margin                        : {np.rad2deg(log['joint_margin'].min()):.1f}°")
    print(f"Limit violation (command / real)        : {log['q_cmd_viol'].max():.1e} / "
          f"{log['q_real_viol'].max():.1e} rad")
    print(f"HQP numerical failures                  : {getattr(ctrl, 'fallos', 0)} "
          f"{getattr(ctrl, 'fallos_por_tarea', '')}")
    print("=" * 70)


def graficas(log, fases, vistas, capturas, pies0, peso, mostrar):
    plt = gr.preparar_matplotlib(mostrar)
    t, apoyo = log["t"], log["apoyo"]
    rutas = []
    C = gr.COLORES
    col_pie = {"L": C["pie_L"], "R": C["pie_R"]}

    def sombrear(axs):
        for i, ax in enumerate(axs):
            gr.sombrear_apoyo(ax, t, apoyo, etiquetas=(i == 0))

    # 1. Top view --------------------------------------------------------------
    claves = [F["nombre"] for F in fases if F["nombre"].startswith("avanzar")]
    fig = plt.figure(figsize=(14, 6.5))
    gs = fig.add_gridspec(2, 1 + (len(claves) + 1) // 2, width_ratios=[1.6] +
                          [1] * ((len(claves) + 1) // 2))
    ax = fig.add_subplot(gs[:, 0])
    for f in "LR":
        r = gr.rectangulo_cerrado(rectangulo_pie(*pies0[f]))
        ax.plot(r[:, 1], r[:, 0], "--", color="0.6", lw=1)
    k = 0
    for F in fases:
        if F["nombre"].startswith("apoyar") and F["nombre"] in vistas:
            k += 1
            f = F["libre"]
            r = gr.rectangulo_cerrado(vistas[F["nombre"]]["rect"][f])
            ax.fill(r[:, 1], r[:, 0], color=col_pie[f], alpha=0.25)
            ax.plot(r[:, 1], r[:, 0], color=col_pie[f], lw=2)
            c = r[:4].mean(0)
            ax.text(c[1], r[:4, 0].max() + 0.012, str(k), ha="center", va="bottom",
                    fontsize=11, weight="bold", color=col_pie[f])
    ax.plot(log["com_des"][:, 1], log["com_des"][:, 0], "--", color=C["com_des"],
            label="desired CoM")
    ax.plot(log["com"][:, 1], log["com"][:, 0], color=C["com"], label="measured CoM")
    cop_f = gr.filtrar(log["cop"], 9)
    ax.plot(cop_f[:, 1], cop_f[:, 0], color=C["cop"], lw=1, alpha=0.8,
            label="measured CoP (filtered)")
    ax.plot([], [], color=col_pie["L"], lw=2, label="left footsteps")
    ax.plot([], [], color=col_pie["R"], lw=2, label="right footsteps")
    ax.plot([], [], "--", color="0.6", label="initial feet")
    ax.set_aspect("equal"); ax.invert_xaxis()
    ax.set_xlabel("y [m]"); ax.set_ylabel("x [m] (forward)")
    ax.set_title("Full path (numbers = footstep order)")
    ax.legend(loc="lower left", fontsize=7)
    for j, kname in enumerate(claves):
        a = fig.add_subplot(gs[j % 2, 1 + j // 2])
        v = vistas.get(kname)
        if v is None:
            continue
        pol = gr.rectangulo_cerrado(v["poligono"])
        a.fill(pol[:, 1], pol[:, 0], color="0.82")
        for f in "LR":
            r = gr.rectangulo_cerrado(v["rect"][f])
            a.plot(r[:, 1], r[:, 0], color=col_pie[f], lw=2,
                   ls="-" if f in v["apoyo"] else ":")
        if v["destino"] is not None:
            r = gr.rectangulo_cerrado(rectangulo_pie(*v["destino"]))
            a.plot(r[:, 1], r[:, 0], "--", color="tab:purple", lw=1)
        a.plot(v["com"][1], v["com"][0], "*", ms=13, color=C["com"])
        if v["cop"] is not None:
            a.plot(v["cop"][1], v["cop"][0], "o", ms=6, color=C["cop"])
        a.set_aspect("equal"); a.invert_xaxis()
        a.set_title(f"Step {j+1}: foot in the air", fontsize=9)
        a.tick_params(labelsize=7)
    fig.suptitle("Top view: in single support the polygon (gray) is only the stance foot; "
                 "the CoM (★) and the CoP (●) must stay inside", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    rutas.append(gr.guardar(fig, CARPETA_RES, "fase3_1_vista_superior.png"))

    # 2. CoM, ZMP (class 07 model) and CoP --------------------------------------
    zmp = gr.zmp_lip(t, log["com"])
    fig, axs = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    for i, (ax, eje) in enumerate(zip(axs[:2], "xy")):
        ax.plot(t, log["com_des"][:, i], "--", color=C["com_des"], label="desired CoM")
        ax.plot(t, log["com"][:, i], color=C["com"], label="measured CoM")
        ax.plot(t, zmp[:, i], color="tab:purple", lw=1, label="ZMP (LIP, from the measured CoM)")
        ax.plot(t, log["cop"][:, i], color=C["cop"], lw=0.5, alpha=0.3)
        ax.plot(t, gr.filtrar(log["cop"][:, i]), color=C["cop"], label="measured CoP (filtered)")
        for f in "LR":
            ax.plot(t, log["xy_" + f][:, i] + (OFF_X if eje == "x" else 0), ":",
                    color=col_pie[f], lw=1.2, label=f"center of {NOMBRE_PIE[f]} foot")
        ax.set_ylabel(f"{eje} [m]"); ax.legend(loc="upper left", ncol=3, fontsize=7)
    axs[0].set_title(r"CoM, ZMP $= x_{cm} - \frac{z_{cm}}{\ddot z_{cm}+g}\ddot x_{cm}$ "
                     "and CoP: in static walking the three match", pad=16)
    d = np.linalg.norm(zmp - log["com"][:, :2], axis=1)
    axs[2].plot(t, 100 * d, color="tab:purple")
    axs[2].set_ylabel("|ZMP - CoM| [cm]")
    axs[2].set_xlabel("time [s]")
    axs[2].set_title("Dynamic term of the ZMP (≈ 0 ⇒ quasi-static; in Phase 4 it is no longer "
                     "negligible)", fontsize=9)
    sombrear(axs); gr.leyenda_apoyo(fig)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    rutas.append(gr.guardar(fig, CARPETA_RES, "fase3_2_com_zmp_cop.png"))

    # 3. Feet: height, load sharing and contacts --------------------------------
    fig, axs = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for f in "LR":
        axs[0].plot(t, 100 * log["z_des_" + f], "--", color=col_pie[f], lw=1,
                    label=f"{NOMBRE_PIE[f]} foot, desired")
        axs[0].plot(t, 100 * log["z_" + f], color=col_pie[f], label=f"{NOMBRE_PIE[f]} foot, measured")
    axs[0].set_ylabel("sole height [cm]"); axs[0].legend(loc="upper right", ncol=2)
    axs[0].set_title("Feet: swing foot trajectory (task 3), load sharing and contacts",
                     pad=16)
    for f in "LR":
        axs[1].plot(t, 100 * gr.filtrar(log["fz_" + f], 5) / peso, color=col_pie[f],
                    label=f"normal force, {NOMBRE_PIE[f]} foot")
    axs[1].set_ylabel("% of weight"); axs[1].legend(loc="upper right", ncol=2)
    for j, f in enumerate("LR"):
        en_contacto = log["fz_" + f] > 0.02 * peso
        axs[2].fill_between(t, j - 0.35, j + 0.35, where=en_contacto, color=col_pie[f],
                            step="mid", label=f"{NOMBRE_PIE[f]} foot in contact")
    axs[2].set_yticks([0, 1]); axs[2].set_yticklabels(["left foot", "right foot"])
    axs[2].set_ylim(-0.6, 1.6); axs[2].set_xlabel("time [s]")
    axs[2].set_ylabel("contacto")
    sombrear(axs); gr.leyenda_apoyo(fig)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    rutas.append(gr.guardar(fig, CARPETA_RES, "fase3_3_pies.png"))

    # 4. HQP tasks ---------------------------------------------------------------
    fig, axs = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    axs[0].plot(t, 100 * log["error_CoM_xy"], label=r"CoM: $\|x_{cm,xy}-x_{cm,xy,d}\|$ [cm]")
    axs[0].plot(t, 100 * log["error_CoM_z"], label=r"CoM: $|z_{cm}-z_{cm,d}|$ [cm]")
    axs[0].plot(t, 0.1 * 1000 * log["error_pie_libre"], color="tab:purple",
                label="swing foot: position error [cm]")
    axs[0].set_ylabel("error [cm]"); axs[0].legend(loc="upper right", fontsize=7)
    axs[0].set_title("HQP tasks: measured errors and optimal slacks", pad=16)
    axs[1].plot(t, 1000 * log["error_soporte"], color="k", label="stance feet (task 1)")
    axs[1].set_ylabel("support error [mm]"); axs[1].legend(loc="upper right")
    for n in TAREAS:
        axs[2].plot(t, log["w_" + n], label=f"$w$ {n}")
    axs[2].set_yscale("symlog", linthresh=1e-6)
    axs[2].set_ylabel(r"slack $\|w_i^*\|$"); axs[2].legend(loc="upper right", ncol=5,
                                                            fontsize=7)
    axs[3].semilogy(t, np.maximum(log["lock_max"], 1e-14), color="tab:gray")
    axs[3].set_ylabel(r"$\|J_i\dot q-(\dot e_i^*-w_i^*)\|$")
    axs[3].set_xlabel("time [s]")
    sombrear(axs); gr.leyenda_apoyo(fig)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    rutas.append(gr.guardar(fig, CARPETA_RES, "fase3_4_tareas_hqp.png"))

    # 5. Balance -----------------------------------------------------------------
    fig, axs = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    axs[0].plot(t, 100 * log["margen_CoM"], color=C["com"], label="CoM margin")
    axs[0].plot(t, 100 * log["margen_CoP"], color=C["cop"], lw=0.5, alpha=0.3)
    axs[0].plot(t, 100 * gr.filtrar(log["margen_CoP"]), color=C["cop"],
                label="CoP margin (filtered)")
    axs[0].axhline(0, color="k", lw=1, ls="--")
    axs[0].set_ylabel("margin [cm]"); axs[0].legend(loc="upper right")
    axs[0].set_title("Static balance: distance to the edge of the current support polygon "
                     "(> 0 = inside)", pad=16)
    axs[1].plot(t, np.rad2deg(log["roll"]), label="roll")
    axs[1].plot(t, np.rad2deg(log["pitch"]), label="pitch")
    axs[1].set_ylabel("pelvis [°]"); axs[1].legend(loc="upper right")
    axs[2].plot(t, np.rad2deg(log["joint_margin"]), color="tab:brown",
                label="minimum distance to a joint limit")
    axs[2].axhline(0, color="k", lw=1, ls="--")
    axs[2].set_ylabel("[°]"); axs[2].legend(loc="upper right"); axs[2].set_xlabel("time [s]")
    sombrear(axs); gr.leyenda_apoyo(fig)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    rutas.append(gr.guardar(fig, CARPETA_RES, "fase3_5_balance.png"))

    # 6. Snapshots (only the most illustrative parts) ---------------------------
    sel = [c for c, F in zip(capturas, fases)
           if F["nombre"] in ("inicio", "final") or F["nombre"].startswith(("peso", "avanzar",
                                                                              "apoyar"))]
    if sel:
        cols = 4
        filas = int(np.ceil(len(sel) / cols))
        fig, axs = plt.subplots(filas, cols, figsize=(3.4 * cols, 2.8 * filas))
        for ax in np.ravel(axs):
            ax.axis("off")
        for ax, (titulo, img) in zip(np.ravel(axs), sel):
            ax.imshow(img); ax.set_title(titulo, fontsize=9)
        fig.suptitle("Phase 3: static walking (snapshot at the end of each part of the step)")
        fig.tight_layout()
        rutas.append(gr.guardar(fig, CARPETA_RES, "fase3_6_capturas.png"))
    return rutas


if __name__ == "__main__":
    main()
