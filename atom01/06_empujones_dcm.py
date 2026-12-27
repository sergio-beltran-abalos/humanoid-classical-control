"""
Phase 5: push recovery with the DCM and the capture point (class 07, sections 4 and 7.2).

The robot stands and receives pushes (external force on the pelvis during 0.1 s). Three
controllers are compared (option --modo):

  sin_dcm : the CoM reference stays fixed (HQP + servos only, as in Phase 2 without the
            outer loop). The robot resists only with the stiffness of its joints.
  tobillo : recovery without changing the supports (notes 4.3 and 7.2). With the measured
            CoM, the DCM is xi = c + cdot/omega and the control law (eq. 24) is
                x_z^d = xi + (k_xi/omega)(xi - xi_ref)
            The feasible ZMP is the projection of x_z^d on the support polygon (QP). With
            that ZMP the reference LIP accelerates the CoM: cddot = omega^2 (c - x_z), and
            the HQP makes the robot follow it. It works if the CP stays in the polygon.
  paso    : the above + recovery by stepping (notes 4.3). If the CP leaves the support
            polygon the robot takes a step to where the CP will be at touchdown:
                x_cp^T = xbar_z + (x_cp^0 - xbar_z) e^(omega T)
            The step has a short transfer (double support: the ZMP unloads the swing foot)
            and the swing (the ZMP stays at the point of the stance foot closest to the CP,
            xbar_z). The landing point (x and y, within the reach of the leg) is updated
            with the measured DCM until half of the swing.
            When to step: if the CP leaves the region where the ZMP can be placed and moves
            away fast (> V_DIVERGE, right after the push), or if it leaves the real polygon
            of the feet. The polygons use the measured position of the feet.

Theoretical limit without stepping (LIP): the CP right after the push is
    xi = c + J/(m omega)   ->   it recovers if  J < m omega d,
with J the impulse and d the distance from the CoM to the polygon edge along the push.
With one step the limit grows little, because the CP moves away as e^(omega T) while the
foot is in the air (T = step duration, L = maximum reach of the foot):
    J_1 = m omega (d + L e^(-omega T))          (e^(omega T) ~ 6 with T = 0.45 s)
With --barrido, the maximum impulse recovered in simulation is found for each direction and
controller, and compared with those limits.

Results (maximum impulse recovered [N s], simulation vs LIP theory):
                 no control    DCM ankle (theory m w d)     DCM + step (theory 1 step)
    forward          10            12   (12.1)                  13  (17.1, reach 22 cm)
    backward          9             9   ( 9.1)                  11  (11.7)
    lateral          15            14   (13.6)                  14  (16.6)
The ankle reaches the theoretical limit; the step adds little because the CP is multiplied
by e^(omega T) ~ 6 while the foot is in the air and the reach of the leg is limited.

In PyBullet:
  - Red arrow: the push.  Red sphere: CoM.  Orange sphere: DCM / capture point.
    Purple sphere: commanded ZMP.  Yellow: measured CoP.  Blue: support polygon.
  - Orange footprint on the ground: landing target; small orange sphere: predicted CP at
    touchdown (updated during the first half of the swing).

Usage (pibot environment):
  python 06_empujones_dcm.py                      # demo with the full controller
  python 06_empujones_dcm.py --modo sin_dcm       # same script without DCM control
  python 06_empujones_dcm.py --barrido --sin-gui  # maximum impulse vs theory (parallel, ~10 min)
"""
import argparse
import os
import time

import numpy as np
import pybullet as p

from humanoide import Robot, Pin, postura_nominal
from humanoide.config import CARPETA_PROYECTO, BASE_FRAME, SOLE_FRAMES
from humanoide.control import Task, Controlador, interpolate_vec
from humanoide.modelo import margen_en_poligono, rectangulo_pie, envolvente_convexa
from humanoide.marcha import centro_pie, rectangulo_reducido
from humanoide.dcm import dcm, zmp_deseado, proyectar_zmp, cp_al_contacto
from humanoide import visual as vis
from humanoide import graficas as gr

np.set_printoptions(precision=4, suppress=True)

SIM_DT, CONTROL_DT = 0.002, 0.01
N_SUBSTEPS = int(round(CONTROL_DT / SIM_DT))
G = 9.81
K_APOYO, K_COM, K_LIBRE, K_PELVIS, K_ORI_PIE, K_POSTURA = 5.0, 10.0, 10.0, 5.0, 5.0, 2.0
TAREAS = ("Support", "CoM", "Swing foot", "Pelvis", "Foot ori.", "Posture")
DQ_MAX = 4.0
KP_TOBILLO = 0.25          # as in Phase 4: the ankle must be able to move the CoP
BAJADA_COM = 0.02

# DCM control (eq. 24) and state estimation of the reference LIP
K_XI = 2.0                 # DCM gain [1/s]: the error decays as e^(-K_XI t)
BETA_LIP = 0.1             # reference LIP <- (1-b) LIP + b (measured CoM), every cycle
MARGEN_ZMP = (0.015, 0.008)  # the commanded ZMP is limited to the reduced foot (length, width) [m]
FILTRO_V = 0.3             # first-order filter of the measured CoM velocity

# Capture step
T_TRANSFERENCIA, T_VUELO, T_FIN_PASO = 0.1, 0.35, 1.5   # [s]
ALTURA_PASO = 0.03
# A step is taken if the CP leaves the region where the ZMP can be placed (reduced foot):
# there the ankle can no longer stop the DCM (xi_dot = omega (xi - x_z) > 0 outwards).
PASO_MAX = (0.22, 0.12)    # maximum reach of the swing foot from the stance foot: x forward, backward
ANCHO_MAX = 0.28           # maximum lateral distance between the feet [m]
ANCHO_MIN = 0.12           # minimum lateral distance (the feet do not collide) [m]
V_DIVERGE = 0.03           # the CP "moves away fast" from the polygon above 3 cm/s

DUR_EMPUJE = 0.1           # [s]
# Demo script: (time [s], direction, impulse [N s])
GUION = [(3.0, "lateral", 8.0), (6.5, "forward", 9.0), (10.0, "forward", 13.0)]
T_DESPUES = 4.0            # observation time after the last push
DIRECCIONES = {"forward": np.array([1.0, 0, 0]), "backward": np.array([-1.0, 0, 0]),
               "lateral": np.array([0, -1.0, 0])}
NOMBRE_MODO = {"sin_dcm": "no DCM control", "tobillo": "DCM (ankle only)",
               "paso": "DCM + capture step"}
NOMBRE_PIE = {"L": "left", "R": "right"}
COLOR_PIE = {"L": [0.55, 0.1, 0.7], "R": [0.0, 0.65, 0.8]}
MORADO, NARANJA = [0.45, 0.0, 0.55], [1.0, 0.5, 0.0]
CARPETA_RES = os.path.join(CARPETA_PROYECTO, "resultados")


# ============================================================================
# Simulation
# ============================================================================
def simular(modo, guion, gui=False, t_despues=T_DESPUES, verbose=True):
    robot = Robot(gui=gui, sim_dt=SIM_DT, kp_tobillo=KP_TOBILLO)
    modelo, medido = Pin(robot.motor_names), Pin(robot.motor_names)
    qa0 = postura_nominal(robot.motor_names)
    if gui:
        p.resetDebugVisualizerCamera(1.7, -60, -20, [0.05, 0.0, 0.40],
                                     physicsClientId=robot.client)
    hud = vis.Overlay(robot.client, activo=gui, leyenda=(
        "Red arrow: push   Red: CoM   Orange: DCM = capture point   "
        "Purple: commanded ZMP   Yellow: CoP   Blue: support polygon"))

    modelo.update([0, 0, 0], [0, 0, 0, 1], qa0)
    z_planta = min(modelo.pose(f)[0][2] for f in SOLE_FRAMES.values())
    robot.set_initial([0, 0, -z_planta + 0.002], [0, 0, 0, 1], qa0)
    for _ in range(int(0.5 / SIM_DT)):
        robot.set_joints(qa0)
        robot.step()
    st = robot.get_state()
    modelo.update(st["xb"], st["quat_b"], qa0)
    pies0 = modelo.feet()
    com0 = modelo.com()[0]
    masa = modelo.mass
    peso = masa * G
    z_suelo = 0.5 * (pies0["L"][0][2] + pies0["R"][0][2])
    com_abajo = com0 - [0, 0, BAJADA_COM]
    z_c = com_abajo[2] - z_suelo
    omega = np.sqrt(G / z_c)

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

    # Controller state
    pies_plan = {f: (pies0[f][0].copy(), pies0[f][1].copy()) for f in "LR"}
    # The HQP works on the reference model (Pinocchio integrated with dq), which shifts with
    # respect to the world when the feet slip. To keep the DCM and the CoM reference in the same
    # frame as the HQP and the planned feet, the measured CoM is moved to the model frame with
    # the shift of the stance feet: delta = planned foot - measured foot.
    delta = np.zeros(2)
    c_ref = com_abajo[:2].copy(); v_ref = np.zeros(2)
    xi_ref = com_abajo[:2].copy()                    # desired DCM: CoM at rest in the center
    v_f = np.zeros(2)
    estado = "equilibrio"                            # or "paso"
    paso = None                                      # data of the current capture step
    margen_xi_prev, dmargen = np.inf, 0.0            # DCM margin and its filtered derivative
    pasos_dados = []
    i_guion = 0
    t_fin = guion[-1][0] + t_despues if guion else 6.0
    empuje_vec = np.zeros(3)
    t_empuje_fin = -1.0

    log = {k: [] for k in ["t", "com", "com_ref", "vcom", "dcm", "zmp_d", "zmp", "cop",
                           "empuje", "margen_CP", "margen_CoP", "margen_CoM", "fz_L", "fz_R",
                           "z_L", "z_R", "xy_L", "xy_R", "apoyo", "estado", "error_CoM_xy",
                           "roll", "pitch", "lock_max", "zmp_saturado"]
           + ["w_" + n for n in TAREAS]}
    capturas, eventos = [], []
    t, caido, k = 0.0, False, 0
    fz_pie = {"L": peso / 2, "R": peso / 2}

    def poligono_apoyo(pies, reducido):
        if reducido:
            pts = np.vstack([rectangulo_reducido(*pies[f], *MARGEN_ZMP) for f in pies])
        else:
            pts = np.vstack([rectangulo_pie(*pies[f]) for f in pies])
        return envolvente_convexa(pts)

    hud.texto(0, f"Phase 5 - Pushes: {NOMBRE_MODO[modo]}", vis.GRIS, 1.5)
    hud.texto(1, "Preparation: lower the CoM", vis.GRIS, 1.15)

    while t < t_fin:
        t0_wall = time.perf_counter()
        apoyo_actual = ["L", "R"]
        zmp_d = zmp = np.full(2, np.nan)
        saturado = False
        # ------------------------------------------------ scripted pushes
        if i_guion < len(guion) and t >= guion[i_guion][0]:
            t_e, direc, J = guion[i_guion]
            empuje_vec = DIRECCIONES[direc] * J / DUR_EMPUJE
            robot.empujar(empuje_vec, DUR_EMPUJE)
            t_empuje_fin = t + DUR_EMPUJE
            eventos.append(("empuje", t, direc, J))
            if verbose:
                print(f"  t = {t:5.2f} s  push {direc} of {J:.1f} N s "
                      f"({np.linalg.norm(empuje_vec):.0f} N for {DUR_EMPUJE} s)")
            hud.texto(1, f"PUSH {direc}: impulse {J:.0f} N s "
                         f"({np.linalg.norm(empuje_vec):.0f} N x {DUR_EMPUJE:.1f} s)", vis.ROJO, 1.2)
            i_guion += 1
        empujando = t < t_empuje_fin

        # ------------------------------------------------ references
        if t < 1.0:
            com_des, dcom_des = com0, np.zeros(3)
        elif t < 2.5:
            com_des, dcom_des = interpolate_vec(com0, com_abajo, (t - 1.0) / 1.5, 1.5)
        elif modo == "sin_dcm":
            com_des, dcom_des = com_abajo, np.zeros(3)
            zmp = np.full(2, np.nan)
        else:
            com_m = com[:2] + delta                       # measured CoM in the model frame
            xi = dcm(com_m, v_f, omega)
            region = poligono_apoyo(pies_plan, reducido=True)
            # Is a step needed? (notes 4.3) The CP diverges: xidot = omega (xi - x_z). If the CP leaves
            # the region where the ZMP can be placed and moves away fast (right after a push), the step
            # is taken at once; if it only drifts slowly, the step waits until the CP leaves the real
            # support polygon (full feet). dmargen = filtered derivative.
            margen_xi = margen_en_poligono(xi, region)
            if np.isfinite(margen_xi_prev):
                dmargen = 0.7 * dmargen + 0.3 * (margen_xi - margen_xi_prev) / CONTROL_DT
            margen_xi_prev = margen_xi
            margen_real = margen_en_poligono(xi, poligono_apoyo(pies_plan, reducido=False))
            hace_falta = ((margen_xi < 0 and dmargen < -V_DIVERGE)
                          or (margen_real < 0 and dmargen < 0))
            if modo == "paso" and estado == "equilibrio" and hace_falta:
                paso = planificar_paso(xi, com_m, pies_plan, omega, t, hud)
                estado = "paso"
                pasos_dados.append(paso)
                eventos.append(("paso", t, paso["pie"], paso["destino"].copy()))
                if verbose:
                    print(f"  t = {t:5.2f} s  CP outside the polygon -> capture step with the "
                          f"{NOMBRE_PIE[paso['pie']]} foot: predicted CP at touchdown = "
                          f"{np.round(paso['cp_T'], 3)}")
            if estado == "equilibrio":
                # DCM control law (eq. 24) + feasible ZMP (projection with a QP)
                zmp_d = zmp_deseado(xi, xi_ref, omega, K_XI)
                zmp, saturado = proyectar_zmp(zmp_d, region)
            else:
                zmp, apoyo_actual, terminado = ejecutar_paso(
                    paso, t, xi, omega, ctrl, tarea_apoyo, tarea_libre, tarea_ori_pie, modelo, hud)
                if terminado:
                    pies_plan = paso["pies_final"]
                    i_ev = max(i for i, e in enumerate(eventos) if e[0] == "paso")
                    eventos[i_ev] = ("paso", eventos[i_ev][1], paso["pie"],
                                     pies_plan[paso["pie"]][0].copy())
                    margen_xi_prev, dmargen = np.inf, 0.0
                    xi_ref = 0.5 * (centro_pie(*pies_plan["L"]) +
                                    centro_pie(*pies_plan["R"]))[:2]
                    tarea_apoyo.set_support(["L", "R"], pies_plan)
                    estado = "equilibrio"
                    hud.texto(1, "Step finished: DCM control with the new support "
                                 "soporte", vis.VERDE, 1.15)
            # Reference LIP: state estimated with the measured CoM and accelerated by the ZMP
            c_ref += BETA_LIP * (com_m - c_ref)
            v_ref += BETA_LIP * (v_f - v_ref)
            a_ref = omega**2 * (c_ref - zmp)
            c_ref = c_ref + v_ref * CONTROL_DT + 0.5 * a_ref * CONTROL_DT**2
            v_ref = v_ref + a_ref * CONTROL_DT
            com_des = np.r_[c_ref, com_abajo[2]]
            dcom_des = np.r_[v_ref, 0.0]
        tarea_com.set_reference(com_des, dcom_des)

        # ------------------------------------------------ HQP, servos, simulation
        dq = ctrl.get_control(modelo)
        modelo.integrate(dq, CONTROL_DT)
        robot.set_joints(modelo.qa, dq[6:])
        cop, fz, fz_pie = robot.step_medir(N_SUBSTEPS)

        # ------------------------------------------------ measurement
        st = robot.get_state()
        medido.update(st["xb"], st["quat_b"], st["qa"])
        com, J_com = medido.com()
        # get_state already gives vb in world axes, as J_com expects: do not use v_pin
        vcom = J_com @ np.r_[st["vb"], st["wb"], st["dqa"]]
        v_f = (1 - FILTRO_V) * v_f + FILTRO_V * vcom[:2]
        xi_med = dcm(com[:2], v_f, omega)
        pies = medido.feet()
        if t > 2.5:
            delta = np.mean([pies_plan[f][0][:2] - pies[f][0][:2] for f in apoyo_actual], axis=0)
        com_ref_w = com_des.copy(); com_ref_w[:2] -= delta     # references in the world (log)
        zmp_w, zmp_d_w = zmp - delta, zmp_d - delta
        en_piso = [f for f in "LR" if fz_pie[f] > 0.02 * peso] or apoyo_actual
        poligono = medido.support_polygon(en_piso)
        rpy = np.array(p.getEulerFromQuaternion(st["quat_b"].tolist()))

        log["t"].append(t); log["com"].append(com); log["com_ref"].append(com_ref_w)
        log["vcom"].append(v_f); log["dcm"].append(xi_med)
        log["zmp_d"].append(zmp_d_w); log["zmp"].append(zmp_w)
        log["cop"].append(cop if cop is not None else [np.nan, np.nan])
        log["empuje"].append(empuje_vec if empujando else np.zeros(3))
        log["margen_CP"].append(margen_en_poligono(xi_med, poligono))
        log["margen_CoP"].append(margen_en_poligono(cop, poligono) if cop is not None
                                 else np.nan)
        log["margen_CoM"].append(margen_en_poligono(com[:2], poligono))
        for f in "LR":
            log["fz_" + f].append(fz_pie[f]); log["z_" + f].append(pies[f][0][2])
            log["xy_" + f].append(pies[f][0][:2])
        log["apoyo"].append(0 if len(apoyo_actual) == 2 else (1 if apoyo_actual[0] == "L"
                                                               else 2))
        log["estado"].append(1 if estado == "paso" else 0)
        log["error_CoM_xy"].append(np.linalg.norm(com[:2] - com_ref_w[:2]))
        log["roll"].append(rpy[0]); log["pitch"].append(rpy[1])
        log["lock_max"].append(max(r["lock_error"] for r in ctrl.report.values()))
        log["zmp_saturado"].append(float(saturado))
        for n in TAREAS:
            log["w_" + n].append(ctrl.report[n]["norma_w"] if n in ctrl.report else np.nan)

        # ------------------------------------------------ PyBullet
        if gui:
            robot.dibujar_soporte(poligono, com)
            hud.marcadores(com, None, cop)
            hud.punto("dcm", xi_med, NARANJA, r=0.016)
            if not np.any(np.isnan(zmp_w)):
                hud.punto("zmp", zmp_w, MORADO)
            if empujando:
                base = p.getBasePositionAndOrientation(robot.body_id)[0]
                ini = np.asarray(base) - 0.35 * empuje_vec / np.linalg.norm(empuje_vec)
                hud._flecha = p.addUserDebugLine(ini.tolist(), list(base), vis.ROJO, lineWidth=6,
                                                 replaceItemUniqueId=getattr(hud, "_flecha", -1))
            elif getattr(hud, "_flecha", -1) >= 0:
                p.removeUserDebugItem(hud._flecha); hud._flecha = -1
            if k % 5 == 0:
                hud.traza("com", [com[0], com[1], 0.003], vis.ROJO)
                hud.traza("dcm", [xi_med[0], xi_med[1], 0.004], NARANJA)
            if k % 10 == 0:
                hud.refrescar()
                m_cp = log["margen_CP"][-1]
                hud.texto(2, f"t = {t:4.1f} s   DCM = CP: xi = c + cdot/omega   CP margin "
                             f"in the polygon = {100*m_cp:+.1f} cm "
                             f"({'inside: the ankle is enough' if m_cp > 0 else 'OUTSIDE: a step is needed'})",
                          vis.VERDE if m_cp > 0 else vis.ROJO, 1.15)
                hud.texto(3, f"|v_CoM| = {100*np.linalg.norm(v_f):.0f} cm/s   commanded ZMP "
                             f"{'saturated at the edge' if saturado else 'inside'}   "
                             f"weight L/R = {100*fz_pie['L']/peso:.0f}% / {100*fz_pie['R']/peso:.0f}%",
                          vis.AZUL, 1.1)
                if t > 2.5 and estado == "equilibrio" and not empujando and t > t_empuje_fin + 1.5:
                    hud.texto(1, "Balance: DCM control law (eq. 24) + ZMP projected "
                                 "on the polygon (QP)" if modo != "sin_dcm" else
                              "Fixed CoM reference: only the joints resist",
                              vis.GRIS, 1.15)
            time.sleep(max(0.0, CONTROL_DT - (time.perf_counter() - t0_wall)))

        if st["xb"][2] < 0.4 or np.any(np.abs(rpy[:2]) > np.deg2rad(40)):
            if verbose:
                print(f"  Fall at t = {t:.2f} s!")
            hud.texto(0, "FALL", vis.ROJO, 1.6)
            caido = True
            break
        if gui and any(abs(t - (e[1] + 0.6)) < CONTROL_DT / 2 for e in eventos if e[0] == "empuje"):
            capturas.append((f"t={t:.1f} s (0.6 s after the push)", captura(robot, com, gui)))
        t += CONTROL_DT
        k += 1

    if gui and not caido:
        hud.texto(0, f"FINISHED: {len(guion)} pushes without falling ({NOMBRE_MODO[modo]})",
                  vis.VERDE, 1.5)
    for kk in log:
        log[kk] = np.asarray(log[kk], dtype=float)
    res = dict(log=log, caido=caido, eventos=eventos, pasos=pasos_dados, masa=masa,
               omega=omega, z_c=z_c, pies0=pies0, com0=com_abajo, capturas=capturas,
               ctrl=ctrl, robot=robot, modelo=modelo, hud=hud)
    if not gui:
        robot.close()
    return res


def planificar_paso(xi, com, pies, omega, t, hud):
    """
    Capture step (notes 4.3). Chooses the foot and computes where to step: where the CP will be
    at touchdown. The target is updated in every cycle of the swing (ejecutar_paso).
    """
    d = xi - com[:2]
    centros = {f: centro_pie(*pies[f])[:2] for f in "LR"}
    lateral = abs(d[1]) > abs(d[0])
    if lateral:                      # the foot on the side of the push moves outwards
        f = "L" if d[1] > 0 else "R"
    else:                            # forward/backward: the rear foot takes the step
        f = min("RL", key=lambda g: np.sign(d[0]) * centros[g][0])
    s = "L" if f == "R" else "R"
    paso = dict(pie=f, apoyo=s, t0=t, lateral=lateral, dir=np.sign(d),
                origen=pies[f][0].copy(), R=pies[f][1].copy(), pies=pies, xi0=xi.copy(),
                off=centro_pie(*pies[f]) - pies[f][0],
                region_apoyo=envolvente_convexa(rectangulo_reducido(*pies[s], *MARGEN_ZMP)),
                region_doble=envolvente_convexa(np.vstack(
                    [rectangulo_reducido(*pies[g], *MARGEN_ZMP) for g in "LR"])),
                fase=None)
    paso["destino"] = paso["origen"].copy()
    actualizar_destino(paso, xi, omega, 0.0)
    paso["cp_T0"] = paso["cp_T"].copy()
    hud.texto(1, f"CP OUTSIDE the polygon: capture step with the {NOMBRE_PIE[f]} foot. It lands "
                 f"where the CP will be: x_cp^T = xbar_z + (x_cp^0 - xbar_z) e^(w T)", vis.NARANJA, 1.15)
    return paso


def zmp_transferencia(paso, xi):
    """Short double support: the ZMP goes next to the swing foot (it unloads that foot and pushes
    the DCM towards the stance foot) and as far as possible along the push direction."""
    y_libre = centro_pie(paso["origen"], paso["R"])[1]
    z_d = np.r_[xi[0] + paso["dir"][0] * (0 if paso["lateral"] else 1.0), y_libre]
    return proyectar_zmp(z_d, paso["region_doble"])[0]


def actualizar_destino(paso, xi, omega, tp):
    """Predicted CP at touchdown with the ZMP fixed in each phase (equation in notes 4.3)."""
    if tp < T_TRANSFERENCIA:
        z1 = zmp_transferencia(paso, xi)
        xi = cp_al_contacto(xi, z1, omega, T_TRANSFERENCIA - tp)
        t_rest = T_VUELO
    else:
        t_rest = max(T_TRANSFERENCIA + T_VUELO - tp, 0.0)
    z_bar = proyectar_zmp(xi, paso["region_apoyo"])[0]   # ZMP of the stance foot closest to the CP
    cp_T = cp_al_contacto(xi, z_bar, omega, t_rest)
    pies, f, s = paso["pies"], paso["pie"], paso["apoyo"]
    # The foot center lands on the predicted CP (in x and in y: during the swing the CP also
    # moves sideways away from the stance foot), within the reach of the leg
    c_s = centro_pie(*pies[s])
    lado = np.sign(paso["origen"][1] - pies[s][0][1])          # the swing foot does not cross the other one
    y_lim = sorted([c_s[1] + lado * ANCHO_MIN, c_s[1] + lado * ANCHO_MAX])
    destino = paso["origen"].copy()
    destino[0] = np.clip(cp_T[0], c_s[0] - PASO_MAX[1], c_s[0] + PASO_MAX[0]) - paso["off"][0]
    destino[1] = np.clip(cp_T[1], *y_lim) - paso["off"][1]
    paso.update(cp_T=cp_T, z_bar=z_bar, destino=destino)


def ejecutar_paso(paso, t, xi, omega, ctrl, tarea_apoyo, tarea_libre, tarea_ori_pie, modelo, hud):
    """One cycle of the capture step. Returns (commanded ZMP, stance feet, finished)."""
    tp = t - paso["t0"]
    f, s = paso["pie"], paso["apoyo"]
    if tp < T_TRANSFERENCIA:
        fase = "transferencia"
    elif tp < T_TRANSFERENCIA + T_VUELO:
        fase = "vuelo"
    else:
        fase = "fin"
    if fase != paso["fase"]:
        paso["fase"] = fase
        if fase == "vuelo":
            tarea_apoyo.set_support([s], paso["pies"])
            tarea_libre.frame = tarea_ori_pie.frame = SOLE_FRAMES[f]
            if "Swing foot" not in ctrl.task_names():
                ctrl.add_task(tarea_libre, index=2)
                ctrl.add_task(tarea_ori_pie, index=4)
        elif fase == "fin":
            pose = modelo.pose(SOLE_FRAMES[f])
            pies_final = {g: (paso["pies"][g][0].copy(), paso["pies"][g][1].copy()) for g in "LR"}
            pies_final[f] = (pose[0].copy(), pose[1].copy())
            paso["pies_final"] = pies_final
            if "Swing foot" in ctrl.task_names():
                ctrl.remove_task("Swing foot")
                ctrl.remove_task("Foot ori.")
            hud.borrar_huella("captura")
            hud.huella(f"pisada_{t:.1f}", rectangulo_pie(*pose), COLOR_PIE[f], ancho=3)
            return paso["z_bar"], ["L", "R"], True

    # The landing point is updated with the current DCM until half of the swing
    s_vuelo = (tp - T_TRANSFERENCIA) / T_VUELO
    if s_vuelo < 0.5:
        actualizar_destino(paso, xi, omega, tp)
        hud.huella("captura", rectangulo_pie(paso["destino"], paso["R"]), NARANJA, ancho=4)
        hud.punto("cp_T", paso["cp_T"], NARANJA, r=0.01, z=0.004)

    if fase == "transferencia":
        return zmp_transferencia(paso, xi), ["L", "R"], False
    # Swing: ZMP at the point of the stance foot closest to the CP; swing foot to the target
    zmp = proyectar_zmp(xi, paso["region_apoyo"])[0]
    sv = np.clip(s_vuelo, 0.0, 1.0)
    sig = 10 * sv**3 - 15 * sv**4 + 6 * sv**5
    dsig = (30 * sv**2 - 60 * sv**3 + 30 * sv**4) / T_VUELO
    p0, p1 = paso["origen"], paso["destino"]
    pos = p0 + sig * (p1 - p0)
    vel = dsig * (p1 - p0)
    pos[2] = p0[2] + ALTURA_PASO * np.sin(np.pi * sv) ** 2
    vel[2] = ALTURA_PASO * np.pi / T_VUELO * np.sin(2 * np.pi * sv)
    tarea_libre.set_reference(pos, vel)
    tarea_ori_pie.set_reference(paso["R"])
    return zmp, [s], False


def captura(robot, com, gui):
    return vis.capturar(robot.client, objetivo=(com[0], 0, 0.42), distancia=1.6, yaw=-60,
                        pitch=-15, gui=gui)


# ============================================================================
# Sweep: maximum recoverable impulse vs theory (capture point)
# ============================================================================
IMPULSOS = np.arange(2.0, 24.1, 1.0)
CAIDAS_PARA_PARAR = 2      # the impulse stops increasing after 2 falls in a row


def _barrido_uno(args):
    """Raise the impulse by 1 N s until the robot falls CAIDAS_PARA_PARAR times in a row."""
    direc, modo = args
    ok = np.zeros(len(IMPULSOS), bool)
    probado = np.zeros(len(IMPULSOS), bool)
    seguidas = 0
    for i, J in enumerate(IMPULSOS):
        r = simular(modo, [(3.0, direc, float(J))], gui=False, t_despues=3.0, verbose=False)
        probado[i], ok[i] = True, not r["caido"]
        seguidas = 0 if ok[i] else seguidas + 1
        if seguidas >= CAIDAS_PARA_PARAR:
            break
    return direc, modo, ok, probado


def barrido():
    from concurrent.futures import ProcessPoolExecutor
    tareas = [(d, m) for d in DIRECCIONES for m in NOMBRE_MODO]
    resultados, probados = {}, {}
    with ProcessPoolExecutor(max_workers=min(len(tareas), os.cpu_count() or 1)) as ex:
        for direc, modo, ok, probado in ex.map(_barrido_uno, tareas):
            resultados[(direc, modo)], probados[(direc, modo)] = ok, probado
            rec = IMPULSOS[ok]
            print(f"  {direc:9s} {NOMBRE_MODO[modo]:22s} recovers up to "
                  f"{rec.max() if len(rec) else 0:.0f} N s", flush=True)
    r0 = simular("tobillo", [], gui=False, t_despues=3.0, verbose=False)
    teoria, teoria_paso = limites_teoricos(r0)
    np.savez(os.path.join(CARPETA_RES, "fase5_barrido.npz"), impulsos=IMPULSOS,
             **{f"{d}|{m}": v for (d, m), v in resultados.items()},
             **{f"probado|{d}|{m}": v for (d, m), v in probados.items()},
             **{f"teoria|{d}": v for d, v in teoria.items()},
             **{f"teoria_paso|{d}": v for d, v in teoria_paso.items()})
    return resultados, probados, teoria, teoria_paso


def limites_teoricos(r0):
    """
    Without a step:  J_max = m omega d,  d = distance from the CoM to the polygon edge (full feet).
    With 1 step (approx.): the CP grows as e^(omega T) while the foot is in the air, so a step
    of maximum length L only adds L e^(-omega T):   J_1 = m omega (d + L e^(-omega T)),
    with T = T_TRANSFERENCIA + T_VUELO and L the maximum reach of the foot in that direction.
    """
    pol = envolvente_convexa(np.vstack([rectangulo_pie(*r0["pies0"][f]) for f in "LR"]))
    c = r0["com0"][:2]
    m, w = r0["masa"], r0["omega"]
    sep = abs(r0["pies0"]["L"][0][1] - r0["pies0"]["R"][0][1])
    alcance = {"forward": PASO_MAX[0], "backward": PASO_MAX[1], "lateral": ANCHO_MAX - sep}
    e = np.exp(-w * (T_TRANSFERENCIA + T_VUELO))
    teoria, teoria_paso = {}, {}
    for direc, u in DIRECCIONES.items():
        dist = 0.0
        while margen_en_poligono(c + (dist + 1e-4) * u[:2], pol) > 0:
            dist += 1e-4
        teoria[direc] = m * w * dist
        teoria_paso[direc] = m * w * (dist + alcance[direc] * e)
    return teoria, teoria_paso


# ============================================================================
# Summary and plots
# ============================================================================
def imprimir_resumen(res, modo):
    log = res["log"]
    print("\n" + "=" * 72)
    print(f"RESULTS - Phase 5: pushes with {NOMBRE_MODO[modo]}")
    print("=" * 72)
    print(f"No fall                                 : {'yes' if not res['caido'] else 'NO'}")
    print(f"omega = sqrt(g/z_c)                     : {res['omega']:.2f} 1/s  (z_c = "
          f"{100*res['z_c']:.1f} cm, mass = {res['masa']:.1f} kg)")
    for e in res["eventos"]:
        if e[0] == "empuje":
            sel = (log["t"] >= e[1]) & (log["t"] < e[1] + 2.5)
            print(f"Push {e[2]:9s} {e[3]:4.1f} N s (t={e[1]:4.1f} s): min CP margin = "
                  f"{100*np.nanmin(log['margen_CP'][sel]):+.1f} cm, max |v| = "
                  f"{100*np.nanmax(np.linalg.norm(log['vcom'][sel], axis=1)):.0f} cm/s, "
                  f"theoretical CP c + J/(m w) = "
                  f"{100*e[3]/(res['masa']*res['omega']):.1f} cm from the CoM")
        else:
            print(f"Capture step (t={e[1]:4.1f} s) with the {NOMBRE_PIE[e[2]]} foot: "
                  f"landing at x = {100*e[3][0]:.1f} cm, y = {100*e[3][1]:.1f} cm")
    print(f"Commanded ZMP saturated at the edge     : {100*np.nanmean(log['zmp_saturado']):.1f}% "
          f"of the time")
    ctrl = res["ctrl"]
    print(f"HQP numerical failures                  : {getattr(ctrl, 'fallos', 0)}")
    print("=" * 72)


def grafica_barrido(barr, plt):
    """Figure 3: does it recover? For each direction, controller and impulse, vs the LIP limits."""
    resultados, probados, teoria, teoria_paso = barr
    dirs = list(DIRECCIONES)
    fig, axs = plt.subplots(1, len(dirs), figsize=(15, 5.2), sharey=True)
    x_max = max(IMPULSOS[p].max() for p in probados.values()) + 4
    for ax, d in zip(axs, dirs):
        for j, modo_b in enumerate(NOMBRE_MODO):
            ok = resultados[(d, modo_b)]
            ax.scatter(IMPULSOS[ok], np.full(ok.sum(), j), color="tab:green", s=40)
            malo = probados[(d, modo_b)] & ~ok
            ax.scatter(IMPULSOS[malo], np.full(malo.sum(), j), color="tab:red", marker="x", s=40)
            rec = IMPULSOS[ok]
            ax.text(x_max - 0.3, j + 0.22, f"max {rec.max() if len(rec) else 0:.0f} N s",
                    ha="right", va="center", fontsize=9, fontweight="bold")
        ax.axvline(teoria[d], color="tab:orange", ls="--",
                   label=f"LIP limit without a step: m·ω·d = {teoria[d]:.1f} N s")
        ax.axvline(teoria_paso[d], color="tab:green", ls=":",
                   label=f"limit with 1 step (approx.): m·ω·(d + L·e^(-ωT)) = "
                         f"{teoria_paso[d]:.1f} N s")
        ax.set_yticks(range(len(NOMBRE_MODO)))
        ax.set_yticklabels([NOMBRE_MODO[m] for m in NOMBRE_MODO])
        ax.set_xlabel("push impulse [N s]"); ax.set_title(f"Push {d}")
        ax.set_xlim(0, x_max); ax.set_ylim(-0.6, len(NOMBRE_MODO) - 0.4)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8, frameon=False)
    fig.suptitle("Does it recover? (green = yes, red = falls). Without a step: the CP c + J/(m ω) must "
                 "stay inside the polygon. With a step: the CP grows as e^(ωT) while the foot "
                 "flight", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return gr.guardar(fig, CARPETA_RES, "fase5_3_barrido_impulso.png")


def graficas(res, modo, barr=None, mostrar=False):
    plt = gr.preparar_matplotlib(mostrar)
    log = res["log"]
    t = log["t"]
    C = gr.COLORES
    rutas = []
    col_pie = {"L": C["pie_L"], "R": C["pie_R"]}
    sufijo = "" if modo == "paso" else f"_{modo}"

    def marcar(axs):
        for ax in axs:
            for e in res["eventos"]:
                if e[0] == "empuje":
                    ax.axvspan(e[1], e[1] + DUR_EMPUJE, color="red", alpha=0.25)
                else:
                    ax.axvspan(e[1], e[1] + T_TRANSFERENCIA + T_VUELO, color="orange", alpha=0.15)
        for e in res["eventos"]:
            if e[0] == "empuje":
                axs[0].annotate(f"{e[2]}\n{e[3]:.0f} N s", (e[1], 1.0), xycoords=("data",
                                "axes fraction"), fontsize=8, color="red", ha="center",
                                va="bottom")

    # 1. Time response ---------------------------------------------------------------
    fig, axs = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
    for i, eje in enumerate("xy"):
        ax = axs[i]
        ax.plot(t, log["com"][:, i], color=C["com"], label="measured CoM")
        ax.plot(t, log["dcm"][:, i], color="tab:orange", label=r"DCM = CP $\xi=c+\dot c/\omega$")
        ax.plot(t, log["zmp"][:, i], color="tab:purple", lw=1.2, label="commanded ZMP")
        ax.plot(t, gr.filtrar(log["cop"][:, i], 5), color=C["cop"], lw=0.8, label="measured CoP")
        for f in "LR":
            r = log["xy_" + f][:, i] + (0.025 if eje == "x" else 0)
            ax.plot(t, r, ":", color=col_pie[f], lw=1, label=f"center of {NOMBRE_PIE[f]} foot")
        ax.set_ylabel(f"{eje} [m]"); ax.legend(loc="upper left", ncol=3, fontsize=7)
    axs[0].set_title(f"Phase 5 ({NOMBRE_MODO[modo]}): the push kicks the DCM away; the ZMP "
                     "moves towards it to stop it", pad=22)
    axs[2].plot(t, 100 * log["margen_CP"], color="tab:orange", label="CP margin")
    axs[2].plot(t, 100 * gr.filtrar(log["margen_CoP"], 5), color=C["cop"], lw=1,
                label="CoP margin")
    axs[2].axhline(0, color="k", ls="--", lw=1)
    axs[2].set_ylabel("margin [cm]"); axs[2].legend(loc="lower left", fontsize=8)
    axs[2].set_title("CP inside the polygon (> 0): moving the ZMP is enough;  outside (< 0): a step "
                     "is needed", fontsize=9)
    axs[3].plot(t, 100 * np.linalg.norm(log["vcom"], axis=1), color="k",
                label="|CoM velocity| [cm/s]")
    axs[3].plot(t, np.rad2deg(log["pitch"]) * 10, color="tab:blue", lw=0.8,
                label="pelvis pitch [0.1°]")
    axs[3].plot(t, np.rad2deg(log["roll"]) * 10, color="tab:green", lw=0.8,
                label="pelvis roll [0.1°]")
    axs[3].legend(loc="upper right", fontsize=8); axs[3].set_xlabel("time [s]")
    marcar(axs)
    fig.tight_layout()
    rutas.append(gr.guardar(fig, CARPETA_RES, f"fase5_1_respuesta{sufijo}.png"))

    # 2. Top view --------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 7))
    for f in "LR":
        r = gr.rectangulo_cerrado(rectangulo_pie(*res["pies0"][f]))
        ax.plot(r[:, 0], r[:, 1], color=col_pie[f], lw=2, label=f"initial {NOMBRE_PIE[f]} foot")
    for pa in res["pasos"]:
        pose = pa["pies_final"][pa["pie"]] if "pies_final" in pa else (pa["destino"], pa["R"])
        r = gr.rectangulo_cerrado(rectangulo_pie(*pose))
        ax.fill(r[:, 0], r[:, 1], color=col_pie[pa["pie"]], alpha=0.25)
        ax.plot(r[:, 0], r[:, 1], color=col_pie[pa["pie"]], lw=2, ls="--",
                label=f"capture step ({NOMBRE_PIE[pa['pie']]} foot)")
        ax.plot(*pa["cp_T"], "X", ms=12, color="tab:orange", label=r"predicted CP at touchdown $x_{cp}^T$")
        ax.plot(*pa["xi0"], "o", ms=8, mfc="none", color="tab:orange",
                label=r"CP when the step starts $x_{cp}^0$")
        ax.plot(*pa["z_bar"], "s", ms=7, color="tab:purple", label=r"ZMP during the step $\bar x_z$")
    ax.plot(log["com"][:, 0], log["com"][:, 1], color=C["com"], label="CoM")
    ax.plot(log["dcm"][:, 0], log["dcm"][:, 1], color="tab:orange", lw=1, label="DCM / CP")
    ax.plot(log["zmp"][:, 0], log["zmp"][:, 1], color="tab:purple", lw=1, label="commanded ZMP")
    ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    ax.set_title("Top view: path of the CoM, the DCM (capture point) and the ZMP")
    fig.tight_layout()
    rutas.append(gr.guardar(fig, CARPETA_RES, f"fase5_2_vista_superior{sufijo}.png"))

    # 3. Sweep vs theory ---------------------------------------------------------------
    if barr is not None:
        rutas.append(grafica_barrido(barr, plt))

    # 4. Snapshots ----------------------------------------------------------------------
    if res["capturas"]:
        n = len(res["capturas"])
        fig, axs = plt.subplots(1, n, figsize=(3.6 * n, 3.2))
        for ax, (titulo, img) in zip(np.ravel([axs]), res["capturas"]):
            ax.imshow(img); ax.axis("off"); ax.set_title(titulo, fontsize=8)
        fig.suptitle(f"Phase 5: pushes ({NOMBRE_MODO[modo]})")
        fig.tight_layout()
        rutas.append(gr.guardar(fig, CARPETA_RES, f"fase5_4_capturas{sufijo}.png"))
    return rutas


# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-gui", action="store_true")
    ap.add_argument("--modo", choices=list(NOMBRE_MODO), default="paso")
    ap.add_argument("--barrido", action="store_true")
    args = ap.parse_args()
    gui = not args.sin_gui

    barr = None
    if args.barrido:
        print("Impulse sweep (no GUI)...")
        barr = barrido()
        res_b, _, teoria, teoria_paso = barr
        print("\nMaximum impulse recovered [N s] (theory: without a step m ω d | with 1 step "
              "m ω (d + L e^(-ωT))):")
        for d in DIRECCIONES:
            fila = "   ".join(f"{NOMBRE_MODO[m]}: "
                              f"{IMPULSOS[res_b[(d, m)]].max() if res_b[(d, m)].any() else 0:.0f}"
                              for m in NOMBRE_MODO)
            print(f"  {d:9s} theory {teoria[d]:4.1f} | {teoria_paso[d]:4.1f}  ->  {fila}")
        gui = False

    print(f"Demo: {NOMBRE_MODO[args.modo]}, script {GUION}")
    res = simular(args.modo, GUION, gui=gui)
    imprimir_resumen(res, args.modo)
    rutas = graficas(res, args.modo, barr, mostrar=gui)
    print("Plots saved in:", CARPETA_RES)
    for r in rutas:
        print("   ", os.path.basename(r))
    if gui:
        import matplotlib.pyplot as plt
        print("\nClose the plot windows and then the PyBullet window to finish.")
        plt.show()
        robot, modelo = res["robot"], res["modelo"]
        try:
            while p.isConnected(robot.client):
                robot.set_joints(modelo.qa)
                robot.step(N_SUBSTEPS)
                res["hud"].refrescar()
                time.sleep(CONTROL_DT)
        except p.error:
            pass
        robot.close()


if __name__ == "__main__":
    main()
