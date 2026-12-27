"""
Fase 5: recuperación ante empujones con el DCM y el Punto de Captura (clase 07, secciones 4 y 7.2).

El robot está de pie y recibe empujones (fuerza externa de 0.1 s en la pelvis). Se comparan
tres controladores (opción --modo):

  sin_dcm : la referencia del CoM queda fija (solo el HQP + servos, como en la Fase 2 sin
            lazo externo). El robot resiste solo por la rigidez de sus articulaciones.
  tobillo : "recuperación sin modificar los apoyos" (notas 4.3 y 7.2). Con el CoM medido se
            calcula el DCM  xi = c + cdot/omega  y la ley de control (ec. 24)
                x_z^d = xi + (k_xi/omega)(xi - xi_ref)
            El ZMP realizable es la proyección de x_z^d en el polígono de soporte (QP). Con
            ese ZMP el LIP de referencia acelera el CoM:  cddot = omega^2 (c - x_z), y el
            HQP hace que el robot siga ese CoM. Funciona si el CP queda dentro del polígono.
  paso    : lo anterior + "recuperación mediante colocación de pasos" (notas 4.3). Si el CP
            sale del polígono de soporte se da un paso: el pie se coloca donde estará el CP
            al tocar el piso,  x_cp^T = xbar_z + (x_cp^0 - xbar_z) e^(omega T).  El paso tiene
            una transferencia corta (doble apoyo: el ZMP descarga el pie libre) y el vuelo
            (el ZMP en el punto del pie de apoyo más cercano al CP, xbar_z). El lugar de la
            pisada (x e y, dentro del alcance de la pierna) se recalcula con el DCM medido
            hasta la mitad del vuelo.
            Cuándo dar el paso: si el CP sale de la región donde se puede poner el ZMP y se
            aleja rápido (> V_DIVERGE, justo después del empujón), o si sale del polígono real
            de los pies. Los polígonos se arman con la posición medida de los pies.

Límite teórico sin dar pasos (LIP): el CP justo después del empujón es
    xi = c + J/(m omega)   ->   se recupera si  J < m omega d,
con J el impulso y d la distancia del CoM al borde del polígono en la dirección del empujón.
Con un paso el límite sube poco, porque el CP se aleja como e^(omega T) mientras el pie
vuela (T = duración del paso, L = alcance máximo del pie):
    J_1 = m omega (d + L e^(-omega T))          (e^(omega T) ~ 6 con T = 0.45 s)
Con --barrido se busca, para cada dirección y controlador, el impulso máximo que se
recupera en la simulación y se compara con esos límites.

Resultados (impulso máximo recuperado [N s], simulación vs teoría LIP):
                 sin control   DCM tobillo (teoría m w d)   DCM + paso (teoría 1 paso)
    adelante         10            12   (12.1)                  13  (17.1, alcance 22 cm)
    atrás             9             9   ( 9.1)                  11  (11.7)
    lateral          15            14   (13.6)                  14  (16.6)
El tobillo llega al límite teórico; el paso agrega poco porque el CP se multiplica por
e^(omega T) ~ 6 mientras el pie vuela y el alcance de la pierna es limitado.

Qué se ve en PyBullet:
  - Flecha roja: el empujón.  Esfera roja: CoM.  Esfera naranja: DCM / punto de captura.
    Esfera morada: ZMP comandado.  Amarilla: CoP medido.  Azul: polígono de soporte.
  - Huella naranja en el piso: dónde se va a pisar; esfera naranja chica: CP previsto al
    contacto (se recalcula durante la primera mitad del vuelo).

Uso (entorno pibot):
  python 06_empujones_dcm.py                      # demostración con el controlador completo
  python 06_empujones_dcm.py --modo sin_dcm       # mismo guion sin control del DCM
  python 06_empujones_dcm.py --barrido --sin-gui  # impulso máximo vs teoría (en paralelo, ~10 min)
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
TAREAS = ("Apoyo", "CoM", "Pie libre", "Pelvis", "Ori. pie", "Postura")
DQ_MAX = 4.0
KP_TOBILLO = 0.25          # como en la Fase 4: el tobillo debe poder mover el CoP
BAJADA_COM = 0.02

# Control del DCM (ec. 24) y estimación del estado del LIP de referencia
K_XI = 2.0                 # ganancia del DCM [1/s]: el error decae como e^(-K_XI t)
BETA_LIP = 0.1             # LIP de referencia <- (1-b) LIP + b (CoM medido), en cada ciclo
MARGEN_ZMP = (0.015, 0.008)  # el ZMP comandado se limita al pie reducido (largo, ancho) [m]
FILTRO_V = 0.3             # filtro de primer orden de la velocidad medida del CoM

# Paso de captura
T_TRANSFERENCIA, T_VUELO, T_FIN_PASO = 0.1, 0.35, 1.5   # [s]
ALTURA_PASO = 0.03
# Se da un paso si el CP sale de la región donde se puede poner el ZMP (pie reducido): ahí
# el tobillo ya no puede frenar el DCM (xi_dot = omega (xi - x_z) > 0 hacia afuera).
PASO_MAX = (0.22, 0.12)    # alcance máximo del pie libre respecto del de apoyo: x adelante, atrás
ANCHO_MAX = 0.28           # separación lateral máxima entre los pies [m]
ANCHO_MIN = 0.12           # separación lateral mínima (los pies no chocan) [m]
V_DIVERGE = 0.03           # el CP "se aleja rápido" del polígono si lo hace a más de 3 cm/s

DUR_EMPUJE = 0.1           # [s]
# Guion de la demostración: (tiempo [s], dirección, impulso [N s])
GUION = [(3.0, "lateral", 8.0), (6.5, "adelante", 9.0), (10.0, "adelante", 13.0)]
T_DESPUES = 4.0            # tiempo de observación después del último empujón
DIRECCIONES = {"adelante": np.array([1.0, 0, 0]), "atras": np.array([-1.0, 0, 0]),
               "lateral": np.array([0, -1.0, 0])}
NOMBRE_MODO = {"sin_dcm": "sin control del DCM", "tobillo": "DCM (solo tobillo)",
               "paso": "DCM + paso de captura"}
NOMBRE_PIE = {"L": "izq.", "R": "der."}
COLOR_PIE = {"L": [0.55, 0.1, 0.7], "R": [0.0, 0.65, 0.8]}
MORADO, NARANJA = [0.45, 0.0, 0.55], [1.0, 0.5, 0.0]
CARPETA_RES = os.path.join(CARPETA_PROYECTO, "resultados")


# ============================================================================
# Simulación
# ============================================================================
def simular(modo, guion, gui=False, t_despues=T_DESPUES, verbose=True):
    robot = Robot(gui=gui, sim_dt=SIM_DT, kp_tobillo=KP_TOBILLO)
    modelo, medido = Pin(robot.motor_names), Pin(robot.motor_names)
    qa0 = postura_nominal(robot.motor_names)
    if gui:
        p.resetDebugVisualizerCamera(1.7, -60, -20, [0.05, 0.0, 0.40],
                                     physicsClientId=robot.client)
    hud = vis.Overlay(robot.client, activo=gui, leyenda=(
        "Flecha roja: empujon   Rojo: CoM   Naranja: DCM = punto de captura   "
        "Morado: ZMP comandado   Amarillo: CoP   Azul: poligono de soporte"))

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

    tarea_apoyo = Task("Apoyo", "soporte", K_APOYO).set_support(["L", "R"], pies0)
    tarea_com = Task("CoM", "com", K_COM, ejes="xyz").set_reference(com0)
    tarea_libre = Task("Pie libre", "posicion", K_LIBRE, frame=SOLE_FRAMES["R"])
    tarea_ori_pie = Task("Ori. pie", "orientacion", K_ORI_PIE, frame=SOLE_FRAMES["R"])
    tarea_pelvis = Task("Pelvis", "orientacion", K_PELVIS, frame=BASE_FRAME)
    tarea_pelvis.set_reference(modelo.pose(BASE_FRAME)[1])
    tarea_postura = Task("Postura", "postura", K_POSTURA).set_reference(qa0)
    ctrl = Controlador(modelo.nv, dt=CONTROL_DT)
    ctrl.add_limits(robot.q_min, robot.q_max, dq_max=np.full(len(qa0), DQ_MAX))
    for t in (tarea_apoyo, tarea_com, tarea_pelvis, tarea_postura):
        ctrl.add_task(t)

    # Estado del controlador
    pies_plan = {f: (pies0[f][0].copy(), pies0[f][1].copy()) for f in "LR"}
    # El HQP trabaja sobre el modelo de referencia (Pinocchio integrado con dq), que con los
    # resbalones de los pies queda corrido respecto del mundo. Para que el DCM y la referencia
    # del CoM estén en el mismo marco que el HQP y los pies del plan, el CoM medido se pasa al
    # marco del modelo con el corrimiento de los pies de apoyo: delta = pie_plan - pie_medido.
    delta = np.zeros(2)
    c_ref = com_abajo[:2].copy(); v_ref = np.zeros(2)
    xi_ref = com_abajo[:2].copy()                    # DCM deseado: CoM quieto en el centro
    v_f = np.zeros(2)
    estado = "equilibrio"                            # o "paso"
    paso = None                                      # datos del paso de captura en curso
    margen_xi_prev, dmargen = np.inf, 0.0            # margen del DCM y su derivada filtrada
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

    hud.texto(0, f"Fase 5 - Empujones: {NOMBRE_MODO[modo]}", vis.GRIS, 1.5)
    hud.texto(1, "Preparacion: bajar el CoM", vis.GRIS, 1.15)

    while t < t_fin:
        t0_wall = time.perf_counter()
        apoyo_actual = ["L", "R"]
        zmp_d = zmp = np.full(2, np.nan)
        saturado = False
        # ------------------------------------------------ empujones del guion
        if i_guion < len(guion) and t >= guion[i_guion][0]:
            t_e, direc, J = guion[i_guion]
            empuje_vec = DIRECCIONES[direc] * J / DUR_EMPUJE
            robot.empujar(empuje_vec, DUR_EMPUJE)
            t_empuje_fin = t + DUR_EMPUJE
            eventos.append(("empuje", t, direc, J))
            if verbose:
                print(f"  t = {t:5.2f} s  empujón {direc} de {J:.1f} N s "
                      f"({np.linalg.norm(empuje_vec):.0f} N durante {DUR_EMPUJE} s)")
            hud.texto(1, f"EMPUJON {direc}: impulso {J:.0f} N s "
                         f"({np.linalg.norm(empuje_vec):.0f} N x {DUR_EMPUJE:.1f} s)", vis.ROJO, 1.2)
            i_guion += 1
        empujando = t < t_empuje_fin

        # ------------------------------------------------ referencias
        if t < 1.0:
            com_des, dcom_des = com0, np.zeros(3)
        elif t < 2.5:
            com_des, dcom_des = interpolate_vec(com0, com_abajo, (t - 1.0) / 1.5, 1.5)
        elif modo == "sin_dcm":
            com_des, dcom_des = com_abajo, np.zeros(3)
            zmp = np.full(2, np.nan)
        else:
            com_m = com[:2] + delta                       # CoM medido en el marco del modelo
            xi = dcm(com_m, v_f, omega)
            region = poligono_apoyo(pies_plan, reducido=True)
            # ¿Hace falta un paso? (notas 4.3) El CP diverge: xidot = omega (xi - x_z). Si el CP
            # sale de la región donde se puede poner el ZMP y se aleja rápido (justo después de
            # un empujón) se da el paso de inmediato; si solo deriva despacio, recién cuando sale
            # del polígono de soporte real (pies completos). dmargen = derivada filtrada.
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
                    print(f"  t = {t:5.2f} s  CP fuera del polígono -> paso de captura con el "
                          f"pie {NOMBRE_PIE[paso['pie']]}: CP previsto al contacto = "
                          f"{np.round(paso['cp_T'], 3)}")
            if estado == "equilibrio":
                # Ley de control del DCM (ec. 24) + ZMP realizable (proyección con QP)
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
                    hud.texto(1, "Paso terminado: control del DCM con el nuevo poligono de "
                                 "soporte", vis.VERDE, 1.15)
            # LIP de referencia: estado estimado con el CoM medido y acelerado por el ZMP
            c_ref += BETA_LIP * (com_m - c_ref)
            v_ref += BETA_LIP * (v_f - v_ref)
            a_ref = omega**2 * (c_ref - zmp)
            c_ref = c_ref + v_ref * CONTROL_DT + 0.5 * a_ref * CONTROL_DT**2
            v_ref = v_ref + a_ref * CONTROL_DT
            com_des = np.r_[c_ref, com_abajo[2]]
            dcom_des = np.r_[v_ref, 0.0]
        tarea_com.set_reference(com_des, dcom_des)

        # ------------------------------------------------ HQP, servos, simulación
        dq = ctrl.get_control(modelo)
        modelo.integrate(dq, CONTROL_DT)
        robot.set_joints(modelo.qa, dq[6:])
        cop, fz, fz_pie = robot.step_medir(N_SUBSTEPS)

        # ------------------------------------------------ medición
        st = robot.get_state()
        medido.update(st["xb"], st["quat_b"], st["qa"])
        com, J_com = medido.com()
        # get_state ya da vb en ejes del mundo y J_com lo espera así: no pasar por v_pin
        vcom = J_com @ np.r_[st["vb"], st["wb"], st["dqa"]]
        v_f = (1 - FILTRO_V) * v_f + FILTRO_V * vcom[:2]
        xi_med = dcm(com[:2], v_f, omega)
        pies = medido.feet()
        if t > 2.5:
            delta = np.mean([pies_plan[f][0][:2] - pies[f][0][:2] for f in apoyo_actual], axis=0)
        com_ref_w = com_des.copy(); com_ref_w[:2] -= delta     # referencias en el mundo (log)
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
                hud.texto(2, f"t = {t:4.1f} s   DCM = CP: xi = c + cdot/omega   margen del CP "
                             f"en el poligono = {100*m_cp:+.1f} cm "
                             f"({'dentro: basta el tobillo' if m_cp > 0 else 'FUERA: hace falta un paso'})",
                          vis.VERDE if m_cp > 0 else vis.ROJO, 1.15)
                hud.texto(3, f"|v_CoM| = {100*np.linalg.norm(v_f):.0f} cm/s   ZMP comandado "
                             f"{'saturado en el borde' if saturado else 'dentro'}   "
                             f"peso L/R = {100*fz_pie['L']/peso:.0f}% / {100*fz_pie['R']/peso:.0f}%",
                          vis.AZUL, 1.1)
                if t > 2.5 and estado == "equilibrio" and not empujando and t > t_empuje_fin + 1.5:
                    hud.texto(1, "Equilibrio: ley de control del DCM (ec. 24) + ZMP proyectado "
                                 "al poligono (QP)" if modo != "sin_dcm" else
                              "Referencia del CoM fija: solo resisten las articulaciones",
                              vis.GRIS, 1.15)
            time.sleep(max(0.0, CONTROL_DT - (time.perf_counter() - t0_wall)))

        if st["xb"][2] < 0.4 or np.any(np.abs(rpy[:2]) > np.deg2rad(40)):
            if verbose:
                print(f"  ¡Caída en t = {t:.2f} s!")
            hud.texto(0, "CAIDA", vis.ROJO, 1.6)
            caido = True
            break
        if gui and any(abs(t - (e[1] + 0.6)) < CONTROL_DT / 2 for e in eventos if e[0] == "empuje"):
            capturas.append((f"t={t:.1f} s (0.6 s tras el empujón)", captura(robot, com, gui)))
        t += CONTROL_DT
        k += 1

    if gui and not caido:
        hud.texto(0, f"TERMINADO: {len(guion)} empujones sin caer ({NOMBRE_MODO[modo]})",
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
    Paso de captura (notas 4.3). Elige el pie y calcula dónde pisar: donde estará el CP al
    tocar el piso. El destino se vuelve a calcular en cada ciclo del vuelo (ejecutar_paso).
    """
    d = xi - com[:2]
    centros = {f: centro_pie(*pies[f])[:2] for f in "LR"}
    lateral = abs(d[1]) > abs(d[0])
    if lateral:                      # el pie del lado del empujón sale hacia afuera
        f = "L" if d[1] > 0 else "R"
    else:                            # adelante/atrás: da el paso el pie de atrás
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
    hud.texto(1, f"CP FUERA del poligono: paso de captura con el pie {NOMBRE_PIE[f]}. Se pisa "
                 f"donde estara el CP: x_cp^T = xbar_z + (x_cp^0 - xbar_z) e^(w T)", vis.NARANJA, 1.15)
    return paso


def zmp_transferencia(paso, xi):
    """Doble apoyo corto: el ZMP va al lado del pie libre (descarga ese pie y empuja el DCM
    hacia el pie de apoyo) y lo más adelante posible en la dirección del empujón."""
    y_libre = centro_pie(paso["origen"], paso["R"])[1]
    z_d = np.r_[xi[0] + paso["dir"][0] * (0 if paso["lateral"] else 1.0), y_libre]
    return proyectar_zmp(z_d, paso["region_doble"])[0]


def actualizar_destino(paso, xi, omega, tp):
    """CP previsto al contacto con el ZMP fijo en cada fase (ec. de la nota 4.3)."""
    if tp < T_TRANSFERENCIA:
        z1 = zmp_transferencia(paso, xi)
        xi = cp_al_contacto(xi, z1, omega, T_TRANSFERENCIA - tp)
        t_rest = T_VUELO
    else:
        t_rest = max(T_TRANSFERENCIA + T_VUELO - tp, 0.0)
    z_bar = proyectar_zmp(xi, paso["region_apoyo"])[0]   # ZMP del pie de apoyo más cerca del CP
    cp_T = cp_al_contacto(xi, z_bar, omega, t_rest)
    pies, f, s = paso["pies"], paso["pie"], paso["apoyo"]
    # Se pisa con el centro del pie sobre el CP previsto (en x y en y: durante el vuelo el CP
    # también se aleja del pie de apoyo hacia el costado), dentro del alcance de la pierna
    c_s = centro_pie(*pies[s])
    lado = np.sign(paso["origen"][1] - pies[s][0][1])          # el pie libre no cruza al otro
    y_lim = sorted([c_s[1] + lado * ANCHO_MIN, c_s[1] + lado * ANCHO_MAX])
    destino = paso["origen"].copy()
    destino[0] = np.clip(cp_T[0], c_s[0] - PASO_MAX[1], c_s[0] + PASO_MAX[0]) - paso["off"][0]
    destino[1] = np.clip(cp_T[1], *y_lim) - paso["off"][1]
    paso.update(cp_T=cp_T, z_bar=z_bar, destino=destino)


def ejecutar_paso(paso, t, xi, omega, ctrl, tarea_apoyo, tarea_libre, tarea_ori_pie, modelo, hud):
    """Un ciclo del paso de captura. Devuelve (ZMP comandado, pies de apoyo, terminado)."""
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
            if "Pie libre" not in ctrl.task_names():
                ctrl.add_task(tarea_libre, index=2)
                ctrl.add_task(tarea_ori_pie, index=4)
        elif fase == "fin":
            pose = modelo.pose(SOLE_FRAMES[f])
            pies_final = {g: (paso["pies"][g][0].copy(), paso["pies"][g][1].copy()) for g in "LR"}
            pies_final[f] = (pose[0].copy(), pose[1].copy())
            paso["pies_final"] = pies_final
            if "Pie libre" in ctrl.task_names():
                ctrl.remove_task("Pie libre")
                ctrl.remove_task("Ori. pie")
            hud.borrar_huella("captura")
            hud.huella(f"pisada_{t:.1f}", rectangulo_pie(*pose), COLOR_PIE[f], ancho=3)
            return paso["z_bar"], ["L", "R"], True

    # Se recalcula dónde pisar con el DCM actual hasta la mitad del vuelo
    s_vuelo = (tp - T_TRANSFERENCIA) / T_VUELO
    if s_vuelo < 0.5:
        actualizar_destino(paso, xi, omega, tp)
        hud.huella("captura", rectangulo_pie(paso["destino"], paso["R"]), NARANJA, ancho=4)
        hud.punto("cp_T", paso["cp_T"], NARANJA, r=0.01, z=0.004)

    if fase == "transferencia":
        return zmp_transferencia(paso, xi), ["L", "R"], False
    # Vuelo: ZMP en el punto del pie de apoyo más cercano al CP; pie libre hacia el destino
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
# Barrido: impulso máximo recuperable vs teoría (Capture Point)
# ============================================================================
IMPULSOS = np.arange(2.0, 24.1, 1.0)
CAIDAS_PARA_PARAR = 2      # se deja de subir el impulso tras 2 caídas seguidas


def _barrido_uno(args):
    """Sube el impulso de a 1 N s hasta que el robot cae CAIDAS_PARA_PARAR veces seguidas."""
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
            print(f"  {direc:9s} {NOMBRE_MODO[modo]:22s} recupera hasta "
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
    Sin paso:  J_max = m omega d,  d = distancia del CoM al borde del polígono (pies completos).
    Con 1 paso (aprox.): el CP crece como e^(omega T) mientras el pie vuela, así que el paso
    de largo máximo L solo agrega L e^(-omega T):   J_1 = m omega (d + L e^(-omega T)),
    con T = T_TRANSFERENCIA + T_VUELO y L el alcance máximo del pie en esa dirección.
    """
    pol = envolvente_convexa(np.vstack([rectangulo_pie(*r0["pies0"][f]) for f in "LR"]))
    c = r0["com0"][:2]
    m, w = r0["masa"], r0["omega"]
    sep = abs(r0["pies0"]["L"][0][1] - r0["pies0"]["R"][0][1])
    alcance = {"adelante": PASO_MAX[0], "atras": PASO_MAX[1], "lateral": ANCHO_MAX - sep}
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
# Resumen y gráficas
# ============================================================================
def imprimir_resumen(res, modo):
    log = res["log"]
    print("\n" + "=" * 72)
    print(f"RESULTADOS - Fase 5: empujones con {NOMBRE_MODO[modo]}")
    print("=" * 72)
    print(f"Sin caída                               : {'sí' if not res['caido'] else 'NO'}")
    print(f"omega = sqrt(g/z_c)                     : {res['omega']:.2f} 1/s  (z_c = "
          f"{100*res['z_c']:.1f} cm, masa = {res['masa']:.1f} kg)")
    for e in res["eventos"]:
        if e[0] == "empuje":
            sel = (log["t"] >= e[1]) & (log["t"] < e[1] + 2.5)
            print(f"Empujón {e[2]:9s} {e[3]:4.1f} N s (t={e[1]:4.1f} s): margen mín. del CP = "
                  f"{100*np.nanmin(log['margen_CP'][sel]):+.1f} cm, |v| máx = "
                  f"{100*np.nanmax(np.linalg.norm(log['vcom'][sel], axis=1)):.0f} cm/s, "
                  f"CP teórico c + J/(m w) = "
                  f"{100*e[3]/(res['masa']*res['omega']):.1f} cm del CoM")
        else:
            print(f"Paso de captura (t={e[1]:4.1f} s) con el pie {NOMBRE_PIE[e[2]]}: "
                  f"pisada en x = {100*e[3][0]:.1f} cm, y = {100*e[3][1]:.1f} cm")
    print(f"ZMP comandado saturado en el borde      : {100*np.nanmean(log['zmp_saturado']):.1f}% "
          f"del tiempo")
    ctrl = res["ctrl"]
    print(f"Fallas numéricas del HQP                : {getattr(ctrl, 'fallos', 0)}")
    print("=" * 72)


def grafica_barrido(barr, plt):
    """Figura 3: ¿se recupera? para cada dirección, controlador e impulso, vs los límites LIP."""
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
            ax.text(x_max - 0.3, j + 0.22, f"máx {rec.max() if len(rec) else 0:.0f} N s",
                    ha="right", va="center", fontsize=9, fontweight="bold")
        ax.axvline(teoria[d], color="tab:orange", ls="--",
                   label=f"límite LIP sin paso: m·ω·d = {teoria[d]:.1f} N s")
        ax.axvline(teoria_paso[d], color="tab:green", ls=":",
                   label=f"límite con 1 paso (aprox.): m·ω·(d + L·e^(-ωT)) = "
                         f"{teoria_paso[d]:.1f} N s")
        ax.set_yticks(range(len(NOMBRE_MODO)))
        ax.set_yticklabels([NOMBRE_MODO[m] for m in NOMBRE_MODO])
        ax.set_xlabel("impulso del empujón [N s]"); ax.set_title(f"Empujón {d}")
        ax.set_xlim(0, x_max); ax.set_ylim(-0.6, len(NOMBRE_MODO) - 0.4)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8, frameon=False)
    fig.suptitle("¿Se recupera? (verde = sí, rojo = cae). Sin paso: el CP c + J/(m ω) debe "
                 "quedar dentro del polígono. Con paso: el CP crece como e^(ωT) mientras el pie "
                 "vuela", fontsize=10)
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

    # 1. Respuesta en el tiempo ------------------------------------------------------
    fig, axs = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
    for i, eje in enumerate("xy"):
        ax = axs[i]
        ax.plot(t, log["com"][:, i], color=C["com"], label="CoM medido")
        ax.plot(t, log["dcm"][:, i], color="tab:orange", label=r"DCM = CP $\xi=c+\dot c/\omega$")
        ax.plot(t, log["zmp"][:, i], color="tab:purple", lw=1.2, label="ZMP comandado")
        ax.plot(t, gr.filtrar(log["cop"][:, i], 5), color=C["cop"], lw=0.8, label="CoP medido")
        for f in "LR":
            r = log["xy_" + f][:, i] + (0.025 if eje == "x" else 0)
            ax.plot(t, r, ":", color=col_pie[f], lw=1, label=f"centro pie {NOMBRE_PIE[f]}")
        ax.set_ylabel(f"{eje} [m]"); ax.legend(loc="upper left", ncol=3, fontsize=7)
    axs[0].set_title(f"Fase 5 ({NOMBRE_MODO[modo]}): el empujón dispara el DCM; el ZMP se "
                     "mueve hacia él para frenarlo", pad=22)
    axs[2].plot(t, 100 * log["margen_CP"], color="tab:orange", label="margen del CP")
    axs[2].plot(t, 100 * gr.filtrar(log["margen_CoP"], 5), color=C["cop"], lw=1,
                label="margen del CoP")
    axs[2].axhline(0, color="k", ls="--", lw=1)
    axs[2].set_ylabel("margen [cm]"); axs[2].legend(loc="lower left", fontsize=8)
    axs[2].set_title("CP dentro del polígono (> 0): basta mover el ZMP;  fuera (< 0): hace "
                     "falta un paso", fontsize=9)
    axs[3].plot(t, 100 * np.linalg.norm(log["vcom"], axis=1), color="k",
                label="|velocidad del CoM| [cm/s]")
    axs[3].plot(t, np.rad2deg(log["pitch"]) * 10, color="tab:blue", lw=0.8,
                label="pitch pelvis [0.1°]")
    axs[3].plot(t, np.rad2deg(log["roll"]) * 10, color="tab:green", lw=0.8,
                label="roll pelvis [0.1°]")
    axs[3].legend(loc="upper right", fontsize=8); axs[3].set_xlabel("tiempo [s]")
    marcar(axs)
    fig.tight_layout()
    rutas.append(gr.guardar(fig, CARPETA_RES, f"fase5_1_respuesta{sufijo}.png"))

    # 2. Vista superior --------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 7))
    for f in "LR":
        r = gr.rectangulo_cerrado(rectangulo_pie(*res["pies0"][f]))
        ax.plot(r[:, 0], r[:, 1], color=col_pie[f], lw=2, label=f"pie {NOMBRE_PIE[f]} inicial")
    for pa in res["pasos"]:
        pose = pa["pies_final"][pa["pie"]] if "pies_final" in pa else (pa["destino"], pa["R"])
        r = gr.rectangulo_cerrado(rectangulo_pie(*pose))
        ax.fill(r[:, 0], r[:, 1], color=col_pie[pa["pie"]], alpha=0.25)
        ax.plot(r[:, 0], r[:, 1], color=col_pie[pa["pie"]], lw=2, ls="--",
                label=f"paso de captura (pie {NOMBRE_PIE[pa['pie']]})")
        ax.plot(*pa["cp_T"], "X", ms=12, color="tab:orange", label=r"CP previsto al contacto $x_{cp}^T$")
        ax.plot(*pa["xi0"], "o", ms=8, mfc="none", color="tab:orange",
                label=r"CP al iniciar el paso $x_{cp}^0$")
        ax.plot(*pa["z_bar"], "s", ms=7, color="tab:purple", label=r"ZMP durante el paso $\bar x_z$")
    ax.plot(log["com"][:, 0], log["com"][:, 1], color=C["com"], label="CoM")
    ax.plot(log["dcm"][:, 0], log["dcm"][:, 1], color="tab:orange", lw=1, label="DCM / CP")
    ax.plot(log["zmp"][:, 0], log["zmp"][:, 1], color="tab:purple", lw=1, label="ZMP comandado")
    ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    ax.set_title("Vista superior: recorrido del CoM, del DCM (punto de captura) y del ZMP")
    fig.tight_layout()
    rutas.append(gr.guardar(fig, CARPETA_RES, f"fase5_2_vista_superior{sufijo}.png"))

    # 3. Barrido vs teoría -------------------------------------------------------------
    if barr is not None:
        rutas.append(grafica_barrido(barr, plt))

    # 4. Capturas -----------------------------------------------------------------------
    if res["capturas"]:
        n = len(res["capturas"])
        fig, axs = plt.subplots(1, n, figsize=(3.6 * n, 3.2))
        for ax, (titulo, img) in zip(np.ravel([axs]), res["capturas"]):
            ax.imshow(img); ax.axis("off"); ax.set_title(titulo, fontsize=8)
        fig.suptitle(f"Fase 5: empujones ({NOMBRE_MODO[modo]})")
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
        print("Barrido de impulsos (sin GUI)...")
        barr = barrido()
        res_b, _, teoria, teoria_paso = barr
        print("\nImpulso máximo recuperado [N s] (teoría: sin paso m ω d | con 1 paso "
              "m ω (d + L e^(-ωT))):")
        for d in DIRECCIONES:
            fila = "   ".join(f"{NOMBRE_MODO[m]}: "
                              f"{IMPULSOS[res_b[(d, m)]].max() if res_b[(d, m)].any() else 0:.0f}"
                              for m in NOMBRE_MODO)
            print(f"  {d:9s} teoría {teoria[d]:4.1f} | {teoria_paso[d]:4.1f}  ->  {fila}")
        gui = False

    print(f"Demostración: {NOMBRE_MODO[args.modo]}, guion {GUION}")
    res = simular(args.modo, GUION, gui=gui)
    imprimir_resumen(res, args.modo)
    rutas = graficas(res, args.modo, barr, mostrar=gui)
    print("Gráficas guardadas en:", CARPETA_RES)
    for r in rutas:
        print("   ", os.path.basename(r))
    if gui:
        import matplotlib.pyplot as plt
        print("\nCierra las ventanas de las gráficas y luego la de PyBullet para terminar.")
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
