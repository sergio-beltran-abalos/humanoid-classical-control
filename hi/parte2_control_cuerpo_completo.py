# =============================================================================
# Proyecto humanoide Hi - Parte 2: control de cuerpo completo con HQP  (tema 6.5)
#
# El robot (con gravedad y contactos reales en PyBullet) cumple una secuencia de
# objetivos visibles en la escena:
#   1) Mano derecha toca la esfera roja.
#   2) Mano izquierda toca la esfera roja de arriba (la derecha se prepara frente al pecho).
#   3) Gira la cintura hacia el pedestal (izquierda) y toma la caja con ambas manos.
#   4) Levanta la caja y la lleva hacia la mesa (derecha) girando la cintura.
#   5) Se agacha y deja la caja sobre la mesa baja.
#   6) Suelta la caja: retira las manos hacia el pecho (así los brazos no barren el pedestal).
#   7) Gira la cintura al frente con las manos en el pecho.
#   8) Baja los brazos (postura inicial).
# Cada objeto se pone verde cuando la mano llega (error < 2 cm, medido en la simulación).
# Estabilidad, en el piso: polígono de soporte (rectángulo verde translúcido bajo los pies),
# proyección del centro de masa (azul) y ZMP medido con las fuerzas de contacto (morado).
# Con movimientos lentos el ZMP casi coincide con la proyección del CdM; el robot no se cae
# mientras ambos queden dentro del polígono (si salen, el rectángulo se pone rojo).
# Giro de la cintura: disco en el piso con aguja gris (pedido) y aguja verde/naranja (medido).
# Pedestal y mesa se ponen rojos si el robot o la caja los atraviesan.
#
# Control (clase 06): en cada paso (100 Hz) se resuelve un HQP con ProxQP
#   T1 pies fijos (12)  >  T2 CdM sobre los pies (2)  >  T3 ambas manos (6)
#   > T4 cuerpo: altura de la pelvis, pelvis sin roll/yaw, giro de la cintura (4)
#   > T5 la cabeza mira el objetivo (2)  >  T6 postura (25)
# con límites articulares de posición y velocidad en todos los niveles.
# La solución nu se integra (modelo interno) y las posiciones articulares se envían
# como consignas a los motores (control PD de posición de PyBullet).
#
# Ejecutar:   python parte2_control_cuerpo_completo.py             (con ventana)
#             python parte2_control_cuerpo_completo.py --sin-gui   (solo cálculo, gráficas y capturas)
#             python parte2_control_cuerpo_completo.py --video     (además graba resultados/parte2.mp4)
# =============================================================================

# %% Librerías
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
# 1. Parámetros
# ============================================================================
DT = 0.01               # periodo de control [s] (100 Hz)
N_SUB = 4               # pasos de simulación por paso de control (PyBullet a 400 Hz)
# Ganancias de posición de los motores de PyBullet: piernas suaves (con ambos pies en el piso
# las piernas forman una cadena cerrada y motores muy rígidos se "empujan" entre sí)
KP_MOTOR = np.r_[[0.05]*12, [0.3]*13]
DQ_MAX = 2.0            # velocidad articular máxima permitida al HQP [rad/s]

# Ganancias K de cada tarea (v = dx_d + K e); constante de tiempo 1/K
K_PIES, K_COM, K_MANO, K_CUERPO, K_MIRAR, K_POST = 20.0, 10.0, 10.0, 5.0, 4.0, 1.0
TOL_OBJETIVO = 0.02     # error para considerar cumplido un objetivo [m]

# Escena (posiciones en el mundo [m]; el robot mira hacia +x, su derecha es -y)
ESFERA_1 = np.array([0.20, -0.17, 0.62])     # para la mano derecha
ESFERA_2 = np.array([0.15, 0.25, 0.78])      # para la mano izquierda (arriba)
CAJA = np.array([0.12, 0.26, 0.08])          # medidas de la caja (fondo, ancho, alto): las manos la toman
                                              # de los lados, casi a la altura de los hombros (brazos rectos)
ALTO_CAJA = 0.50                              # altura del centro de la caja sobre el pedestal
DIST_PEDESTAL, DIST_MESA = 0.22, 0.22         # distancia horizontal desde el eje de la cintura [m]
GIRO_TOMA = np.deg2rad(40)                    # el pedestal está a la izquierda: la cintura gira 40° para tomarla
GIRO_CAJA = np.deg2rad(-40)                   # la mesa está a la derecha: la cintura gira -40° para dejarla
                                              # (separados ~7 cm contando las manos, que sobresalen de la caja)
SUBIR_CAJA = 0.03                             # la caja se levanta 3 cm del pedestal al llevarla
ALTO_MESA = 0.44                              # mesa baja
BAJAR_PELVIS = 0.05                           # cuánto se agacha (doblando las rodillas) [m]
MIRAR_FRENTE = np.array([1.0, 0.0, 0.75])    # punto al que mira la cabeza sin objetivo
FRICCION = dict(lateralFriction=1.0, spinningFriction=0.02)    # pies - piso
CAMARA = (1.8, 30, -30, [0.08, -0.02, 0.48])  # distancia, yaw, pitch, objetivo (adelante a la derecha, desde arriba)


# %% =========================================================================
# 2. Robot, escena y estado inicial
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

# Polígono de soporte: con los pies alineados es el rectángulo que encierra ambas plantas
esquinas = np.vstack([pies_ref[s].act(c)[:2] for s in "lr" for c in SOLE_CORNERS])
x_lim = (esquinas[:, 0].min(), esquinas[:, 0].max())
y_lim = (esquinas[:, 1].min(), esquinas[:, 1].max())

def dentro_del_poligono(xy):
    return x_lim[0] <= xy[0] <= x_lim[1] and y_lim[0] <= xy[1] <= y_lim[1]

# Límites articulares (URDF)
q_min, q_max = robot.q_min.copy(), robot.q_max.copy()
dq_max = np.minimum(robot.dq_max, DQ_MAX)
for s in "lr":
    q_min[robot.idx[f"{s}_hip_calf_joint"]] = 0.2        # rodilla sin estirar del todo


# %% =========================================================================
# 3. Objetos de la escena y secuencia de objetivos (etapas)
# ============================================================================
def girar_alrededor_cintura(punto, giro):
    """ Gira un punto alrededor del eje vertical de la cintura """
    r = punto - centro_cintura
    c, s = np.cos(giro), np.sin(giro)
    return centro_cintura + np.array([c*r[0] - s*r[1], s*r[0] + c*r[1], r[2]])

def puntos_agarre(centro, giro):
    """ Las manos van a los lados de la caja (según su giro) """
    lado = np.array([-np.sin(giro), np.cos(giro), 0.0])*(CAJA[1]/2 + 0.005)
    return {"l": centro + lado, "r": centro - lado}

caja_inicio = girar_alrededor_cintura(np.array([DIST_PEDESTAL, 0, ALTO_CAJA]), GIRO_TOMA)                       # sobre el pedestal
caja_girada = girar_alrededor_cintura(np.array([DIST_MESA, 0, ALTO_CAJA + SUBIR_CAJA]), GIRO_CAJA)  # sobre la mesa, en el aire
caja_en_mesa = np.r_[caja_girada[:2], ALTO_MESA + CAJA[2]/2]
# al soltar la caja, las manos se retiran hacia el pecho (girado con la cintura), algo por fuera de la caja
PECHO = {"l": np.array([0.20, 0.17, 0.58]), "r": np.array([0.20, -0.17, 0.58])}   # brazos a medio estirar, codos sobre el pedestal
manos_pecho = {s: girar_alrededor_cintura(x, GIRO_CAJA) for s, x in PECHO.items()}
manos_pecho_frente = PECHO

# Objetos de la escena. El pedestal (izquierda) y la mesa (derecha) son angostos y la caja sobresale a
# los lados. No chocan con nada (no cambian la simulación), pero tienen forma de colisión para medir
# en cada paso la distancia de todo el robot y de la caja a cada mueble (getClosestPoints de PyBullet):
# si algo lo atraviesa, el mueble se pone rojo.
alto_pedestal = caja_inicio[2] - CAJA[2]/2
MUEBLES = {"pedestal": (np.r_[caja_inicio[:2], alto_pedestal/2], [0.06, 0.06, alto_pedestal], GIRO_TOMA, vis.GRIS),
           "mesa": (np.r_[caja_en_mesa[:2], ALTO_MESA/2], [0.06, 0.08, ALTO_MESA], GIRO_CAJA, (0.6, 0.45, 0.3, 1))}
id_mueble = {n: escena.caja(c, m, color, yaw=g, medible=True) for n, (c, m, g, color) in MUEBLES.items()}
id_esfera1 = escena.esfera(ESFERA_1, 0.03, vis.ROJO)
id_esfera2 = escena.esfera(ESFERA_2, 0.03, vis.ROJO)
id_caja = escena.caja(caja_inicio, CAJA, vis.ROJO, yaw=GIRO_TOMA, medible=True)

# Estabilidad: polígono de soporte (verde translúcido; rojo si el CdM o el ZMP salen),
# proyección del CdM en el piso (azul) y ZMP medido con las fuerzas de contacto (morado).
# Con movimientos lentos el ZMP casi coincide con la proyección del CdM; ambos deben quedar adentro.
id_soporte = escena.caja([np.mean(x_lim), np.mean(y_lim), 0.001], [x_lim[1] - x_lim[0], y_lim[1] - y_lim[0], 0.002],
                         (0.15, 0.75, 0.2, 0.35))
id_com = escena.esfera([com0[0], com0[1], 0.006], 0.016, vis.AZUL)
id_zmp = escena.esfera([com0[0], com0[1], 0.006], 0.012, vis.MORADO)

# Indicador del giro de la cintura: un "reloj" en el piso, al costado derecho del robot (lejos del cartel
# y de la mesa). Aguja gris = giro pedido; aguja naranja = hacia dónde apunta el torso (medido),
# se pone verde cuando llega (error < 3°). Ambas apuntan como el torso: 0° = hacia adelante (+x).
DIAL, LARGO_AGUJA = np.array([-0.05, -0.42]), 0.12
escena.disco([DIAL[0], DIAL[1], 0.002], LARGO_AGUJA + 0.02, color=(0.85, 0.85, 0.85, 1))
escena.caja([DIAL[0] + LARGO_AGUJA + 0.01, DIAL[1], 0.005], [0.02, 0.01, 0.004], (0.2, 0.2, 0.2, 1))   # marca de 0°
id_aguja_ref = escena.caja([0, 0, 0.007], [LARGO_AGUJA, 0.02, 0.008], (0.3, 0.3, 0.3, 1))
id_aguja_med = escena.caja([0, 0, 0.013], [LARGO_AGUJA, 0.03, 0.01], vis.VERDE)

def mover_aguja(cuerpo, giro, z):
    """ La aguja sale del centro del indicador y apunta en la dirección 'giro' """
    escena.mover(cuerpo, [DIAL[0] + LARGO_AGUJA/2*np.cos(giro), DIAL[1] + LARGO_AGUJA/2*np.sin(giro), z], giro)

mover_aguja(id_aguja_ref, 0.0, 0.007)
mover_aguja(id_aguja_med, 0.0, 0.013)

# Cada etapa lleva las referencias desde su valor al empezar la etapa hasta su valor final
# (mínimo jerk en T segundos) y luego las mantiene "espera" segundos. Lo que una etapa no
# indica vuelve a su valor de reposo (manos en su posición inicial, pelvis a su altura,
# cintura sin girar, cabeza al frente).
#   manos: {"r": punto, "l": punto}       caja: (centro, giro) si ambas manos sujetan la caja
#   evaluar: manos cuyo error se mide para decidir si el objetivo se cumplió
ETAPAS = [
    dict(titulo="Postura inicial", detalle="De pie, ambos pies fijos", T=1.0, espera=0.5),
    dict(titulo="1) Mano derecha -> esfera roja", detalle="La cabeza mira el objetivo",
         T=2.0, espera=1.0, manos={"r": ESFERA_1}, mirar=ESFERA_1, objeto=id_esfera1, evaluar="r"),
    dict(titulo="2) Mano izquierda -> esfera roja de arriba", detalle="La mano derecha se prepara frente al pecho",
         T=2.0, espera=1.0, manos={"l": ESFERA_2, "r": PECHO["r"]}, mirar=ESFERA_2, objeto=id_esfera2, evaluar="l"),
    dict(titulo="3) Tomar la caja con ambas manos", detalle="Gira la cintura hacia el pedestal; una mano a cada lado",
         T=2.5, espera=0.5, caja=(caja_inicio, GIRO_TOMA), cintura=GIRO_TOMA, mirar=caja_inicio, objeto=id_caja,
         evaluar="lr"),
    dict(titulo="4) Llevar la caja hacia la mesa", detalle="La levanta y gira la cintura de izquierda a derecha",
         T=5.0, espera=0.5, caja=(caja_girada, GIRO_CAJA), lleva_caja=True, apoyo="pedestal", cintura=GIRO_CAJA,
         mirar=caja_girada, objeto=id_caja, evaluar="lr"),
    dict(titulo="5) Agacharse y dejar la caja en la mesa", detalle=f"La pelvis baja {100*BAJAR_PELVIS:.0f} cm",
         T=3.0, espera=1.0, caja=(caja_en_mesa, GIRO_CAJA), lleva_caja=True, apoyo="mesa", cintura=GIRO_CAJA,
         pelvis=z_pelvis0 - BAJAR_PELVIS, mirar=caja_en_mesa, objeto=id_caja, evaluar="lr"),
    dict(titulo="6) Soltar la caja", detalle="Las manos se retiran hacia el pecho (sin girar todavia)",
         T=2.0, espera=0.3, manos=manos_pecho, cintura=GIRO_CAJA, mirar=caja_en_mesa),
    dict(titulo="7) Girar al frente", detalle="Con las manos en el pecho, la cintura vuelve a 0 grados",
         T=3.0, espera=0.3, manos=manos_pecho_frente),
    dict(titulo="8) Bajar los brazos", detalle="Vuelve a la postura inicial",
         T=2.0, espera=1.0),
]

def valores_finales(et):
    """ Valores de las referencias al final de la etapa """
    fin = dict(pelvis=et.get("pelvis", z_pelvis0), cintura=et.get("cintura", 0.0),
               mirar=et.get("mirar", MIRAR_FRENTE), caja=et.get("caja"))
    fin["manos"] = puntos_agarre(*et["caja"]) if "caja" in et else {s: et.get("manos", {}).get(s, manos0[s]) for s in "lr"}
    return fin


# %% =========================================================================
# 4. Bucle de control
# ============================================================================
escena.camara(*CAMARA)
ctl.colocar_de_pie(robot, pos0, quat0, qj0, KP_MOTOR)
bp, bq, qj = pos0.copy(), quat0.copy(), qj0.copy()     # modelo interno (referencia)
actual = dict(pelvis=z_pelvis0, cintura=0.0, mirar=MIRAR_FRENTE, caja=(caja_inicio, GIRO_TOMA), manos=dict(manos0))
# Pies en el modelo interno: siguen la posición (x, y) y el giro medidos de cada pie. Con los dos pies
# en el piso la cadena es cerrada: si un pie desliza 1 mm y las piernas insisten en la distancia original,
# los motores (control de posición muy rígido) se "pelean" y el torque de la cadera llega a su límite.
pies_obj = dict(pies_ref)
log = {k: [] for k in ["t", "etapa", "err", "com", "zmp", "pies", "tau", "q_cmd", "q_med", "holgura"]}
zmp_f = com0[:2].copy()                                 # ZMP medido, filtrado (pasa-bajos)
resumen = []
video = vis.iniciar_video(os.path.join(RESULTADOS, "parte2.mp4")) if GRABAR else None

escena.cartel("Parte 2: control de cuerpo completo (HQP)", "Objetivos: esferas rojas y caja roja (se ponen VERDES al lograrlos)",
              "En el piso: soporte (verde), CdM (azul) y ZMP (morado)", (0, 0, 0))
escena.esperar(3.0)
escena.capturar("inicio")

for i_et, et in enumerate(ETAPAS):
    ini, fin = actual, valores_finales(et)
    robot.update(robot.pin_q_from_state(bp, bq, qj))
    hombros = {s: robot.data.oMi[robot.model.getJointId(f"{s}_shoulder_pitch_joint")].translation.copy() for s in "lr"}
    holgura_min, choque = np.inf, None
    for k in range(int(round((et["T"] + et["espera"])/DT))):
        t = k*DT
        # ---- referencias de la etapa (mínimo jerk entre el inicio y el final) ----
        z_p, dz_p = ctl.minimo_jerk(ini["pelvis"], fin["pelvis"], t, et["T"])
        yaw_c, _ = ctl.minimo_jerk(ini["cintura"], fin["cintura"], t, et["T"])
        mirar, _ = ctl.minimo_jerk(ini["mirar"], fin["mirar"], t, et["T"])
        if et.get("lleva_caja"):
            # Las manos llevan la caja: sus referencias salen de la trayectoria de la caja
            c0, c1 = (ini["caja"][0], ini["caja"][1]), (fin["caja"][0], fin["caja"][1])
            agarre = lambda tt: puntos_agarre(ctl.minimo_jerk(c0[0], c1[0], tt, et["T"])[0],
                                              float(ctl.minimo_jerk(c0[1], c1[1], tt, et["T"])[0]))
            manos_ref, siguiente = agarre(t), agarre(t + DT)
            manos_vel = {s: (siguiente[s] - manos_ref[s])/DT for s in "lr"}
        else:
            # Cada mano se mueve en arco alrededor de su hombro (como un brazo real)
            mj = {s: ctl.arco_mano(ini["manos"][s], fin["manos"][s], hombros[s], t, et["T"]) for s in "lr"}
            manos_ref, manos_vel = {s: mj[s][0] for s in "lr"}, {s: mj[s][1] for s in "lr"}

        # ---- tareas sobre el modelo interno y HQP ----
        q = robot.pin_q_from_state(bp, bq, qj)
        robot.update(q)
        S = robot.S_world(q)
        J1, v1 = zip(*[ctl.tarea_pie(robot, PIES[s], q, S, pies_obj[s], K_PIES) for s in "lr"])
        J3, v3 = zip(*[ctl.tarea_posicion(robot, MANOS[s], q, S, manos_ref[s], manos_vel[s], K_MANO) for s in "lr"])
        J4a, v4a = ctl.tarea_altura(robot, "base_link", q, S, z_p, dz_p, K_CUERPO)
        # pelvis sin roll ni yaw; el pitch queda libre (el robot se inclina lo necesario para alcanzar).
        # (fijar también el pitch deja sin grados de libertad libres a las piernas y el HQP oscila)
        J4b, v4b = ctl.tarea_orientacion(robot, "base_link", q, S, np.eye(3), K_CUERPO, ejes=(0, 2))
        J4c, v4c = ctl.tarea_orientacion(robot, "waist_yaw_link", q, S, pin.utils.rpyToMatrix(0, 0, float(yaw_c)),
                                         K_CUERPO, ejes=(2,))
        tareas = [(np.vstack(J1), np.concatenate(v1)),                                     # T1 pies
                  ctl.tarea_com(robot, q, S, com0, np.zeros(3), K_COM, ejes=(0, 1)),        # T2 CdM
                  (np.vstack(J3), np.concatenate(v3)),                                     # T3 manos
                  (np.vstack([J4a, J4b, J4c]), np.r_[v4a, v4b, v4c]),                      # T4 cuerpo
                  ctl.tarea_mirar(robot, "head_pitch_link", q, S, mirar, K_MIRAR),          # T5 cabeza
                  ctl.tarea_postura(robot, qj, qj0, K_POST)]                                # T6 postura
        nu = ctl.resolver_hqp(tareas, *ctl.limites(qj, q_min, q_max, dq_max))
        bp, bq, qj = robot.integrate_state(bp, bq, qj, nu, DT)

        # ---- motores y simulación ----
        for i in range(N_SUB):
            ctl.enviar_a_motores(robot, qj - (N_SUB - 1 - i)/N_SUB*DT*nu[6:], nu[6:], KP_MOTOR)
            p.stepSimulation()

        # ---- medición en el robot simulado ----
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

        # ---- visualización ----
        if et.get("lleva_caja"):                     # la caja va entre las manos
            d = manos_m["l"] - manos_m["r"]
            escena.mover(id_caja, 0.5*(manos_m["l"] + manos_m["r"]), np.arctan2(-d[0], d[1]))
        # holgura a los muebles: todo el robot y la caja que lleva (salvo con el mueble del que sale o
        # en el que se apoya)
        h_paso = np.inf
        for n in MUEBLES:
            holgura, link = vis.Escena.distancia(robot.robot_id, id_mueble[n])
            parte = "-" if link is None else ("base_link" if link < 0 else p.getJointInfo(robot.robot_id, link)[12].decode())
            if et.get("lleva_caja") and n != et["apoyo"]:
                d_caja = vis.Escena.distancia(id_caja, id_mueble[n])[0]
                if d_caja < holgura:
                    holgura, parte = d_caja, "caja"
            if holgura < holgura_min:
                holgura_min, choque = holgura, f"{parte} - {n}"
            escena.color(id_mueble[n], MUEBLES[n][3] if holgura > 0 else vis.ROJO)
            h_paso = min(h_paso, holgura)
        log["holgura"].append(h_paso)
        cumplido = err < TOL_OBJETIVO
        dentro = dentro_del_poligono(com_m[:2]) and dentro_del_poligono(zmp_f)
        escena.mover(id_com, [com_m[0], com_m[1], 0.006])
        escena.mover(id_zmp, [zmp_f[0], zmp_f[1], 0.006])
        # giro medido de la cintura (respecto del mundo): rumbo de la pelvis + ángulo de la articulación.
        # (el rumbo del eje x del torso no sirve: al inclinarse hacia adelante su proyección se deforma)
        giro_med = p.getEulerFromQuaternion(bqm)[2] + qjm[robot.idx["waist_yaw_joint"]]
        mover_aguja(id_aguja_ref, fin["cintura"], 0.007)
        mover_aguja(id_aguja_med, giro_med, 0.013)
        escena.color(id_aguja_med, vis.VERDE if abs(giro_med - fin["cintura"]) < np.deg2rad(3) else vis.NARANJA)
        escena.color(id_soporte, (0.15, 0.75, 0.2, 0.35) if dentro else (0.9, 0.1, 0.1, 0.5))
        if "objeto" in et:
            escena.color(et["objeto"], vis.VERDE if cumplido else vis.ROJO)
        if k % 5 == 0:
            escena.linea("com_vertical", com_m, [com_m[0], com_m[1], 0.006], (0.15, 0.35, 0.9), 2)
            escena.texto("com_txt", "CdM", [com_m[0] - 0.02, com_m[1] - 0.12, 0.03], (0.15, 0.35, 0.9), 1.1)
            escena.texto("zmp_txt", "ZMP", [zmp_f[0] - 0.02, zmp_f[1] + 0.06, 0.03], (0.55, 0.2, 0.8), 1.1)
            escena.texto("cintura_txt", f"giro cintura: {np.rad2deg(giro_med):+4.0f} (pedido {np.rad2deg(fin['cintura']):+.0f}) grados",
                         [DIAL[0], DIAL[1] - 0.05, 0.06], (0.8, 0.4, 0), 1.1)
            estado = "" if np.isnan(err) else f"error mano-objetivo: {100*err:4.1f} cm -> {'CUMPLIDO' if cumplido else 'en camino'}   |   "
            escena.cartel(et["titulo"], et["detalle"], estado + f"CdM y ZMP dentro del soporte: {'SI' if dentro else 'NO'}",
                          (0, 0.55, 0) if cumplido else (0.1, 0.1, 0.6))
        escena.esperar(DT)

    escena.capturar(et["titulo"].split(" ->")[0][:32])
    resumen.append(dict(etapa=et["titulo"], err=err, com_dentro=dentro, desliz=desliz, holgura=holgura_min, choque=choque))
    actual = dict(fin)
    actual["manos"] = {s: manos_ref[s] for s in "lr"}
    if fin["caja"] is None:
        actual["caja"] = ini["caja"]

escena.cartel("Parte 2 TERMINADA", "Objetivos cumplidos: " +
              f"{sum(r['err'] < TOL_OBJETIVO for r in resumen)} de {sum(not np.isnan(r['err']) for r in resumen)}", "",
              (0, 0.55, 0))
escena.esperar(3.0)
vis.detener_video(video)


# %% =========================================================================
# 5. Resultados
# ============================================================================
L = {k: np.array(v) for k, v in log.items()}
print("\n=== Resultados por etapa (medidos en la simulación, al final de cada etapa) ===")
print(f"{'etapa':48s} {'error mano [cm]':>16s} {'cumplido':>9s} {'CdM/ZMP dentro':>15s} {'desliz. pies [mm]':>18s} "
      f"{'holgura a muebles [cm]':>23s}  {'lo mas cercano'}")
for r in resumen:
    error = "-" if np.isnan(r["err"]) else f"{100*r['err']:.2f}"
    cumplido = "-" if np.isnan(r["err"]) else ("SI" if r["err"] < TOL_OBJETIVO else "NO")
    print(f"{r['etapa']:48s} {error:>16s} {cumplido:>9s} {'SI' if r['com_dentro'] else 'NO':>15s} {1e3*r['desliz']:>18.2f} {100*r['holgura']:>23.1f}  {r['choque']}")
ddq = np.diff(L["q_cmd"], 2, axis=0)/DT**2
k_dd, j_dd = np.unravel_index(np.abs(ddq).argmax(), ddq.shape)
print(f"\nAceleración articular máxima de las consignas: {np.abs(ddq).max():.1f} rad/s^2 en {robot.joint_names[j_dd]} "
      f"a t = {L['t'][k_dd + 1]:.2f} s (suavidad del movimiento)")
print(f"Error máximo de seguimiento articular (consigna vs medido): {np.abs(L['q_cmd'] - L['q_med']).max():.3f} rad")
k_tau, j_tau = np.unravel_index(np.abs(L["tau"]).argmax(), L["tau"].shape)
print(f"Torque máximo: {np.abs(L['tau']).max():.1f} Nm en {robot.joint_names[j_tau]} a t = {L['t'][k_tau]:.2f} s "
      f"(límite de ese motor: {robot.tau_max[j_tau]:.1f} Nm)")

t = L["t"]

def margen(xy):
    """ Distancia de un punto al borde del polígono de soporte [m]: > 0 adentro, < 0 afuera """
    return np.minimum.reduce([xy[:, 0] - x_lim[0], x_lim[1] - xy[:, 0], xy[:, 1] - y_lim[0], y_lim[1] - xy[:, 1]])

# Cada gráfica responde una pregunta; la línea de referencia dice de qué lado debe quedar la curva
fig, ax = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
ax[0].plot(t, 100*L["err"], "m", label="error medido")
ax[0].axhline(100*TOL_OBJETIVO, color="g", ls="--", label="tolerancia: 2 cm")
ax[0].set_ylim(0, 40); ax[0].set_ylabel("[cm]")
ax[0].set_title("a) ¿La mano llega al objetivo?  Al empezar cada etapa el objetivo está lejos; "
                "la curva debe bajar de la línea verde", fontsize=10, loc="left")
ax[1].plot(t, 100*margen(L["com"][:, :2]), "C0", label="CdM")
ax[1].plot(t, 100*margen(L["zmp"]), color="purple", lw=0.8, label="ZMP")
ax[1].axhline(0, color="r", ls="--", label="borde del soporte (se cae)")
ax[1].set_ylim(-1, 10); ax[1].set_ylabel("[cm]")
ax[1].set_title("b) ¿Está estable?  Distancia del CdM y del ZMP al borde del polígono de soporte: "
                "debe ser > 0", fontsize=10, loc="left")
ax[2].plot(t, 100*np.max(np.abs(L["tau"])/robot.tau_max, axis=1), "k", lw=0.8, label="motor más exigido")
ax[2].axhline(100, color="r", ls="--", label="torque máximo del motor")
ax[2].set_ylim(0, 110); ax[2].set_ylabel("[%]")
ax[2].set_title("c) ¿Los motores aguantan?  Torque / torque máximo del motor más exigido: "
                "debe ser < 100 %", fontsize=10, loc="left")
ax[3].plot(t, 100*np.minimum(L["holgura"], 0.2), "C2", label="distancia mínima")
ax[3].axhline(0, color="r", ls="--", label="contacto")
ax[3].set_ylim(-5, 20); ax[3].set_ylabel("[cm]"); ax[3].set_xlabel("t [s]")
ax[3].set_title("d) ¿Atraviesa los muebles?  Distancia del robot y de la caja al pedestal y la mesa: "
                "debe ser > 0", fontsize=10, loc="left")
cambios = np.r_[0, np.where(np.diff(L["etapa"]))[0] + 1]
for a in ax:
    for c_ in cambios:
        a.axvline(t[c_], color="gray", lw=0.6)
    a.grid(True, alpha=0.4)
    a.legend(loc="upper right", fontsize=8)
for c_, et in zip(cambios[1:], ETAPAS[1:]):
    ax[0].text(t[c_] + 0.1, 36, et["titulo"][:2], fontsize=10)
fig.suptitle("Parte 2: control de cuerpo completo (líneas grises = cambio de etapa)")
fig.tight_layout()
fig.savefig(os.path.join(RESULTADOS, "parte2_resultados.png"), dpi=110)
escena.guardar_capturas(os.path.join(RESULTADOS, "parte2_capturas.png"), "Parte 2: final de cada etapa")
print("Gráficas guardadas en la carpeta 'resultados'")
if USE_GUI:
    plt.show()
robot.desconectar()
