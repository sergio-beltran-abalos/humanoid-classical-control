# =============================================================================
# Proyecto humanoide Hi - Parte 5: optimización de trayectorias
# (sílabo 6.7.1 transcripción directa, 6.7.2 shooting directo, 6.7.3 colocación directa,
#  6.7.4 iLQR; modelos simplificados 6.4.5; notas de clase 07 sección 5)
#
# El robot hace dos movimientos que no se pueden "programar a mano": hay que optimizarlos.
#   a) Salto en el lugar: se agacha, se impulsa, despega los dos pies y aterriza.
#      El plan del CdM y de la fuerza del piso sale de un problema de optimización con el
#      modelo de masa puntual (vertical) y el péndulo de altura variable VHIP (horizontal),
#      transcrito de dos formas: colocación directa y shooting directo (deben dar lo mismo).
#   b) Patada: se apoya en el pie izquierdo, lleva la pierna derecha atrás y patea una pelota
#      hacia el arco. El golpe (pie en la pelota a 1.2 m/s) se optimiza con iLQR sobre la
#      dinámica no lineal de la pierna, respetando la velocidad de los motores y sin rozar el piso.
# Los dos planes se ejecutan con el control dinámico por torques de la parte 4 (QP con
# dinámica de base flotante, contactos y límites).
# Marcadores: las huellas se ponen verdes con el pie en el aire; la marca de golpe se pone
# verde si el pie llega a la pelota; los postes del arco se ponen verdes con el GOL.
#
# Ejecutar:   python parte5_optimizacion_trayectorias.py             (con ventana)
#             python parte5_optimizacion_trayectorias.py --sin-gui   (solo cálculo, gráficas y capturas)
#             python parte5_optimizacion_trayectorias.py --video     (además graba resultados/parte5.mp4)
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
# 1. Parámetros
# ============================================================================
DT = 1/500              # periodo de control = paso de simulación [s] (500 Hz)
G = 9.81
FRICCION = dict(lateralFriction=1.0, spinningFriction=0.02)    # pies - piso
KP_MOTOR = np.r_[[0.05]*12, [0.3]*13]                          # solo para ponerlo de pie al inicio

def pd(kp):
    return kp, 2*np.sqrt(kp)
K_COM, K_TORSO, K_POST, K_PIE, K_ART = pd(100.0), pd(100.0), pd(30.0), pd(400.0), pd(400.0)
PESO = dict(com=100.0, torso=10.0, postura=0.02, pie=100.0, art=100.0)

# a) salto en el lugar
T_APOYO, T_VUELO, T_ATERRIZAJE = 0.7, 0.10, 0.7   # duración de las fases del plan [s]
PESO_COM_SALTO = 3000.0                           # el CdM debe seguir el plan casi exacto
H_PIE = 0.03                                      # cuánto recoge los pies en el vuelo [m]
CAMARA_LENTA = 0.1                                # con ventana: el vuelo se ve 10 veces más lento
MARGEN_LENTA = (0.10, 0.15)                       # cámara lenta desde 0.10 s antes del despegue hasta 0.15 s después del plan
REGLA = 0.03                                      # regla junto al pie derecho: 0 a 3 cm, marcas cada 1 cm

# b) patada
ROLL_PATADA = -0.10                               # cadera derecha abierta: el pie pasa lejos del otro
Q_ATRAS = np.array([0.3, 1.0, -0.5])              # pierna atrás [cadera pitch, rodilla, tobillo pitch]
V_GOLPE = 1.2                                     # velocidad del pie al golpear [m/s]
N_ILQR, DT_ILQR = 40, 0.01                        # horizonte del iLQR: 0.4 s
DQ_ILQR = 4.5                                     # velocidad articular máx. en el plan (motor: 5.5 rad/s)
Q_LIM = (np.array([-1.5, 0.2, -0.9]), np.array([1.5, 2.0, 0.75]))   # la rodilla no se estira del todo
MARGEN_PISO = 0.01                                # la suela pasa al menos 1 cm sobre el piso
RADIO_BOLA, MASA_BOLA = 0.06, 0.15
BOLA0 = np.array([0.24, -0.03, RADIO_BOLA])
ADENTRO = 0.02                                    # el plan apunta 2 cm "dentro" de la pelota (golpe firme):
                                                  # con un error del plan menor que eso igual la golpea de lleno
ARCO_X, ARCO_Y, ARCO_ANCHO, ARCO_ALTO = 1.40, -0.05, 0.50, 0.30
PUNTA = SOLE_OFFSET + [0.085, 0, 0.02]            # punto del pie que golpea (en el tobillo)
SUELA = [SOLE_OFFSET + [0.085, 0, 0], SOLE_OFFSET + [-0.09, 0, 0]]   # punta y talón de la planta


# %% =========================================================================
# 2. Robot y controlador
# ============================================================================
robot = HiRobot(use_gui=USE_GUI, gravedad=-9.81, dt_sim=DT)
escena = vis.Escena(USE_GUI)
for s in "lr":
    p.changeDynamics(robot.robot_id, robot.link_ids[f"{s}_ankle_roll_link"], **FRICCION)
cd = dyn.ControlDinamico(robot)
cd.dq_max = robot.dq_max                          # límites reales de los motores
MASA = robot.mass

qj0 = robot.postura_nominal()
quat0 = np.array([0., 0., 0., 1.])
pos0 = robot.base_sobre_piso(qj0, quat0)
robot.update(robot.pin_q_from_state(pos0, quat0, qj0))
R_PELVIS = robot.pose("base_link").rotation.copy()
NOMBRES = robot.joint_names
PIERNA = [NOMBRES.index(n) for n in ("r_hip_pitch_joint", "r_hip_calf_joint", "r_ankle_pitch_joint")]
FIJAS = [NOMBRES.index(n) for n in ("r_hip_roll_joint", "r_hip_thigh_joint", "r_ankle_roll_joint")]
USO = []                                         # torque / torque máximo del motor más exigido, en cada paso


def de_pie():
    """ Pone al robot de pie (control de posición) y pasa a control por torque """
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
    """ Resuelve el QP, envía los torques y avanza la simulación un paso """
    tau, _ = cd.resolver(tareas)
    dyn.enviar_torques(robot, tau)
    USO.append(np.max(np.abs(tau)/robot.tau_max))
    p.stepSimulation()
    return tau


def inclinacion():
    _, bq = p.getBasePositionAndOrientation(robot.robot_id)
    return np.rad2deg(np.abs(p.getEulerFromQuaternion(bq)[:2]).max())


def contacto_pie(nombre):
    """ Fuerza normal del piso sobre un pie (contactos de PyBullet) """
    link = robot.link_ids[nombre.replace("sole", "ankle_roll_link")]
    return sum(c[9] for c in p.getContactPoints(robot.robot_id, robot.plane_id, link))


class Reloj:
    """ Con ventana, mantiene la animación en tiempo real; velocidad < 1: cámara lenta (puede cambiar en el camino) """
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
# 3. a) Salto en el lugar: plan óptimo (colocación vs shooting) y ejecución
# ============================================================================
def prueba_salto():
    """
    Plan (trayectorias.PlanSalto): fases apoyo -> vuelo -> aterrizaje de duración fija.
      vertical:   m z'' = f_z - m g;  f_z >= 0 en el apoyo, f_z = 0 en el vuelo;
                  la altura del CdM y su velocidad de subida están limitadas por las piernas
                  y por la velocidad de los motores (restricciones de estado);
      horizontal: VHIP x'' = (f_z/(m z)) (x - p), con el CdP p dentro de los pies.
    Costo: fuerzas suaves y cercanas al peso. Se resuelve con colocación y con shooting.
    Ejecución: en el apoyo el QP sigue el CdM y la fuerza del plan; en el vuelo no hay contactos
    (cd.pies = []) y los pies se recogen; al tocar el piso vuelven los contactos y sigue el plan
    del aterrizaje desde el instante del contacto real.
    """
    titulo = "a) Salto en el lugar: trayectoria optima del CdM (transcripcion directa)"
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
    print(f"a) plan offline del salto: colocación directa {sol['colocacion']['n_var']} variables ({1000*tiempo['colocacion']:.0f} ms), "
          f"shooting directo simple {sol['shooting']['n_var']} variables ({1000*tiempo['shooting']:.0f} ms); diferencia máx {1000*dif:.4f} mm")
    S = sol["colocacion"]
    huellas = {s: escena.huella(pies0[s][:2], PIE_LARGO, PIE_ANCHO, vis.GRIS) for s in pies0}
    id_plan, id_com = escena.esfera(c0, 0.02, (0.55, 0.55, 0.55, 0.5)), escena.esfera(c0, 0.015, vis.AZUL)
    # regla junto a la punta del pie derecho (del lado de la cámara): barra vertical y marcas cada 1 cm
    x_regla, y_regla = pies0["r_sole"][0] + PIE_LARGO/2 + 0.03, pies0["r_sole"][1]
    regla = [escena.caja([x_regla, y_regla, REGLA/2], [0.004, 0.004, REGLA], (0.1, 0.1, 0.1, 1))]
    regla += [escena.caja([x_regla, y_regla, h], [0.02, 0.004, 0.002], (0.1, 0.1, 0.1, 1))
              for h in np.arange(0.0, REGLA + 1e-6, 0.01)]
    marca_pie = escena.caja([x_regla - 0.02, y_regla, 0.0], [0.03, 0.006, 0.003], vis.ROJO)     # altura actual de los pies
    marca_max = escena.caja([x_regla + 0.02, y_regla, 0.0], [0.03, 0.006, 0.003], vis.VERDE)    # máxima alcanzada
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
        # ---- fases ----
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
        else:                                     # en el aire: recoger los pies y estirarlos para aterrizar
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
        h_pies = max(min(pies_z), 0.0)                    # altura del pie más bajo sobre el piso
        if aire:
            h_max = max(h_max, h_pies)
        for clave, valor in zip(log, [t, cd.c.copy(), c_d, f[1], sum(fz.values()), pies_z, aire, inclinacion()]):
            log[clave].append(valor)
        # ---- visualización ----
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
                texto = {"apoyo": "Fase de apoyo: se agacha y se impulsa (sigue la trayectoria optima del CdM)",
                         "vuelo": "Fase de vuelo: sin contactos (huellas verdes), recoge los pies",
                         "aterrizaje": "Fase de aterrizaje: sigue el plan desde el contacto real"}[fase]
                escena.cartel(titulo, texto, f"pies a {100*h_pies:.1f} cm del piso (max {100*h_max:.1f} cm)  |  "
                              f"fuerza de contacto vertical {sum(fz.values()):4.0f} N" +
                              (f"  |  CAMARA LENTA x{1/CAMARA_LENTA:.0f}" if lenta else ""),
                              (0, 0.55, 0) if aire else (0, 0, 0), x=0.0, z=0.32)
            reloj.esperar(t)
        for t_cap, etq in [(0.55, "a) se agacha e impulsa"), (None, "a) en el aire"), (1.3, "a) aterrizo")]:
            if (t_cap is not None and abs(t - t_cap) < DT/2) or (t_cap is None and aire and t_desp and
                                                                  abs(t - t_desp - 0.04) < DT/2):           # punto más alto del vuelo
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
# 4. b) Patada a la pelota: golpe optimizado con iLQR
# ============================================================================
def pierna_ilqr():
    """ Modelo de la pierna derecha (pelvis fija, cadera abierta ROLL_PATADA) para el iLQR """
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
    Cinemática inversa con el modelo, antes de moverse: la postura de apoyo simple a la que el
    control va a llevar al robot (pierna derecha atrás, pelvis derecha, planta izquierda donde
    está y CdM sobre el pie izquierdo). Incógnitas: posición de la pelvis y pierna izquierda (9);
    ecuaciones: pose de la planta izquierda (6) y CdM (3). Gauss-Newton.
    """
    m, d = robot.model, robot.data
    fid = robot.fid["l_sole"]
    pin.framesForwardKinematics(m, d, cd.q)
    M_pie = d.oMf[fid].copy()
    q = cd.q.copy()
    q[robot.pin_q_indices] = q_post
    q[robot.pin_q_indices[PIERNA]] = Q_ATRAS
    col = np.r_[0:3, robot.pin_v_indices[:6]]          # traslación de la pelvis y pierna izquierda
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
    """ Postes y travesaño (solo visuales) y una red al fondo (sólida, para frenar la pelota) """
    y0, y1 = ARCO_Y - ARCO_ANCHO/2, ARCO_Y + ARCO_ANCHO/2
    partes = [escena.caja([ARCO_X, y, ARCO_ALTO/2], [0.03, 0.03, ARCO_ALTO], vis.GRIS) for y in (y0, y1)]
    partes.append(escena.caja([ARCO_X, ARCO_Y, ARCO_ALTO], [0.03, ARCO_ANCHO + 0.03, 0.03], vis.GRIS))
    red = escena.caja([ARCO_X + 0.25, ARCO_Y, ARCO_ALTO/2], [0.02, ARCO_ANCHO + 0.2, ARCO_ALTO],
                      (0.85, 0.85, 0.9, 0.5), solida=True)
    linea = escena.caja([ARCO_X, ARCO_Y, 0.001], [0.01, ARCO_ANCHO, 0.002], (1, 1, 1, 1))
    return partes, [red, linea]


def prueba_patada():
    """
    Planificación offline + seguimiento en línea (como el salto): el golpe se optimiza antes de
    moverse y después se ejecuta todo seguido, sin pausas.
    0) Plan offline, con el robot quieto de pie:
       - cinemática inversa con el modelo: dónde quedará la pelvis en apoyo simple (el iLQR usa
         un modelo reducido: la pierna con la pelvis fija);
       - iLQR (sílabo 6.7.4): desde la pierna quieta atrás, el punto de golpe debe llegar a la
         pelota con velocidad V_GOLPE hacia adelante en 0.4 s. Costos suaves: torques, velocidad
         de los motores, límites articulares y altura de la suela sobre el piso;
       - mientras patea, el CdM se mantiene sobre el pie: la pelvis retrocede lo que la pierna
         adelanta el CdM. Ese corrimiento se calcula con el plan y se corrige el objetivo
         (segunda pasada del iLQR, arrancando de la primera solución).
    1) Doble apoyo: transfiere el peso al pie izquierdo (CdM sobre el pie, mínimo jerk).
    2) Apoyo simple (cd.pies = ["l_sole"]): lleva la pierna derecha atrás (Q_ATRAS).
    3) Golpe: el QP sigue la trayectoria óptima con una tarea articular (realimentación)
       a* = q''_plan + Kd (q'_plan - q') + Kp (q_plan - q).
    4) Frena la pierna, apoya el pie derecho y el CdM vuelve al centro.
    """
    titulo = "b) Patada: trayectoria optima del golpe con iLQR"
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
    # ---- 0) plan offline: el robot espera quieto de pie mientras se optimiza ----
    if USE_GUI:
        escena.cartel(titulo, "Planificacion offline: el robot espera de pie mientras se optimiza el golpe (iLQR)",
                      "", x=0.3)
    t0 = time.perf_counter()
    q_prev, pelvis_prev = postura_prevista(q_post, c_apoyo)
    golpe = BOLA0 - [RADIO_BOLA - ADENTRO, 0, 0]
    corrimiento, U = np.zeros(3), None
    for pasada in range(2):
        p_obj = R_PELVIS.T @ (golpe - pelvis_prev - corrimiento)
        p_obj[1] = L_ilqr.punto(Q_ATRAS)[0][1]                # la pierna (3 gdl) se mueve en su plano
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
    print(f"b) plan offline: pelvis prevista {np.round(pelvis_prev, 3)}; iLQR {len(historia) - 1} iteraciones en "
          f"{t_ilqr:.1f} s; error del golpe {1000*historia[-1, 0]:.1f} mm y {historia[-1, 1]:.2f} m/s; "
          f"corrimiento de la pelvis al patear {100*corrimiento[0]:.1f} cm")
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
        # ---- fases ----
        if fase == "asentar" and t >= T_ASENT:
            fase = "peso"
        elif fase == "peso" and t >= t_lev:
            fase, cd.pies, q_ini = "levantar", ["l_sole"], cd.qj[PIERNA].copy()
        elif fase == "levantar" and t >= t_lev + T_LEV:
            fase = "esperar"
        elif fase == "esperar" and t >= t_lev + T_LEV + T_ESP:
            fase, t_pat = "patear", t
            err_pelvis = Mb.translation - pelvis_prev           # ¿acertó la predicción del plan offline?
        elif fase == "patear" and t >= t_pat + N_ILQR*DT_ILQR:
            fase, t_fr = "frenar", t
        elif fase == "frenar" and t >= t_fr + T_FRENO:
            fase, t_baja, p_baja = "bajar", t, cd.marco("r_sole")[0].translation.copy()
        elif fase == "bajar" and t >= t_baja + T_BAJA:
            fase, t_vuelta, cd.pies = "volver", t, ["l_sole", "r_sole"]
        elif fase == "volver" and t >= t_vuelta + T_VUELTA + 1.5:
            break
        # ---- tareas ----
        tareas = [cd.tarea_orientacion("base_link", R_PELVIS, *K_TORSO, PESO["torso"]),
                  cd.tarea_postura(qj0 if fase in ("asentar", "volver") else q_post, *K_POST, PESO["postura"])]
        if fase == "peso":
            c_d, dc_d, ddc_d = dyn.minimo_jerk_pva(c0, c_apoyo, t - T_ASENT, T_PESO)
        elif fase == "volver":
            c_d, dc_d, ddc_d = dyn.minimo_jerk_pva(c_apoyo, c0, t - t_vuelta, T_VUELTA)
        else:
            c_d, dc_d, ddc_d = (c0 if fase == "asentar" else c_apoyo), np.zeros(3), np.zeros(3)
        tareas.append(cd.tarea_com(c_d, dc_d, ddc_d, *K_COM, PESO["com"]))
        if fase in ("levantar", "esperar", "patear", "frenar"):     # cadera abierta, sin girar el pie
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
        elif fase == "frenar":                        # 50 ms sin frenar (acompaña el golpe) y luego frena
            tareas.append(cd.tarea_articulaciones(PIERNA, np.zeros(3) if t < t_fr + 0.05 else -15.0*cd.dqj[PIERNA],
                                                  PESO["art"]))
        elif fase == "bajar":                         # arco de 4 cm hasta su huella
            s_, meta = t - t_baja, pies0["r_sole"]
            pxy, vxy, axy = dyn.minimo_jerk_pva(p_baja[:2], meta[:2], s_, T_BAJA)
            if s_ < T_BAJA/2:
                pz, vz, az = dyn.minimo_jerk_pva(p_baja[2], 0.04, s_, T_BAJA/2)
            else:
                pz, vz, az = dyn.minimo_jerk_pva(0.04, meta[2] - 0.003, s_ - T_BAJA/2, T_BAJA/2)
            tareas += [cd.tarea_posicion("r_sole", np.r_[pxy, pz], np.r_[vxy, vz], np.r_[axy, az], *K_PIE, PESO["pie"]),
                       cd.tarea_orientacion("r_sole", np.eye(3), *K_PIE, 30.0)]
        paso(tareas)
        # ---- medición ----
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
        # ---- visualización ----
        if k % 10 == 0:
            if USE_GUI:
                texto = {"asentar": "Doble apoyo (plan offline listo)",
                         "peso": "Doble apoyo: transfiere el peso al pie izquierdo (linea azul: CdM)",
                         "levantar": "Apoyo simple: lleva la pierna derecha atras",
                         "esperar": "Apoyo simple: listo para patear",
                         "patear": f"Golpe: sigue la trayectoria optima del iLQR (pie a {V_GOLPE} m/s)",
                         "frenar": "Frena la pierna", "bajar": "Apoya el pie derecho",
                         "volver": "Doble apoyo: el CdM vuelve al centro"}[fase]
                info = ("GOL" if gol else "afuera") if gol is not None else (
                    f"pelota a {ARCO_X - pos_b[0]:.2f} m del arco" if t_golpe else
                    f"iLQR: {len(historia) - 1} iteraciones, error del plan {1000*historia[-1, 0]:.0f} mm")
                escena.cartel(titulo, texto, info, (0, 0.55, 0) if gol else (0, 0, 0), x=0.3)
                escena.linea("cdm", [cd.c[0], cd.c[1], 0.002], [cd.c[0], cd.c[1], 0.03], (0.15, 0.35, 0.9), 6)
            reloj.esperar(t)
        if fase == "esperar" and abs(t - (t_lev + T_LEV + 0.2)) < DT/2:
            escena.capturar("b) pierna atras")
        if t_golpe is not None and abs(t - t_golpe - 0.02) < DT/2:
            escena.capturar("b) golpe")
        if gol is not None and not cap_gol and pos_b[0] > ARCO_X + 0.1:
            escena.capturar("b) GOL" if gol else "b) afuera")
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
# 5. Ejecutar las pruebas
# ============================================================================
video = vis.iniciar_video(os.path.join(RESULTADOS, "parte5.mp4")) if GRABAR else None
t0 = time.time()
R = {}
if "a" in SOLO:
    escena.camara(0.55, 0, -2, [0.05, 0.0, 0.08])            # de costado, a la altura de los pies
    R["a"] = prueba_salto()
if "b" in SOLO:
    escena.camara(1.9, 35, -20, [0.6, 0.0, 0.25])
    R["b"] = prueba_patada()
vis.detener_video(video)
print(f"Tiempo de simulación: {time.time() - t0:.0f} s")


# %% =========================================================================
# 6. Resultados
# ============================================================================
filas = []
if "a" in R:
    L = R["a"]
    sol = L["sol"]
    filas.append(("a) colocación vs shooting simple", "misma solución",
                  f"{sol['colocacion']['n_var']} vs {sol['shooting']['n_var']} variables; "
                  f"{1000*L['tiempo']['colocacion']:.0f} vs {1000*L['tiempo']['shooting']:.0f} ms; dif. máx {1000*L['dif']:.4f} mm",
                  L["dif"] < 1e-4, np.nan))
    aire = L["t"][L["aire"]]
    t_aire = DT*L["aire"].sum()
    h_pies = L["pies_z"][L["aire"]].min(axis=1).max() if len(aire) else 0.0
    filas.append(("a) salto en el lugar", "despegar los 2 pies y aterrizar",
                  f"{1000*t_aire:.0f} ms en el aire (plan {1000*T_VUELO:.0f}); pies a {100*h_pies:.1f} cm; "
                  f"inclinación máx {L['incl'].max():.1f}°; pies corridos {100*L['pies_fin']:.1f} cm",
                  t_aire > 0.04 and L["incl"].max() < 10, L["uso"]))
if "b" in R:
    L = R["b"]
    filas.append(("b) plan offline del golpe (iLQR)", f"pie en la pelota a {V_GOLPE} m/s (±{100*ADENTRO:.0f} cm)",
                  f"error {1000*L['historia'][-1, 0]:.1f} mm, {L['historia'][-1, 1]:.2f} m/s; vel. motores máx "
                  f"{L['dq_plan']:.1f} rad/s; suela bajo el margen {1000*L['hundimiento']:.1f} mm; {L['t_ilqr']:.0f} s; "
                  f"pelvis prevista vs medida {1000*L['err_pelvis'][0]:+.0f} mm en x",
                  L["historia"][-1, 0] < ADENTRO and abs(L["err_pelvis"][0]) < ADENTRO, np.nan))
    pie = L["pie_apoyo"].max()
    filas.append(("b) patada en el simulador", "golpear y meter GOL",
                  (f"golpe a {L['t_golpe'] - L['t_pat']:.2f} s (plan {N_ILQR*DT_ILQR:.2f}) a {L['v_golpe']:.2f} m/s; "
                   if L["t_golpe"] else "no toca la pelota; ") +
                  f"{'GOL' if L['gol'] else 'sin gol'}; pie de apoyo se mueve {1000*pie:.1f} mm; incl. máx {L['incl'].max():.1f}°",
                  L["gol"] and pie < 0.005, L["uso"]))

print("\n=== Resultados (medidos en la simulación) ===")
print(f"{'prueba':34s} {'qué se pide':32s} {'resultado':100s} {'cumple':>7s} {'torque máx [%]':>15s}")
for nombre, pide, res, ok, uso in filas:
    print(f"{nombre:34s} {pide:32s} {res:100s} {'SI' if ok else 'NO':>7s} {'' if np.isnan(uso) else f'{uso:.0f}':>15s}")

# Gráficas: cada panel responde una pregunta; la línea de referencia dice dónde debe quedar la curva
if set("ab") <= set(SOLO):
    fig, ax = plt.subplots(3, 2, figsize=(13, 10.5))
    ax = ax.ravel()
    # a) CdM: plan vs real
    L = R["a"]
    plan = L["plan"]
    for a in ax[:3]:
        a.axvspan(plan.t_despegue, plan.t_contacto, color="0.85", label="vuelo del plan")
    ax[0].plot(L["t"], 100*L["c_d"][:, 2], "k--", lw=1, label="plan (colocación directa)")
    ax[0].plot(L["t"], 100*L["c"][:, 2], "C0", label="medida")
    ax[0].set_ylabel("altura del CdM [cm]")
    ax[0].set_title("a) ¿El CdM sigue la trayectoria óptima?  La curva azul debe ir sobre la línea negra", loc="left", fontsize=10)
    # a) pies en el aire
    pz = 100*L["pies_z"]
    ax[1].plot(L["t"], pz[:, 0], "C0", label="pie izquierdo")
    ax[1].plot(L["t"], pz[:, 1], "C1", label="pie derecho")
    ax[1].fill_between(L["t"], 0, 1.05*pz.max(), where=L["aire"], color="g", alpha=0.25, label="los 2 pies sin contacto")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_ylabel("altura del pie [cm]")
    ax[1].set_xlim(0.4, 1.4)
    ax[1].set_title("a) ¿Hay fase de vuelo (los dos pies sin contacto)?  Debe haber una franja verde", loc="left", fontsize=10)
    # a) colocación vs shooting (fuerza del piso del plan)
    for metodo, nombre, est in [("colocacion", "colocación directa", "C0"), ("shooting", "shooting directo simple", "C3--")]:
        S = L["sol"][metodo]
        ax[2].plot(S["t"], S["f"][:, 1], est, label=f"{nombre} ({S['n_var']} variables)")
    ax[2].plot(L["t"], L["fz"], "0.5", lw=0.8, label="medida en el simulador")
    ax[2].axhline(MASA*G, color="k", ls=":", lw=1, label="peso m g")
    ax[2].set_ylabel("fuerza de contacto vertical [N]")
    ax[2].set_xlim(0, 1.5)
    ax[2].set_title("a) ¿Colocación directa y shooting directo dan la misma solución?  Deben coincidir", loc="left", fontsize=10)
    # b) convergencia del iLQR
    L = R["b"]
    h = L["historia"]
    ax[3].semilogy(1000*h[:, 0], "C0", label="error de posición del pie [mm]")
    ax[3].semilogy(1000*h[:, 1], "C1", label="error de velocidad del pie [mm/s]")
    ax[3].axhline(1000*ADENTRO, color="g", ls="--", label=f"tolerancia de posición ({100*ADENTRO:.0f} cm)")
    ax[3].axvline(L["it_2da"], color="0.4", ls=":", label="2da pasada: objetivo corregido (la pelvis retrocede al patear)")
    ax[3].set_xlabel("iteración del iLQR")
    ax[3].set_title("b) ¿Converge el iLQR?  El error de posición debe terminar bajo la línea verde", loc="left", fontsize=10)
    # b) camino de la punta del pie: plan vs real
    v = (L["fase"] == "patear") | (L["fase"] == "frenar")
    ax[4].plot(100*L["punta_plan"][:, 0], 100*L["punta_plan"][:, 2], "k--", lw=1.5, label="trayectoria óptima (iLQR)")
    ax[4].plot(100*L["punta"][v, 0], 100*L["punta"][v, 2], "C0", label="punta del pie, medida")
    ax[4].add_patch(plt.Circle((100*BOLA0[0], 100*BOLA0[2]), 100*RADIO_BOLA, color="0.6", alpha=0.5, label="pelota"))
    ax[4].axhline(100*MARGEN_PISO, color="r", ls=":", label="piso + margen (suela)")
    ax[4].axhline(0, color="k", lw=1)
    ax[4].set_aspect("equal")
    ax[4].set_xlabel("x [cm]"); ax[4].set_ylabel("z [cm]")
    ax[4].set_title("b) ¿El pie sigue la trayectoria óptima hasta la pelota?  (vista lateral)", loc="left", fontsize=10)
    # b) pelota hacia el arco
    ax[5].plot(L["t"], L["bola"][:, 0], "C0", label="x de la pelota")
    ax[5].axhline(ARCO_X, color="g", ls="--", label="línea del arco")
    if L["t_golpe"]:
        ax[5].axvline(L["t_golpe"], color="r", lw=0.8, ls=":", label="golpe")
    ax[5].set_ylabel("[m]")
    ax[5].set_title("b) ¿La pelota llega al arco?  Debe cruzar la línea verde", loc="left", fontsize=10)
    for a in ax:
        a.grid(True, alpha=0.4)
        a.legend(loc="best", fontsize=8)
    for a in (ax[0], ax[1], ax[2], ax[5]):
        a.set_xlabel("t [s]")
    fig.suptitle("Parte 5: optimización de trayectorias (planificación offline + seguimiento con el control de cuerpo completo)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTADOS, "parte5_resultados.png"), dpi=110)
    escena.guardar_capturas(os.path.join(RESULTADOS, "parte5_capturas.png"), "Parte 5: optimización de trayectorias",
                            columnas=3)
    print("Figuras guardadas en", RESULTADOS)
    if USE_GUI:
        plt.show()
robot.desconectar()
