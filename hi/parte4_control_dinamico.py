# =============================================================================
# Proyecto humanoide Hi - Parte 4: control dinámico de cuerpo completo, control de fuerza
# y control adaptativo (sílabo 6.2, 6.3, 6.4.4, 6.5.5, 6.10; notas de clase 06 sección 5 y 07 sección 1.3)
#
# Desde aquí los motores reciben torques (en las partes 2 y 3 recibían posiciones).
# Cuatro pruebas, cada una con el robot de pie:
#   a) Control híbrido fuerza/posición: la mano derecha empuja una pared con 20 N y, sin dejar
#      de empujar, sube 8 cm por la pared. La fuerza se mide con los contactos de PyBullet.
#   b) Control de impedancia: alguien empuja la mano hacia abajo con 10 N; la mano cede como un
#      resorte (desplazamiento F/K) y vuelve al soltarla. Primero blanda (K = 150 N/m), luego rígida.
#   c) Empujones al cuerpo: con la restricción del CdP (centro de presión) dentro de los pies el
#      robot resiste; sin ella, el QP pide momentos que el piso no puede dar y el pie se voltea.
#   d) Caja de masa desconocida: el robot la levanta sin conocer su masa; un control adaptativo
#      estima la masa y corrige la caída de las manos; la masa también se identifica por mínimos
#      cuadrados con las fuerzas medidas en los pies.
# Marcadores: cada objetivo gris/rojo se pone verde cuando se cumple (medido en la simulación).
#
# Control (notas 06, sección 5: redundancia a nivel dinámico), a 500 Hz:
#   dinámica de base flotante      M(q) dv + h(q, v) = S^T tau + sum J_i^T w_i
#   QP ponderado sobre x = [dv, tau, w_pies, (f_mano)] con restricciones físicas:
#     - ecuación de la dinámica (las 6 filas de la base no tienen motor: solo las mueven las fuerzas de contacto)
#     - pies fijos: J_pie dv + dJ_pie v = 0
#     - pirámide de fricción |f_x|, |f_y| <= mu f_z, f_z >= 0          (notas 07, sección 1.3)
#     - CdP dentro de cada pie |m_x| <= (W/2) f_z, |m_y| <= (L/2) f_z  (notas 07, sección 2.1)
#     - límites de torque, de velocidad y de posición articular
#   tareas de aceleración (PD):  J dv = a_d + Kd (v_d - v) + Kp (x_d - x) - dJ v,  con pesos
#   (CdM 100 > mano 30 > pelvis 10 > postura 0.02): la prioridad la dan los pesos (notas 06, 5.1).
#   Los torques salen del mismo QP y van directo a los motores (PyBullet en modo TORQUE_CONTROL).
#
# Ejecutar:   python parte4_control_dinamico.py             (con ventana)
#             python parte4_control_dinamico.py --sin-gui   (solo cálculo, gráficas y capturas)
#             python parte4_control_dinamico.py --video     (además graba resultados/parte4.mp4)
# =============================================================================

# %% Librerías
import os
import sys
import time
import numpy as np
import pybullet as p

from hi_robot import HiRobot, PIE_LARGO, PIE_ANCHO
import control as ctl
import dinamica as dyn
import visual as vis

USE_GUI = "--sin-gui" not in sys.argv
GRABAR = "--video" in sys.argv and USE_GUI
SOLO = sys.argv[sys.argv.index("--solo") + 1] if "--solo" in sys.argv else "abcd"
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

# Ganancias de las tareas (Kp, Kd = 2 sqrt(Kp): amortiguamiento crítico) y pesos del QP
def pd(kp):
    return kp, 2*np.sqrt(kp)
K_COM, K_TORSO, K_MANO, K_POST = pd(100.0), pd(100.0), pd(400.0), pd(30.0)
PESO = dict(com=100.0, torso=10.0, mano=30.0, fuerza=1.0, postura=0.02)

# a) control híbrido: pared frente a la mano derecha
PARED_X = 0.20                          # cara de la pared [m]
MANO_Y, Z0_PARED, Z1_PARED = -0.13, 0.58, 0.66
F_PARED = 20.0                          # fuerza deseada [N]
KI_FUERZA = 8.0                         # acción integral sobre el error de fuerza [1/s]
TOL_FUERZA = 2.0                        # [N]

# b) impedancia: la mano se comporta como masa-resorte-amortiguador  M_d dde + D de + K e = F
MANO_REPOSO = np.array([0.15, -0.15, 0.55])
F_MANO = np.array([0.0, 0.0, -10.0])    # empujón hacia abajo [N]
K_BLANDA, K_RIGIDA, M_D = 150.0, 600.0, 1.0
TOL_IMP = 0.01                          # [m]

# c) empujones al cuerpo (sobre la pelvis): (instante [s], fuerza [N], duración [s])
EMPUJONES = [(1.0, np.array([60.0, 0, 0]), 0.05),
             (3.0, np.array([0, 80.0, 0]), 0.05),
             (5.0, np.array([-50.0, 0, 0]), 0.05)]

# d) caja de masa desconocida
MASA_CAJA = 1.5                         # [kg] (el controlador no la conoce)
CAJA = np.array([0.10, 0.20, 0.10])     # medidas [m]
CAJA_POS = np.array([0.16, 0.0, 0.52])  # centro de la caja sobre la mesa
SUBIDA = 0.10                           # cuánto la levanta [m]
K_MANO_CAJA = pd(100.0)                 # manos más blandas: se ve cuánto se hunden sin adaptación
GAMMA, LAMBDA = 8.0, 5.0                # ley adaptativa  dm = GAMMA s,  s = de + LAMBDA e
TOL_ALTURA = 0.01                       # error de altura de las manos [m]


# %% =========================================================================
# 2. Robot y controlador
# ============================================================================
robot = HiRobot(use_gui=USE_GUI, gravedad=-9.81, dt_sim=DT)
escena = vis.Escena(USE_GUI)
for s in "lr":
    p.changeDynamics(robot.robot_id, robot.link_ids[f"{s}_ankle_roll_link"], **FRICCION)
cd = dyn.ControlDinamico(robot)
MASA = robot.mass

qj0 = robot.postura_nominal()
quat0 = np.array([0., 0., 0., 1.])
pos0 = robot.base_sobre_piso(qj0, quat0)
q0 = robot.pin_q_from_state(pos0, quat0, qj0)
robot.update(q0)
R_PELVIS = robot.pose("base_link").rotation.copy()
id_pelvis = -1                                   # PyBullet: la base es el eslabón -1
id_muneca_der = robot.link_ids["r_wrist_link"]


USO = []                                         # torque / torque máximo del motor más exigido, en cada paso


def de_pie():
    """ Pone al robot de pie (control de posición) y pasa a control por torque """
    USO.clear()
    ctl.colocar_de_pie(robot, pos0, quat0, qj0, KP_MOTOR, pasos=400)
    dyn.preparar_torque(robot)
    cd.mano, cd.F_ext, cd.carga, cd.limitar_cdp = None, {}, {}, True
    medir()
    return cd.c.copy()


def medir():
    q, v = dyn.estado_medido(robot)
    cd.actualizar(q, v)


def tareas_cuerpo(c_d, dc_d=np.zeros(3)):
    """ CdM, pelvis derecha y postura (el resto del cuerpo) """
    return [cd.tarea_com(c_d, dc_d, np.zeros(3), *K_COM, PESO["com"]),
            cd.tarea_orientacion("base_link", R_PELVIS, *K_TORSO, PESO["torso"]),
            cd.tarea_postura(qj0, *K_POST, PESO["postura"])]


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


def fuerza_contacto(cuerpo):
    return sum(c[9] for c in p.getContactPoints(robot.robot_id, cuerpo))


class Reloj:
    """ Con ventana, mantiene la animación en tiempo real (velocidad de la escena) """
    def __init__(self):
        self.t0 = time.time()

    def esperar(self, t):
        if USE_GUI:
            falta = t/escena.velocidad - (time.time() - self.t0)
            if falta > 0:
                time.sleep(falta)


def flecha(clave, punta, F, escala=0.01, color=(1, 0, 0)):
    """ Flecha de una fuerza F que llega a 'punta' (1 cm por N) """
    escena.linea(clave, np.asarray(punta) - escala*np.asarray(F), punta, color, 6)


# %% =========================================================================
# 3. a) Control híbrido fuerza/posición: empujar la pared con 20 N
# ============================================================================
def prueba_pared():
    """
    Control híbrido (sílabo 6.3.4): la dirección normal a la pared (x) se controla en fuerza y
    las tangentes (y, z) en posición. Con la mano apoyada, el QP incluye la fuerza de la pared
    f_n (restricción: aceleración normal nula, f_n >= 0) y la tarea f_n = f_d.
    Control de fuerza explícito con acción integral: f_d = F + KI * integral(F - f_medida).
    Equilibrio: la pared empuja al robot hacia atrás con F a la altura h de la mano; para que
    el CdP quede en el centro de los pies el CdM se adelanta  dc = F h / (m g).
    """
    titulo = "a) Control hibrido: empujar la pared con 20 N"
    c0 = de_pie()
    pared = escena.caja([PARED_X + 0.05, MANO_Y, 0.45], [0.10, 0.50, 0.90], (0.75, 0.75, 0.8, 1), solida=True)
    p.changeDynamics(pared, -1, lateralFriction=0.02)       # pared lisa: la mano puede deslizar
    marca = escena.caja([PARED_X - 0.001, MANO_Y, Z0_PARED], [0.002, 0.04, 0.04], vis.GRIS)
    linea_z = escena.caja([PARED_X - 0.001, MANO_Y, (Z0_PARED + Z1_PARED)/2], [0.001, 0.004, Z1_PARED - Z0_PARED], vis.GRIS)
    M_mano = cd.marco("r_hand")[0].translation.copy()
    p_pre = np.array([PARED_X - 0.04, MANO_Y, Z0_PARED])
    log = {k: [] for k in ["t", "f_d", "f_med", "f_qp", "mano", "z_d", "c", "c_d", "incl"]}
    T_IDA, V_ACERC = 2.0, 0.04
    t_cont, integral, f_filt, z_d = None, 0.0, 0.0, Z0_PARED
    reloj = Reloj()
    escena.cartel(titulo, "La mano va hacia la pared", "", x=0.0)
    for k in range(int(12.0/DT)):
        t = k*DT
        medir()
        f_med = fuerza_contacto(pared)
        f_filt += 0.05*(f_med - f_filt)                       # pasa-bajos (~4 Hz)
        p_mano = cd.marco("r_hand")[0].translation
        # ---- fases ----
        F, f_d = 0.0, 0.0
        if t < T_IDA:                                           # 1) acercarse
            p_d, v_d, a_d = dyn.minimo_jerk_pva(M_mano, p_pre, t, T_IDA)
            fase = "La mano va hacia la pared"
        elif t_cont is None:                                    # 2) avanzar despacio hasta tocar
            p_d = p_pre + [V_ACERC*(t - T_IDA), 0, 0]
            v_d, a_d = np.array([V_ACERC, 0, 0]), np.zeros(3)
            fase = "Avanza despacio hasta tocar la pared"
            if f_med > 1.0:
                t_cont = t
                cd.mano = ("r_hand", np.array([-1.0, 0, 0]))  # la pared empuja a la mano hacia -x
                y_cont = p_mano[1]
        if t_cont is not None:
            tc = t - t_cont
            F = F_PARED*np.clip(tc/1.0, 0, 1) if tc < 7.5 else F_PARED*np.clip((8.5 - tc)/1.0, 0, 1)
            z_d, dz_d, ddz_d = dyn.minimo_jerk_pva(Z0_PARED, Z1_PARED, tc - 2.0, 3.0)
            if tc < 1.0:
                fase = "Aumenta la fuerza hasta 20 N"
            elif tc < 5.0:
                fase = "Sube por la pared sin dejar de empujar (fuerza en x, posicion en y-z)"
            elif tc < 7.5:
                fase = "Mantiene 20 N"
            else:
                fase = "Suelta la pared"
            integral += DT*(F - f_filt) if 1.0 < tc < 7.5 else 0.0
            f_d = F + KI_FUERZA*integral
            p_d, v_d, a_d = np.array([0, y_cont, z_d]), np.array([0, 0, dz_d]), np.array([0, 0, ddz_d])
            if tc > 8.5 and cd.mano is not None:                # retirar la mano
                cd.mano, t_suelta, p_suelta = None, t, p_mano.copy()
            if cd.mano is None:
                p_d, v_d, a_d = dyn.minimo_jerk_pva(p_suelta, p_suelta - [0.06, 0, 0], t - t_suelta, 1.0)
        # ---- CdM: equilibrio de momentos con la fuerza de la pared ----
        c_d = c0 + np.r_[F*p_mano[2]/(MASA*G), 0, 0]
        tareas = tareas_cuerpo(c_d)
        if cd.mano is not None:
            tareas += [cd.tarea_posicion("r_hand", p_d, v_d, a_d, *K_MANO, PESO["mano"], ejes=(1, 2)),
                       cd.tarea_fuerza_mano(f_d, PESO["fuerza"])]
        else:
            tareas += [cd.tarea_posicion("r_hand", p_d, v_d, a_d, *K_MANO, PESO["mano"])]
        paso(tareas)
        f_qp = cd.x[-1] if cd.mano is not None else 0.0
        for clave, valor in zip(log, [t, F, f_filt, f_qp, p_mano.copy(), z_d, cd.c.copy(), c_d, inclinacion()]):
            log[clave].append(valor)
        # ---- visualización ----
        if k % 10 == 0:
            cumple = t_cont is not None and abs(f_filt - F_PARED) < TOL_FUERZA and abs(p_mano[2] - z_d) < 0.015
            escena.mover(marca, [PARED_X - 0.001, MANO_Y, z_d])
            escena.color(marca, vis.VERDE if cumple else vis.GRIS)
            if USE_GUI:
                flecha("f", [PARED_X, p_mano[1], p_mano[2]], [f_filt, 0, 0])
                escena.cartel(titulo, fase, f"fuerza medida: {f_filt:5.1f} N  (deseada {F:4.1f} N)   |   "
                              f"altura de la mano: {100*p_mano[2]:.1f} cm (deseada {100*z_d:.1f})",
                              (0, 0.55, 0) if cumple else (0, 0, 0), x=0.0)
            reloj.esperar(t)
        if t_cont is not None and abs(t - t_cont - 5.0) < DT/2:
            escena.capturar("a) empuja 20 N y sube")
    escena.esperar(1.0)
    escena.borrar()
    for b in (pared, marca, linea_z):
        p.removeBody(b)
    L = {k: np.array(v) for k, v in log.items()}
    L["t_cont"], L["uso"] = t_cont, 100*max(USO)
    return L


# %% =========================================================================
# 4. b) Control de impedancia: la mano cede como un resorte
# ============================================================================
def prueba_impedancia():
    """
    Control de impedancia (sílabo 6.3.3): se impone a la mano la dinámica deseada
        M_d dde + D de + K e = F_ext,    e = x - x_reposo,   D = 2 sqrt(K M_d)
    -> aceleración deseada  a* = (F_ext - D de - K e) / M_d.  La fuerza F_ext la mide un sensor
    de fuerza en la muñeca (aquí se conoce porque la aplica el script) y entra en la dinámica del QP.
    En régimen permanente la mano se desplaza e = F/K: blanda (K chico) cede mucho, rígida poco.
    """
    titulo = "b) Control de impedancia de la mano"
    c0 = de_pie()
    M_mano = cd.marco("r_hand")[0].translation.copy()
    reposo = escena.esfera(MANO_REPOSO, 0.015, vis.AZUL)
    meta = escena.esfera(MANO_REPOSO + F_MANO/K_BLANDA, 0.02, (0.55, 0.55, 0.55, 0.6))
    # (instante de inicio, rigidez); cada empujón: sube 0.3 s, se mantiene 1.5 s, baja 0.3 s
    empujes = [(2.5, K_BLANDA), (6.0, K_RIGIDA)]
    log = {k: [] for k in ["t", "e", "F", "K", "incl"]}
    reloj = Reloj()
    K = K_BLANDA
    for k in range(int(9.5/DT)):
        t = k*DT
        medir()
        M, J, vel, _ = cd.marco("r_hand")
        e, de = M.translation - MANO_REPOSO, vel[:3]
        # rigidez vigente y fuerza del "empujón"
        F, fase = np.zeros(3), "La mano va a su posicion de reposo (punto azul)"
        for t_i, K_i in empujes:
            if t >= t_i - 1.0:
                K = K_i
                s = np.clip(min((t - t_i)/0.3, (t_i + 2.1 - t)/0.3), 0, 1)
                F = s*F_MANO
                fase = (f"Rigidez K = {K:.0f} N/m: " + ("empujan la mano 10 N hacia abajo" if s > 0 else
                        "la sueltan: vuelve al reposo" if t > t_i else "lista para el empujon"))
        D = 2*np.sqrt(K*M_D)
        cd.F_ext = {"r_hand": F}
        if t < 2.0:
            p_d, v_d, a_d = dyn.minimo_jerk_pva(M_mano, MANO_REPOSO, t, 1.5)
            tarea_mano = cd.tarea_posicion("r_hand", p_d, v_d, a_d, *K_MANO, PESO["mano"])
        else:
            a_imp = (F - D*de - K*e)/M_D
            tarea_mano = cd.tarea_posicion("r_hand", MANO_REPOSO, np.zeros(3), a_imp, 0.0, 0.0, PESO["mano"])
        if np.any(F):
            p.applyExternalForce(robot.robot_id, id_muneca_der, F.tolist(), M.translation.tolist(), p.WORLD_FRAME)
        paso(tareas_cuerpo(c0) + [tarea_mano])
        for clave, valor in zip(log, [t, e.copy(), F.copy(), K, inclinacion()]):
            log[clave].append(valor)
        if k % 10 == 0:
            escena.mover(meta, MANO_REPOSO + F_MANO/K)
            empujando = np.linalg.norm(F) > 0.99*np.linalg.norm(F_MANO)
            en_meta = np.linalg.norm(M.translation - (MANO_REPOSO + F_MANO/K)) < TOL_IMP
            escena.color(meta, vis.VERDE if (empujando and en_meta) else (0.55, 0.55, 0.55, 0.6))
            escena.color(reposo, vis.VERDE if (t > 2.0 and not np.any(F) and np.linalg.norm(e) < TOL_IMP) else vis.AZUL)
            if USE_GUI:
                flecha("f", M.translation, F, 0.012)
                escena.cartel(titulo, fase, f"desplazamiento: {100*np.linalg.norm(e):4.1f} cm   |   "
                              f"esperado F/K = {100*np.linalg.norm(F)/K:4.1f} cm", x=0.0)
            reloj.esperar(t)
        for t_i, K_i in empujes:
            if abs(t - (t_i + 1.5)) < DT/2:
                escena.capturar(f"b) K = {K_i:.0f} N/m")
    cd.F_ext = {}
    escena.esperar(1.0)
    escena.borrar()
    for b in (reposo, meta):
        p.removeBody(b)
    L = {k: np.array(v) for k, v in log.items()}
    L["empujes"], L["uso"] = empujes, 100*max(USO)
    return L


# %% =========================================================================
# 5. c) Empujones al cuerpo, con y sin la restricción del CdP
# ============================================================================
def prueba_empujones(limitar_cdp):
    """
    Tres empujones cortos a la pelvis (adelante, izquierda, atrás). El robot no los conoce:
    los corrige con la realimentación del CdM. Sin la restricción del CdP el QP calcula
    momentos en los tobillos que el piso no puede dar (CdP fuera del pie): el pie se voltea.
    """
    titulo = f"c) Empujones al cuerpo, {'CON' if limitar_cdp else 'SIN'} restriccion del CdP"
    c0 = de_pie()
    cd.limitar_cdp = limitar_cdp
    esquinas = np.vstack([cd.marco(s)[0].act(np.array([sx*PIE_LARGO/2, sy*PIE_ANCHO/2, 0]))[:2]
                          for s in ("l_sole", "r_sole") for sx in (-1, 1) for sy in (-1, 1)])
    x_lim, y_lim = (esquinas[:, 0].min(), esquinas[:, 0].max()), (esquinas[:, 1].min(), esquinas[:, 1].max())
    soporte = escena.caja([np.mean(x_lim), np.mean(y_lim), 0.001], [np.ptp(x_lim), np.ptp(y_lim), 0.002],
                          (0.15, 0.75, 0.2, 0.35))
    id_com, id_cdp = escena.esfera([0, 0, 0], 0.012, vis.AZUL), escena.esfera([0, 0, 0], 0.012, vis.MORADO)
    pies0 = {s: cd.marco(s)[0].translation.copy() for s in ("l_sole", "r_sole")}
    log = {k: [] for k in ["t", "c", "cdp", "margen", "incl", "pies"]}
    reloj, caida = Reloj(), None
    for k in range(int(7.0/DT)):
        t = k*DT
        medir()
        cdp, _ = ctl.zmp_medido(robot)
        cdp = cd.c[:2] if cdp is None else cdp
        margen = min(cdp[0] - x_lim[0], x_lim[1] - cdp[0], cdp[1] - y_lim[0], y_lim[1] - cdp[1])
        F = np.zeros(3)
        for t_i, F_i, T_i in EMPUJONES:
            if t_i <= t < t_i + T_i:
                F = F_i
        if np.any(F):
            pos = p.getBasePositionAndOrientation(robot.robot_id)[0]
            p.applyExternalForce(robot.robot_id, id_pelvis, F.tolist(), pos, p.WORLD_FRAME)
        paso(tareas_cuerpo(c0))
        pies = max(np.linalg.norm(cd.marco(s)[0].translation - pies0[s]) for s in pies0)
        for clave, valor in zip(log, [t, cd.c.copy(), cdp, margen, inclinacion(), pies]):
            log[clave].append(valor)
        if k % 10 == 0:
            escena.mover(id_com, [cd.c[0], cd.c[1], 0.004])
            escena.mover(id_cdp, [cdp[0], cdp[1], 0.004])
            escena.color(soporte, (0.15, 0.75, 0.2, 0.35) if margen > 0.005 else (0.9, 0.1, 0.1, 0.5))
            if USE_GUI:
                activo = [(t_i, F_i) for t_i, F_i, _ in EMPUJONES if t_i - 0.05 <= t < t_i + 0.6]
                if activo:
                    pos = np.array(p.getBasePositionAndOrientation(robot.robot_id)[0])
                    F_i = activo[0][1]
                    escena.linea("empujon", pos - 0.004*F_i, pos, (1, 0, 0), 8)
                    escena.texto("empujon_txt", "EMPUJON", pos - 0.004*F_i + [0, 0, 0.05], (1, 0, 0), 1.5)
                else:
                    for clave in ["empujon", "empujon_txt"]:
                        if clave in escena.ids:
                            p.removeUserDebugItem(escena.ids.pop(clave))
                escena.cartel(titulo, "En el piso: soporte (verde), CdM (azul) y CdP medido (morado)",
                              f"inclinacion: {inclinacion():4.1f} grados   |   los pies se movieron {100*pies:.1f} cm", x=0.0)
            reloj.esperar(t)
        if inclinacion() > 30:
            caida = t
            break
    if caida is None:
        escena.cartel(titulo, "RESISTIO los 3 empujones", "", (0, 0.55, 0), x=0.0)
    else:
        escena.cartel(titulo, f"SE CAYO a los {caida:.1f} s", "el CdP pedido sale del pie: el pie se voltea", (0.85, 0, 0), x=0.0)
    escena.capturar(titulo[:2] + (" con CdP" if limitar_cdp else " sin CdP"))
    escena.esperar(2.0)
    escena.borrar()
    for b in (soporte, id_com, id_cdp):
        p.removeBody(b)
    L = {k: np.array(v) for k, v in log.items()}
    L["caida"], L["uso"] = caida, 100*max(USO)
    return L


# %% =========================================================================
# 6. d) Caja de masa desconocida: control adaptativo e identificación
# ============================================================================
def prueba_caja(adaptativo):
    """
    Control adaptativo (sílabo 6.2): la caja entra en la dinámica del QP como media masa m_est/2
    en cada mano (fuerza m_est/2 (g - a_mano)). Con m_est = 0 las manos se hunden; la ley adaptativa
        dm_est/dt = GAMMA s,     s = de + LAMBDA e,   e = z_d - z   (promedio de las dos manos)
    sube m_est hasta que el error se reduce (comprobado en simulación). No es una prueba de estabilidad:
    con LAMBDA = 5 y las ganancias usadas, V = s^2/2 + (m - m_est)^2/(2 GAMMA) puede crecer por momentos.
    Identificación (sílabo 6.10): con las fuerzas medidas en los pies,
        sum f_z - M (g + ddc_z) = m (g + ddz_caja)   ->   m por mínimos cuadrados recursivos.
    """
    titulo = f"d) Levantar una caja de masa desconocida, {'CON' if adaptativo else 'SIN'} control adaptativo"
    c0 = de_pie()
    mesa = escena.caja([CAJA_POS[0] + 0.04, 0, (CAJA_POS[2] - CAJA[2]/2)/2], [0.16, 0.30, CAJA_POS[2] - CAJA[2]/2],
                       (0.55, 0.4, 0.25, 1), solida=True)
    vis_caja = p.createVisualShape(p.GEOM_BOX, halfExtents=list(CAJA/2), rgbaColor=vis.ROJO)
    col_caja = p.createCollisionShape(p.GEOM_BOX, halfExtents=list(CAJA/2))
    caja = p.createMultiBody(MASA_CAJA, col_caja, vis_caja, basePosition=list(CAJA_POS))
    for j in range(-1, p.getNumJoints(robot.robot_id)):        # el agarre es con restricciones fijas
        p.setCollisionFilterPair(robot.robot_id, caja, j, -1, 0)
    manos = ("l_hand", "r_hand")
    agarre = {"l_hand": CAJA_POS + [0, CAJA[1]/2 + 0.02, 0], "r_hand": CAJA_POS - [0, CAJA[1]/2 + 0.02, 0]}
    inicio = {m: cd.marco(m)[0].translation.copy() for m in manos}
    T_IR, T_AGARRE, T_SUBIR, T_FIN = 2.0, 2.3, 2.8, 10.0
    m_est, restr = 0.0, []
    P_rls, m_rls, dz_ant = 1e2, 0.0, 0.0
    log = {k: [] for k in ["t", "m_est", "m_rls", "e_z", "incl"]}
    reloj = Reloj()
    for k in range(int(T_FIN/DT)):
        t = k*DT
        medir()
        if t < T_IR:
            fase = "Las manos van a los lados de la caja"
        elif t < T_SUBIR:
            fase = "Toma la caja"
        else:
            fase = "Levanta la caja 10 cm sin conocer su masa"
        if t >= T_AGARRE and not restr:                          # "cierra las manos"
            for m, lado in zip(manos, "lr"):
                Mw = p.getLinkState(robot.robot_id, robot.link_ids[f"{lado}_wrist_link"])
                pc, qc = p.getBasePositionAndOrientation(caja)
                rel = p.multiplyTransforms(*p.invertTransform(Mw[0], Mw[1]), pc, qc)
                restr.append(p.createConstraint(robot.robot_id, robot.link_ids[f"{lado}_wrist_link"], caja, -1,
                                                p.JOINT_FIXED, [0, 0, 0], rel[0], [0, 0, 0], rel[1]))
        tareas, e_z, de_z = tareas_cuerpo(c0), [], []
        for m in manos:
            if t < T_IR:
                p_d, v_d, a_d = dyn.minimo_jerk_pva(inicio[m], agarre[m], t, T_IR)
            else:
                dz, vz, az = dyn.minimo_jerk_pva(0.0, SUBIDA, t - T_SUBIR, 2.0)
                p_d, v_d, a_d = agarre[m] + [0, 0, dz], np.array([0, 0, vz]), np.array([0, 0, az])
            Mm, _, vel, _ = cd.marco(m)
            e_z.append(p_d[2] - Mm.translation[2])
            de_z.append(v_d[2] - vel[2])
            tareas.append(cd.tarea_posicion(m, p_d, v_d, a_d, *K_MANO_CAJA, PESO["mano"]))
        # ---- control adaptativo: el peso estimado entra en la dinámica ----
        e_z, de_z = np.mean(e_z), np.mean(de_z)
        if adaptativo and t >= T_SUBIR:
            m_est = max(0.0, m_est + DT*GAMMA*(de_z + LAMBDA*e_z))
        cd.carga = {m: m_est/2 for m in manos}
        paso(tareas)
        # ---- identificación por mínimos cuadrados recursivos (caja en el aire) ----
        dz_caja = p.getBaseVelocity(caja)[0][2]
        ddz_caja, dz_ant = (dz_caja - dz_ant)/DT, dz_caja
        en_aire = len(p.getContactPoints(caja, mesa)) == 0 and t > T_SUBIR
        if en_aire:
            fz = fuerza_contacto(robot.plane_id)
            y, phi = fz - MASA*G, G + ddz_caja                      # (ddc_z del robot ~ 0: está quieto)
            K_rls = P_rls*phi/(1 + phi*P_rls*phi)
            m_rls += K_rls*(y - phi*m_rls)
            P_rls -= K_rls*phi*P_rls
        for clave, valor in zip(log, [t, m_est, m_rls if en_aire or m_rls else np.nan, e_z, inclinacion()]):
            log[clave].append(valor)
        if k % 10 == 0:
            ok = t > T_SUBIR + 2.0 and abs(e_z) < TOL_ALTURA
            p.changeVisualShape(caja, -1, rgbaColor=vis.VERDE if ok else vis.ROJO)
            if USE_GUI:
                escena.cartel(titulo, fase, f"masa estimada (adaptativo): {m_est:4.2f} kg  |  identificada (pies): "
                              f"{m_rls:4.2f} kg  |  real: {MASA_CAJA} kg  |  error de altura: {100*e_z:4.1f} cm",
                              (0, 0.55, 0) if ok else (0, 0, 0), x=0.0)
            reloj.esperar(t)
        if abs(t - (T_FIN - 0.5)) < DT/2:
            escena.capturar(f"d) {'con' if adaptativo else 'sin'} adaptativo")
    escena.esperar(1.0)
    escena.borrar()
    for r_ in restr:
        p.removeConstraint(r_)
    for b in (mesa, caja):
        p.removeBody(b)
    cd.carga = {}
    L = {k: np.array(v) for k, v in log.items()}
    L["uso"] = 100*max(USO)
    return L


# %% =========================================================================
# 7. Ejecutar las pruebas
# ============================================================================
escena.camara(1.3, 60, -15, [0.05, 0.0, 0.50])
video = vis.iniciar_video(os.path.join(RESULTADOS, "parte4.mp4")) if GRABAR else None
t0 = time.time()
R = {}
if "a" in SOLO:
    escena.camara(1.2, 0, -10, [0.10, -0.05, 0.50])          # de costado: se ven la mano y la pared
    R["a"] = prueba_pared()
if "b" in SOLO:
    escena.camara(1.1, 30, -12, [0.10, -0.10, 0.50])
    R["b"] = prueba_impedancia()
if "c" in SOLO:
    escena.camara(1.6, 50, -20, [0.0, 0.0, 0.40])
    R["c_sin"] = prueba_empujones(False)
    R["c_con"] = prueba_empujones(True)
if "d" in SOLO:
    escena.camara(1.1, 50, -15, [0.10, 0.0, 0.50])
    R["d_sin"] = prueba_caja(False)
    R["d_con"] = prueba_caja(True)
vis.detener_video(video)
print(f"Tiempo de simulación: {time.time() - t0:.0f} s")


# %% =========================================================================
# 8. Resultados
# ============================================================================
def ventana(L, t0, t1):
    return (L["t"] >= t0) & (L["t"] < t1)

filas = []
if "a" in R:
    L = R["a"]
    tc = L["t_cont"]
    v = ventana(L, tc + 1.5, tc + 7.5)
    err_z = np.abs(L["mano"][v, 2] - L["z_d"][v]).max()
    filas.append(("a) empujar la pared", f"{F_PARED:.0f} N y subir {100*(Z1_PARED - Z0_PARED):.0f} cm",
                  f"{L['f_med'][v].mean():.1f} N (de {L['f_med'][v].min():.1f} a {L['f_med'][v].max():.1f}); "
                  f"error de altura máx {100*err_z:.1f} cm",
                  np.all(np.abs(L["f_med"][v] - F_PARED) < TOL_FUERZA) and err_z < 0.015, L["uso"]))
if "b" in R:
    L = R["b"]
    for t_i, K_i in L["empujes"]:
        v = ventana(L, t_i + 1.3, t_i + 1.8)
        d = -L["e"][v, 2].mean()
        vuelta = np.abs(L["e"][ventana(L, t_i + 3.0, t_i + 3.4)]).max()
        filas.append((f"b) impedancia K = {K_i:.0f} N/m", f"ceder F/K = {100*np.linalg.norm(F_MANO)/K_i:.1f} cm y volver",
                      f"cede {100*d:.1f} cm; al soltar queda a {1000*vuelta:.1f} mm",
                      abs(d - np.linalg.norm(F_MANO)/K_i) < TOL_IMP and vuelta < TOL_IMP, L["uso"]))
for clave, nombre in [("c_sin", "c) empujones, SIN restricción del CdP"), ("c_con", "c) empujones, CON restricción del CdP")]:
    if clave in R:
        L = R[clave]
        res = (f"se cae a {L['caida']:.1f} s" if L["caida"] is not None else
               f"resiste; inclinación máx {L['incl'].max():.1f}°, pies se mueven {1000*L['pies'].max():.1f} mm")
        filas.append((nombre, "resistir 3 empujones", res, L["caida"] is None, L["uso"]))
for clave, nombre in [("d_sin", "d) caja, SIN adaptativo"), ("d_con", "d) caja, CON adaptativo")]:
    if clave in R:
        L = R[clave]
        v = L["t"] > L["t"][-1] - 1.0
        m_rls = L["m_rls"][~np.isnan(L["m_rls"])]
        ident = f"; identificada {m_rls[-1]:.2f} kg" if len(m_rls) else "; la caja no despega de la mesa"
        filas.append((nombre, f"levantar {100*SUBIDA:.0f} cm ({MASA_CAJA} kg)",
                      f"error de altura {100*np.abs(L['e_z'][v]).max():.1f} cm; estimada {L['m_est'][-1]:.2f} kg{ident}",
                      np.abs(L["e_z"][v]).max() < TOL_ALTURA, L["uso"]))

print("\n=== Resultados (medidos en la simulación) ===")
print(f"{'prueba':40s} {'qué se pide':28s} {'resultado':70s} {'cumple':>7s} {'torque máx [%]':>15s}")
for nombre, pide, res, ok, uso in filas:
    print(f"{nombre:40s} {pide:28s} {res:70s} {'SI' if ok else 'NO':>7s} {uso:>15.0f}")

# Gráficas: cada panel responde una pregunta; la línea de referencia dice dónde debe quedar la curva
if set("abcd") <= set(SOLO):
    fig, ax = plt.subplots(3, 2, figsize=(13, 10.5))
    ax = ax.ravel()
    # a) fuerza
    L = R["a"]
    ax[0].plot(L["t"], L["f_med"], "C0", label="medida (contactos de PyBullet)")
    ax[0].plot(L["t"], L["f_qp"], "0.6", lw=1, label="pedida por el QP (con acción integral)")
    ax[0].plot(L["t"], L["f_d"], "k--", lw=1, label="deseada")
    ax[0].axhspan(F_PARED - TOL_FUERZA, F_PARED + TOL_FUERZA, color="g", alpha=0.15, label=f"±{TOL_FUERZA:.0f} N")
    ax[0].set_ylabel("[N]"); ax[0].set_ylim(-2, 28)
    ax[0].set_title("a) ¿Empuja la pared con 20 N?  La curva azul debe quedar en la franja verde", loc="left", fontsize=10)
    ax[1].plot(L["t"], 100*L["mano"][:, 2], "C1", label="medida")
    ax[1].plot(L["t"], 100*L["z_d"], "k--", lw=1, label="deseada")
    ax[1].axvline(L["t_cont"], color="gray", lw=0.8, ls=":", label="toca la pared")
    ax[1].set_ylabel("altura de la mano [cm]")
    ax[1].set_title("a) ¿Sube por la pared mientras empuja?  (posición en z, fuerza en x)", loc="left", fontsize=10)
    # b) impedancia
    L = R["b"]
    ax[2].plot(L["t"], -100*L["e"][:, 2], "C0", label="desplazamiento de la mano (hacia abajo)")
    for (t_i, K_i), col in zip(L["empujes"], ["C2", "C3"]):
        ax[2].hlines(100*np.linalg.norm(F_MANO)/K_i, t_i, t_i + 1.8, colors=col, ls="--",
                     label=f"F/K con K = {K_i:.0f} N/m")
    ax[2].axhline(0, color="k", lw=0.8)
    ax[2].set_ylabel("[cm]"); ax[2].set_xlim(2.0, L["t"][-1]); ax[2].set_ylim(-0.5, 8)
    ax[2].set_title("b) ¿La mano cede como un resorte y vuelve?  La curva debe tocar cada línea y volver a 0",
                    loc="left", fontsize=10)
    # c) empujones
    for clave, col, nombre in [("c_sin", "C3", "SIN restricción del CdP"), ("c_con", "C2", "CON restricción del CdP")]:
        L = R[clave]
        ax[3].plot(L["t"], L["incl"], col, label=nombre)
    for t_i, _, _ in EMPUJONES:
        ax[3].axvline(t_i, color="r", lw=0.8, ls=":")
    ax[3].axhline(30, color="r", ls="--", label="caída (30°)")
    ax[3].set_ylabel("inclinación [°]"); ax[3].set_ylim(0, 35)
    ax[3].set_title("c) ¿Resiste los empujones? (líneas rojas: empujón)  Debe quedar lejos de 30°", loc="left", fontsize=10)
    # d) caja
    for clave, col, nombre in [("d_sin", "C3", "SIN adaptativo"), ("d_con", "C2", "CON adaptativo")]:
        L = R[clave]
        ax[4].plot(L["t"], 100*L["e_z"], col, label=nombre)
    ax[4].axhspan(-100*TOL_ALTURA, 100*TOL_ALTURA, color="g", alpha=0.15, label="±1 cm")
    ax[4].set_ylabel("altura pedida - medida [cm]")
    ax[4].set_title("d) ¿Las manos suben la caja a la altura pedida?  Debe terminar en la franja verde", loc="left", fontsize=10)
    L = R["d_con"]
    ax[5].plot(L["t"], L["m_est"], "C2", label="estimada (control adaptativo)")
    ax[5].plot(L["t"], L["m_rls"], "C0", label="identificada (mínimos cuadrados, fuerzas en los pies)")
    ax[5].axhline(MASA_CAJA, color="k", ls="--", label=f"masa real ({MASA_CAJA} kg)")
    ax[5].set_ylabel("[kg]"); ax[5].set_ylim(0, 2.2)
    ax[5].set_title("d) ¿Cuánto pesa la caja?  Las curvas deben llegar a la línea negra", loc="left", fontsize=10)
    for i, a in enumerate(ax):
        a.grid(True, alpha=0.4)
        a.legend(loc="upper right" if i == 2 else "lower right", fontsize=8)
        a.set_xlabel("t [s]")
    fig.suptitle("Parte 4: control dinámico por torques (QP con dinámica y contactos)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTADOS, "parte4_resultados.png"), dpi=110)
    escena.guardar_capturas(os.path.join(RESULTADOS, "parte4_capturas.png"), "Parte 4: control dinámico", columnas=4)
    print("Figuras guardadas en", RESULTADOS)
    if USE_GUI:
        plt.show()
robot.desconectar()
