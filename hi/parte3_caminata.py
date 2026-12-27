# =============================================================================
# Proyecto humanoide Hi - Parte 3: patrones de marcha usando LIP y MPC, y control de balance
# mediante DCM (sílabo 6.4.5, 6.5, 6.6.3, 6.6.4; notas de clase 07, secciones 7.1 y 7.2)
#
# El robot camina 8 pasos hacia adelante sobre huellas dibujadas en el piso:
#   a) sin control de balance (lazo abierto) y con el empujón: sigue el patrón a ciegas -> se cae.
#   b) con control de balance mediante DCM: camina los 8 pasos.
#   c) con control de balance y el mismo empujón lateral a mitad de camino: se recupera.
#   d) con control de balance, sube 3 escalones de 3 cm (el pie derecho sube y el izquierdo se le junta).
#      Mismo esquema: las huellas tienen altura, el pie en vuelo sube antes de avanzar (no choca
#      con el borde) y la altura del CdM sigue al suelo.
# En la escena: huellas planificadas (grises; se ponen verdes cuando el pie aterriza
# a menos de 1.5 cm), ZMP medido (punto rojo) y proyección del centro de masa (azul).
#
# Esquema (notas 07): control del modelo reducido -> control de cuerpo completo -> servomotores
#   1) Patrón de marcha usando LIP y MPC (7.1): posiciones de los pasos -> ZMP de referencia ->
#      MPC sobre el LIP con el ZMP dentro de la región de soporte (horizonte deslizante, ProxQP)
#      -> trayectoria de referencia del CdM. Se compara con el control preview (LQR, 6.6.3).
#   2) Control de cuerpo completo: HQP (Parte 2): pies, CdM, pie en vuelo, torso, postura
#      -> consignas a los motores (PD de PyBullet)
#   3) Control de balance mediante DCM (7.2), con el estado medido del robot:
#      DCM  xi = c + dc/omega;  ZMP deseado (ec. 24)  p_d = xi - dxi_ref/omega + (k_xi/omega)(xi - xi_ref),
#      proyectado a la región de soporte (ZMP realizable). Con V = e^2/2, e = xi - xi_ref -> de = -k_xi e.
#      Control de admitancia del CdM (seguimiento del ZMP): dc = A_c (p_medido - p_d) corrige la referencia del CdM.
# Escaleras: el LIP supone suelo horizontal y altura constante; con escalones bajos y la altura
# del CdM cambiando despacio la aproximación vale (el modelo de altura variable es el VHIP, notas 5.2).
#
# Ejecutar:   python parte3_caminata.py             (con ventana)
#             python parte3_caminata.py --sin-gui   (solo cálculo, gráficas y capturas)
#             python parte3_caminata.py --video     (además graba resultados/parte3.mp4)
# =============================================================================

# %% Librerías
import os
import sys
import time
import numpy as np
import pinocchio as pin
import pybullet as p

from hi_robot import HiRobot, PIE_LARGO, PIE_ANCHO
import control as ctl
import marcha as mc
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
DT = 0.01               # periodo del generador de marcha y del control [s]
N_SUB = 4               # pasos de simulación por paso de control (PyBullet a 400 Hz)
KP_MOTOR = 0.3          # ganancia de posición de los motores de PyBullet

# Marcha
N_PASOS, LARGO = 8, 0.05            # número de pasos y largo de cada paso [m]
T_SS, T_DS = 0.5, 0.2               # tiempo de apoyo simple y de doble apoyo [s]
ALTURA_PASO = 0.03                  # altura del pie en vuelo [m]
ZC = 0.40                           # altura del CdM durante la marcha [m]
NP = 100                            # horizonte del MPC (1 s)
OMEGA = np.sqrt(mc.G/ZC)
MEDIO_LARGO, MEDIO_ANCHO = 0.075, 0.022   # caja del ZMP dentro de cada pie (margen ~1 cm)

# HQP (v = dx_d + K e)
K_PIES, K_COM, K_VUELO, K_ORI, K_POST = 20.0, 10.0, 20.0, 10.0, 1.0

# Control de balance mediante DCM
K_XI, A_C = 2.0, 3.0                # ganancia del DCM [1/s] y de la admitancia del CdM [1/s]
EMPUJON = 0.15                      # empujón lateral: cambio de velocidad de la base [m/s]
T_EMPUJON = 2.6                     # (durante el apoyo sobre el pie izquierdo)
TOL_HUELLA = 0.015                  # error de aterrizaje aceptable [m]

# Escaleras (prueba d)
N_ESCALONES = 3
ALTO_ESCALON, HUELLA_ESCALON = 0.03, 0.20     # alto y largo de cada escalón [m] (el pie mide 17.7 cm)
HOLGURA_ESCALON = 0.03                        # distancia de la punta del pie al primer escalón [m]
T_SS_ESC, T_DS_ESC = 0.8, 0.5                 # pasos más lentos que en el plano [s]
ALTURA_PASO_ESC = 0.015                       # altura extra del pie en vuelo sobre el escalón [m]
FRICCION = dict(lateralFriction=1.0, spinningFriction=0.02)


# %% =========================================================================
# 2. Robot y estado inicial
# ============================================================================
robot = HiRobot(use_gui=USE_GUI, gravedad=-9.81, dt_sim=DT/N_SUB)
escena = vis.Escena(USE_GUI)
for s in "lr":
    p.changeDynamics(robot.robot_id, robot.link_ids[f"{s}_ankle_roll_link"], **FRICCION)
na = robot.na

qj0 = robot.postura_nominal()
quat0 = np.array([0., 0., 0., 1.])
pos0 = robot.base_sobre_piso(qj0, quat0)
q0 = robot.pin_q_from_state(pos0, quat0, qj0)
robot.update(q0)
PIES = {"l": "l_sole", "r": "r_sole"}
pies0 = {s: robot.pose(f).copy() for s, f in PIES.items()}
com0, _ = robot.com(q0)
R_torso0 = robot.pose("waist_yaw_link").rotation.copy()

q_min, q_max, dq_max = robot.q_min.copy(), robot.q_max.copy(), robot.dq_max.copy()
for s in "lr":
    q_min[robot.idx[f"{s}_hip_calf_joint"]] = 0.2


# %% =========================================================================
# 3. Patrón de marcha: pasos, ZMP de referencia y CdM con el MPC sobre el LIP
# ============================================================================
def preparar(plan):
    """
    Para un plan de pasos: ZMP de referencia, caja del ZMP dentro del pie, trayectoria del CdM
    con el MPC y altura del suelo bajo el robot (para subir el CdM en las escaleras).
    """
    N = int(round((plan.T_total + 1.0)/DT))             # muestras simuladas (+1 s de pie al final)
    tt = DT*np.arange(N + NP)
    tc = np.minimum(tt, plan.T_total - 1e-9)
    zmp_ref = np.array([plan.zmp_ref(t) for t in tc])
    lims = [plan.zmp_limites(t, MEDIO_LARGO, MEDIO_ANCHO) for t in tc]
    zmp_min, zmp_max = np.array([l[0] for l in lims]), np.array([l[1] for l in lims])
    # MPC (Wieber): trayectoria del CdM con el ZMP dentro del pie de apoyo, eje por eje
    com_xy = np.stack([mc.MPCZmp(DT, ZC, NP).simular(zmp_ref[:, i], zmp_min[:, i], zmp_max[:, i],
                                                      x0=[com0[i], 0, 0])[0] for i in range(2)], axis=1)
    # suelo bajo el robot: promedio de la altura de los dos pies, suavizado (ventana de 0.8 s)
    suelo = np.array([np.mean(list(plan.fase(t)["z"].values())) for t in tc])
    v = int(0.8/DT)
    suelo = np.convolve(np.r_[np.full(v, suelo[0]), suelo, np.full(v, suelo[-1])], np.ones(v)/v, "same")[v:-v]
    return dict(plan=plan, N=N, tt=tt, zmp_ref=zmp_ref, zmp_min=zmp_min, zmp_max=zmp_max, com_xy=com_xy,
                suelo=suelo, dsuelo=np.gradient(suelo, DT))

plan = mc.PlanPasos(pies0["l"].translation[:2], pies0["r"].translation[:2],
                    n_pasos=N_PASOS, largo=LARGO, T_ss=T_SS, T_ds=T_DS)
PLANO = preparar(plan)
N, tt, zmp_ref, zmp_min, zmp_max, com_xy = (PLANO[k] for k in ["N", "tt", "zmp_ref", "zmp_min", "zmp_max", "com_xy"])
print(f"Plan: {N_PASOS} pasos de {100*LARGO:.0f} cm, duración {plan.T_total:.1f} s")

# Escaleras (prueba d): sube de a un escalón por vez; el pie derecho sube primero y el izquierdo
# se le junta (como sube un niño), así cada escalón puede ser del largo del pie
x_pies = pies0["l"].translation[0]
x_borde = x_pies + PIE_LARGO/2 + HOLGURA_ESCALON           # borde del primer escalón
largos, alturas = [], []
for i in range(N_ESCALONES):
    centro = x_borde + (i + 0.5)*HUELLA_ESCALON
    largos += [centro - (x_pies if i == 0 else centro - HUELLA_ESCALON), 0.0]
    alturas += [(i + 1)*ALTO_ESCALON]*2
plan_esc = mc.PlanPasos(pies0["l"].translation[:2], pies0["r"].translation[:2], n_pasos=2*N_ESCALONES,
                        T_ss=T_SS_ESC, T_ds=T_DS_ESC, largos=largos, alturas=alturas, z0=pies0["l"].translation[2])
ESCALERA = preparar(plan_esc)
print(f"Escalera: {N_ESCALONES} escalones de {100*ALTO_ESCALON:.0f} cm, duración {plan_esc.T_total:.1f} s")

# Comparación control preview (LQR de Kajita) vs MPC en el LIP, con un empujón lateral
pc = mc.PreviewControl(DT, ZC, NP)
k_emp = int(round(T_EMPUJON/DT))
lip = {}
for nombre in ["preview", "MPC"]:
    if nombre == "preview":
        xs, ps, _ = pc.simular(zmp_ref[:, 1], x0=[zmp_ref[0, 1], 0, 0], perturbacion={k_emp: EMPUJON})
    else:
        xs, ps, _ = mc.MPCZmp(DT, ZC, NP).simular(zmp_ref[:, 1], zmp_min[:, 1], zmp_max[:, 1],
                                                   x0=[zmp_ref[0, 1], 0, 0], perturbacion={k_emp: EMPUJON})
    lip[nombre] = (xs, ps)
    fuera = np.maximum(0, np.maximum(zmp_min[:N, 1] - ps, ps - zmp_max[:N, 1])).max()
    print(f"LIP con empujón, {nombre:7s}: ZMP máximo fuera del pie = {100*fuera:.1f} cm")


# %% =========================================================================
# 4. Escena: huellas planificadas y marcadores
# ============================================================================
def dibujar_huellas(plan):
    """ Huellas planificadas (grises). Devuelve [(lado, xy, id)] de cada pisada y los ids de todas """
    huellas = [(f["vuelo"], f["destino"].copy(),
                escena.huella(f["destino"], PIE_LARGO, PIE_ANCHO, vis.GRIS, z=f["z_destino"]))
               for f in plan.fases if f["tipo"] == "ss"]
    iniciales = [escena.huella(pies0[s].translation[:2], PIE_LARGO, PIE_ANCHO, vis.GRIS) for s in "lr"]
    return huellas, [h for _, _, h in huellas] + iniciales

def dibujar_escalera():
    """ Escalones sólidos (el robot se apoya en ellos). El último es un descanso largo """
    ids = []
    for i in range(N_ESCALONES):
        largo = HUELLA_ESCALON if i < N_ESCALONES - 1 else 0.40
        alto = (i + 1)*ALTO_ESCALON
        ids.append(escena.caja([x_borde + i*HUELLA_ESCALON + largo/2, 0, alto/2], [largo, 0.60, alto],
                               (0.75, 0.6, 0.45, 1) if i % 2 == 0 else (0.65, 0.5, 0.35, 1), solida=True))
        p.changeDynamics(ids[-1], -1, **FRICCION)
    return ids

huellas_plano, ids_huellas = dibujar_huellas(plan)
id_zmp = escena.esfera([0, 0, 0.005], 0.012, vis.ROJO)
id_com = escena.esfera([0, 0, 0.005], 0.012, vis.AZUL)


# %% =========================================================================
# 5. Caminata: HQP sobre el modelo interno + control de balance con el estado medido
# ============================================================================
def referencia_com(k, P):
    """
    CdM del MPC en x, y; la altura baja de 0.433 a ZC en 0.8 s (mínimo jerk)
    y luego sigue la altura del suelo bajo el robot (sube con los escalones)
    """
    kk = min(k, len(P["com_xy"]) - 1)
    z, dz = ctl.minimo_jerk(com0[2], ZC, k*DT, 0.8)
    return (np.r_[P["com_xy"][kk, :, 0], z + P["suelo"][kk]],
            np.r_[P["com_xy"][kk, :, 1], dz + P["dsuelo"][kk]])

def paso_hqp(k, P, altura_paso, bp, bq, qj, c_ref, dc_ref):
    """
    HQP de cuerpo completo (Parte 2):
      T1 pies en contacto (6 o 12) > T2 CdM (3) > T3 pie en vuelo (6)
      > T4 torso y pelvis derechos (6) > T5 postura (25)
    """
    plan = P["plan"]
    pos_f, vel_f, contacto = plan.pies(min(k*DT, plan.T_total - 1e-9), altura_paso)
    q = robot.pin_q_from_state(bp, bq, qj)
    robot.update(q)
    S = robot.S_world(q)
    apoyo, vuelo = [], []
    for s, f in PIES.items():
        M_des = pin.SE3(pies0[s].rotation, pos_f[s])
        if contacto[s]:
            apoyo.append(ctl.tarea_pie(robot, f, q, S, M_des, K_PIES))
        else:
            vuelo.append(ctl.tarea_pie(robot, f, q, S, M_des, K_VUELO, v_ff=np.r_[vel_f[s], 0, 0, 0]))
    tareas = [(np.vstack([J for J, _ in apoyo]), np.concatenate([v for _, v in apoyo])),
              ctl.tarea_com(robot, q, S, c_ref, dc_ref, K_COM)]
    if vuelo:
        tareas.append(vuelo[0])
    J_t, v_t = ctl.tarea_orientacion(robot, "waist_yaw_link", q, S, R_torso0, K_ORI)
    J_b, v_b = ctl.tarea_orientacion(robot, "base_link", q, S, np.eye(3), K_ORI)
    tareas += [(np.vstack([J_t, J_b]), np.r_[v_t, v_b]), ctl.tarea_postura(robot, qj, qj0, K_POST)]
    return ctl.resolver_hqp(tareas, *ctl.limites(qj, q_min, q_max, dq_max))

def caminar(titulo, balance, empujon=0.0, P=PLANO, huellas=huellas_plano, suelos=(), altura_paso=ALTURA_PASO):
    """
    Simula la caminata completa con el plan P. Devuelve el registro y el instante de caída (o None).
    suelos: cuerpos (además del piso) sobre los que se apoya, p. ej. los escalones.
    """
    plan, N = P["plan"], P["N"]
    zmp_ref, zmp_min, zmp_max, com_xy = P["zmp_ref"], P["zmp_min"], P["zmp_max"], P["com_xy"]
    n_pasos = sum(f["tipo"] == "ss" for f in plan.fases)
    k_xi, a_c = (K_XI, A_C) if balance else (0.0, 0.0)
    ctl.colocar_de_pie(robot, pos0, quat0, qj0, KP_MOTOR)
    for _, _, h in huellas:
        escena.color(h, vis.GRIS)
    bp, bq, qj = pos0.copy(), quat0.copy(), qj0.copy()          # modelo interno
    delta_c, p_filt = np.zeros(2), None
    log = {k: [] for k in ["t", "c", "c_ref", "xi", "xi_ref", "p", "p_filt", "p_d", "rpy", "pies"]}
    aterrizajes, caida, i_huella = [], None, 0
    fases_ss = [f for f in plan.fases if f["tipo"] == "ss"]
    escena.cartel(titulo, "Preparado...", "", (0, 0, 0), x=pos0[0])
    escena.esperar(2.0)

    for k in range(N):
        t = k*DT
        if empujon and abs(t - T_EMPUJON) < DT/2:            # empujón lateral (hacia la izquierda)
            v_lin, v_ang = map(list, p.getBaseVelocity(robot.robot_id))
            v_lin[1] += empujon
            p.resetBaseVelocity(robot.robot_id, v_lin, v_ang)
        # ---- medición ----
        bpm, bqm, qjm, num = robot.get_pybullet_state()
        qm = robot.pin_q_from_state(bpm, bqm, qjm)
        robot.update(qm)
        c, Jc = robot.com(qm)
        dc = Jc @ num
        xi = c[:2] + dc[:2]/OMEGA
        p_med, _ = ctl.zmp_medido(robot, suelos)
        p_med = c[:2] if p_med is None else p_med
        p_filt = p_med if p_filt is None else 0.7*p_filt + 0.3*p_med     # pasa-bajos
        pies_m = {s: robot.pose(f).translation.copy() for s, f in PIES.items()}
        # ---- control de balance mediante DCM (ec. 24) + admitancia del CdM ----
        kk = min(k, len(com_xy) - 1)
        c_ref, dc_ref = referencia_com(k, P)
        xi_ref = c_ref[:2] + dc_ref[:2]/OMEGA
        dxi_ref = com_xy[kk, :, 1] + com_xy[kk, :, 2]/OMEGA
        p_d = np.clip(xi - dxi_ref/OMEGA + k_xi/OMEGA*(xi - xi_ref), zmp_min[kk], zmp_max[kk])   # ZMP realizable
        d_dc = a_c*(p_filt - p_d)
        delta_c += DT*d_dc
        # ---- HQP sobre el modelo interno y motores ----
        nu = paso_hqp(k, P, altura_paso, bp, bq, qj, c_ref + np.r_[delta_c, 0], dc_ref + np.r_[d_dc, 0])
        bp, bq, qj = robot.integrate_state(bp, bq, qj, nu, DT)
        for i in range(N_SUB):
            ctl.enviar_a_motores(robot, qj - (N_SUB - 1 - i)/N_SUB*DT*nu[6:], nu[6:], KP_MOTOR)
            p.stepSimulation()
        rpy = np.array(p.getEulerFromQuaternion(bqm))
        for clave, valor in zip(log, [t, c, c_ref, xi, xi_ref, p_med, p_filt, p_d, rpy, np.r_[pies_m["l"], pies_m["r"]]]):
            log[clave].append(valor)

        # ---- aterrizaje de cada paso: ¿cayó el pie sobre su huella? ----
        if i_huella < len(fases_ss) and t >= fases_ss[i_huella]["t1"] + 0.05:
            lado, xy, h = huellas[i_huella]
            e = np.linalg.norm(pies_m[lado][:2] - xy)
            aterrizajes.append(e)
            escena.color(h, vis.VERDE if e < TOL_HUELLA else vis.NARANJA)
            i_huella += 1

        # ---- visualización ----
        z_marcas = P["suelo"][kk] + 0.005
        escena.mover(id_zmp, [p_filt[0], p_filt[1], z_marcas])
        escena.mover(id_com, [c[0], c[1], z_marcas])
        if USE_GUI and k % 5 == 0:
            f = plan.fase(t)
            fase = ("doble apoyo" if f["tipo"] == "ds" else
                    f"paso {fases_ss.index(f) + 1} de {n_pasos}: apoyo en el pie {'izquierdo' if f['apoyo'] == 'l' else 'derecho'}")
            dentro = np.all(zmp_min[kk] - 0.012 <= p_filt) and np.all(p_filt <= zmp_max[kk] + 0.012)
            escena.cartel(titulo, fase, f"ZMP dentro del pie: {'SI' if dentro else 'NO'}   |   inclinacion: "
                          f"{np.rad2deg(np.abs(rpy[:2]).max()):4.1f} grados", (0, 0, 0.6), x=c[0])
            escena.camara(1.6, 50, -18, [c[0], 0.0, c[2]])
            if empujon and T_EMPUJON <= t < T_EMPUJON + 0.8:
                escena.linea("empujon", [c[0], c[1] - 0.35, c[2]], [c[0], c[1] - 0.05, c[2]], (1, 0, 0), 8)
                escena.texto("empujon_txt", "EMPUJON", [c[0], c[1] - 0.35, c[2] + 0.05], (1, 0, 0), 1.5)
            elif "empujon" in escena.ids:
                for clave in ["empujon", "empujon_txt"]:
                    p.removeUserDebugItem(escena.ids.pop(clave))
        if np.rad2deg(np.abs(rpy[:2])).max() > 30:
            caida = t
            break
        escena.esperar(DT)

    if caida is not None:
        escena.cartel(titulo, f"SE CAYO a los {caida:.1f} s", "Sin realimentacion el error crece (dinamica divergente del LIP)",
                      (0.85, 0, 0), x=c[0])
    else:
        ok = sum(e < TOL_HUELLA for e in aterrizajes)
        escena.cartel(titulo, f"CAMINO {n_pasos} pasos sin caerse", f"Huellas en verde: {ok} de {len(aterrizajes)}",
                      (0, 0.55, 0), x=c[0])
    escena.capturar(f"{titulo[:2]} t = {log['t'][-1]:.1f} s")
    escena.esperar(3.0)
    escena.borrar()
    L = {k: np.array(v) for k, v in log.items()}
    L["caida"], L["aterrizajes"] = caida, np.array(aterrizajes)
    return L


# %% =========================================================================
# 6. Ejecutar las cuatro pruebas
# ============================================================================
escena.camara(1.6, 50, -18, [0.0, 0.0, 0.40])
video = vis.iniciar_video(os.path.join(RESULTADOS, "parte3.mp4")) if GRABAR else None
t0 = time.time()
pruebas = {"a": caminar("a) SIN control de balance + empujon lateral", False, EMPUJON),
           "b": caminar("b) CON control de balance (DCM)", True),
           "c": caminar("c) CON control de balance + empujon lateral", True, EMPUJON)}
# d) escaleras: se borran las huellas del plano y se ponen los escalones
for h in ids_huellas:
    p.removeBody(h)
ids_escalera = dibujar_escalera()
huellas_esc, _ = dibujar_huellas(plan_esc)
pruebas["d"] = caminar(f"d) Subir {N_ESCALONES} escalones (CON control de balance)", True, P=ESCALERA,
                       huellas=huellas_esc, suelos=ids_escalera, altura_paso=ALTURA_PASO_ESC)
vis.detener_video(video)
print(f"Tiempo de simulación: {time.time() - t0:.0f} s")


# %% =========================================================================
# 7. Resultados
# ============================================================================
print("\n=== Resultados de la caminata (medidos en la simulación) ===")
print(f"{'prueba':42s} {'resultado':>14s} {'huellas OK':>11s} {'error aterrizaje máx [cm]':>26s} {'inclinación máx [deg]':>22s}")
for clave, titulo in [("a", "a) sin control de balance + empujón"), ("b", "b) con control de balance"),
                      ("c", "c) con control de balance + empujón"), ("d", f"d) subir {N_ESCALONES} escalones")]:
    L = pruebas[clave]
    res = f"cae a {L['caida']:.1f} s" if L["caida"] is not None else ("sube" if clave == "d" else "camina")
    at = L["aterrizajes"]
    n = N_PASOS if clave != "d" else 2*N_ESCALONES
    print(f"{titulo:42s} {res:>14s} {f'{(at < TOL_HUELLA).sum()} de {n}':>11s} "
          f"{(100*at.max() if len(at) else np.nan):>26.2f} {np.rad2deg(np.abs(L['rpy'][:, :2]).max()):>22.1f}")

# Gráfica 1: ¿por qué MPC? control preview (LQR) vs MPC en el LIP con un empujón
t = tt[:N]
COLOR = {"a": "tab:red", "b": "tab:blue", "c": "tab:green"}
NOMBRE = {"a": "a) sin control de balance + empujón", "b": "b) con control de balance", "c": "c) con control de balance + empujón"}
fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
for i, (clave, texto) in enumerate([("ZMP", "¿El ZMP queda dentro de la región de soporte? (si sale, el pie se voltea)"),
                                    ("CdM", "Centro de masa: con los dos vuelve a la marcha; la diferencia está en el ZMP que se pidió")]):
    if clave == "ZMP":
        ax[i].fill_between(t, zmp_min[:N, 1], zmp_max[:N, 1], color="0.85", label="región de soporte (pie de apoyo)")
    for nombre, col in [("preview", "tab:orange"), ("MPC", "tab:blue")]:
        xs, ps = lip[nombre]
        ax[i].plot(t, ps if clave == "ZMP" else xs[:, 0], color=col, lw=1.5, label=f"{nombre}")
    ax[i].axvline(T_EMPUJON, color="r", lw=1.2, ls="--", label="empujón")
    ax[i].set_ylim(-0.15, 0.45 if clave == "ZMP" else 0.15); ax[i].set_ylabel(f"{clave} lateral y [m]")
    ax[i].grid(True, alpha=0.4)
    ax[i].set_title(f"{'ab'[i]}) {texto}", loc="left", fontsize=10)
fuera = np.max(lip["preview"][1] - zmp_max[:N, 1])
ax[0].annotate(f"preview: el ZMP sale {100*fuera:.0f} cm fuera del pie", (T_EMPUJON, 0.37), (T_EMPUJON + 0.4, 0.33),
               color="tab:orange", arrowprops=dict(arrowstyle="->", color="tab:orange"))
ax[0].annotate("MPC: se queda en el borde del pie", (3.0, 0.122), (3.6, 0.22),
               color="tab:blue", arrowprops=dict(arrowstyle="->", color="tab:blue"))
ax[0].legend(ncol=4, fontsize=8, loc="upper right")
ax[1].set_xlabel("t [s]")
fig.suptitle("Modelo LIP (sin robot): control preview (LQR) vs MPC con restricción del ZMP")
fig.tight_layout()
fig.savefig(os.path.join(RESULTADOS, "parte3_preview_vs_mpc.png"), dpi=110)

def margen_zmp(L, plan=plan):
    """
    Distancia del ZMP medido al borde del pie de apoyo (medido) [m], > 0 = adentro.
    Solo en apoyo simple (sin los 0.05 s iniciales ni los 0.1 s finales, donde el contacto pasa de un pie al otro).
    """
    m = np.full(len(L["t"]), np.nan)
    for k, (t_k, p_k, pies_k) in enumerate(zip(L["t"], L["p_filt"], L["pies"])):
        f = plan.fase(t_k)
        if f["tipo"] == "ss" and f["t0"] + 0.05 <= t_k <= f["t1"] - 0.1:
            c = pies_k[:2] if f["apoyo"] == "l" else pies_k[3:5]
            m[k] = np.min(np.r_[p_k - c + [PIE_LARGO/2, PIE_ANCHO/2], c + [PIE_LARGO/2, PIE_ANCHO/2] - p_k])
    return m

def lineas_etapas(a, plan=plan, empujon=True):
    for f in plan.fases:
        if f["tipo"] == "ss":
            a.axvline(f["t1"], color="0.75", lw=0.8)
    if empujon:
        a.axvline(T_EMPUJON, color="r", lw=1.2, ls="--")

# Gráfica 2: resultados de las tres pruebas, cada panel es una pregunta
fig, ax = plt.subplots(4, 1, figsize=(11, 13))
t_fin = tt[N - 1]
for clave in "abc":
    L = pruebas[clave]
    ax[0].plot(L["t"], np.rad2deg(np.abs(L["rpy"][:, :2]).max(axis=1)), color=COLOR[clave], label=NOMBRE[clave])
    if L["caida"] is not None:
        ax[0].plot(L["caida"], 30, "x", color=COLOR[clave], ms=12, mew=3)
        ax[0].annotate(f"se cae a {L['caida']:.1f} s", (L["caida"], 30), (L["caida"] + 0.3, 24), color=COLOR[clave])
    ax[1].plot(L["t"], 100*margen_zmp(L), color=COLOR[clave], lw=1.2, label=NOMBRE[clave])
    ax[2].plot(L["t"], 100*L["c"][:, 1], color=COLOR[clave], label=NOMBRE[clave])
ax[0].axhline(30, color="r", ls="--", label="se considera caída")
ax[0].set_ylim(0, 35); ax[0].set_ylabel("[deg]")
ax[0].set_title("a) ¿Se cae?  Inclinación del cuerpo (máx. de roll y pitch): debe quedar cerca de 0", loc="left", fontsize=10)
ax[1].axhline(0, color="r", ls="--", label="borde del pie (el pie se voltea)")
ax[1].set_ylim(-1, 5); ax[1].set_ylabel("[cm]")
ax[1].set_title("b) ¿El ZMP queda dentro del pie de apoyo?  Distancia del ZMP medido al borde (en apoyo simple): "
                "debe ser > 0;  en 0 el pie gira sobre su borde", loc="left", fontsize=10)
ax[2].plot(t, 100*com_xy[:N, 1, 0], "k--", lw=1.2, label="CdM planificado por el MPC")
ax[2].set_ylabel("[cm]")
ax[2].set_title("c) ¿El CdM sigue el plan?  Balanceo lateral del CdM: oscila de un pie al otro; el empujón lo saca del plan",
                loc="left", fontsize=10)
for a in ax[:3]:
    lineas_etapas(a); a.set_xlim(0, t_fin); a.grid(True, alpha=0.4); a.legend(fontsize=8, loc="upper right")
ax[2].set_xlabel("t [s]")
ancho = 0.27
for j, clave in enumerate("abc"):
    at = pruebas[clave]["aterrizajes"]
    ax[3].bar(np.arange(1, len(at) + 1) + (j - 1)*ancho, 100*at, ancho, color=COLOR[clave], label=NOMBRE[clave])
ax[3].axhline(100*TOL_HUELLA, color="g", ls="--", label=f"tolerancia: {100*TOL_HUELLA:.1f} cm")
ax[3].set_xticks(range(1, N_PASOS + 1)); ax[3].set_xlabel("número de paso"); ax[3].set_ylabel("[cm]")
ax[3].set_ylim(0, 4); ax[3].grid(True, axis="y", alpha=0.4); ax[3].legend(fontsize=8, loc="upper right")
ax[3].set_title("d) ¿Pisa sobre la huella?  Error de aterrizaje de cada paso: debe quedar bajo la línea verde "
                "(a: no hay barras después de caerse)", loc="left", fontsize=10)
fig.suptitle("Parte 3: caminata de 8 pasos (líneas grises = aterrizaje de cada paso, línea roja = empujón)")
fig.tight_layout()
fig.savefig(os.path.join(RESULTADOS, "parte3_caminata.png"), dpi=110)
# Gráfica 3: escaleras (prueba d)
L, P = pruebas["d"], ESCALERA
fig, ax = plt.subplots(4, 1, figsize=(11, 12), sharex=True)
z_plan = np.array([[plan_esc.pies(min(t_k, plan_esc.T_total - 1e-9), ALTURA_PASO_ESC)[0][s][2] for s in "lr"]
                   for t_k in L["t"]])
for j, (s, nombre, col) in enumerate([("l", "izquierdo", "tab:blue"), ("r", "derecho", "tab:orange")]):
    ax[0].plot(L["t"], 100*z_plan[:, j], color=col, ls="--", lw=1, label=f"pie {nombre}: planificado")
    ax[0].plot(L["t"], 100*L["pies"][:, 3*j + 2], color=col, lw=1.5, label=f"pie {nombre}: medido")
for i in range(N_ESCALONES):
    ax[0].axhline(100*(i + 1)*ALTO_ESCALON, color="0.5", lw=0.8, ls=":")
ax[0].set_ylabel("[cm]"); ax[0].legend(fontsize=8, ncol=2, loc="upper left")
ax[0].set_title("a) ¿Sube cada escalón?  Altura de las plantas: el derecho sube primero y el izquierdo se le junta "
                "(líneas punteadas = escalones)", loc="left", fontsize=10)
ax[1].plot(L["t"], 100*(L["c_ref"][:, 2] - ZC), "k--", lw=1.2, label="planificado (sigue al suelo)")
ax[1].plot(L["t"], 100*(L["c"][:, 2] - ZC), color="tab:green", label="medido")
ax[1].set_ylabel("[cm]"); ax[1].legend(fontsize=8, loc="upper left")
ax[1].set_title(f"b) ¿El CdM sube con la escalera?  Altura del CdM sobre {100*ZC:.0f} cm", loc="left", fontsize=10)
ax[2].plot(L["t"], np.rad2deg(L["rpy"][:, 0]), label="lateral (roll)")
ax[2].plot(L["t"], np.rad2deg(L["rpy"][:, 1]), label="adelante/atrás (pitch)")
ax[2].axhline(30, color="r", ls="--", label="se considera caída"); ax[2].axhline(-30, color="r", ls="--")
ax[2].set_ylim(-35, 35); ax[2].set_ylabel("[deg]"); ax[2].legend(fontsize=8, loc="upper left")
ax[2].set_title("c) ¿Se cae?  Inclinación del cuerpo: debe quedar lejos de ±30°", loc="left", fontsize=10)
ax[3].plot(L["t"], 100*margen_zmp(L, plan_esc), color="tab:purple", lw=1.2, label="ZMP medido")
ax[3].axhline(0, color="r", ls="--", label="borde del pie")
ax[3].set_ylim(-1, 6); ax[3].set_ylabel("[cm]"); ax[3].set_xlabel("t [s]"); ax[3].legend(fontsize=8, loc="upper left")
ax[3].set_title("d) ¿El ZMP queda dentro del pie de apoyo?  Distancia al borde (en apoyo simple): debe ser > 0",
                loc="left", fontsize=10)
for a in ax:
    lineas_etapas(a, plan_esc, empujon=False); a.grid(True, alpha=0.4); a.set_xlim(0, L["t"][-1])
fig.suptitle(f"Parte 3 d): subir {N_ESCALONES} escalones de {100*ALTO_ESCALON:.0f} cm (líneas grises = aterrizaje de cada paso)")
fig.tight_layout()
fig.savefig(os.path.join(RESULTADOS, "parte3_escaleras.png"), dpi=110)
escena.guardar_capturas(os.path.join(RESULTADOS, "parte3_capturas.png"), "Parte 3: final de cada prueba", columnas=4)
print("Gráficas guardadas en la carpeta 'resultados'")
if USE_GUI:
    plt.show()
robot.desconectar()
