"""
Fase 6: el humanoide esquiva un cono, llega a la pelota y la patea al arco.
Optimización de trayectorias (sílabo 6.7, clase 08): transcripción directa + TV-LQR vs iLQR.

Inspirado en los humanoides futbolistas (Haarnoja et al. 2024, "Learning agile soccer skills
for a bipedal robot", OP3)

Etapas
  1. Pisadas que esquivan el cono: NLP (CasADi + IPOPT), idea de Deits & Tedrake (2014).
     Las pisadas son variables; el alcance de la pierna, la distancia al cono (no convexa)
     y la postura final (pies paralelos frente a la pelota) son restricciones. Se busca el
     menor número de pasos factible.
  2. Caminata con LIP + MPC y HQP (Fase 4) siguiendo esas pisadas (pasos con dx y dy).
  3. Preparación (HQP, control de posición): el CoM pasa sobre el pie izquierdo y el pie
     derecho se levanta 3 cm a la postura inicial de la patada q0.
  4. Patada (control por torque).  Se optimiza la trayectoria de cuerpo completo con el pie
     de apoyo como contacto rígido (M a + h = S^T tau + J_c^T lambda,  J_c v = 0):
       a) Transcripción directa (clase 08-4): estados, torques y fuerzas de contacto son
          variables; dinámica, fricción, CoP en el pie, límites y el golpe (punta del pie en
          la pelota a >= 3.5 m/s) son restricciones duras. IPOPT.
       b) iLQR (sílabo 6.7.4): solo los torques son variables; la trayectoria sale de simular
          (shooting) y las restricciones entran como penalizaciones.
     y se sigue con
       - TV-LQR (clase 08-6): Riccati hacia atrás sobre la referencia linealizada;
       - las ganancias K_k que el iLQR entrega al resolver;
       - lazo abierto (solo torques planificados) para mostrar que hace falta realimentar.
  5. La pelota rueda hacia el arco; se detecta el gol.

Qué se ve en PyBullet
  - Huellas violetas: pisadas optimizadas. Círculo rojo: zona prohibida alrededor del cono.
  - Rojo: CoM; verde: CoM deseado; morado: ZMP del MPC; amarillo: CoP; azul: soporte.
  - Naranja: trayectoria planificada de la punta del pie; cian: la medida.

Resultados (golpe >= 3.5 m/s, N = 60, dt = 20 ms, mismo costo):
                         Transcripción + IPOPT        iLQR (penalizaciones)
    costo J                    0.736                        7.89
    iteraciones / tiempo       31 / 21 s                    304 / 465 s
    golpe (error, rapidez)     0 mm, 3.50 m/s               0 mm, 3.50 m/s
  Seguimiento en PyBullet (torque, con pelota):
  (arco a 1.2 m de la pelota)
    transcripción + TV-LQR     no cae, GOL (punta 3.61 m/s, pelota 2.7 m/s)
    iLQR + sus ganancias K     patea pero se cae después
    iLQR + TV-LQR              no cae, GOL (punta 3.1 m/s, pelota 2.5 m/s)
    lazo abierto               se cae a los ~0.6 s
  Demostración: 21 pisadas optimizadas (menor n factible), sin tocar el cono, sin caer y GOL.
  Para caminar 21 pasos laterales hizo falta (a) llevar el CoM medido al marco del plan
  (delta de los pies, como en la fase 5; sin eso ~50% de caídas por la deriva acumulada) y
  (b) que el ZMP "hacia adentro" apunte al otro pie, no a la línea media inicial.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pybullet as p

from humanoide import Robot, Pin, postura_nominal
from humanoide.config import CARPETA_PROYECTO, BASE_FRAME, SOLE_FRAMES, FOOT_X, FOOT_Y
from humanoide.control import Task, Controlador, interpolate_vec
from humanoide.modelo import margen_en_poligono, rectangulo_pie
from humanoide.marcha import PlanMarcha, centro_pie, OFF_X
from humanoide.lip_mpc import MPCLIP, integrar_lip
from humanoide.trayectorias import (ModeloPatada, postura_un_pie, optimizar_patada,
                                    evaluar_patada)
from humanoide.ilqr import ilqr
from humanoide.futbol import EjecutorPatada, MarcoApoyo, _R_de_quat
from humanoide.pisadas import minimo_pasos, pasos_para_plan
from humanoide.escena import crear_pelota, Arco, crear_cono, contacto, R_PELOTA
from humanoide import visual as vis
from humanoide import graficas as gr

# ------------------------------------------------------------------ simulación y caminata
SIM_DT, CONTROL_DT = 0.002, 0.01
N_SUBSTEPS = int(round(CONTROL_DT / SIM_DT))
G = 9.81
K_APOYO, K_COM, K_LIBRE, K_PELVIS, K_ORI_PIE, K_POSTURA = 5.0, 10.0, 10.0, 5.0, 5.0, 2.0
BAJADA_COM = 0.02
ALTURA_PASO = 0.035      # 5 mm más que en la fase 4: pasos más largos y laterales
T_INICIO, T_SS, T_DS, T_FINAL = 1.0, 0.7, 0.3, 1.5
MARGEN_ZMP = (0.02, 0.012)
MPC_DT, MPC_N = 0.05, 32
Q_Z, Q_V, R_JERK = 1.0, 0.0, 1e-6
BETA_MPC, BETA_V = 0.2, 0.2
ZMP_ADENTRO = 0.01
KP_TOBILLO = 0.25
CORREGIR_DERIVA = True    # CoM medido en el marco del plan (delta de los pies, fase 5)
RETRASO_XY = 0.2          # el pie libre primero sube, avanza en el 60% central y luego baja
DQ_MAX = 4.0

# ------------------------------------------------------------------ escena
AVANCE_FINAL = 0.74       # la postura final (pies paralelos) está 74 cm adelante
CONO_X = 0.37             # el cono está en el camino recto, a mitad de distancia
CONO_Y = 0.0              # desplazamiento lateral del cono respecto de la línea recta
R_CONO = 0.09             # radio de la base del cono
R_SEGURO = 0.16           # distancia mínima de talón/centro/punta del pie al centro del cono
                          # (radio base 10 cm + medio ancho del pie 3 cm + margen 3 cm)
DIST_ARCO = 1.2           # de la pelota a la línea de gol
PISADAS = dict(dx_lim=(-0.03, 0.07), ancho_lim=(0.13, 0.19), recorrido_max=0.12)

# ------------------------------------------------------------------ patada
V_GOLPE = 3.5             # rapidez mínima de la punta del pie al golpear [m/s]
ADELANTE = 0.06           # la pelota está 6 cm delante de la punta del pie en q0
T_PATADA, N_PATADA, T_GOLPE = 1.2, 60, 0.66
PIES_CANON = {"L": (np.array([-0.04, 0.0725, 0.0]), np.eye(3)),
              "R": (np.array([-0.04, -0.0725, 0.0]), np.eye(3))}
T_PREP_COM, T_PREP_PIE, T_PREP_QUIETO, T_SOSTENER, T_DESPUES = 2.0, 1.0, 0.5, 0.5, 2.5

CARPETA_RES = os.path.join(CARPETA_PROYECTO, "resultados")
CACHE = os.path.join(CARPETA_RES, "fase6_optimizacion.npz")
NOMBRE_METODO = {"transcripcion": "Transcripcion directa (IPOPT)", "ilqr": "iLQR"}
NOMBRE_CTRL = {"tvlqr": "TV-LQR", "ilqr": "ganancias K del iLQR", "abierto": "lazo abierto"}
COLOR_PIE = {"L": [0.55, 0.1, 0.7], "R": [0.0, 0.65, 0.8]}
VIOLETA, MORADO = [0.6, 0.3, 0.9], [0.45, 0.0, 0.55]


# ============================================================================
# 1. Optimización de la patada
# ============================================================================
def _nombres_motores():
    r = Robot(gui=False)
    n = r.motor_names
    r.close()
    return n


def optimizar(recalcular=False):
    """Postura q0, transcripción directa e iLQR del mismo problema. Devuelve un dict."""
    if os.path.exists(CACHE) and not recalcular:
        d = np.load(CACHE, allow_pickle=True)
        print(f"Optimización leída de {os.path.basename(CACHE)} (usa --recalcular para rehacerla)")
        return d["datos"].item()
    mod = ModeloPatada(_nombres_motores())
    print("Optimizando la postura inicial en un pie (IK estática)...")
    q0 = postura_un_pie(mod, PIES_CANON)
    punta0 = np.array(mod.f_punta(q0, np.zeros(mod.nv))[0]).ravel()
    pc = np.array([punta0[0] + ADELANTE, punta0[1], R_PELOTA])
    datos = dict(q0=q0, pc=pc)
    print(f"Transcripción directa: N = {N_PATADA}, T = {T_PATADA} s, golpe >= {V_GOLPE} m/s ...")
    tr = optimizar_patada(mod, q0, pc, [1, 0, 0], V_GOLPE, T=T_PATADA, N=N_PATADA,
                          t_golpe=T_GOLPE)
    print(f"   {tr['estado']}: {tr['iter']} iteraciones, {tr['t_sol']:.1f} s, J = {tr['costo']:.4f}")
    print("iLQR (misma dinámica y costo; restricciones como penalizaciones) ...")
    print("   (tarda unos 4-6 min; se muestra el avance cada 25 iteraciones)", flush=True)
    il = ilqr(mod, q0, pc, [1, 0, 0], V_GOLPE, T=T_PATADA, N=N_PATADA, t_golpe=T_GOLPE,
              iters=500, verbose=True, cada=25)
    print(f"   {il['iter']} iteraciones, {il['t_sol']:.1f} s, J base = {il['costo']:.4f}")
    for nombre, r in (("tr", tr), ("il", il)):
        for k, v in r.items():
            if isinstance(v, (np.ndarray, float, int, str, bool, np.floating)):
                datos[f"{nombre}_{k}"] = v
    os.makedirs(CARPETA_RES, exist_ok=True)
    np.savez(CACHE, datos=np.array(datos, dtype=object))
    return datos


def resultado(datos, metodo):
    pre = "tr_" if metodo == "transcripcion" else "il_"
    return {k[len(pre):]: v for k, v in datos.items() if k.startswith(pre)}


# ============================================================================
# 2. Ensayo de la patada sola (sin caminar), para comparar controladores
# ============================================================================
def ensayo_patada(args):
    """Robot puesto en q0 (en un pie) -> sostener -> patada -> 3 s. Devuelve métricas."""
    datos, metodo, modo = args
    robot = Robot(gui=False, sim_dt=SIM_DT, kp_tobillo=KP_TOBILLO)
    mod = ModeloPatada(robot.motor_names)
    q0, pc = datos["q0"], datos["pc"]
    res = resultado(datos, metodo)
    ex = EjecutorPatada(mod, res, q0, sim_dt=SIM_DT)
    if modo == "tvlqr":
        ex.calcular_tvlqr()
    robot.set_initial(q0[:3], q0[3:7], mod.qa_completo(q0))
    robot.modo_torque(mod.idx_motor)
    robot.set_joints_parcial(mod.idx_bloq, mod.qa_nom[mod.idx_bloq])
    ps0, Rs0 = [np.array(x) for x in mod.f_poses(q0)[:2]]
    ex.fijar_marco(ps0, Rs0, ps0, Rs0)
    bola = crear_pelota(robot.client, (pc + [R_PELOTA, 0, 0])[:2])
    arco = Arco(robot.client, pc[0] + DIST_ARCO, pc[1])
    log = {k: [] for k in ("t", "err", "punta", "punta_ref", "tau_rel", "bola", "cop")}
    caido, gol, t = False, False, 0.0
    p_g = v_g = None
    k_tot = int(T_SOSTENER / ex.dtc) + ex.N + int(T_DESPUES / ex.dtc)
    v_bola = 0.0
    for i in range(k_tot):
        k = i - int(T_SOSTENER / ex.dtc)
        q, v = ex.medir(robot.get_state())
        u, dx = ex.torque(q, v, None if k < 0 else k, modo)
        cop_acc, f_acc = np.zeros(2), 0.0
        for _ in range(ex.nsim):
            u = robot.set_torques(mod.idx_motor, u)
            robot.step(1)
            c, f = robot.cop()
            if c is not None:
                cop_acc += f * c
                f_acc += f
        t += ex.dtc
        pb_, vb_ = p.getBasePositionAndOrientation(bola, physicsClientId=robot.client)[0], \
            p.getBaseVelocity(bola, physicsClientId=robot.client)[0]
        v_bola = max(v_bola, np.linalg.norm(vb_))
        gol = gol or arco.es_gol(pb_)
        kk = min(max(k, 0), ex.N)
        log["t"].append(t)
        log["err"].append(np.linalg.norm(dx[:mod.nv]))
        log["punta"].append(np.array(mod.f_punta(q, v)[0]).ravel())
        log["punta_ref"].append(np.array(mod.f_punta(ex.Qr[:, kk], np.zeros(mod.nv))[0]).ravel())
        log["tau_rel"].append(np.max(np.abs(u) / mod.tau_max))
        log["bola"].append(np.array(pb_))
        log["cop"].append(cop_acc / f_acc if f_acc > 0 else [np.nan, np.nan])
        if k == ex.k_golpe:
            p_g, v_g = [np.array(x).ravel() for x in mod.f_punta(q, v)]
        if q[2] < 0.5:
            caido = True
            break
    robot.close()
    log = {k: np.asarray(v, float) for k, v in log.items()}
    fase = (log["t"] > T_SOSTENER) & (log["t"] <= T_SOSTENER + ex.N * ex.dtc)
    cop = log["cop"][fase]
    m_cop = np.nanmin(np.minimum.reduce([cop[:, 0] - (ps0[0] + FOOT_X[0]),
                                         ps0[0] + FOOT_X[1] - cop[:, 0],
                                         cop[:, 1] - (ps0[1] + FOOT_Y[0]),
                                         ps0[1] + FOOT_Y[1] - cop[:, 1]])) if len(cop) else np.nan
    met = dict(metodo=metodo, modo=modo, caido=caido, gol=gol,
               err_max=float(np.max(log["err"][fase])) if fase.any() else np.nan,
               err_rms=float(np.sqrt(np.mean(log["err"][fase] ** 2))) if fase.any() else np.nan,
               err_golpe=float(np.linalg.norm(p_g - pc)) if p_g is not None else np.nan,
               v_golpe=float(v_g[0]) if v_g is not None else np.nan, v_bola=v_bola,
               dist_bola=float(log["bola"][-1, 0] - (pc[0] + R_PELOTA)),
               tau_rel=float(np.max(log["tau_rel"][fase])) if fase.any() else np.nan,
               cop_margen=float(m_cop))
    return met, log


# ============================================================================
# 3. Demostración completa en PyBullet
# ============================================================================
def demo(datos, metodo, gui, control="tvlqr"):
    robot = Robot(gui=gui, sim_dt=SIM_DT, kp_tobillo=KP_TOBILLO)
    c = robot.client
    modelo = Pin(robot.motor_names)        # modelo de referencia (HQP, cinemático)
    medido = Pin(robot.motor_names)        # estado medido
    mod = ModeloPatada(robot.motor_names)  # modelo reducido de la patada (dinámico)
    qa0 = postura_nominal(robot.motor_names)
    q0, pc = datos["q0"], datos["pc"]
    res = resultado(datos, metodo)
    modo = control
    if gui:
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=c)
        p.resetDebugVisualizerCamera(1.6, 40, -20, [0.4, 0.1, 0.3], physicsClientId=c)
    hud = vis.Overlay(c, activo=gui, leyenda=(
        "Violeta: pisadas optimizadas   Circulo rojo: zona prohibida del cono   Rojo: CoM   "
        "Morado: ZMP del MPC   Amarillo: CoP   Naranja: punta del pie planificada   "
        "Cian: punta medida"))

    # -------------------------------------------------------------- asentar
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
    peso = modelo.mass * G
    z_suelo = 0.5 * (pies0["L"][0][2] + pies0["R"][0][2])
    com_abajo = com0 - [0, 0, BAJADA_COM]
    z_c = com_abajo[2] - z_suelo

    # -------------------------------------------------------------- escena y pisadas
    ps0, Rs0, pl0, Rl0, com_q0 = [np.array(x) for x in mod.f_poses(q0)]
    ps0, pl0, com_q0 = ps0.ravel(), pl0.ravel(), com_q0.ravel()
    pL_fin = pies0["L"][0] + [AVANCE_FINAL, 0, 0]
    marco_plan = MarcoApoyo(ps0, Rs0, pL_fin, pies0["L"][1])
    pR_fin = marco_plan.a_mundo(PIES_CANON["R"][0])
    bola_xy = marco_plan.a_mundo(pc + [R_PELOTA, 0, 0])[:2]
    medio0 = 0.5 * (pies0["L"][0] + pies0["R"][0])
    cono_xy = np.array([medio0[0] + OFF_X + CONO_X, medio0[1] + CONO_Y])
    print("Optimizando las pisadas (NLP con la distancia al cono como restricción)...")
    xy0 = {f: pies0[f][0][:2] for f in "LR"}
    pis, hist = minimo_pasos(xy0, {"L": pL_fin[:2], "R": pR_fin[:2]},
                             [(cono_xy[0], cono_xy[1], R_SEGURO)], n_min=8, **PISADAS)
    print(f"   menor número de pasos factible: {pis['n']} (empieza el pie "
          f"{'izq.' if pis['pies'][0] == 'L' else 'der.'}), {sum(h[4] for h in hist):.2f} s en "
          f"{len(hist)} NLP; costo {pis['costo']:.4f}")
    pasos = pasos_para_plan(pis, xy0)

    ids_cono = crear_cono(c, cono_xy, r_base=R_CONO)
    bola = crear_pelota(c, bola_xy)
    arco = Arco(c, bola_xy[0] + DIST_ARCO, bola_xy[1])
    ang = np.linspace(0, 2 * np.pi, 41)
    circulo = cono_xy + (R_SEGURO - OFF_X * 0) * np.c_[np.cos(ang), np.sin(ang)]
    hud.linea("zona_cono", circulo, vis.ROJO, ancho=2)
    for k, (f, xy) in enumerate(pis["pasos"], start=1):
        pos = np.r_[xy, pies0[f][0][2]]
        hud.huella(f"plan_{k}", rectangulo_pie(pos, pies0[f][1]), VIOLETA)

    plan = PlanMarcha(pies0, pasos, T_INICIO, T_SS, T_DS, T_FINAL, ALTURA_PASO, MARGEN_ZMP,
                      zmp_adentro=ZMP_ADENTRO, retraso_xy=RETRASO_XY)
    mpc = MPCLIP(z_c, MPC_DT, MPC_N, q_z=Q_Z, q_v=Q_V, r=R_JERK)
    n_mpc = int(round(MPC_DT / CONTROL_DT))

    # -------------------------------------------------------------- tareas HQP
    t_apoyo = Task("Apoyo", "soporte", K_APOYO).set_support(["L", "R"], pies0)
    t_com = Task("CoM", "com", K_COM, ejes="xyz").set_reference(com0)
    t_libre = Task("Pie libre", "posicion", K_LIBRE, frame=SOLE_FRAMES["R"])
    t_ori = Task("Ori. pie", "orientacion", K_ORI_PIE, frame=SOLE_FRAMES["R"])
    t_pelvis = Task("Pelvis", "orientacion", K_PELVIS, frame=BASE_FRAME)
    t_pelvis.set_reference(modelo.pose(BASE_FRAME)[1])
    t_post = Task("Postura", "postura", K_POSTURA).set_reference(qa0)
    ctrl = Controlador(modelo.nv, dt=CONTROL_DT)
    ctrl.add_limits(robot.q_min, robot.q_max, dq_max=np.full(len(qa0), DQ_MAX))
    for t_ in (t_apoyo, t_com, t_pelvis, t_post):
        ctrl.add_task(t_)

    print("Ganancias del controlador de la patada...")
    ex = EjecutorPatada(mod, res, q0, sim_dt=SIM_DT)
    if modo == "tvlqr":
        t0 = time.time()
        ex.calcular_tvlqr()
        print(f"   TV-LQR: {ex.N} ganancias K_k ({mod.nu} x {2 * mod.nv}) en {time.time()-t0:.1f} s")

    log = {k: [] for k in ("t", "etapa", "com", "com_des", "zmp", "cop", "xy_L", "xy_R",
                           "bola", "punta", "punta_ref", "err", "tau_rel", "margen_cop",
                           "yaw", "paso", "z_L", "z_R")}
    capturas = []
    eventos = {}
    estado = dict(t=0.0, caido=False, gol=False, choque_cono=False)

    def registrar(etapa, com, com_des, zmp, cop, pies, punta=None, punta_ref=None, err=np.nan,
                  tau_rel=np.nan, margen=np.nan):
        pb_ = p.getBasePositionAndOrientation(bola, physicsClientId=c)[0]
        log["t"].append(estado["t"]); log["etapa"].append(etapa)
        log["com"].append(com); log["com_des"].append(com_des)
        log["zmp"].append(zmp if zmp is not None else [np.nan] * 2)
        log["cop"].append(cop if cop is not None else [np.nan] * 2)
        log["xy_L"].append(pies["L"][0][:2]); log["xy_R"].append(pies["R"][0][:2])
        log["bola"].append(pb_)
        log["punta"].append(punta if punta is not None else [np.nan] * 3)
        log["punta_ref"].append(punta_ref if punta_ref is not None else [np.nan] * 3)
        log["err"].append(err); log["tau_rel"].append(tau_rel); log["margen_cop"].append(margen)
        qb = p.getBasePositionAndOrientation(robot.body_id, physicsClientId=c)[1]
        log["yaw"].append(p.getEulerFromQuaternion(qb)[2])
        log["paso"].append(sg["paso"] if (etapa == 3 and sg is not None) else -1)
        log["z_L"].append(pies["L"][0][2]); log["z_R"].append(pies["R"][0][2])
        if arco.es_gol(pb_) and not estado["gol"]:
            estado["gol"] = True
            eventos["gol"] = estado["t"]
            print(f"   ¡GOL! t = {estado['t']:.2f} s")
            hud.texto(0, "GOOOL!  La pelota cruzo la linea entre los postes", vis.VERDE, 2.0)
            arco.pintar([0.0, 0.85, 0.2])

    def medir():
        st_ = robot.get_state()
        medido.update(st_["xb"], st_["quat_b"], st_["qa"])
        com_, J_ = medido.com()
        # get_state ya da vb en ejes del mundo y J_com lo espera así: no pasar por v_pin
        vcom_ = J_ @ np.r_[st_["vb"], st_["wb"], st_["dqa"]]
        return st_, com_, vcom_, medido.feet()

    def dormir(t0w, dt):
        if gui:
            time.sleep(max(0.0, dt - (time.perf_counter() - t0w)))

    # -------------------------------------------------------------- A. caminata
    etapas_pos = [("inicio", 0.5), ("agacharse", 1.0), ("caminar", plan.duracion)]
    lip_x = lip_y = None
    jerk = np.zeros(2)
    sg, i_seg_actual = None, -1
    com, vcom = com0, np.zeros(3)
    for i_et, (etapa, T_et) in enumerate(etapas_pos, start=1):
        print(f"[{i_et}] {etapa}")
        N = int(round(T_et / CONTROL_DT))
        if etapa == "caminar":
            lip_x = np.array([com_abajo[0], 0.0, 0.0])
            lip_y = np.array([com_abajo[1], 0.0, 0.0])
        else:
            hud.texto(0, "Fase 6 - Futbol: esquivar el cono y patear al arco", vis.GRIS, 1.5)
            hud.texto(1, f"Pisadas optimizadas (NLP, IPOPT): {pis['n']} pasos, talon/centro/punta "
                         f"de cada pie a >= {100*R_SEGURO:.0f} cm del cono", vis.GRIS, 1.15)
            hud.texto(4, f"Patada: {NOMBRE_METODO[metodo]} + {NOMBRE_CTRL[modo]}  |  golpe "
                         f">= {V_GOLPE} m/s, J = {res['costo']:.3f}", vis.GRIS, 1.05)
        for k in range(N):
            t0w = time.perf_counter()
            zmp_plan = None
            if etapa == "inicio":
                com_des, dcom_des = com0, np.zeros(3)
            elif etapa == "agacharse":
                com_des, dcom_des = interpolate_vec(com0, com_abajo, k / (N - 1), T_et)
            else:
                tp = k * CONTROL_DT
                i_seg = next((i for i, s in enumerate(plan.segmentos) if tp < s["t1"]),
                             len(plan.segmentos) - 1)
                if i_seg != i_seg_actual:
                    sg_ant, sg, i_seg_actual = sg, plan.segmentos[i_seg], i_seg
                    if sg_ant is not None and sg_ant["tipo"] == "SS":
                        f = sg_ant["libre"]
                        pose = modelo.pose(SOLE_FRAMES[f])
                        for sgi in plan.segmentos:
                            if sgi["t0"] >= sg_ant["t1"] - 1e-9:
                                sgi["plan"][f] = (pose[0].copy(), pose[1].copy())
                        hud.borrar_huella(f"plan_{sg_ant['paso']}")
                        hud.huella(f"pisada_{sg_ant['paso']}", rectangulo_pie(*pose),
                                   COLOR_PIE[f], ancho=3)
                    t_apoyo.set_support(sg["apoyo"], sg["plan"])
                    if sg["tipo"] == "SS":
                        f = sg["libre"]
                        t_libre.frame = t_ori.frame = SOLE_FRAMES[f]
                        if "Pie libre" not in ctrl.task_names():
                            ctrl.add_task(t_libre, index=2)
                            ctrl.add_task(t_ori, index=4)
                        d = sg["destino"][0] - sg["plan"][f][0]
                        hud.texto(0, f"Fase 6 - Paso {sg['paso']}/{plan.n_pasos}: pie "
                                     f"{'izq.' if f == 'L' else 'der.'} en el aire", COLOR_PIE[
                                         sg["apoyo"][0]], 1.5)
                        hud.texto(1, f"Pisada optimizada: dx = {100*d[0]:+.1f} cm, dy = "
                                     f"{100*d[1]:+.1f} cm  (LIP + MPC + HQP, fase 4)",
                                  vis.GRIS, 1.15)
                    elif "Pie libre" in ctrl.task_names():
                        ctrl.remove_task("Pie libre")
                        ctrl.remove_task("Ori. pie")
                if k % n_mpc == 0:
                    # CoM medido llevado al marco del modelo de referencia (como en la fase 5):
                    # delta = pie de apoyo planificado - pie de apoyo medido. Sin esto, el
                    # deslizamiento acumulado de los pies (mm por paso) desplaza el CoM medido
                    # respecto de las pisadas del plan y el MPC lo "corrige" contra el borde.
                    delta = np.mean([sg["plan"][f][0][:2] - pies[f][0][:2] for f in sg["apoyo"]],
                                    axis=0) if CORREGIR_DERIVA else np.zeros(2)
                    b = np.array([BETA_MPC, BETA_V])
                    lip_x[:2] += b * (np.r_[com[0] + delta[0], vcom[0]] - lip_x[:2])
                    lip_y[:2] += b * (np.r_[com[1] + delta[1], vcom[1]] - lip_y[:2])
                    ts = tp + MPC_DT * np.arange(1, MPC_N + 1)
                    zr = np.array([plan.zmp_ref(s) for s in ts])
                    jerk = np.array(mpc.resolver(lip_x, lip_y, zr, np.zeros((MPC_N, 2)),
                                                 [plan.region(s) for s in ts]))
                    hud.linea("prediccion", mpc.ultimo["zmp"], MORADO, ancho=3)
                lip_x = integrar_lip(lip_x, jerk[0], CONTROL_DT)
                lip_y = integrar_lip(lip_y, jerk[1], CONTROL_DT)
                com_des = np.r_[lip_x[0], lip_y[0], com_abajo[2]]
                dcom_des = np.r_[lip_x[1], lip_y[1], 0.0]
                zmp_plan = np.r_[lip_x[0] - z_c / G * lip_x[2], lip_y[0] - z_c / G * lip_y[2]]
                if sg["tipo"] == "SS":
                    pos, vel, R0 = plan.pie_libre(tp)
                    t_libre.set_reference(pos, vel)
                    t_ori.set_reference(R0)
            t_com.set_reference(com_des, dcom_des)
            dq = ctrl.get_control(modelo)
            modelo.integrate(dq, CONTROL_DT)
            robot.set_joints(modelo.qa, dq[6:])
            cop, fz, fz_pie = robot.step_medir(N_SUBSTEPS)
            st, com, vcom, pies = medir()
            estado["t"] += CONTROL_DT
            en_piso = [f for f in "LR" if fz_pie[f] > 0.02 * peso] or ["L", "R"]
            poligono = medido.support_polygon(en_piso)
            margen = margen_en_poligono(cop, poligono) if cop is not None else np.nan
            registrar(i_et, com, com_des, zmp_plan, cop, pies, margen=margen)
            if not estado["choque_cono"] and k % 5 == 0 and any(
                    contacto(c, robot.body_id, i_) for i_ in ids_cono):
                estado["choque_cono"] = True
                print(f"   ¡El robot tocó el cono en t = {estado['t']:.2f} s!")
            robot.dibujar_soporte(poligono, com)
            hud.marcadores(com, com_des, cop)
            if zmp_plan is not None:
                hud.punto("zmp", zmp_plan, MORADO)
            if k % 5 == 0:
                hud.traza("com", [com[0], com[1], 0.003], vis.ROJO)
            if k % 10 == 0:
                hud.refrescar()
                d_cono = min(np.linalg.norm(centro_pie(*pies[f])[:2] - cono_xy) for f in "LR")
                hud.texto(2, f"t = {estado['t']:4.1f} s   pie mas cercano al cono: "
                             f"{100*d_cono:.0f} cm (min {100*R_SEGURO:.0f})   margen CoP = "
                             f"{100*margen:.1f} cm", vis.AZUL, 1.15)
            if st["xb"][2] < 0.4:
                estado["caido"] = True
                break
            if etapa == "caminar" and sg["tipo"] == "SS" and sg["paso"] in (4, 9) and \
                    abs(tp - 0.5 * (sg["t0"] + sg["t1"])) < CONTROL_DT / 2:
                capturas.append((f"paso {sg['paso']}: esquivando el cono  t={estado['t']:.1f} s",
                                 vis.capturar(c, objetivo=(com[0] + 0.1, com[1], 0.4), distancia=1.7,
                                              yaw=45, pitch=-20, gui=gui)))
            dormir(t0w, CONTROL_DT)
        if estado["caido"]:
            break
    eventos["fin_caminata"] = estado["t"]
    if estado["caido"]:
        print("¡Caída durante la caminata!")
        robot.close()
        return dict(log=log, estado=estado, capturas=capturas, eventos=eventos, pis=pis,
                    cono=cono_xy, bola0=bola_xy, arco=(arco.x, arco.y0, arco.ancho), plan=plan)

    # -------------------------------------------------------------- B. preparación (HQP)
    print("[4] preparar: CoM sobre el pie izq. y pie der. arriba (postura q0)")
    if "Pie libre" in ctrl.task_names():
        ctrl.remove_task("Pie libre")
        ctrl.remove_task("Ori. pie")
    pies_ref = modelo.feet()
    marco = MarcoApoyo(ps0, Rs0, *pies_ref["L"])
    t_apoyo.set_support(["L", "R"], pies_ref)
    t_pelvis.set_reference(marco.R @ np.array(mod.f_base_R(q0)))
    t_post.set_reference(mod.qa_completo(q0))
    com_ini = modelo.com()[0]
    com_w = marco.a_mundo(com_q0)
    pR_ini, pR_q0, RR_q0 = pies_ref["R"][0], marco.a_mundo(pl0), marco.R @ Rl0
    hud.linea("prediccion", np.zeros((2, 2)) - 5, MORADO)
    for nombre, T_et in (("com", T_PREP_COM), ("pie", T_PREP_PIE), ("quieto", T_PREP_QUIETO)):
        N = int(round(T_et / CONTROL_DT))
        if nombre == "com":
            hud.texto(0, "Fase 6 - Preparar la patada: CoM sobre el pie izquierdo", vis.GRIS, 1.5)
            hud.texto(1, "HQP (control de posicion): el peso pasa al pie de apoyo", vis.GRIS, 1.15)
        elif nombre == "pie":
            t_apoyo.set_support(["L"], {"L": pies_ref["L"]})
            t_libre.frame = t_ori.frame = SOLE_FRAMES["R"]
            ctrl.add_task(t_libre, index=2)
            ctrl.add_task(t_ori, index=4)
            t_ori.set_reference(RR_q0)
            hud.texto(0, "Fase 6 - Preparar la patada: pie derecho arriba (postura q0)",
                      COLOR_PIE["L"], 1.5)
        for k in range(N):
            t0w = time.perf_counter()
            s = k / max(N - 1, 1)
            if nombre == "com":
                cd, dcd = interpolate_vec(com_ini, com_w, s, T_et)
                t_com.set_reference(cd, dcd)
            elif nombre == "pie":
                pp, vv = interpolate_vec(pR_ini, pR_q0, s, T_et)
                t_libre.set_reference(pp, vv)
            dq = ctrl.get_control(modelo)
            modelo.integrate(dq, CONTROL_DT)
            robot.set_joints(modelo.qa, dq[6:])
            cop, fz, fz_pie = robot.step_medir(N_SUBSTEPS)
            st, com, vcom, pies = medir()
            estado["t"] += CONTROL_DT
            apoyo = ["L"] if nombre != "com" else ["L", "R"]
            margen = margen_en_poligono(cop, medido.support_polygon(apoyo)) \
                if cop is not None else np.nan
            registrar(4, com, t_com.target, None, cop, pies, margen=margen)
            robot.dibujar_soporte(medido.support_polygon(apoyo), com)
            hud.marcadores(com, t_com.target, cop)
            if k % 10 == 0:
                hud.refrescar()
                hud.texto(2, f"t = {estado['t']:4.1f} s   peso L/R = {100*fz_pie['L']/peso:.0f}%"
                             f" / {100*fz_pie['R']/peso:.0f}%   margen CoP = {100*margen:.1f} cm",
                          vis.AZUL, 1.15)
            dormir(t0w, CONTROL_DT)
    capturas.append((f"preparar: en un pie (q0)  t={estado['t']:.1f} s",
                     vis.capturar(c, objetivo=(com[0] + 0.1, com[1], 0.4), distancia=1.6, yaw=45,
                                  pitch=-15, gui=gui)))

    # -------------------------------------------------------------- C. patada (torque)
    print(f"[5] patada: {NOMBRE_METODO[metodo]} + {NOMBRE_CTRL[modo]} (control por torque)")
    pL, qL = robot.sole_pose("L")
    ex.fijar_marco(ps0, Rs0, np.array(pL), _R_de_quat(qL))
    q, v = ex.medir(robot.get_state())
    e0 = ex.error(q, v, None)
    print(f"   error al pasar a torque: |dq| = {np.linalg.norm(e0[:mod.nv]):.4f}")
    robot.modo_torque(mod.idx_motor)
    robot.set_joints_parcial(mod.idx_bloq, mod.qa_nom[mod.idx_bloq])
    punta_plan = np.array([ex.marco.a_mundo(np.array(mod.f_punta(ex.Qr[:, k],
                          np.zeros(mod.nv))[0]).ravel()) for k in range(0, ex.N + 1, 2)])
    for i in range(len(punta_plan) - 1):
        if gui:
            p.addUserDebugLine(punta_plan[i].tolist(), punta_plan[i + 1].tolist(),
                               vis.NARANJA, 3, physicsClientId=c)
    hud.texto(0, f"Fase 6 - PATADA: control por torque ({NOMBRE_CTRL[modo]})", vis.NARANJA, 1.5)
    hud.texto(1, f"Trayectoria optima de cuerpo completo ({NOMBRE_METODO[metodo]}), contacto "
                 f"rigido en el pie izq.", vis.GRIS, 1.15)
    k_sost = int(T_SOSTENER / ex.dtc)
    n_tot = k_sost + ex.N + int(T_DESPUES / ex.dtc)
    v_bola_max = 0.0
    for i in range(n_tot):
        t0w = time.perf_counter()
        k = i - k_sost
        q, v = ex.medir(robot.get_state())
        u, dx = ex.torque(q, v, None if k < 0 else k, modo)
        cop_acc, f_acc = np.zeros(2), 0.0
        for _ in range(ex.nsim):
            u = robot.set_torques(mod.idx_motor, u)
            robot.step(1)
            cp_, f_ = robot.cop()
            if cp_ is not None:
                cop_acc += f_ * cp_
                f_acc += f_
        cop = cop_acc / f_acc if f_acc > 0 else None
        estado["t"] += ex.dtc
        st, com, vcom, pies = medir()
        kk = min(max(k, 0), ex.N)
        punta = ex.marco.a_mundo(np.array(mod.f_punta(q, v)[0]).ravel())
        punta_ref = ex.marco.a_mundo(np.array(mod.f_punta(ex.Qr[:, kk],
                                                           np.zeros(mod.nv))[0]).ravel())
        margen = margen_en_poligono(cop, medido.support_polygon(["L"])) \
            if cop is not None else np.nan
        registrar(5, com, ex.marco.a_mundo(np.array(mod.f_poses(ex.Qr[:, kk])[4]).ravel()),
                  None, cop, pies, punta, punta_ref, np.linalg.norm(dx[:mod.nv]),
                  float(np.max(np.abs(u) / mod.tau_max)), margen)
        vb_ = np.linalg.norm(p.getBaseVelocity(bola, physicsClientId=c)[0])
        v_bola_max = max(v_bola_max, vb_)
        if k == ex.k_golpe:
            vp = ex.marco.R @ np.array(mod.f_punta(q, v)[1]).ravel()
            eventos["golpe"] = estado["t"]
            eventos["v_punta"] = float(np.linalg.norm(vp))
            print(f"   golpe: t = {estado['t']:.2f} s, punta a {np.linalg.norm(vp):.2f} m/s, "
                  f"error de posición {1000*np.linalg.norm(punta - punta_ref):.1f} mm")
        if k == ex.k_golpe + 3 * ex.n_sub:
            capturas.append((f"golpe a {eventos.get('v_punta', 0):.1f} m/s  t={estado['t']:.1f} s",
                             vis.capturar(c, objetivo=(com[0] + 0.15, com[1], 0.35), distancia=1.4,
                                          yaw=15, pitch=-10, gui=gui)))
        robot.dibujar_soporte(medido.support_polygon(["L"]), com)
        hud.marcadores(com, None, cop)
        if i % 2 == 0:
            hud.traza("punta", punta, [0.0, 0.8, 0.9], min_dist=0.004, ancho=3)
            pb_ = log["bola"][-1]
            hud.traza("bola", [pb_[0], pb_[1], 0.01], vis.GRIS, min_dist=0.02)
        if i % 25 == 0:
            hud.refrescar()
            hud.texto(2, f"t = {estado['t']:4.1f} s   |x - x_ref| = {log['err'][-1]:.3f}   "
                         f"tau max = {100*log['tau_rel'][-1]:.0f}% del limite   pelota a "
                         f"{vb_:.2f} m/s (max {v_bola_max:.2f})", vis.AZUL, 1.15)
            if k > ex.N and not estado["gol"]:
                hud.texto(0, "Fase 6 - La pelota rueda hacia el arco...", vis.GRIS, 1.5)
        if q[2] < 0.5:
            estado["caido"] = True
            print("¡Caída durante la patada!")
            break
        if gui and k > ex.N:
            pb_ = log["bola"][-1]
            p.resetDebugVisualizerCamera(2.0, 35, -22, [0.5 * (com[0] + pb_[0]) + 0.2,
                                                        com[1], 0.3], physicsClientId=c)
            hud.refrescar()
        dormir(t0w, ex.dtc)
    eventos["v_bola"] = v_bola_max
    if estado["gol"]:
        pb_ = log["bola"][-1]
        capturas.append((f"GOL  t={estado['t']:.1f} s",
                         vis.capturar(c, objetivo=(arco.x - 0.4, arco.y0, 0.25), distancia=1.6,
                                      yaw=-40, pitch=-15, gui=gui)))
    hud.texto(0, "Fase 6 - TERMINADO: " + ("GOL" if estado["gol"] else "sin gol")
              + ("" if not estado["caido"] else " (cayo)"),
              vis.VERDE if estado["gol"] else vis.ROJO, 1.6)
    for k_ in log:
        log[k_] = np.asarray(log[k_], dtype=float)
    out = dict(log=log, estado=estado, capturas=capturas, eventos=eventos, pis=pis, hist=hist,
               cono=cono_xy, bola0=bola_xy, arco=(arco.x, arco.y0, arco.ancho), plan=plan,
               pies0=pies0, robot=robot, ex=ex)
    return out


# ============================================================================
# 4. Resumen y gráficas
# ============================================================================
def tabla_metodos(mod, datos):
    q0, pc = datos["q0"], datos["pc"]
    filas = {}
    for m in ("transcripcion", "ilqr"):
        r = resultado(datos, m)
        ev = evaluar_patada(mod, r, q0, pc, [1, 0, 0], V_GOLPE)
        ev.update(iter=int(r["iter"]), t_sol=float(r["t_sol"]))
        filas[m] = ev
    return filas


def imprimir_resumen(filas, ensayos, demo_out, texto_extra=""):
    lineas = []
    w = lineas.append
    w("=" * 78)
    w("RESULTADOS - Fase 6: optimización de trayectorias (patada) y pisadas (cono)")
    w("=" * 78)
    w("-- Optimización de la patada (mismo modelo, costo y discretización: N = 60, dt = 20 ms)")
    w(f"{'métrica':<44s}{'Transcripción':>16s}{'iLQR':>14s}")
    tr, il = filas["transcripcion"], filas["ilqr"]
    def fila(nombre, clave, fmt, esc=1.0):
        a, b = (tr[clave], il[clave]) if esc == 1.0 else (esc * tr[clave], esc * il[clave])
        w(f"{nombre:<44s}{format(a, fmt):>16s}{format(b, fmt):>14s}")
    fila("costo J (esfuerzo + suavidad + postura)", "costo", ".4f")
    fila("iteraciones", "iter", "d")
    fila("tiempo de cómputo [s]", "t_sol", ".1f")
    fila("defecto de la dinámica (máx)", "defecto", ".1e")
    fila("error de la punta en el golpe [mm]", "err_golpe", ".2f", 1000)
    fila(f"rapidez de la punta en el golpe [m/s] (>= {V_GOLPE})", "v_golpe", ".3f")
    fila("fuerza normal mínima [mg]", "fz_min", ".2f")
    fila("fricción usada máx. |f_t| / (mu f_z)", "friccion", ".2f")
    fila("margen mín. del CoP al borde del pie [mm]", "cop_margen", ".1f", 1000)
    fila("torque máx. / límite", "tau_rel", ".2f")
    fila("violación de límites articulares [rad]", "viol_q", ".1e")
    fila("velocidad final máx. [rad/s]", "v_final", ".1e")
    fila("error final del pie libre [mm]", "err_final", ".2f", 1000)
    if ensayos:
        w("-- Seguimiento en PyBullet (robot puesto en q0, control por torque, con pelota)")
        w(f"{'trayectoria / control':<40s}{'cae':>5s}{'gol':>5s}{'err máx':>9s}{'err RMS':>9s}"
          f"{'golpe mm':>10s}{'v punta':>9s}{'v bola':>8s}{'tau':>6s}{'CoP mm':>8s}")
        for met, _ in ensayos:
            nom = {"transcripcion": "Transcripción", "ilqr": "iLQR"}[met["metodo"]]
            w(f"{nom + ' / ' + NOMBRE_CTRL[met['modo']]:<40s}"
              f"{'sí' if met['caido'] else 'no':>5s}{'sí' if met['gol'] else 'no':>5s}"
              f"{met['err_max']:>9.3f}{met['err_rms']:>9.3f}{1000*met['err_golpe']:>10.1f}"
              f"{met['v_golpe']:>9.2f}{met['v_bola']:>8.2f}{met['tau_rel']:>6.2f}"
              f"{1000*met['cop_margen']:>8.1f}")
    if demo_out is not None:
        e, ev = demo_out["estado"], demo_out["eventos"]
        pis = demo_out["pis"]
        log = demo_out["log"]
        cam = log["etapa"] == 3
        d_cono = np.inf
        for f in "LR":                     # talón, centro y punta (pies sin girar en yaw)
            for ox in (FOOT_X[0] + 0.03, OFF_X, FOOT_X[1] - 0.03):
                xy = log["xy_" + f][cam] + [ox, 0]
                d_cono = min(d_cono, np.min(np.linalg.norm(xy - demo_out["cono"], axis=1)))
        w("-- Demostración completa")
        w(f"Pisadas optimizadas: {pis['n']} pasos (menor n factible), costo {pis['costo']:.4f}")
        w(f"Dist. mín. talón/centro/punta-cono [cm] : {100*d_cono:.1f}  (restricción "
          f"{100*R_SEGURO:.0f})   tocó el cono: {'sí' if e['choque_cono'] else 'no'}")
        w(f"Caída                                    : {'sí' if e['caido'] else 'no'}")
        w(f"Rapidez de la punta en el golpe [m/s]    : {ev.get('v_punta', np.nan):.2f}")
        w(f"Rapidez máx. de la pelota [m/s]          : {ev.get('v_bola', np.nan):.2f}")
        w(f"GOL                                      : {'SÍ' if e['gol'] else 'no'}"
          + (f"  (t = {ev['gol']:.1f} s)" if 'gol' in ev else ""))
    w(texto_extra)
    w("=" * 78)
    txt = "\n".join(lineas)
    print("\n" + txt)
    with open(os.path.join(CARPETA_RES, "fase6_metricas.txt"), "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")


def graficas(mod, datos, filas, ensayos, demo_out, mostrar):
    plt = gr.preparar_matplotlib(mostrar)
    rutas = []
    tr, il = resultado(datos, "transcripcion"), resultado(datos, "ilqr")
    C_TR, C_IL = "tab:blue", "tab:orange"
    pc = datos["pc"]
    mg = mod.masa * G

    # 1. Trayectorias óptimas -------------------------------------------------------
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.5))
    for r, col, nom in ((tr, C_TR, "Transcripción directa"), (il, C_IL, "iLQR")):
        t = r["t"]
        P = np.array([np.array(mod.f_punta(r["Q"][:, k], r["V"][:, k])[0]).ravel()
                      for k in range(len(t))])
        Vp = np.array([np.array(mod.f_punta(r["Q"][:, k], r["V"][:, k])[1]).ravel()
                       for k in range(len(t))])
        L = filas["transcripcion" if r is tr else "ilqr"]["L"]
        axs[0, 0].plot(P[:, 0], P[:, 2], color=col, label=nom, marker=".", ms=3)
        axs[0, 1].plot(t, Vp[:, 0], color=col, label=nom)
        tau = np.abs(r["U"]).T / mod.tau_max
        axs[0, 2].plot(t[:-1], tau.max(axis=1), color=col, label=nom)
        axs[1, 0].plot(t[:-1], L[2] / mg, color=col, label=nom)
        axs[1, 1].plot(t[:-1], 100 * (-L[4] / L[2]), color=col, label=f"{nom}: x")
        axs[1, 1].plot(t[:-1], 100 * (L[3] / L[2]), "--", color=col, label=f"{nom}: y")
        axs[1, 2].plot(t[:-1], np.max(np.abs(L[:2]), axis=0) / (0.6 * L[2]), color=col, label=nom)
    circ = plt.Circle((pc[0] + R_PELOTA, pc[2]), R_PELOTA, color="0.7", alpha=0.6)
    axs[0, 0].add_patch(circ)
    axs[0, 0].plot(pc[0], pc[2], "k*", ms=12, label="punto de golpe")
    axs[0, 0].set_aspect("equal"); axs[0, 0].set_xlabel("x [m]"); axs[0, 0].set_ylabel("z [m]")
    axs[0, 0].set_title("Punta del pie (vista lateral) y pelota")
    axs[0, 1].axhline(V_GOLPE, color="k", ls="--", lw=1, label=f"mínimo {V_GOLPE} m/s")
    axs[0, 1].axvline(T_GOLPE, color="0.5", ls=":")
    axs[0, 1].set_title("Velocidad de la punta en x [m/s]"); axs[0, 1].set_xlabel("t [s]")
    axs[0, 2].axhline(1, color="k", ls="--", lw=1)
    axs[0, 2].set_title(r"Torque máximo / límite  $\max_j |\tau_j|/\tau_{max,j}$")
    axs[0, 2].set_xlabel("t [s]")
    axs[1, 0].axhline(0.2, color="k", ls="--", lw=1, label="mínimo 0.2 mg")
    axs[1, 0].set_title("Fuerza normal del pie de apoyo [mg]"); axs[1, 0].set_xlabel("t [s]")
    for v_, txt in ((FOOT_X[0] + 0.02, "x mín"), (FOOT_X[1] - 0.02, "x máx"),
                    (FOOT_Y[0] + 0.01, "y mín"), (FOOT_Y[1] - 0.01, "y máx")):
        axs[1, 1].axhline(100 * v_, color="k", ls=":", lw=1)
    axs[1, 1].set_title("CoP en el pie de apoyo [cm] (punteado: pie reducido)")
    axs[1, 1].set_xlabel("t [s]")
    axs[1, 2].axhline(1, color="k", ls="--", lw=1, label="cono de fricción")
    axs[1, 2].set_title(r"Fricción usada $|f_t|/(\mu f_z)$"); axs[1, 2].set_xlabel("t [s]")
    for ax in axs.ravel():
        ax.legend(fontsize=7)
    fig.suptitle(f"Fase 6: patada óptima (golpe en t = {T_GOLPE} s a >= {V_GOLPE} m/s) — "
                 f"J transcripción = {filas['transcripcion']['costo']:.3f}, "
                 f"J iLQR = {filas['ilqr']['costo']:.3f}")
    fig.tight_layout()
    rutas.append(gr.guardar(fig, CARPETA_RES, "fase6_patada_optima.png"))

    # 2. Convergencia -----------------------------------------------------------------
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
    h_tr = tr.get("historia", np.array([]))
    if len(h_tr):
        axs[0].semilogy(np.arange(len(h_tr)), np.abs(h_tr), color=C_TR,
                        label="Transcripción (IPOPT): costo J")
        axs[0].semilogy(np.arange(len(tr["inf_pr"])), tr["inf_pr"], ":", color=C_TR,
                        label="Transcripción: violación de restricciones")
    axs[0].semilogy(np.arange(len(il["historia"])), il["historia"], color=C_IL,
                    label="iLQR: costo + penalizaciones")
    axs[0].axhline(filas["transcripcion"]["costo"], color=C_TR, ls="--", lw=1)
    axs[0].set_xlabel("iteración"); axs[0].set_title("Convergencia"); axs[0].legend(fontsize=7)
    nombres = ["Transcripción", "iLQR"]
    axs[1].bar(nombres, [filas["transcripcion"]["t_sol"], filas["ilqr"]["t_sol"]],
               color=[C_TR, C_IL])
    axs[1].set_ylabel("tiempo [s]"); axs[1].set_title("Tiempo de cómputo")
    axs[2].bar(nombres, [filas["transcripcion"]["costo"], filas["ilqr"]["costo"]],
               color=[C_TR, C_IL])
    axs[2].set_yscale("log"); axs[2].set_title("Costo final J (mismo costo)")
    for ax, clave in ((axs[1], "t_sol"), (axs[2], "costo")):
        for i, m in enumerate(("transcripcion", "ilqr")):
            ax.text(i, filas[m][clave], f"{filas[m][clave]:.3g}", ha="center", va="bottom")
    fig.tight_layout()
    rutas.append(gr.guardar(fig, CARPETA_RES, "fase6_convergencia.png"))

    # 3. Seguimiento en PyBullet ------------------------------------------------------
    if ensayos:
        fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
        estilos = {("transcripcion", "tvlqr"): (C_TR, "-"), ("transcripcion", "abierto"): ("k", ":"),
                   ("ilqr", "ilqr"): (C_IL, "-"), ("ilqr", "tvlqr"): (C_IL, "--")}
        for met, lg in ensayos:
            col, ls = estilos.get((met["metodo"], met["modo"]), ("0.5", "-"))
            nom = f"{NOMBRE_METODO[met['metodo']].split(' (')[0]} + {NOMBRE_CTRL[met['modo']]}"
            t = lg["t"] - T_SOSTENER
            axs[0].semilogy(t, lg["err"], ls, color=col, label=nom + (" (cae)" if met["caido"] else ""))
            axs[1].plot(t, lg["punta"][:, 0], ls, color=col, label=nom)
            axs[2].plot(lg["bola"][:, 0] - (pc[0] + R_PELOTA), lg["bola"][:, 1], ls, color=col,
                        label=nom + (" GOL" if met["gol"] else ""))
        axs[1].plot(ensayos[0][1]["t"] - T_SOSTENER, ensayos[0][1]["punta_ref"][:, 0], color="0.6", lw=4, alpha=0.5,
                    label="referencia (transcripción)", zorder=0)
        axs[0].set_title(r"Error de seguimiento $\|q \ominus q_{ref}\|$"); axs[0].set_xlabel("t [s]")
        axs[1].set_title("Punta del pie: x [m]"); axs[1].set_xlabel("t [s] (0 = inicio patada)")
        axs[1].set_xlim(-0.2, T_PATADA + 0.3)
        ancho = 0.9
        axs[2].plot([DIST_ARCO - R_PELOTA] * 2, [-ancho / 2, ancho / 2], "k", lw=4, label="arco")
        axs[2].set_title("Pelota (vista superior) [m]"); axs[2].set_aspect("equal")
        for ax in axs:
            ax.legend(fontsize=7)
        fig.suptitle("Fase 6: la misma trayectoria seguida con distintos controladores (PyBullet)")
        fig.tight_layout()
        rutas.append(gr.guardar(fig, CARPETA_RES, "fase6_seguimiento.png"))

    # 4. Vista superior de la demostración --------------------------------------------
    if demo_out is not None:
        log = demo_out["log"]
        fig, ax = plt.subplots(figsize=(15, 5.5))
        cono = demo_out["cono"]
        ax.add_patch(plt.Circle(cono, R_CONO, color="tab:orange", alpha=0.8, label="cono"))
        ax.add_patch(plt.Circle(cono, R_SEGURO, color="red", fill=False, ls="--",
                                label=f"restricción: talón/centro/punta a >= {100*R_SEGURO:.0f} cm"))
        pies0 = demo_out["pies0"]
        for k, (f, xy) in enumerate(demo_out["pis"]["pasos"], start=1):
            r = gr.rectangulo_cerrado(rectangulo_pie(np.r_[xy, 0], pies0[f][1]))
            ax.plot(r[:, 0], r[:, 1], color=gr.COLORES["pie_" + f], lw=1.2,
                    label=("pisada pie " + ("izq." if f == "L" else "der.")) if k <= 2 else None)
            ax.text(xy[0] + OFF_X, xy[1], str(k), ha="center", va="center", fontsize=7)
        cam = log["etapa"] <= 4
        ax.plot(log["com"][cam, 0], log["com"][cam, 1], color=gr.COLORES["com"], label="CoM medido")
        ax.plot(log["zmp"][:, 0], log["zmp"][:, 1], color="tab:purple", lw=0.8, label="ZMP del MPC")
        ax.plot(log["bola"][:, 0], log["bola"][:, 1], color="0.3", lw=2, label="pelota")
        ax.add_patch(plt.Circle(demo_out["bola0"], R_PELOTA, color="0.8", ec="k"))
        ax_, ay_, aw_ = demo_out["arco"]
        ax.plot([ax_, ax_], [ay_ - aw_ / 2, ay_ + aw_ / 2], "k", lw=5, label="arco")
        ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
        e = demo_out["estado"]
        ax.set_title(f"Fase 6: {demo_out['pis']['n']} pisadas optimizadas esquivan el cono y la "
                     f"patada mete {'GOL' if e['gol'] else '(sin gol)'}")
        ax.legend(loc="upper right", fontsize=7, ncol=2)
        fig.tight_layout()
        rutas.append(gr.guardar(fig, CARPETA_RES, "fase6_vista_superior.png"))

        if demo_out["capturas"]:
            n = len(demo_out["capturas"])
            fig, axs = plt.subplots(1, n, figsize=(3.6 * n, 3.4))
            for ax, (tit, img) in zip(np.atleast_1d(axs), demo_out["capturas"]):
                ax.imshow(img); ax.set_title(tit, fontsize=9); ax.axis("off")
            fig.tight_layout()
            rutas.append(gr.guardar(fig, CARPETA_RES, "fase6_capturas.png"))
    return rutas


# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-gui", action="store_true")
    ap.add_argument("--metodo", choices=["transcripcion", "ilqr"], default="transcripcion")
    ap.add_argument("--control", choices=["tvlqr", "ilqr", "abierto"], default="tvlqr",
                    help="tvlqr: Riccati sobre la referencia; ilqr: ganancias K del iLQR "
                         "(solo con --metodo ilqr); abierto: sin realimentación (se cae)")
    ap.add_argument("--recalcular", action="store_true")
    ap.add_argument("--sin-comparacion", action="store_true",
                    help="no corre los ensayos de seguimiento con cada controlador")
    args = ap.parse_args()
    gui = not args.sin_gui

    datos = optimizar(args.recalcular)
    mod = ModeloPatada(_nombres_motores())
    filas = tabla_metodos(mod, datos)

    ensayos = []
    if not args.sin_comparacion:
        print("Ensayos de seguimiento en PyBullet (en paralelo)...")
        casos = [("transcripcion", "tvlqr"), ("ilqr", "ilqr"), ("ilqr", "tvlqr"),
                 ("transcripcion", "abierto")]
        with ProcessPoolExecutor(max_workers=4) as pool:
            ensayos = list(pool.map(ensayo_patada, [(datos, m, c) for m, c in casos]))

    if args.control == "ilqr" and args.metodo != "ilqr":
        ap.error("--control ilqr necesita --metodo ilqr (las K salen del iLQR)")
    out = demo(datos, args.metodo, gui, args.control)
    imprimir_resumen(filas, ensayos, out)
    rutas = graficas(mod, datos, filas, ensayos, out, mostrar=gui)
    print("Gráficas guardadas en:", CARPETA_RES)
    for r in rutas:
        print("   ", os.path.basename(r))
    robot = out.get("robot")
    if gui and robot is not None:
        import matplotlib.pyplot as plt
        print("\nCierra las ventanas de las gráficas y luego la de PyBullet para terminar.")
        plt.show()
        ex = out["ex"]
        try:
            while p.isConnected(robot.client):
                q, v = ex.medir(robot.get_state())
                u, _ = ex.torque(q, v, ex.N, "tvlqr")
                for _ in range(ex.nsim):
                    robot.set_torques(mod.idx_motor, u)
                    robot.step(1)
                time.sleep(ex.dtc)
        except p.error:
            pass
    if robot is not None:
        robot.close()


if __name__ == "__main__":
    main()
