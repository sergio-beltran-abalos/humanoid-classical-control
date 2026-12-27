# =============================================================================
# Hi humanoid - Part 3: walking patterns with LIP and MPC, and balance control with the DCM
# (syllabus 6.4.5, 6.5, 6.6.3, 6.6.4; class 07 notes, sections 7.1 and 7.2)
#
# The robot walks 8 steps forward on footprints drawn on the ground:
#   a) without balance control (open loop) and with the push: it follows the pattern blindly -> it falls.
#   b) with DCM balance control: it walks the 8 steps.
#   c) with balance control and the same lateral push halfway: it recovers.
#   d) with balance control, it climbs 3 steps of 3 cm (the right foot goes up and the left one joins it).
#      Same scheme: the footprints have a height, the swing foot goes up before moving forward (it does
#      not hit the edge) and the CoM height follows the ground.
# In the scene: planned footprints (gray; they turn green when the foot lands at less than 1.5 cm),
# measured ZMP (red dot) and center of mass projection (blue).
#
# Scheme (notes 07): control of the reduced model -> whole-body control -> servomotors
#   1) Walking pattern with LIP and MPC (7.1): footstep positions -> reference ZMP -> MPC on the LIP
#      with the ZMP inside the support region (receding horizon, ProxQP) -> reference CoM trajectory.
#      It is compared with preview control (LQR, 6.6.3).
#   2) Whole-body control: HQP (Part 2): feet, CoM, swing foot, torso, posture -> motor references
#      (PyBullet PD)
#   3) Balance control with the DCM (7.2), using the measured state of the robot:
#      DCM  xi = c + dc/omega;  desired ZMP (eq. 24)  p_d = xi - dxi_ref/omega + (k_xi/omega)(xi - xi_ref),
#      projected on the support region (feasible ZMP). With V = e^2/2, e = xi - xi_ref -> de = -k_xi e.
#      CoM admittance control (ZMP tracking): dc = A_c (p_measured - p_d) corrects the CoM reference.
# Stairs: the LIP assumes flat ground and constant height; with low steps and a slowly changing CoM height
# the approximation holds (the variable-height model is the VHIP, notes 5.2).
#
# Run:   python parte3_caminata.py             (with window)
#        python parte3_caminata.py --sin-gui   (results, plots and snapshots only)
#        python parte3_caminata.py --video     (also records resultados/parte3.mp4)
# =============================================================================

# %% Libraries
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
# 1. Parameters
# ============================================================================
DT = 0.01               # period of the pattern generator and of the control [s]
N_SUB = 4               # simulation steps per control step (PyBullet at 400 Hz)
KP_MOTOR = 0.3          # position gain of the PyBullet motors

# Walking
N_PASOS, LARGO = 8, 0.05            # number of steps and length of each step [m]
T_SS, T_DS = 0.5, 0.2               # single and double support time [s]
ALTURA_PASO = 0.03                  # swing foot height [m]
ZC = 0.40                           # CoM height while walking [m]
NP = 100                            # MPC horizon (1 s)
OMEGA = np.sqrt(mc.G/ZC)
MEDIO_LARGO, MEDIO_ANCHO = 0.075, 0.022   # ZMP box inside each foot (~1 cm margin)

# HQP (v = dx_d + K e)
K_PIES, K_COM, K_VUELO, K_ORI, K_POST = 20.0, 10.0, 20.0, 10.0, 1.0

# Balance control with the DCM
K_XI, A_C = 2.0, 3.0                # DCM gain [1/s] and CoM admittance gain [1/s]
EMPUJON = 0.15                      # lateral push: change of the base velocity [m/s]
T_EMPUJON = 2.6                     # (during the support on the left foot)
TOL_HUELLA = 0.015                  # acceptable landing error [m]

# Stairs (test d)
N_ESCALONES = 3
ALTO_ESCALON, HUELLA_ESCALON = 0.03, 0.20     # height and length of each stair step [m] (the foot is 17.7 cm long)
HOLGURA_ESCALON = 0.03                        # distance from the toe to the first step [m]
T_SS_ESC, T_DS_ESC = 0.8, 0.5                 # slower steps than on flat ground [s]
ALTURA_PASO_ESC = 0.015                       # extra height of the swing foot above the step [m]
FRICCION = dict(lateralFriction=1.0, spinningFriction=0.02)


# %% =========================================================================
# 2. Robot and initial state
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
# 3. Walking pattern: steps, reference ZMP and CoM with the MPC on the LIP
# ============================================================================
def preparar(plan):
    """
    For a step plan: reference ZMP, ZMP box inside the foot, CoM trajectory with the MPC and
    ground height under the robot (to raise the CoM on the stairs).
    """
    N = int(round((plan.T_total + 1.0)/DT))             # simulated samples (+1 s standing at the end)
    tt = DT*np.arange(N + NP)
    tc = np.minimum(tt, plan.T_total - 1e-9)
    zmp_ref = np.array([plan.zmp_ref(t) for t in tc])
    lims = [plan.zmp_limites(t, MEDIO_LARGO, MEDIO_ANCHO) for t in tc]
    zmp_min, zmp_max = np.array([l[0] for l in lims]), np.array([l[1] for l in lims])
    # MPC (Wieber): CoM trajectory with the ZMP inside the stance foot, axis by axis
    com_xy = np.stack([mc.MPCZmp(DT, ZC, NP).simular(zmp_ref[:, i], zmp_min[:, i], zmp_max[:, i],
                                                      x0=[com0[i], 0, 0])[0] for i in range(2)], axis=1)
    # ground under the robot: mean height of both feet, smoothed (0.8 s window)
    suelo = np.array([np.mean(list(plan.fase(t)["z"].values())) for t in tc])
    v = int(0.8/DT)
    suelo = np.convolve(np.r_[np.full(v, suelo[0]), suelo, np.full(v, suelo[-1])], np.ones(v)/v, "same")[v:-v]
    return dict(plan=plan, N=N, tt=tt, zmp_ref=zmp_ref, zmp_min=zmp_min, zmp_max=zmp_max, com_xy=com_xy,
                suelo=suelo, dsuelo=np.gradient(suelo, DT))

plan = mc.PlanPasos(pies0["l"].translation[:2], pies0["r"].translation[:2],
                    n_pasos=N_PASOS, largo=LARGO, T_ss=T_SS, T_ds=T_DS)
PLANO = preparar(plan)
N, tt, zmp_ref, zmp_min, zmp_max, com_xy = (PLANO[k] for k in ["N", "tt", "zmp_ref", "zmp_min", "zmp_max", "com_xy"])
print(f"Plan: {N_PASOS} steps of {100*LARGO:.0f} cm, duration {plan.T_total:.1f} s")

# Stairs (test d): one step at a time; the right foot goes up first and the left one joins it (like a
# child), so each stair step can be as long as the foot
x_pies = pies0["l"].translation[0]
x_borde = x_pies + PIE_LARGO/2 + HOLGURA_ESCALON           # edge of the first step
largos, alturas = [], []
for i in range(N_ESCALONES):
    centro = x_borde + (i + 0.5)*HUELLA_ESCALON
    largos += [centro - (x_pies if i == 0 else centro - HUELLA_ESCALON), 0.0]
    alturas += [(i + 1)*ALTO_ESCALON]*2
plan_esc = mc.PlanPasos(pies0["l"].translation[:2], pies0["r"].translation[:2], n_pasos=2*N_ESCALONES,
                        T_ss=T_SS_ESC, T_ds=T_DS_ESC, largos=largos, alturas=alturas, z0=pies0["l"].translation[2])
ESCALERA = preparar(plan_esc)
print(f"Stairs: {N_ESCALONES} steps of {100*ALTO_ESCALON:.0f} cm, duration {plan_esc.T_total:.1f} s")

# Comparison of preview control (Kajita's LQR) vs MPC on the LIP, with a lateral push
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
    print(f"LIP with push, {nombre:7s}: maximum ZMP outside the foot = {100*fuera:.1f} cm")


# %% =========================================================================
# 4. Scene: planned footprints and markers
# ============================================================================
def dibujar_huellas(plan):
    """ Planned footprints (gray). Returns [(side, xy, id)] of each footstep and the ids of all of them """
    huellas = [(f["vuelo"], f["destino"].copy(),
                escena.huella(f["destino"], PIE_LARGO, PIE_ANCHO, vis.GRIS, z=f["z_destino"]))
               for f in plan.fases if f["tipo"] == "ss"]
    iniciales = [escena.huella(pies0[s].translation[:2], PIE_LARGO, PIE_ANCHO, vis.GRIS) for s in "lr"]
    return huellas, [h for _, _, h in huellas] + iniciales

def dibujar_escalera():
    """ Solid steps (the robot stands on them). The last one is a long landing """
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
# 5. Walk: HQP on the internal model + balance control with the measured state
# ============================================================================
def referencia_com(k, P):
    """
    CoM of the MPC in x, y; the height goes down from 0.433 to ZC in 0.8 s (minimum jerk) and
    then follows the ground height under the robot (it rises with the steps)
    """
    kk = min(k, len(P["com_xy"]) - 1)
    z, dz = ctl.minimo_jerk(com0[2], ZC, k*DT, 0.8)
    return (np.r_[P["com_xy"][kk, :, 0], z + P["suelo"][kk]],
            np.r_[P["com_xy"][kk, :, 1], dz + P["dsuelo"][kk]])

def paso_hqp(k, P, altura_paso, bp, bq, qj, c_ref, dc_ref):
    """
    Whole-body HQP (Part 2):
      T1 feet in contact (6 or 12) > T2 CoM (3) > T3 swing foot (6)
      > T4 torso and pelvis upright (6) > T5 posture (25)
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
    Simulate the full walk with the plan P. Returns the log and the time of the fall (or None).
    suelos: bodies (besides the ground) that can support the robot, e.g. the stair steps.
    """
    plan, N = P["plan"], P["N"]
    zmp_ref, zmp_min, zmp_max, com_xy = P["zmp_ref"], P["zmp_min"], P["zmp_max"], P["com_xy"]
    n_pasos = sum(f["tipo"] == "ss" for f in plan.fases)
    k_xi, a_c = (K_XI, A_C) if balance else (0.0, 0.0)
    ctl.colocar_de_pie(robot, pos0, quat0, qj0, KP_MOTOR)
    for _, _, h in huellas:
        escena.color(h, vis.GRIS)
    bp, bq, qj = pos0.copy(), quat0.copy(), qj0.copy()          # internal model
    delta_c, p_filt = np.zeros(2), None
    log = {k: [] for k in ["t", "c", "c_ref", "xi", "xi_ref", "p", "p_filt", "p_d", "rpy", "pies"]}
    aterrizajes, caida, i_huella = [], None, 0
    fases_ss = [f for f in plan.fases if f["tipo"] == "ss"]
    escena.cartel(titulo, "Ready...", "", (0, 0, 0), x=pos0[0])
    escena.esperar(2.0)

    for k in range(N):
        t = k*DT
        if empujon and abs(t - T_EMPUJON) < DT/2:            # lateral push (to the left)
            v_lin, v_ang = map(list, p.getBaseVelocity(robot.robot_id))
            v_lin[1] += empujon
            p.resetBaseVelocity(robot.robot_id, v_lin, v_ang)
        # ---- measurement ----
        bpm, bqm, qjm, num = robot.get_pybullet_state()
        qm = robot.pin_q_from_state(bpm, bqm, qjm)
        robot.update(qm)
        c, Jc = robot.com(qm)
        dc = Jc @ num
        xi = c[:2] + dc[:2]/OMEGA
        p_med, _ = ctl.zmp_medido(robot, suelos)
        p_med = c[:2] if p_med is None else p_med
        p_filt = p_med if p_filt is None else 0.7*p_filt + 0.3*p_med     # low-pass
        pies_m = {s: robot.pose(f).translation.copy() for s, f in PIES.items()}
        # ---- balance control with the DCM (eq. 24) + CoM admittance -----------
        kk = min(k, len(com_xy) - 1)
        c_ref, dc_ref = referencia_com(k, P)
        xi_ref = c_ref[:2] + dc_ref[:2]/OMEGA
        dxi_ref = com_xy[kk, :, 1] + com_xy[kk, :, 2]/OMEGA
        p_d = np.clip(xi - dxi_ref/OMEGA + k_xi/OMEGA*(xi - xi_ref), zmp_min[kk], zmp_max[kk])   # feasible ZMP
        d_dc = a_c*(p_filt - p_d)
        delta_c += DT*d_dc
        # ---- HQP on the internal model and motors -----
        nu = paso_hqp(k, P, altura_paso, bp, bq, qj, c_ref + np.r_[delta_c, 0], dc_ref + np.r_[d_dc, 0])
        bp, bq, qj = robot.integrate_state(bp, bq, qj, nu, DT)
        for i in range(N_SUB):
            ctl.enviar_a_motores(robot, qj - (N_SUB - 1 - i)/N_SUB*DT*nu[6:], nu[6:], KP_MOTOR)
            p.stepSimulation()
        rpy = np.array(p.getEulerFromQuaternion(bqm))
        for clave, valor in zip(log, [t, c, c_ref, xi, xi_ref, p_med, p_filt, p_d, rpy, np.r_[pies_m["l"], pies_m["r"]]]):
            log[clave].append(valor)

        # ---- landing of each step: did the foot land on its footprint? ----
        if i_huella < len(fases_ss) and t >= fases_ss[i_huella]["t1"] + 0.05:
            lado, xy, h = huellas[i_huella]
            e = np.linalg.norm(pies_m[lado][:2] - xy)
            aterrizajes.append(e)
            escena.color(h, vis.VERDE if e < TOL_HUELLA else vis.NARANJA)
            i_huella += 1

        # ---- display ----------
        z_marcas = P["suelo"][kk] + 0.005
        escena.mover(id_zmp, [p_filt[0], p_filt[1], z_marcas])
        escena.mover(id_com, [c[0], c[1], z_marcas])
        if USE_GUI and k % 5 == 0:
            f = plan.fase(t)
            fase = ("double support" if f["tipo"] == "ds" else
                    f"step {fases_ss.index(f) + 1} of {n_pasos}: support on the {'left' if f['apoyo'] == 'l' else 'right'} foot")
            dentro = np.all(zmp_min[kk] - 0.012 <= p_filt) and np.all(p_filt <= zmp_max[kk] + 0.012)
            escena.cartel(titulo, fase, f"ZMP inside the foot: {'YES' if dentro else 'NO'}   |   tilt: "
                          f"{np.rad2deg(np.abs(rpy[:2]).max()):4.1f} degrees", (0, 0, 0.6), x=c[0])
            escena.camara(1.6, 50, -18, [c[0], 0.0, c[2]])
            if empujon and T_EMPUJON <= t < T_EMPUJON + 0.8:
                escena.linea("empujon", [c[0], c[1] - 0.35, c[2]], [c[0], c[1] - 0.05, c[2]], (1, 0, 0), 8)
                escena.texto("empujon_txt", "PUSH", [c[0], c[1] - 0.35, c[2] + 0.05], (1, 0, 0), 1.5)
            elif "empujon" in escena.ids:
                for clave in ["empujon", "empujon_txt"]:
                    p.removeUserDebugItem(escena.ids.pop(clave))
        if np.rad2deg(np.abs(rpy[:2])).max() > 30:
            caida = t
            break
        escena.esperar(DT)

    if caida is not None:
        escena.cartel(titulo, f"IT FELL after {caida:.1f} s", "Without feedback the error grows (divergent dynamics of the LIP)",
                      (0.85, 0, 0), x=c[0])
    else:
        ok = sum(e < TOL_HUELLA for e in aterrizajes)
        escena.cartel(titulo, f"WALKED {n_pasos} steps without falling", f"Green footprints: {ok} of {len(aterrizajes)}",
                      (0, 0.55, 0), x=c[0])
    escena.capturar(f"{titulo[:2]} t = {log['t'][-1]:.1f} s")
    escena.esperar(3.0)
    escena.borrar()
    L = {k: np.array(v) for k, v in log.items()}
    L["caida"], L["aterrizajes"] = caida, np.array(aterrizajes)
    return L


# %% =========================================================================
# 6. Run the four tests
# ============================================================================
escena.camara(1.6, 50, -18, [0.0, 0.0, 0.40])
video = vis.iniciar_video(os.path.join(RESULTADOS, "parte3.mp4")) if GRABAR else None
t0 = time.time()
pruebas = {"a": caminar("a) WITHOUT balance control + lateral push", False, EMPUJON),
           "b": caminar("b) WITH balance control (DCM)", True),
           "c": caminar("c) WITH balance control + lateral push", True, EMPUJON)}
# d) stairs: the flat ground footprints are removed and the steps are added
for h in ids_huellas:
    p.removeBody(h)
ids_escalera = dibujar_escalera()
huellas_esc, _ = dibujar_huellas(plan_esc)
pruebas["d"] = caminar(f"d) Climb {N_ESCALONES} steps (WITH balance control)", True, P=ESCALERA,
                       huellas=huellas_esc, suelos=ids_escalera, altura_paso=ALTURA_PASO_ESC)
vis.detener_video(video)
print(f"Simulation time: {time.time() - t0:.0f} s")


# %% =========================================================================
# 7. Results
# ============================================================================
print("\n=== Walking results (measured in the simulation) ===")
print(f"{'test':42s} {'result':>14s} {'footprints OK':>11s} {'max landing error [cm]':>26s} {'max tilt [deg]':>22s}")
for clave, titulo in [("a", "a) without balance control + push"), ("b", "b) with balance control"),
                      ("c", "c) with balance control + push"), ("d", f"d) climb {N_ESCALONES} steps")]:
    L = pruebas[clave]
    res = f"falls at {L['caida']:.1f} s" if L["caida"] is not None else ("climbs" if clave == "d" else "walks")
    at = L["aterrizajes"]
    n = N_PASOS if clave != "d" else 2*N_ESCALONES
    print(f"{titulo:42s} {res:>14s} {f'{(at < TOL_HUELLA).sum()} of {n}':>11s} "
          f"{(100*at.max() if len(at) else np.nan):>26.2f} {np.rad2deg(np.abs(L['rpy'][:, :2]).max()):>22.1f}")

# Plot 1: why MPC? preview control (LQR) vs MPC on the LIP with a push
t = tt[:N]
COLOR = {"a": "tab:red", "b": "tab:blue", "c": "tab:green"}
NOMBRE = {"a": "a) without balance control + push", "b": "b) with balance control", "c": "c) with balance control + push"}
fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
for i, (clave, texto) in enumerate([("ZMP", "Does the ZMP stay inside the support region? (if it leaves, the foot tips over)"),
                                    ("CoM", "Center of mass: both return to the walk; the difference is in the requested ZMP")]):
    if clave == "ZMP":
        ax[i].fill_between(t, zmp_min[:N, 1], zmp_max[:N, 1], color="0.85", label="support region (stance foot)")
    for nombre, col in [("preview", "tab:orange"), ("MPC", "tab:blue")]:
        xs, ps = lip[nombre]
        ax[i].plot(t, ps if clave == "ZMP" else xs[:, 0], color=col, lw=1.5, label=f"{nombre}")
    ax[i].axvline(T_EMPUJON, color="r", lw=1.2, ls="--", label="push")
    ax[i].set_ylim(-0.15, 0.45 if clave == "ZMP" else 0.15); ax[i].set_ylabel(f"{clave} lateral y [m]")
    ax[i].grid(True, alpha=0.4)
    ax[i].set_title(f"{'ab'[i]}) {texto}", loc="left", fontsize=10)
fuera = np.max(lip["preview"][1] - zmp_max[:N, 1])
ax[0].annotate(f"preview: the ZMP goes {100*fuera:.0f} cm outside the foot", (T_EMPUJON, 0.37), (T_EMPUJON + 0.4, 0.33),
               color="tab:orange", arrowprops=dict(arrowstyle="->", color="tab:orange"))
ax[0].annotate("MPC: it stays at the edge of the foot", (3.0, 0.122), (3.6, 0.22),
               color="tab:blue", arrowprops=dict(arrowstyle="->", color="tab:blue"))
ax[0].legend(ncol=4, fontsize=8, loc="upper right")
ax[1].set_xlabel("t [s]")
fig.suptitle("LIP model (no robot): preview control (LQR) vs MPC with the ZMP constraint")
fig.tight_layout()
fig.savefig(os.path.join(RESULTADOS, "parte3_preview_vs_mpc.png"), dpi=110)

def margen_zmp(L, plan=plan):
    """
    Distance from the measured ZMP to the edge of the (measured) stance foot [m], > 0 = inside.
    Only in single support (without the first 0.05 s and the last 0.1 s, where the contact changes foot).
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

# Plot 2: results of the three tests, each panel is a question
fig, ax = plt.subplots(4, 1, figsize=(11, 13))
t_fin = tt[N - 1]
for clave in "abc":
    L = pruebas[clave]
    ax[0].plot(L["t"], np.rad2deg(np.abs(L["rpy"][:, :2]).max(axis=1)), color=COLOR[clave], label=NOMBRE[clave])
    if L["caida"] is not None:
        ax[0].plot(L["caida"], 30, "x", color=COLOR[clave], ms=12, mew=3)
        ax[0].annotate(f"falls at {L['caida']:.1f} s", (L["caida"], 30), (L["caida"] + 0.3, 24), color=COLOR[clave])
    ax[1].plot(L["t"], 100*margen_zmp(L), color=COLOR[clave], lw=1.2, label=NOMBRE[clave])
    ax[2].plot(L["t"], 100*L["c"][:, 1], color=COLOR[clave], label=NOMBRE[clave])
ax[0].axhline(30, color="r", ls="--", label="considered a fall")
ax[0].set_ylim(0, 35); ax[0].set_ylabel("[deg]")
ax[0].set_title("a) Does it fall?  Body tilt (max of roll and pitch): it must stay near 0", loc="left", fontsize=10)
ax[1].axhline(0, color="r", ls="--", label="foot edge (the foot tips over)")
ax[1].set_ylim(-1, 5); ax[1].set_ylabel("[cm]")
ax[1].set_title("b) Does the ZMP stay inside the stance foot?  Distance to the edge (single support): "
                "it must be > 0", loc="left", fontsize=10)
ax[2].plot(t, 100*com_xy[:N, 1, 0], "k--", lw=1.2, label="CoM planned by the MPC")
ax[2].set_ylabel("[cm]")
ax[2].set_title("c) Does the CoM follow the plan?  Lateral sway of the CoM: from one foot to the other; the push takes it off the plan",
                loc="left", fontsize=10)
for a in ax[:3]:
    lineas_etapas(a); a.set_xlim(0, t_fin); a.grid(True, alpha=0.4); a.legend(fontsize=8, loc="upper right")
ax[2].set_xlabel("t [s]")
ancho = 0.27
for j, clave in enumerate("abc"):
    at = pruebas[clave]["aterrizajes"]
    ax[3].bar(np.arange(1, len(at) + 1) + (j - 1)*ancho, 100*at, ancho, color=COLOR[clave], label=NOMBRE[clave])
ax[3].axhline(100*TOL_HUELLA, color="g", ls="--", label=f"tolerance: {100*TOL_HUELLA:.1f} cm")
ax[3].set_xticks(range(1, N_PASOS + 1)); ax[3].set_xlabel("step number"); ax[3].set_ylabel("[cm]")
ax[3].set_ylim(0, 4); ax[3].grid(True, axis="y", alpha=0.4); ax[3].legend(fontsize=8, loc="upper right")
ax[3].set_title("d) Does it land on the footprint?  Landing error of each step: it must be below the green line "
                "(a: no bars after the fall)", loc="left", fontsize=10)
fig.suptitle("Part 3: 8-step walk (gray lines = landing of each step, red line = push)")
fig.tight_layout()
fig.savefig(os.path.join(RESULTADOS, "parte3_caminata.png"), dpi=110)
# Plot 3: stairs (test d)
L, P = pruebas["d"], ESCALERA
fig, ax = plt.subplots(4, 1, figsize=(11, 12), sharex=True)
z_plan = np.array([[plan_esc.pies(min(t_k, plan_esc.T_total - 1e-9), ALTURA_PASO_ESC)[0][s][2] for s in "lr"]
                   for t_k in L["t"]])
for j, (s, nombre, col) in enumerate([("l", "left", "tab:blue"), ("r", "right", "tab:orange")]):
    ax[0].plot(L["t"], 100*z_plan[:, j], color=col, ls="--", lw=1, label=f"{nombre} foot: planned")
    ax[0].plot(L["t"], 100*L["pies"][:, 3*j + 2], color=col, lw=1.5, label=f"{nombre} foot: measured")
for i in range(N_ESCALONES):
    ax[0].axhline(100*(i + 1)*ALTO_ESCALON, color="0.5", lw=0.8, ls=":")
ax[0].set_ylabel("[cm]"); ax[0].legend(fontsize=8, ncol=2, loc="upper left")
ax[0].set_title("a) Does it climb each step?  Height of the soles: the right one goes up first and the left one joins it "
                "(dotted lines = steps)", loc="left", fontsize=10)
ax[1].plot(L["t"], 100*(L["c_ref"][:, 2] - ZC), "k--", lw=1.2, label="planned (follows the ground)")
ax[1].plot(L["t"], 100*(L["c"][:, 2] - ZC), color="tab:green", label="measured")
ax[1].set_ylabel("[cm]"); ax[1].legend(fontsize=8, loc="upper left")
ax[1].set_title(f"b) Does the CoM rise with the stairs?  CoM height above {100*ZC:.0f} cm", loc="left", fontsize=10)
ax[2].plot(L["t"], np.rad2deg(L["rpy"][:, 0]), label="lateral (roll)")
ax[2].plot(L["t"], np.rad2deg(L["rpy"][:, 1]), label="forward/backward (pitch)")
ax[2].axhline(30, color="r", ls="--", label="considered a fall"); ax[2].axhline(-30, color="r", ls="--")
ax[2].set_ylim(-35, 35); ax[2].set_ylabel("[deg]"); ax[2].legend(fontsize=8, loc="upper left")
ax[2].set_title("c) Does it fall?  Body tilt: it must stay far from ±30°", loc="left", fontsize=10)
ax[3].plot(L["t"], 100*margen_zmp(L, plan_esc), color="tab:purple", lw=1.2, label="measured ZMP")
ax[3].axhline(0, color="r", ls="--", label="foot edge")
ax[3].set_ylim(-1, 6); ax[3].set_ylabel("[cm]"); ax[3].set_xlabel("t [s]"); ax[3].legend(fontsize=8, loc="upper left")
ax[3].set_title("d) Does the ZMP stay inside the stance foot?  Distance to the edge (single support): it must be > 0",
                loc="left", fontsize=10)
for a in ax:
    lineas_etapas(a, plan_esc, empujon=False); a.grid(True, alpha=0.4); a.set_xlim(0, L["t"][-1])
fig.suptitle(f"Part 3 d): climb {N_ESCALONES} steps of {100*ALTO_ESCALON:.0f} cm (gray lines = landing of each step)")
fig.tight_layout()
fig.savefig(os.path.join(RESULTADOS, "parte3_escaleras.png"), dpi=110)
escena.guardar_capturas(os.path.join(RESULTADOS, "parte3_capturas.png"), "Part 3: end of each test", columnas=4)
print("Plots saved in the folder 'resultados'")
if USE_GUI:
    plt.show()
robot.desconectar()
