"""
Phase 5 (H1-2): pick up a box, turn, walk with it and put it on another table.

The box (3 kg) is on table A, in front of the robot. Table B is ~1 m away, to its right.
The robot:
  1) picks up the box while standing (friction grasp, as in Phase 3: 04_agarrar_caja.py),
  2) turns -90° in place with steps, without twisting the waist
     (../caminata/05_caminata_lip_mpc.py --giro),
  3) walks ~1 m to table B with the box (LIP + MPC, Phase 4),
  4) lowers the box onto table B, releases it and moves the hands away.

All with one controller (class 06, HQP on the Pinocchio reference model):
  standing: Support (6D x 2) > CoM > Palms (position) > Palms (orientation) > Pelvis > Posture
  walking : Support > CoM (xyz, from the LIP) > Swing foot > Palms > Palms (ori.) > Pelvis
            > Foot ori. > Posture
Differences with the standing grasp and the walk without load:
  - Transport frame: while walking, the box is fixed relative to the CoM planned by the MPC
    and to the pelvis yaw:  c_box = [CoM_LIP_xy + Rz(psi) d, z_transport], with its velocity
    (dCoM_LIP + w x Rz d) as feedforward. The box sways with the body (the CoM moves ±12 cm
    sideways) and the arms do not have to compensate it.
  - The box mass is in the model (Pin.poner_carga): the LIP and the CoM are those of
    robot + box.
  - Without the angular momentum task of Phase 4: the arms are busy with the box (Phase 4
    also walks without it).
  - Footsteps: turn (pairs of steps around the CoM) followed by straight steps in the new
    direction, in a single MPC plan (absolute footsteps {"pos", "R"}).

Usage (pibot environment, from this folder):
  python 06_transporte_caja.py
  python 06_transporte_caja.py --sin-gui
  python 06_transporte_caja.py --masa 5 --sufijo _5kg
  python 06_transporte_caja.py --giro 90           # table B on the left
"""

import argparse
import os
import time

import numpy as np
import pinocchio as pin
import pybullet as p

from humanoide import Robot, Pin, postura_nominal
from humanoide.metricas import guardar_evaluacion, evaluar_entrega
from humanoide.seguridad import ejecutar, confirmar_agarre, confirmar_apoyo_caja
from humanoide.config import CARPETA_PROYECTO, BASE_FRAME, SOLE_FRAMES, PALM_FRAMES, GRIP_LINKS
from humanoide.control import Task, Controlador, interpolate_vec
from humanoide.brazos import ControlBrazos
from humanoide.modelo import margen_en_poligono, rectangulo_pie
from humanoide.contactos import RelojMarcha, iteraciones_fase
from humanoide.marcha import PlanMarcha
from humanoide.lip_mpc import MPCLIP, integrar_lip
from humanoide import almacen
from humanoide import visual as vis
from humanoide import graficas as gr

np.set_printoptions(precision=4, suppress=True)

SIM_DT = 0.002
CONTROL_DT = 0.01
N_SUBSTEPS = int(round(CONTROL_DT / SIM_DT))
G = 9.81

# HQP task gains
K_APOYO, K_COM, K_PALMAS, K_ORI = 5.0, 10.0, 5.0, 3.0
K_LIBRE, K_ORI_PIE, K_PELVIS, K_POSTURA = 10.0, 5.0, 4.0, 1.5
DQ_CINTURA = 0.5  # maximum waist speed with the box [rad/s]
K_BRAZOS = 10.0  # waist and arms locked while walking with the box

# Station A (pickup): same as Phase 3
X_CAJA = 0.38  # box center relative to the robot axis when picking it up [m]
BORDE_A = 0.26  # edge of table A
ALTURA_A = 1.00
HOLGURA = 0.05  # palms at 5 cm from the box before gripping
APRIETE = 0.003  # the reference of each palm goes 3 mm into the box
APRIETE_N = 3.0  # grip force per palm = 3 N_min (while walking, 2 N_min is not enough)
ELEVACION = 0.04  # the box is lifted 4 cm above table A
RAMPA_CARGA = 0.4  # fraction of the phase in which the mass enters/leaves the model
# Station B (delivery), at the end of the walk
ALTURA_B = 1.00
BORDE_B = 0.26  # edge of table B relative to the robot axis on arrival (= A)
# Guard pose to move the hands away (Phase 3): hands high and near the chest
R_GUARDIA, Z_GUARDIA, INCL_GUARDIA, MEDIO_ANCHO_GUARDIA = 0.18, 1.28, -1.2, 0.13

# Walking (Phase 4)
GIRO, GIRO_PASO = -90.0, 22.5  # turn in place [°] and turn per pair of steps [°]
N_PASOS, LARGO_PASO = 9, 0.12  # straight steps after the turn (the last one brings the feet together)
# Turn center behind the CoM: turning about the CoM (26 cm from the edge of table A), the
# side of the (wide) pelvis hits the board at -70°. With the center further back, the robot
# moves away from table A while it turns.
CENTRO_ATRAS = 0.0
ESTRECHAR = 0.0  # option: bring the feet closer in the backward steps (tested: worse)
N_ATRAS, LARGO_ATRAS = 3, 0.10  # before turning: 3 steps back (the robot moves back 20 cm)
ALTURA_PASO = 0.05
T_INICIO, T_SS, T_DS, T_FINAL = 1.0, 1.0, 0.4, 2.0
BAJADA_COM = 0.09
MPC_DT, MPC_N = 0.05, 32
Q_Z, Q_V, R_JERK = 1.0, 0.0, 1e-6
MARGEN_ZMP = (0.04, 0.005)
BETA = 0.2
ZMP_ADENTRO = 0.015

TAREAS = (
    "Support",
    "Arms",
    "CoM",
    "Swing foot",
    "Palms",
    "Palm ori.",
    "Pelvis",
    "Foot ori.",
    "Ang. momentum",
    "Posture",
)
FASES_SIN_CAJA = ("inicio", "acercar", "retirar", "volver", "final")
NOMBRE_PIE = {"L": "left", "R": "right"}
COLOR_PIE = {"L": [0.55, 0.1, 0.7], "R": [0.0, 0.65, 0.8]}
MORADO, VIOLETA = [0.45, 0.0, 0.55], [0.6, 0.3, 0.9]
CARPETA_RES = os.path.join(CARPETA_PROYECTO, "resultados")


# ============================================================================
# Utilities
# ============================================================================
def rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def suave(s):
    s = float(np.clip(s, 0.0, 1.0))
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def interp_rot(R0, R1, h):
    return R0 @ pin.exp3(h * pin.log3(R0.T @ R1))


def yaw_de(R):
    return float(np.arctan2(R[1][0], R[0][0]))


def angulo_medio(a, b):
    return a + 0.5 * np.arctan2(np.sin(b - a), np.cos(b - a))


def mundo(O, psi, v):
    """Point v = (x, y, z) from the local frame (origin O on the ground, yaw psi) to the world."""
    v = np.asarray(v, float)
    return np.r_[np.asarray(O)[:2] + rz(psi)[:2, :2] @ v[:2], v[2]]


def palmas_de_caja(c, yaw, medio_ancho, incl=0.0):
    """Palms on each side of a box with center c and orientation yaw (Phase 3)."""
    R = rz(yaw)
    return ({"L": c + R @ [0, medio_ancho, 0], "R": c + R @ [0, -medio_ancho, 0]}, R @ ry(incl))


def lista_giro(pies0, giro, delta, centro):
    """Turn in place: pairs of footsteps that rotate the feet around `centro`."""
    c = 0.5 * (np.asarray(pies0["L"][0]) + np.asarray(pies0["R"][0]))
    c[:2] = np.asarray(centro)[:2]
    n = int(np.ceil(abs(giro) / delta - 1e-9))
    orden = ("L", "R") if giro > 0 else ("R", "L")
    pasos = []
    for k in range(1, n + 1):
        Rz = rz(np.sign(giro) * min(k * delta, abs(giro)))
        for f in orden:
            p0, R0 = np.asarray(pies0[f][0]), np.asarray(pies0[f][1])
            pasos.append((f, {"pos": c + Rz @ (p0 - c), "R": Rz @ R0}))
    return pasos


def pisadas_ciclo(
    pies0, centro, giro, delta, n_rectos, largo, n_atras=0, largo_atras=0.0, estrechar=0.0
):
    """
    n_atras steps back (the last one brings the feet together: it moves the robot away from
    table A), turn in place around `centro` (moved back by the same distance) and then n_rectos
    steps in the new direction (the last one brings the feet together).
    estrechar: in the backward steps each foot moves this much towards the other (in y). The
    H1-2 stands with the feet 33 cm apart: walking with the box the CoM sways ±15 cm and the
    ankle roll (±15°) of the stance leg reaches its limit. Closer feet, less sway.
    """
    pies = {f: (np.asarray(pies0[f][0], float), np.asarray(pies0[f][1], float)) for f in "LR"}
    pasos = []
    atras = -np.asarray(pies0["L"][1])[:, 0]  # -x of the robot
    lateral = np.asarray(pies0["L"][1])[:, 1]  # +y of the robot
    adentro = (
        {"L": -estrechar * lateral, "R": estrechar * lateral}
        if n_atras
        else {"L": 0.0 * lateral, "R": 0.0 * lateral}
    )
    primero_giro = "L" if giro > 0 else "R"  # the last step back is with the other foot
    otro = "R" if primero_giro == "L" else "L"
    for k in range(1, n_atras + 1):
        f = otro if (n_atras - k) % 2 == 0 else primero_giro
        d = min(k, n_atras - 1) * largo_atras if n_atras > 1 else largo_atras
        pasos.append((f, {"pos": pies0[f][0] + d * atras + adentro[f], "R": pies0[f][1]}))
    retro = (max(n_atras - 1, 1) * largo_atras if n_atras else 0.0) * atras
    if n_atras:
        pies = {f: (pies[f][0] + retro + adentro[f], pies[f][1]) for f in "LR"}
        if n_atras == 1:  # a single step back: the other foot catches up
            pasos.append((primero_giro, {"pos": pies[primero_giro][0], "R": pies[primero_giro][1]}))
    centro = np.asarray(centro, float) + retro
    pasos += lista_giro(pies, giro, delta, centro) if giro else []
    for f, d in pasos:
        pies[f] = (np.asarray(d["pos"], float), np.asarray(d["R"], float))
    direccion = rz(giro)[:, 0]
    ultimo = pasos[-1][0] if pasos else "L"
    orden = ("R", "L") if ultimo == "L" else ("L", "R")
    for k in range(1, n_rectos + 1):
        f = orden[(k - 1) % 2]
        avance = min(k, n_rectos - 1) * largo
        pasos.append((f, {"pos": pies[f][0] + avance * direccion, "R": pies[f][1]}))
    fin = {f: (pies[f][0] + (n_rectos - 1) * largo * direccion, pies[f][1]) for f in "LR"}
    return pasos, fin


def simular(robot, brazos, n):
    """n physics steps (arm PD at each one). CoP and force on each foot."""
    ids = {lid: pie for pie, lid in robot.foot_link_ids.items()}
    acc, f_acc, f_pie = np.zeros(2), 0.0, {"L": 0.0, "R": 0.0}
    for _ in range(n):
        brazos.aplicar()
        robot.step()
        for ct in p.getContactPoints(
            bodyA=robot.body_id, bodyB=robot.plane_id, physicsClientId=robot.client
        ):
            acc += ct[9] * np.asarray(ct[5][:2])
            f_acc += ct[9]
            if ct[3] in ids:
                f_pie[ids[ct[3]]] += ct[9]
    cop = acc / f_acc if f_acc > 1e-6 else None
    return cop, {k: v / n for k, v in f_pie.items()}


def esquinas_mesa(origen, borde, yaw):
    R = rz(yaw)[:2, :2]
    loc = np.array(
        [
            [borde, -almacen.ANCHO_MESA / 2],
            [borde + almacen.FONDO_MESA, -almacen.ANCHO_MESA / 2],
            [borde + almacen.FONDO_MESA, almacen.ANCHO_MESA / 2],
            [borde, almacen.ANCHO_MESA / 2],
        ]
    )
    return np.asarray(origen)[:2] + loc @ R.T


# ============================================================================
# Main program
# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-gui", action="store_true")
    ap.add_argument(
        "--servo",
        choices=("interpolado", "retenido", "coordinado"),
        default="coordinado",
        help="coordinado (default): position and PD references in torque; retenido: earlier comparison; interpolado: position only",
    )
    ap.add_argument("--masa", type=float, default=almacen.MASA_CAJA)
    ap.add_argument("--apriete", type=float, default=APRIETE_N, help="force per palm / N_min")
    ap.add_argument("--giro", type=float, default=GIRO, help="turn in place [°]")
    ap.add_argument("--giro-paso", type=float, default=GIRO_PASO)
    ap.add_argument(
        "--centro-atras",
        type=float,
        default=CENTRO_ATRAS,
        help="center of the turn behind the initial CoM [m]",
    )
    ap.add_argument("--atras", type=int, default=N_ATRAS, help="steps back")
    ap.add_argument("--largo-atras", type=float, default=LARGO_ATRAS)
    ap.add_argument(
        "--estrechar",
        type=float,
        default=ESTRECHAR,
        help="how much each foot moves towards the other in the backward steps [m]",
    )
    ap.add_argument("--pasos", type=int, default=N_PASOS, help="straight steps after the turn")
    ap.add_argument("--largo", type=float, default=LARGO_PASO)
    ap.add_argument("--tss", type=float, default=T_SS)
    ap.add_argument("--tds", type=float, default=T_DS)
    ap.add_argument("--borde-b", type=float, default=BORDE_B)
    ap.add_argument(
        "--bajada", type=float, default=BAJADA_COM, help="how far the pelvis goes down to walk [m]"
    )
    ap.add_argument(
        "--peso-momento",
        type=float,
        default=0.3,
        help="weight of the angular momentum (0 = without the task)",
    )
    ap.add_argument("--dq-cintura", type=float, default=DQ_CINTURA)
    ap.add_argument("--zmp-adentro", type=float, default=ZMP_ADENTRO)
    ap.add_argument("--sufijo", default="")
    args = ap.parse_args()
    gui = not args.sin_gui
    os.makedirs(CARPETA_RES, exist_ok=True)
    dims = almacen.DIMS_CAJA
    a_caja, b_caja, c_caja = dims
    libre, apretado = b_caja / 2 + HOLGURA, b_caja / 2 - APRIETE
    z_transporte = ALTURA_A + c_caja / 2 + ELEVACION

    # ------------------------------------------------------------ scene and robot
    robot = Robot(gui=gui, sim_dt=SIM_DT, kp_tobillo=0.3)
    NOMBRES_MOTOR[:] = robot.motor_names
    c = robot.client
    robot.agarre_modelado = "friccion"
    modelo = Pin(robot.motor_names)
    medido = Pin(robot.motor_names)
    qa0 = postura_nominal(robot.motor_names)
    ids_mano = {lado: [robot.link_ids[n] for n in GRIP_LINKS[lado]] for lado in "LR"}
    # The materials of wrists and forearms of the original model are kept.
    # The elbow keeps its material, but it does not count as palm contact.
    ids_material = sum(ids_mano.values(), []) + [
        robot.link_ids[f"{lado}_elbow_link"] for lado in ("left", "right")
    ]
    for lid in ids_material:
        p.changeDynamics(
            robot.body_id, lid, lateralFriction=1.0, spinningFriction=0.03, physicsClientId=c
        )
    hud = vis.Overlay(
        c,
        activo=gui,
        leyenda=(
            "Red: CoM (robot + box)   Green: desired CoM   Purple: MPC ZMP   "
            "Yellow: CoP   Orange: box trail   F key: fixed camera / follow the robot"
        ),
    )

    modelo.update([0, 0, 0], [0, 0, 0, 1], qa0)
    z_planta = min(modelo.pose(f)[0][2] for f in SOLE_FRAMES.values())
    robot.set_initial([0, 0, -z_planta + 0.002], [0, 0, 0, 1], qa0)
    for _ in range(int(0.5 / SIM_DT)):
        robot.set_joints(qa0)
        robot.step()
    st = robot.get_state()
    modelo.update(st["xb"], st["quat_b"], st["qa"])
    medido.update(st["xb"], st["quat_b"], st["qa"])
    pies0 = modelo.feet()
    com0 = modelo.com()[0]
    medio0 = 0.5 * (pies0["L"][0] + pies0["R"][0])
    palmas0 = {k: modelo.pose(PALM_FRAMES[k])[0] for k in "LR"}
    R_palmas0 = {k: modelo.pose(PALM_FRAMES[k])[1] for k in "LR"}
    R_pelvis0 = modelo.pose(BASE_FRAME)[1]
    pelvis0_z = modelo.q[2]
    yaw_pies0 = angulo_medio(yaw_de(pies0["L"][1]), yaw_de(pies0["R"][1]))

    # Footstep plan: turn + straight steps. Table B is placed at the end of the plan.
    giro = np.deg2rad(args.giro)
    centro_giro = com0 - [args.centro_atras, 0.0, 0.0]
    pasos, pies_fin = pisadas_ciclo(
        pies0,
        centro_giro,
        giro,
        np.deg2rad(args.giro_paso),
        args.pasos,
        args.largo,
        args.atras,
        args.largo_atras,
        args.estrechar,
    )
    medio_fin = 0.5 * (pies_fin["L"][0] + pies_fin["R"][0])
    yaw_fin_plan = yaw_pies0 + giro
    plan = PlanMarcha(
        pies0,
        pasos,
        T_INICIO,
        args.tss,
        args.tds,
        T_FINAL,
        ALTURA_PASO,
        MARGEN_ZMP,
        zmp_adentro=args.zmp_adentro,
    )
    mesas = list(almacen.crear_mesa(c, BORDE_A, ALTURA_A, 0.0, origen=medio0))
    mesas += almacen.crear_mesa(
        c, args.borde_b, ALTURA_B, yaw_fin_plan, origen=medio_fin, color=(0.30, 0.45, 0.60, 1)
    )
    c_rec = np.r_[medio0[:2] + [X_CAJA, 0.0], ALTURA_A + c_caja / 2]
    caja = almacen.crear_caja(c, c_rec + [0, 0, 0.002], 0.0, dims, args.masa)
    robot.observar_objeto(caja, ids_mano)
    # nominal target: the box is placed relative to the feet as it was on table A
    c_meta = np.r_[
        medio_fin[:2] + rz(giro)[:2, :2] @ (c_rec[:2] - medio0[:2]), ALTURA_B + c_caja / 2
    ]
    n_giro = len(lista_giro(pies0, giro, np.deg2rad(args.giro_paso), centro_giro)) if giro else 0
    print(
        f"Plan: {args.atras} steps back ({100*max(args.atras-1,1)*args.largo_atras*(args.atras>0):.0f}"
        f" cm) + turn of {args.giro:.0f}° ({n_giro} steps)"
        f" + {args.pasos} steps of {100*args.largo:.0f} cm  ->  table B at "
        f"{np.linalg.norm(medio_fin[:2] - medio0[:2]):.2f} m;  walking time "
        f"{plan.duracion:.1f} s"
    )
    if gui:
        p.resetDebugVisualizerCamera(3.2, 200, -28, [0.2, -0.4, 0.7], physicsClientId=c)

    brazos = ControlBrazos(robot)
    ip = brazos.idx_pos
    for _ in range(int(0.3 / CONTROL_DT)):  # the box settles on the table
        st = robot.get_state()
        medido.update(st["xb"], st["quat_b"], st["qa"])
        brazos.referencia(qa0, np.zeros(len(qa0)), brazos.feedforward(medido, 0.0)[0])
        robot.set_joints_parcial(ip, qa0[ip])
        simular(robot, brazos, N_SUBSTEPS)
    mu = almacen.FRICCION_CAJA
    n_min = args.masa * G / (2 * mu)
    n_apriete = args.apriete * n_min
    print(
        f"Box {args.masa:.1f} kg: N_min = m g / (2 mu) = {n_min:.1f} N per palm; "
        f"grip force {n_apriete:.1f} N"
    )

    # ------------------------------------------------------------ tasks
    t_apoyo = Task("Support", "soporte", K_APOYO).set_support(["L", "R"], pies0)
    t_com_xy = Task("CoM", "com", K_COM, ejes="xy").set_reference(com0[:2])
    t_com_xyz = Task("CoM", "com", K_COM, ejes="xyz").set_reference(com0)
    marcos = [PALM_FRAMES["L"], PALM_FRAMES["R"]]
    t_palmas = Task("Palms", "posiciones", K_PALMAS, frames=marcos)
    t_palmas.set_reference(np.r_[palmas0["L"], palmas0["R"]])
    t_ori = Task("Palm ori.", "orientaciones", K_ORI, frames=marcos)
    t_ori.set_reference([R_palmas0["L"], R_palmas0["R"]])
    t_pelvis = Task("Pelvis", "orientacion", K_PELVIS, frame=BASE_FRAME).set_reference(R_pelvis0)
    t_libre = Task("Swing foot", "posicion", K_LIBRE, frame=SOLE_FRAMES["R"])
    t_ori_pie = Task("Foot ori.", "orientacion", K_ORI_PIE, frame=SOLE_FRAMES["R"])
    t_post = Task("Posture", "postura", K_POSTURA).set_reference(qa0)
    sup = [
        k
        for k, n in enumerate(robot.motor_names)
        if any(x in n for x in ("shoulder", "elbow", "wrist"))
    ]
    i_torso = [k for k, n in enumerate(robot.motor_names) if "torso" in n]
    t_brazos = Task("Arms", "postura", K_BRAZOS, articulaciones=sup)
    # centroidal angular momentum L -> 0 with the waist (Phase 4: arms and waist); the arms
    # are busy with the box, the waist turns the torso (+ arms + box)
    t_mom = Task(
        "Ang. momentum", "momento", K_POSTURA, peso=args.peso_momento, articulaciones=i_torso
    )
    ctrl = Controlador(modelo.nv, dt=CONTROL_DT)
    robot.controlador_hqp = ctrl
    # Slow waist: when a leg reached a limit (ankle roll ±15°), the higher priority tasks (CoM,
    # pelvis) used the waist at 4 rad/s -> the torso with the arms and the box turned 40° in
    # 0.2 s, the stance foot slipped in yaw and the box was thrown away.
    dq_max = np.minimum(robot.dq_max, 4.0)
    dq_max[[k for k, n in enumerate(robot.motor_names) if "torso" in n]] = args.dq_cintura
    ctrl.add_limits(robot.q_min, robot.q_max, dq_max=dq_max)

    def pila(com_xyz, pie_libre=False, palmas=False):
        """
        Standing (CoM xy): Support > CoM > Palms > Palm ori. > Pelvis > Posture (Phase 3).
        Carrying the box (CoM xyz: prepare, walk, put down):
            Support > Arms (waist + arms locked) > CoM > Swing foot > Pelvis
            > Foot ori. > Posture
        Why locked arms and not the palm tasks: on one stance foot, the tasks Support + CoM +
        Swing foot + Pelvis + Foot ori. (18 rows) use up the legs and the base, and the
        minimum-norm solution of the CoM also moves the arms. The palms (12 rows) get what is
        left: their error grows step after step and jumps when a single support starts, the arms
        shake and the box slips. With waist and arms fixed in the posture used to lift the box,
        the upper part is a rigid body (robot + box): the box follows the pelvis (position and
        yaw) and the CoM is controlled only with the legs.
        """
        if not com_xyz:
            ctrl.tasks = [t_apoyo, t_com_xy, t_palmas, t_ori, t_pelvis, t_post]
        elif palmas:  # release: the CoM height stays fixed and the palms open
            ctrl.tasks = [t_apoyo, t_com_xyz, t_palmas, t_ori, t_pelvis, t_post]
        else:
            ctrl.tasks = (
                [t_apoyo, t_brazos, t_com_xyz]
                + ([t_libre] if pie_libre else [])
                + [t_pelvis]
                + ([t_ori_pie] if pie_libre else [])
                + ([t_mom] if args.peso_momento > 0 else [])
                + [t_post]
            )

    # ------------------------------------------------------------ stages
    # Each standing stage gives ref(s) -> dict(caja=desired center or None, psi=box yaw,
    # palmas=(P, R) or None, com=xy or xyz). The walking stage is solved apart (LIP + MPC).
    ctx = {}  # values known when each stage starts

    def ref_fija(s):
        return dict(palmas=(palmas0, R_palmas0), com=com0[:2])

    def ref_acercar(s):
        h = suave(s)
        P1, R1 = palmas_de_caja(c_rec, 0.0, libre)
        return dict(
            palmas=(
                {k: (1 - h) * palmas0[k] + h * P1[k] for k in "LR"},
                {k: interp_rot(R_palmas0[k], R1, h) for k in "LR"},
            ),
            com=com0[:2],
        )

    def ref_apretar(s):
        m = (1 - suave(s)) * libre + suave(s) * apretado
        return dict(caja=c_rec, psi=0.0, ancho=m, com=com0[:2])

    def ref_levantar(s):
        c_arriba = np.r_[c_rec[:2], z_transporte]
        return dict(caja=(1 - suave(s)) * c_rec + suave(s) * c_arriba, psi=0.0, com=com0[:2])

    d_caja = np.r_[c_rec[:2] - com0[:2]]  # box relative to the CoM (robot frame)

    # Box height: it goes up and down with the CoM (dz). In the walking stack the CoM z is
    # fixed by the CoM task (the legs no longer help the palms): if the pelvis rises 7 cm and
    # the box stays at the same height, the arms must go down, the wrist (pitch ±26°) reaches
    # its limit in 0.2 s and the box slips. With the box fixed relative to the CoM, the arms
    # keep the posture they had when lifting it.
    alt = {"dz": 0.0}

    def caja_transporte(com_xy, psi):
        return np.r_[com_xy[:2] + rz(psi)[:2, :2] @ d_caja, z_transporte + alt["dz"]]

    def ref_preparar(s):
        # Height: the pelvis goes down to the Phase 4 height (initial pelvis - BAJADA_COM). With
        # the arms forward and the box, "CoM 5 cm down" left the pelvis 4 cm lower, the knees 8°
        # more bent and the ankle roll of the swing leg at its limit (±15°) during the lateral
        # sway: the swing foot tilted and its toe touched the ground.
        z_obj = ctx["com_ini"][2] + (pelvis0_z - args.bajada) - ctx["pelvis_ini"]
        com, dcom = interpolate_vec(ctx["com_ini"], np.r_[com0[:2], z_obj], s, ctx["T"])
        alt["dz"] = com[2] - ctx["com_ini"][2]
        return dict(caja=caja_transporte(com, 0.0), psi=0.0, com=com, dcom=dcom)

    def ref_dejar(s):
        # Put the box down by squatting with the arms locked: the legs lower the CoM until the box
        # touches table B (simpler and more robust than going back to the palm tasks: when rising
        # with the box in front, the ankle pitch saturated and the robot fell).
        com, dcom = interpolate_vec(
            ctx["com_ini"], ctx["com_ini"] - [0, 0, ctx["baja"]], s, ctx["T"]
        )
        alt["dz"] = ctx["dz0"] + com[2] - ctx["com_ini"][2]
        return dict(caja=caja_transporte(com, ctx["psi"]), psi=ctx["psi"], com=com, dcom=dcom)

    def ref_soltar(s):
        m = (1 - suave(s)) * apretado + suave(s) * libre
        return dict(
            caja=ctx["caja_B"], psi=ctx["psi_caja"], ancho=m, com=ctx["com_ini"], sin_caja=True
        )

    def ref_retirar(s):
        h = suave(s)
        r = (1 - h) * ctx["x_B"] + h * R_GUARDIA
        z = (1 - h) * ctx["caja_B"][2] + h * Z_GUARDIA
        P, R = palmas_de_caja(
            mundo(ctx["O_B"], ctx["psi_B"], [r, 0.0, z]),
            (1 - h) * ctx["psi_caja"] + h * ctx["psi_B"],
            (1 - h) * libre + h * MEDIO_ANCHO_GUARDIA,
            h * INCL_GUARDIA,
        )
        return dict(
            palmas=(P, {"L": R, "R": R}), com=(1 - h) * ctx["com_ini"][:2] + h * ctx["com_B"]
        )

    def ref_volver(s):
        h = suave(s)
        P1, R1 = palmas_de_caja(
            mundo(ctx["O_B"], ctx["psi_B"], [R_GUARDIA, 0.0, Z_GUARDIA]),
            ctx["psi_B"],
            MEDIO_ANCHO_GUARDIA,
            INCL_GUARDIA,
        )
        P0 = {
            k: mundo(ctx["O_B"], ctx["psi_B"], np.r_[palmas0[k][:2] - medio0[:2], palmas0[k][2]])
            for k in "LR"
        }
        R0 = {k: rz(ctx["psi_B"]) @ R_palmas0[k] for k in "LR"}
        return dict(
            palmas=(
                {k: (1 - h) * P1[k] + h * P0[k] for k in "LR"},
                {k: interp_rot(R1, R0[k], h) for k in "LR"},
            ),
            com=ctx["com_B"],
        )

    def ref_final(s):
        return ref_volver(1.0)

    uno = lambda s: 1.0
    cero = lambda s: 0.0
    GR, AZ, NA, MO, VE = vis.GRIS, vis.AZUL, vis.NARANJA, [0.55, 0.1, 0.7], vis.VERDE
    etapas = [
        dict(
            nombre="inicio",
            T=1.0,
            ref=ref_fija,
            fuerza=cero,
            color=GR,
            titulo="Start in front of table A",
            texto="3 kg box on table A (1.00 m)",
        ),
        dict(
            nombre="acercar",
            T=3.5,
            ref=ref_acercar,
            fuerza=cero,
            color=AZ,
            titulo="Move the hands to the box",
            texto="The robot squats by itself (Palms task)",
        ),
        dict(
            nombre="apretar",
            T=1.5,
            ref=ref_apretar,
            fuerza=suave,
            color=NA,
            tomar=True,
            titulo="Press the box",
            texto="Grip force J^T f up to 2 N_min per palm",
        ),
        dict(
            nombre="levantar",
            T=2.0,
            ref=ref_levantar,
            fuerza=uno,
            color=NA,
            rampa_carga=True,
            titulo="Lift the box",
            texto="Its mass enters the model as a ramp",
        ),
        dict(
            nombre="preparar",
            T=1.5,
            ref=ref_preparar,
            fuerza=uno,
            color=MO,
            com_xyz=True,
            titulo="Prepare the walk",
            texto=f"The CoM (robot + box) goes down "
            f"{100*BAJADA_COM:.0f} cm; the box stays fixed relative to the CoM",
        ),
        dict(nombre="caminar", T=plan.duracion, fuerza=uno, color=MO, caminar=True),
        dict(
            nombre="dejar",
            T=2.0,
            ref=ref_dejar,
            fuerza=uno,
            color=MO,
            com_xyz=True,
            titulo="Put the box on table B",
            texto="Locked arms: the legs lower the CoM until the box rests on the table",
        ),
        dict(
            nombre="soltar",
            T=1.5,
            ref=ref_soltar,
            fuerza=lambda s: 1.0 - suave(s),
            color=AZ,
            com_xyz=True,
            palmas=True,
            rampa_descarga=True,
            titulo="Release the box",
            texto="The mass leaves the model as a ramp and the grip goes down to 0",
        ),
        dict(
            nombre="retirar",
            T=2.5,
            ref=ref_retirar,
            fuerza=cero,
            color=AZ,
            titulo="Move the hands away",
            texto="Hands in guard, away from the box",
        ),
        dict(
            nombre="volver",
            T=2.0,
            ref=ref_volver,
            fuerza=cero,
            color=GR,
            titulo="Return to the initial posture",
            texto="",
        ),
        dict(
            nombre="final",
            T=1.0,
            ref=ref_final,
            fuerza=cero,
            color=VE,
            titulo="FINISHED",
            texto="Box moved from table A to table B: pick up, turn, walk, put down",
        ),
    ]

    # ------------------------------------------------------------ log
    claves = [
        "t",
        "etapa",
        "apoyo",
        "com",
        "com_des",
        "cop",
        "zmp_plan",
        "caja",
        "caja_des",
        "desliz",
        "fn_L",
        "fn_R",
        "fz_L",
        "fz_R",
        "margen_CoP",
        "error_soporte",
        "error_CoM",
        "tau_rel",
        "yaw",
        "yaw_caja",
        "masa_modelo",
        "n_malos",
        "mpc_ms",
        "xy_L",
        "xy_R",
        "qa_ref",
        "qa_med",
        "pelvis_z",
        "z_L",
        "z_R",
        "zm_L",
        "zm_R",
        "roll",
        "pitch",
        "inc_L",
        "inc_R",
        "incm_L",
        "incm_R",
    ] + ["w_" + n for n in TAREAS]
    log = {k: [] for k in claves}
    robot.log_control = log
    capturas, pisadas, predicciones = [], [], []
    nombre_link = {v: k for k, v in robot.link_ids.items()}
    nombre_link[-1] = "pelvis"
    ids_mano_todos = set(sum(ids_mano.values(), []))
    contactos_malos = {}
    robot.contactos_malos = contactos_malos
    t_global, caido, caja_caida = 0.0, False, False
    tomada, carga_activa = False, False
    rel0 = None
    lip_x = lip_y = None
    jerk = np.zeros(2)
    mpc = None
    reloj = None
    sg, i_seg_actual = None, -1
    psi = 0.0
    com_des = com0.copy()
    pies_apoyo = pies0
    st = robot.get_state()
    medido.update(st["xb"], st["quat_b"], st["qa"])
    com, J_com = medido.com()
    vcom = J_com @ np.r_[st["vb"], st["wb"], st["dqa"]]
    pies = medido.feet()

    def cambiar_carga(frac):
        pos_caja, R_caja = almacen.pose_caja(c, caja)
        for m in (modelo, medido):
            m.quitar_carga()
            if frac > 0:
                m.poner_carga(frac * args.masa, pos_caja, R_caja, dims)

    if args.servo in ('interpolado', 'coordinado'):
        robot.activar_interpolacion_posicion(CONTROL_DT)
    if args.servo == 'coordinado':
        brazos.activar_interpolacion_referencia(CONTROL_DT)
    robot.marcar_inicio_tarea()
    for i_et, E in enumerate(etapas, start=1):
        print(f"[{i_et:2d}/{len(etapas)}] {E.get('titulo', 'Walk with the box')}")
        N = int(round(E["T"] / CONTROL_DT))
        ctx["T"] = E["T"]
        ctx["com_ini"] = modelo.com()[0]
        ctx["pelvis_ini"] = modelo.q[2]
        if E.get("caminar"):
            reloj = RelojMarcha(CONTROL_DT)
            robot.reloj_marcha = reloj
            com_abajo = modelo.com()[0]
            z_c = com_abajo[2] - 0.5 * (pies0["L"][0][2] + pies0["R"][0][2])
            mpc = MPCLIP(z_c, MPC_DT, MPC_N, q_z=Q_Z, q_v=Q_V, r=R_JERK)
            robot.controlador_mpc = mpc
            n_mpc = int(round(MPC_DT / CONTROL_DT))
            robot.controlador_mpc = mpc
            lip_x = np.array([com_des[0], 0.0, 0.0])
            lip_y = np.array([com_des[1], 0.0, 0.0])
            print(
                f"   LIP: z_c = {z_c:.3f} m (CoM of robot + box), omega = "
                f"{np.sqrt(G / z_c):.2f} 1/s"
            )
            for sgi in plan.segmentos:
                if sgi["tipo"] == "SS":
                    hud.huella(f"plan_{sgi['paso']}", rectangulo_pie(*sgi["destino"]), VIOLETA)
        else:
            pila(E.get("com_xyz", False), palmas=E.get("palmas", False))
            hud.texto(0, f"Phase 5 - {i_et}/{len(etapas)}: {E['titulo']}", E["color"], 1.5)
            hud.texto(1, E["texto"], vis.GRIS, 1.15)
        if E["nombre"] == "preparar":
            t_brazos.set_reference(modelo.qa[sup])
            t_mom.set_reference(modelo.qa[i_torso])
        if E["nombre"] == "dejar":
            ctx["psi"] = psi
            ctx["dz0"] = alt["dz"]
            fin = plan.segmentos[-1]["plan"]
            t_apoyo.set_support(["L", "R"], fin)
            pies_apoyo = fin
            ctx["O_B"] = 0.5 * (fin["L"][0] + fin["R"][0])
            ctx["psi_B"] = angulo_medio(yaw_de(fin["L"][1]), yaw_de(fin["R"][1])) - yaw_pies0
            ctx["com_B"] = ctx["O_B"][:2] + rz(ctx["psi_B"])[:2, :2] @ (com0[:2] - medio0[:2])
            # how far to go down: measured box height (it slips ~1 cm while walking) above the table
            ctx["baja"] = max(
                almacen.pose_caja(c, caja)[0][2] - (ALTURA_B + c_caja / 2) + 0.004, 0.0
            )
            print(f"   the box is {100*ctx['baja']:.1f} cm above table B: the CoM goes down that much")
        if E["nombre"] == "soltar":
            confirmar_apoyo_caja(c, caja, mesas[2])
            robot.t_suelta = robot.t_fisico
            tomada = False
            # the box is between the palms of the model: they open from there
            PL, PR = modelo.pose(PALM_FRAMES["L"])[0], modelo.pose(PALM_FRAMES["R"])[0]
            ctx["caja_B"] = 0.5 * (PL + PR)
            v = PR - PL
            ctx["psi_caja"] = float(np.arctan2(v[0], -v[1]))
            ctx["x_B"] = float(rz(ctx["psi_B"])[:2, 0] @ (ctx["caja_B"][:2] - ctx["O_B"][:2]))

        for k in iteraciones_fase(N, reloj if E.get("caminar") else None, plan):
            t0w = time.perf_counter()
            s = k / max(N - 1, 1)
            zmp_plan = np.full(2, np.nan)
            mpc_ms = np.nan
            codigo_apoyo = 0

            # ---------------------------------------------- load (ramps)
            if E.get("rampa_carga") and tomada:
                cambiar_carga(suave(s / RAMPA_CARGA))
                carga_activa = True
            if E.get("rampa_descarga") and carga_activa:
                frac = 1.0 - suave(min(s / RAMPA_CARGA, 1.0))
                cambiar_carga(frac)
                carga_activa = frac > 0

            # ---------------------------------------------- references
            if E.get("caminar"):
                tp = reloj.t
                i_seg = plan.indice_segmento(tp)
                if i_seg != i_seg_actual:
                    sg_ant, sg, i_seg_actual = sg, plan.segmentos[i_seg], i_seg
                    if sg_ant is not None and sg_ant["tipo"] == "SS":
                        aterrizaje(sg_ant, plan, modelo, hud, pisadas, medido=medido)
                    t_apoyo.set_support(sg["apoyo"], sg["plan"])
                    pies_apoyo = sg["plan"]
                    if sg["tipo"] == "SS":
                        t_libre.frame = t_ori_pie.frame = SOLE_FRAMES[sg["libre"]]
                        hud.huella("destino", rectangulo_pie(*sg["destino"]), VIOLETA, ancho=4)
                    pila(True, sg["tipo"] == "SS")
                    texto_segmento(sg, plan, hud, args)
                if sg["tipo"] == "SS":
                    codigo_apoyo = 1 if sg["apoyo"][0] == "L" else 2
                if k % n_mpc == 0:
                    delta = np.mean(
                        [sg["plan"][f][0][:2] - pies[f][0][:2] for f in sg["apoyo"]], axis=0
                    )
                    lip_x[:2] += BETA * (np.r_[com[0] + delta[0], vcom[0]] - lip_x[:2])
                    lip_y[:2] += BETA * (np.r_[com[1] + delta[1], vcom[1]] - lip_y[:2])
                    ts = tp + MPC_DT * np.arange(1, MPC_N + 1)
                    zr = np.array([plan.zmp_ref(x) for x in ts])
                    regiones = [plan.region(x) for x in ts]
                    if reloj.espera > 0:
                        regiones = [plan.region(tp)] * MPC_N
                        zr = np.tile(plan.zmp_ref(tp), (MPC_N, 1))
                    t_qp = time.perf_counter()
                    jerk = np.array(mpc.resolver(lip_x, lip_y, zr, np.zeros((MPC_N, 2)), regiones))
                    mpc_ms = 1000 * (time.perf_counter() - t_qp)
                    if "SOLVED" not in mpc.ultimo["status"].upper():
                        print(f"   MPC QP without a solution at t = {t_global:.2f} s")
                    predicciones.append((t_global, mpc.ultimo["zmp"].copy()))
                    hud.linea("prediccion", mpc.ultimo["zmp"], MORADO, ancho=3)
                lip_x = integrar_lip(lip_x, jerk[0], CONTROL_DT)
                lip_y = integrar_lip(lip_y, jerk[1], CONTROL_DT)
                com_des = np.r_[lip_x[0], lip_y[0], com_abajo[2]]
                dcom_des = np.r_[lip_x[1], lip_y[1], 0.0]
                zmp_plan = np.r_[lip_x[0] - z_c / G * lip_x[2], lip_y[0] - z_c / G * lip_y[2]]
                t_com_xyz.set_reference(com_des, dcom_des)
                if sg["tipo"] == "SS":
                    pos, vel, R_l, w_l = plan.pie_libre(tp, con_giro=True)
                    pos[2] -= reloj.bajada_busqueda
                    t_libre.set_reference(pos, vel)
                    t_ori_pie.set_reference(R_l, w_l)
                    ya, yb, wz = yaw_de(sg["plan"][sg["apoyo"][0]][1]), yaw_de(R_l), 0.5 * w_l[2]
                else:
                    ya, yb, wz = yaw_de(sg["plan"]["L"][1]), yaw_de(sg["plan"]["R"][1]), 0.0
                psi = angulo_medio(ya, yb) - yaw_pies0
                t_pelvis.set_reference(rz(psi) @ R_pelvis0, [0.0, 0.0, wz])
                # Transport frame: box fixed relative to the LIP CoM and the pelvis yaw
                c_des = caja_transporte(com_des, psi)
                d = rz(psi) @ np.r_[d_caja, 0.0]
                v_caja = np.r_[dcom_des[:2] + wz * np.array([-d[1], d[0]]), 0.0]
                P, Rp = palmas_de_caja(c_des, psi, apretado)
                t_palmas.set_reference(
                    np.r_[P["L"], P["R"]],
                    np.r_[
                        v_caja + wz * np.r_[-(P["L"] - c_des)[1], (P["L"] - c_des)[0], 0],
                        v_caja + wz * np.r_[-(P["R"] - c_des)[1], (P["R"] - c_des)[0], 0],
                    ],
                )
                t_ori.set_reference([Rp, Rp], np.r_[0, 0, wz, 0, 0, wz])
            else:
                r = E["ref"](s)
                r_sig = E["ref"](min(s + 1.0 / max(N - 1, 1), 1.0))
                if "caja" in r:
                    m = r.get("ancho", apretado)
                    P, Rp = palmas_de_caja(r["caja"], r["psi"], m)
                    P_sig = palmas_de_caja(
                        r_sig["caja"], r_sig["psi"], r_sig.get("ancho", apretado)
                    )[0]
                    R_l = {"L": Rp, "R": Rp}
                else:
                    P, R_l = r["palmas"]
                    P_sig = r_sig["palmas"][0]
                ref = np.r_[P["L"], P["R"]]
                t_palmas.set_reference(ref, (np.r_[P_sig["L"], P_sig["R"]] - ref) / CONTROL_DT)
                t_ori.set_reference([R_l["L"], R_l["R"]])
                c_des = r.get("caja") if not r.get("sin_caja") else None
                if len(r["com"]) == 3:
                    com_des = np.asarray(r["com"], float)
                    t_com_xyz.set_reference(com_des, r.get("dcom"))
                else:
                    com_des = np.r_[r["com"], com[2]]
                    t_com_xy.set_reference(np.asarray(r["com"], float))

            # ---------------------------------------------- HQP + reference model
            dq = ctrl.get_control(modelo)
            modelo.integrate(dq, CONTROL_DT)
            f_ap = n_apriete * E["fuerza"](s)
            brazos.referencia(modelo.qa, dq[6:], brazos.feedforward(medido, f_ap)[0])
            robot.set_joints_parcial(ip, modelo.qa[ip], dq[6:][ip])
            cop, fz_pie = simular(robot, brazos, N_SUBSTEPS)

            # ---------------------------------------------- measurement
            st = robot.get_state()
            medido.update(st["xb"], st["quat_b"], st["qa"])
            com, J_com = medido.com()
            vcom = J_com @ np.r_[st["vb"], st["wb"], st["dqa"]]
            pies = medido.feet()
            pos_caja, R_caja = almacen.pose_caja(c, caja)
            fp = almacen.fuerzas_palmas(c, robot.body_id, caja, ids_mano)
            rpy = np.array(p.getEulerFromQuaternion(st["quat_b"].tolist()))
            apoyo_plan = sg["apoyo"] if (E.get("caminar")) else ["L", "R"]
            en_piso = list(robot.contactos)
            poligono = medido.support_polygon(en_piso) if en_piso else np.empty((0, 2))
            m_cop = margen_en_poligono(cop, poligono) if cop is not None else np.nan
            # Box slip in the hands: box in the palm frame
            pl, pr = medido.pose(PALM_FRAMES["L"]), medido.pose(PALM_FRAMES["R"])[0]
            rel = pl[1].T @ (pos_caja - 0.5 * (pl[0] + pr))
            if tomada and rel0 is None and E["nombre"] == "levantar":
                rel0 = rel
            desliz = np.linalg.norm(rel - rel0) if (rel0 is not None and tomada) else np.nan
            malos = [
                (nombre_link[ct[3]], "table " + "AABB"[i_m])
                for i_m, mz in enumerate(mesas)
                for ct in p.getContactPoints(bodyA=robot.body_id, bodyB=mz, physicsClientId=c)
            ]
            malos += [
                (nombre_link[ct[3]], "box")
                for ct in p.getContactPoints(bodyA=robot.body_id, bodyB=caja, physicsClientId=c)
                if ct[3] not in ids_mano_todos or E["nombre"] in FASES_SIN_CAJA
            ]
            for clave in set(malos):
                if clave not in contactos_malos:
                    print(f"   ! unwanted contact t={t_global:.2f} s: {clave[0]} with {clave[1]}")
                contactos_malos[clave] = contactos_malos.get(clave, 0) + 1

            log["t"].append(t_global)
            log["etapa"].append(i_et)
            log["apoyo"].append(codigo_apoyo)
            log["com"].append(com)
            log["com_des"].append(com_des)
            log["cop"].append(cop if cop is not None else [np.nan, np.nan])
            log["zmp_plan"].append(zmp_plan)
            log["caja"].append(pos_caja)
            log["caja_des"].append(c_des if c_des is not None else [np.nan] * 3)
            log["desliz"].append(desliz)
            log["fn_L"].append(fp["L"][0])
            log["fn_R"].append(fp["R"][0])
            log["fz_L"].append(fz_pie["L"])
            log["fz_R"].append(fz_pie["R"])
            log["margen_CoP"].append(m_cop)
            log["error_soporte"].append(
                max(np.linalg.norm(pies[f][0] - pies_apoyo[f][0]) for f in apoyo_plan)
            )
            log["error_CoM"].append(np.linalg.norm(com[:2] - com_des[:2]))
            log["tau_rel"].append(np.abs(st["tau"]) / robot.tau_max)
            log["yaw"].append(rpy[2])
            log["yaw_caja"].append(yaw_de(R_caja))
            log["masa_modelo"].append(medido.masa_carga)
            log["n_malos"].append(len(malos))
            log["mpc_ms"].append(mpc_ms)
            log["xy_L"].append(pies["L"][0][:2])
            log["xy_R"].append(pies["R"][0][:2])
            log["qa_ref"].append(modelo.qa.copy())
            log["qa_med"].append(st["qa"].copy())
            log["pelvis_z"].append(st["xb"][2])
            log["roll"].append(rpy[0])
            log["pitch"].append(rpy[1])
            for f in "LR":
                log["z_" + f].append(pies[f][0][2])
                log["zm_" + f].append(modelo.pose(SOLE_FRAMES[f])[0][2])
                Rm = modelo.pose(SOLE_FRAMES[f])[1]
                # foot tilt: (roll, pitch) of the sole in its own frame
                log["inc_" + f].append(np.rad2deg(pin.rpy.matrixToRpy(pies[f][1])[:2]))
                log["incm_" + f].append(np.rad2deg(pin.rpy.matrixToRpy(Rm)[:2]))
            for n in TAREAS:
                log["w_" + n].append(ctrl.report[n]["norma_w"] if n in ctrl.report else np.nan)
            t_global += CONTROL_DT
            if E.get("caminar"):
                reloj.avanzar(plan, robot.contactos)

            # ---------------------------------------------- PyBullet
            robot.dibujar_soporte(poligono, com)
            hud.marcadores(com, com_des, cop)
            if E.get("caminar"):
                hud.punto("zmp", zmp_plan, MORADO)
            if k % 5 == 0:
                hud.traza("caja", pos_caja, vis.NARANJA, min_dist=0.01, ancho=4, max_seg=40)
                hud.traza("com", [com[0], com[1], 0.003], vis.ROJO, ancho=1)
            if k % 10 == 0:
                hud.refrescar()
                hud.texto(
                    2,
                    f"t = {t_global:4.1f} s   box z = {pos_caja[2]:.3f} m   grip "
                    f"L/R = {fp['L'][0]:.0f} / {fp['R'][0]:.0f} N (minimum {n_min:.0f} N)"
                    + (
                        f"   slip in the hands = {1000*desliz:.1f} mm"
                        if np.isfinite(desliz)
                        else ""
                    ),
                    vis.AZUL,
                    1.1,
                )
                hud.texto(
                    3,
                    f"Balance: CoP margin = {100*m_cop:.1f} cm   CoM error = "
                    f"{100*log['error_CoM'][-1]:.1f} cm   mass in the model = "
                    f"{medido.masa_carga:.1f} kg",
                    vis.VERDE if m_cop > 0.005 else vis.NARANJA,
                    1.1,
                )
                hud.texto(
                    4,
                    "HQP: " + "  >  ".join(f"{i+1}) {n}" for i, n in enumerate(ctrl.task_names())),
                    vis.GRIS,
                    1.0,
                )
                if gui:
                    hud.seguir([com[0], com[1], 0.7])

            if st["xb"][2] < 0.55 or np.any(np.abs(rpy[:2]) > np.deg2rad(40)):
                print(f"Possible fall at t = {t_global:.2f} s! The sequence stops.")
                hud.texto(0, "FALL DETECTED", vis.ROJO, 1.6)
                caido = True
                break
            if tomada and E["nombre"] != "apretar" and pos_caja[2] < 0.8:
                print(f"The box fell from the hands at t = {t_global:.2f} s!")
                caja_caida = caido = True
                break
            if gui:
                time.sleep(max(0.0, CONTROL_DT - (time.perf_counter() - t0w)))
            if (
                E.get("caminar")
                and sg["tipo"] == "SS"
                and abs(tp - 0.5 * (sg["t0"] + sg["t1"])) < CONTROL_DT / 2
                and sg["paso"] in (2, 6, 10, 14)
            ):
                capturas.append((f"step {sg['paso']}  t={t_global:.1f} s", captura(c, com, gui)))
        if caido:
            break
        if E.get("tomar"):
            confirmar_agarre(c, robot.body_id, caja, ids_mano, args.masa, mu)
            robot.t_agarre = robot.t_fisico
            tomada = True
            fp = almacen.fuerzas_palmas(c, robot.body_id, caja, ids_mano)
            print(
                f"   Box held: normal force L = {fp['L'][0]:.1f} N, R = {fp['R'][0]:.1f} N "
                f"(minimum {n_min:.1f} N)"
            )
        if E["nombre"] in ("levantar", "caminar", "dejar", "final", "acercar"):
            capturas.append((f"{E['nombre']}  t={t_global:.1f} s", captura(c, com, gui)))

    # ------------------------------------------------------------ results
    for k in log:
        log[k] = np.asarray(log[k], dtype=float)
    os.makedirs(CARPETA_RES, exist_ok=True)
    np.savez_compressed(
        os.path.join(CARPETA_RES, f"fase5_log{args.sufijo}.npz"),
        motor_names=robot.motor_names,
        **log,
    )
    pos_f, R_f = almacen.pose_caja(c, caja)
    final = dict(
        pos=pos_f,
        err=np.linalg.norm(pos_f - c_meta),
        err_yaw=np.rad2deg(
            abs(np.arctan2(np.sin(yaw_de(R_f) - yaw_fin_plan), np.cos(yaw_de(R_f) - yaw_fin_plan)))
        ),
        incl=np.rad2deg(np.arccos(np.clip(R_f[2, 2], -1, 1))),
        sobre_mesa=pos_f[2] > ALTURA_B,
    )
    entrega = evaluar_entrega(robot, caja, mesas[2], c_meta, yaw_fin_plan)
    final["ok"] = not caido and entrega["ok"]
    final["sobre_mesa"] = entrega["contacto"]
    guardar_evaluacion(
        robot,
        CARPETA_RES,
        "fase5" + args.sufijo,
        log,
        tarea_completada=final["ok"],
        fallos_mpc=mpc.fallos if mpc else 0,
        fallos_hqp=getattr(ctrl, "fallos", 0),
        contactos_no_deseados=sum(contactos_malos.values()),
        agarre="friccion",
        entrega=entrega,
        parametros=vars(args),
    )
    imprimir_resumen(
        log,
        etapas,
        final,
        mpc,
        ctrl,
        pisadas,
        n_min,
        contactos_malos,
        robot.motor_names,
        medio0,
        medio_fin,
    )
    geo = dict(
        mesas=[
            esquinas_mesa(medio0, BORDE_A, 0.0),
            esquinas_mesa(medio_fin, args.borde_b, yaw_fin_plan),
        ],
        pies0=pies0,
        c_meta=c_meta,
        c_rec=c_rec,
        yaw_meta=yaw_fin_plan,
    )
    rutas = graficas(log, etapas, pisadas, capturas, geo, n_min, args.sufijo, mostrar=gui)
    print("Plots saved in:", CARPETA_RES)
    for r in rutas:
        print("   ", os.path.basename(r))
    if gui:
        import matplotlib.pyplot as plt

        print("\nClose the plot windows and then the PyBullet window to finish.")
        plt.show()
        try:
            while p.isConnected(c):
                st = robot.get_state()
                medido.update(st["xb"], st["quat_b"], st["qa"])
                brazos.referencia(modelo.qa, np.zeros(len(qa0)), brazos.feedforward(medido, 0.0)[0])
                robot.set_joints_parcial(ip, modelo.qa[ip])
                simular(robot, brazos, N_SUBSTEPS)
                hud.refrescar()
                time.sleep(CONTROL_DT)
        except p.error:
            pass
    robot.close()
    return int(not final["ok"])


def captura(client, com, gui):
    return vis.capturar(
        client,
        objetivo=(com[0], com[1], 0.75),
        distancia=2.6,
        yaw=200,
        pitch=-22,
        ancho=360,
        alto=300,
        gui=gui,
    )


def aterrizaje(sg, plan, modelo, hud, pisadas, medido=None):
    """Record the end of the planned swing; the contact is confirmed separately."""
    f = sg["libre"]
    pose = modelo.pose(SOLE_FRAMES[f])
    # The planned footstep is kept, not the integrated pose.
    pisadas.append(
        dict(
            pie=f,
            paso=sg["paso"],
            pose=medido.pose(SOLE_FRAMES[f]) if medido else pose,
            pose_ref=pose,
            destino=sg["destino"],
        )
    )
    hud.borrar_huella("destino")
    hud.borrar_huella(f"plan_{sg['paso']}")
    hud.huella(f"pisada_{sg['paso']}", rectangulo_pie(*pose), COLOR_PIE[f], ancho=3)


def texto_segmento(sg, plan, hud, args):
    n = plan.n_pasos
    if sg["tipo"] == "SS":
        f, s = sg["libre"], sg["apoyo"][0]
        giro = np.rad2deg(yaw_de(sg["destino"][1]) - yaw_de(sg["plan"][f][1]))
        mov = (
            f"turns {giro:+.0f} degrees"
            if abs(giro) > 0.5
            else f"advances {100*np.linalg.norm(sg['destino'][0][:2]-sg['plan'][f][0][:2]):.0f} cm"
        )
        titulo = f"Step {sg['paso']}/{n} with the box: single support on the {NOMBRE_PIE[s]} foot"
        texto = (
            f"The {NOMBRE_PIE[f]} foot {mov}; the box is fixed relative to the LIP CoM "
            "and the pelvis yaw"
        )
        color = COLOR_PIE[s]
    else:
        titulo = (
            f"Step {sg['paso']}/{n}: double support"
            if 0 < sg["paso"] < n
            else (
                "Start of the walk with the box"
                if sg["paso"] == 0
                else "Last double support: the MPC stops the CoM in front of table B"
            )
        )
        texto = "The ZMP moves from one foot to the other (LIP + MPC, class 07)"
        color = vis.GRIS
    hud.texto(0, "Phase 5 - " + titulo, color, 1.5)
    hud.texto(1, texto, vis.GRIS, 1.15)


# ============================================================================
# Summary and plots
# ============================================================================
def imprimir_resumen(
    log, etapas, final, mpc, ctrl, pisadas, n_min, malos, nombres, medio0, medio_fin
):
    nombres_et = [E["nombre"] for E in etapas]
    et = log["etapa"].astype(int)

    def en(*ns):
        return np.isin(et, [nombres_et.index(n) + 1 for n in ns])

    cam = en("caminar")
    llevando = en("levantar", "preparar", "caminar", "dejar")
    simple = log["apoyo"] > 0
    print("\n" + "=" * 72)
    print("RESULTS - Phase 5: pick up the box, turn, walk and put it on table B")
    print("=" * 72)
    print(f"Full cycle (no fall, box on table B)    : {'yes' if final['ok'] else 'NO'}")
    print(
        f"Final box: position error {100*final['err']:.1f} cm, yaw {final['err_yaw']:.1f}°, "
        f"tilt {final['incl']:.1f}°  (on the table: {'yes' if final['sobre_mesa'] else 'no'})"
    )
    t_et = {n: CONTROL_DT * (et == i + 1).sum() for i, n in enumerate(nombres_et)}
    print(
        f"Times: pick up {t_et['inicio']+t_et['acercar']+t_et['apretar']+t_et['levantar']:.1f} s"
        f", prepare {t_et['preparar']:.1f} s, walk {t_et['caminar']:.1f} s, place "
        f"{sum(t_et[n] for n in nombres_et[6:]):.1f} s, total {log['t'][-1]:.1f} s"
    )
    if cam.any():
        d = np.linalg.norm(log["com"][cam][-1, :2] - log["com"][cam][0, :2])
        print(
            f"Steps / CoM path / final yaw            : {len(pisadas)} / {100*d:.0f} cm / "
            f"{np.rad2deg(log['yaw'][-1]):.1f}°"
        )
    print(
        f"MPC QP: mean time / failures : {np.nanmean(log['mpc_ms']):.1f} ms / "
        f"{mpc.fallos if mpc else '-'}"
    )
    print("-- Box --")
    print(
        f"Min grip while carrying (L / R)         : {np.nanmin(log['fn_L'][llevando]):.0f} / "
        f"{np.nanmin(log['fn_R'][llevando]):.0f} N  (N_min = {n_min:.1f} N)"
    )
    print(
        f"Max box slip in the hands               : {1000*np.nanmax(log['desliz']):.1f} mm "
        f"(walking: {1000*np.nanmax(np.where(cam, log['desliz'], np.nan)):.1f} mm)"
    )
    e_caja = np.linalg.norm(log["caja"] - log["caja_des"], axis=1)
    print(
        f"Max box vs reference error (carrying)   : {100*np.nanmax(e_caja[llevando]):.1f} cm"
        f"   (walking: {100*np.nanmax(e_caja[cam]):.1f} cm)"
    )
    print("-- Balance --")
    m_cop = log["margen_CoP"]
    print(
        f"Min UNFILTERED CoP margin (all/single)  : {100*np.nanmin(m_cop):.2f} / "
        f"{100*np.nanmin(m_cop[simple]) if simple.any() else np.nan:.2f} cm"
    )
    print(
        f"Max CoM xy error (standing / walking)   : {100*log['error_CoM'][~cam].max():.2f} / "
        f"{100*log['error_CoM'][cam].max() if cam.any() else np.nan:.2f} cm"
    )
    print(f"Max stance foot error                   : {1000*log['error_soporte'].max():.1f} mm")
    print("-- Joints --")
    filt = gr.filtrar(log["tau_rel"], int(round(0.1 / CONTROL_DT)))
    sat = (log["tau_rel"] > 0.95).any(axis=1)
    print(
        f"Torque > 95% of the limit during {100*sat.mean():.1f}% of the time "
        f"(walking {100*sat[cam].mean() if cam.any() else 0:.1f}%)"
    )
    print("   joint                      inst. peak / 0.1 s mean / time > 95%")
    for j in np.argsort(-filt.max(0))[:6]:
        print(
            f"   {nombres[j]:26s} {100*log['tau_rel'][:, j].max():5.0f}% / "
            f"{100*filt[:, j].max():5.0f}% / {100*(log['tau_rel'][:, j] > 0.95).mean():4.1f}%"
        )
    print(
        f"Unwanted contacts                       : "
        f"{', '.join(f'{a} with {b} ({n})' for (a, b), n in malos.items()) or 'none'}"
    )
    print(f"HQP numerical failures                  : {getattr(ctrl, 'fallos', 0)}")
    print("=" * 72)


def graficas(log, etapas, pisadas, capturas, geo, n_min, sufijo, mostrar):
    plt = gr.preparar_matplotlib(mostrar)
    t = log["t"]
    et = log["etapa"].astype(int)
    nombres_et = [E["nombre"] for E in etapas]
    rutas = []
    C = gr.COLORES

    # ---- 1. Top view
    fig, ax = plt.subplots(figsize=(8.5, 8))
    for i, (esq, nom, col) in enumerate(
        zip(geo["mesas"], ("table A", "table B"), ("#c9a27e", "#8fb0d0"))
    ):
        ax.fill(*gr.rectangulo_cerrado(esq).T, color=col, alpha=0.5, label=nom)
        ax.text(*esq.mean(0), nom, ha="center", va="center", fontsize=10)
    for f in "LR":
        ax.plot(*gr.rectangulo_cerrado(rectangulo_pie(*geo["pies0"][f])).T, color="0.5", lw=1)
    for d in pisadas:
        col = C["pie_" + d["pie"]]
        ax.fill(*gr.rectangulo_cerrado(rectangulo_pie(*d["pose"])).T, color=col, alpha=0.25)
        ax.plot(*gr.rectangulo_cerrado(rectangulo_pie(*d["pose"])).T, color=col, lw=1)
    ax.plot(
        log["zmp_plan"][:, 0],
        log["zmp_plan"][:, 1],
        color="tab:purple",
        lw=1,
        label="planned ZMP (MPC)",
    )
    ax.plot(log["com"][:, 0], log["com"][:, 1], color=C["com"], lw=1.5, label="measured CoM")
    ax.plot(
        log["caja"][:, 0], log["caja"][:, 1], color="tab:orange", lw=2.5, label="box center"
    )
    a, b = almacen.DIMS_CAJA[:2]
    for cc, yaw, ls, lab in (
        (geo["c_rec"], 0.0, "--", "initial box"),
        (geo["c_meta"], geo["yaw_meta"], ":", "box: target"),
        (log["caja"][-1], log["yaw_caja"][-1], "-", "final box"),
    ):
        R = rz(yaw)[:2, :2]
        esq = cc[:2] + np.array([[-a, -b], [a, -b], [a, b], [-a, b]]) / 2 @ R.T
        ax.plot(*gr.rectangulo_cerrado(esq).T, color="tab:brown", ls=ls, lw=1.5, label=lab)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Top view: pick up at A, turn in place, walk and put down at B")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    rutas.append(gr.guardar(fig, CARPETA_RES, f"fase5_1_vista_superior{sufijo}.png"))

    # ---- 2. Time series
    fig, axs = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
    desc = ["start", "approach", "grip", "lift", "prepare", "walk", "place", "release", "retreat", "return", "end"]
    for i, axx in enumerate(axs):
        gr.sombrear_fases(axx, t, et, etiquetas=(i == 0))
        gr.sombrear_apoyo(axx, t, log["apoyo"])
    axs[0].plot(t, log["caja"][:, 2], color="tab:orange", label="box z (measured)")
    axs[0].plot(t, log["caja_des"][:, 2], "k--", lw=1, label="box z (desired)")
    axs[0].axhline(
        1.0 + almacen.DIMS_CAJA[2] / 2, color="0.5", ls=":", lw=1, label="box resting on a table"
    )
    axs[0].set_ylabel("height [m]")
    axs[0].legend(loc="lower right", ncol=3)
    axs[0].set_title("Box: height, grip and slip in the hands")
    axs[1].plot(t, gr.filtrar(log["fn_L"], 5), color=C["pie_L"], label="left palm")
    axs[1].plot(t, gr.filtrar(log["fn_R"], 5), color=C["pie_R"], label="right palm")
    axs[1].axhline(n_min, color="r", ls="--", lw=1, label=f"N_min = {n_min:.0f} N")
    axs[1].set_ylabel("normal force [N]")
    axs[1].legend(loc="upper right", ncol=3)
    axs[2].plot(t, 1000 * log["desliz"], color="tab:brown")
    axs[2].set_ylabel("box relative to\nthe palms [mm]")
    axs[3].plot(
        t, 100 * log["margen_CoP"], color=C["cop"], lw=0.5, alpha=0.4, label="raw CoP margin"
    )
    axs[3].plot(
        t, 100 * gr.filtrar(log["margen_CoP"]), color=C["cop"], label="CoP margin (display only)"
    )
    axs[3].plot(t, 100 * log["error_CoM"], color=C["com"], label="CoM xy error")
    axs[3].axhline(0, color="k", lw=0.8)
    axs[3].set_ylabel("[cm]")
    axs[3].set_xlabel("t [s]")
    axs[3].legend(loc="upper right", ncol=2)
    fig.text(
        0.5,
        0.005,
        "Stages: " + "   ".join(f"{i+1}) {d}" for i, d in enumerate(desc)),
        ha="center",
        fontsize=9,
    )
    rutas.append(gr.guardar(fig, CARPETA_RES, f"fase5_2_caja_balance{sufijo}.png"))

    # ---- 3. Torques
    fig, ax = plt.subplots(figsize=(12, 4.5))
    gr.sombrear_fases(ax, t, et, etiquetas=True)
    crudo = log["tau_rel"]
    for j in np.argsort(-crudo.max(0))[:6]:
        ax.plot(t, 100 * crudo[:, j], lw=0.8, label=NOMBRES_MOTOR[j])
    ax.axhline(100, color="r", ls="--", lw=1)
    ax.set_ylabel("|torque| / limit [%] unfiltered")
    ax.set_xlabel("t [s]")
    ax.set_title("The 6 most loaded · 100 Hz log; 500 Hz data in the common diagnostics")
    ax.legend(loc="upper left", ncol=3)
    rutas.append(gr.guardar(fig, CARPETA_RES, f"fase5_3_torques{sufijo}.png"))

    # ---- 4. Snapshots
    if capturas:
        n = len(capturas)
        cols = 4
        filas = int(np.ceil(n / cols))
        fig, axs = plt.subplots(filas, cols, figsize=(4 * cols, 3.4 * filas))
        for axx in np.ravel(axs):
            axx.axis("off")
        for axx, (tit, img) in zip(np.ravel(axs), capturas):
            axx.imshow(img)
            axx.set_title(tit, fontsize=9)
        fig.suptitle("Phase 5: pick up the box, turn, walk and put it on table B")
        rutas.append(gr.guardar(fig, CARPETA_RES, f"fase5_4_capturas{sufijo}.png"))
    if not mostrar:
        plt.close("all")
    return rutas


NOMBRES_MOTOR = []

if __name__ == "__main__":
    raise SystemExit(ejecutar(main))
