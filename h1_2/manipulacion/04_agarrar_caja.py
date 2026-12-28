"""
Phase 3 (H1-2): pick up a box with both hands and move it to another table (standing).

The box (3 kg) is on a 1.00 m table in front of the robot and must be left on an equal one
to its right. The robot does not walk: it squats, presses the box between the palms, lifts
it, turns the waist and puts it down. The box is held only by friction (no fingers or fixed
joints).

Theory (same as Phase 2):
  - Class 06: hierarchical kinematic control with HQP (ProxQP).
  - Class 07: CoM, CoP and support polygon as balance measures.
  - Friction grasp: 2 mu N >= m g with the box at rest. It ignores the rotation and
    acceleration of the box, so the grip is stronger than that.
  - Known load: once the box is held, its mass and inertia are added to the Pinocchio model
    (at the wrists). The CoM task then controls the CoM of robot + box and the robot leans
    back to compensate.
  - Arms in torque control (humanoide/brazos.py): tau = g(q) + Kp e + Kd de + J^T f. A
    position servo does not regulate force directly; J^T f adds a nominal force
    N = factor * N_min (factor 2 by default), without force feedback.

Task hierarchy (highest to lowest priority):
  1) Feet (6D x 2) > 2) CoM xy > 3) Palms (position, 2 x 3D) >
  4) Palms (orientation) > 5) Pelvis (orientation) > 6) Posture

Usage (pibot environment, from this folder):
  python 04_agarrar_caja.py                       # with window
  python 04_agarrar_caja.py --sin-gui
  python 04_agarrar_caja.py --masa 5              # heavier box
  python 04_agarrar_caja.py --apriete 1.2         # grip with only 1.2 N_min
  python 04_agarrar_caja.py --sin-carga-en-modelo # comparison: the model ignores the box
  python 04_agarrar_caja.py --agarre restriccion  # ideal grasp (fixed joint), as a backup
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
from humanoide.config import (
    CARPETA_PROYECTO,
    BASE_FRAME,
    SOLE_FRAMES,
    PALM_FRAMES,
    PALM_LINKS,
    GRIP_LINKS,
)
from humanoide.control import Task, Controlador
from humanoide.brazos import ControlBrazos
from humanoide.modelo import margen_en_poligono, rectangulo_pie
from humanoide import almacen
from humanoide import visual as vis
from humanoide import graficas as gr

np.set_printoptions(precision=4, suppress=True)

SIM_DT = 0.002
CONTROL_DT = 0.01
N_SUBSTEPS = int(round(CONTROL_DT / SIM_DT))

# Task gains
K_PIES, K_COM, K_PALMAS, K_ORI, K_PELVIS, K_POSTURA = 5.0, 10.0, 5.0, 3.0, 2.0, 1.0
# Outer balance loop (integral of the CoM error). It is off here: with the box, KI = 2
# makes the robot oscillate and fall when turning. It can be tested with --ki.
KI_COM, CORR_MAX = 0.0, 0.03

# Workstation
X_CAJA = 0.38  # distance from the robot axis to the box center when picking it up [m]
BORDE_MESA = 0.26  # distance from the robot axis to the edge of the pickup table
X_ENTREGA = 0.40  # distance to the box center when putting it down [m]
BORDE_ENTREGA = 0.36  # edge of the delivery table. At 0.26 m the right elbow
# hit it when squatting to pick up the box.
INCL_PALMA = 0.0  # forearm tilt (rotation about the palm normal;
# the gripping face stays vertical). With 0.5 rad the elbows
# go up and the arms touch the edge of the box.
ALTURA_RECOGER = 1.00  # pickup table (front). With 0.90 m the pelvis goes down to
# 0.76 m, the knees reach 300 Nm and the feet slide
# 15 mm; with 1.00 m: pelvis at 0.82 m and ~5 mm of slip.
ALTURA_ENTREGAR = 1.00  # delivery table (right). With 1.05 m the wrists brush
# the box when they move away.
YAW_ENTREGAR = np.deg2rad(-80)
HOLGURA = 0.05  # distance from each palm to the box before gripping [m]
APRIETE = 0.003  # the reference of each palm goes 3 mm into the box [m]
# (the grip force comes from J^T f, not from this value)
ELEVACION = 0.06  # extra height to carry the box over the delivery table [m]
# "Guard" pose to turn back after releasing the box: hands high and near the chest,
# forearms almost vertical. The whole arm is then closer to the robot axis (< 0.27 m)
# than the box face (0.28 m) and the turn cannot touch it. Tested:
#  - moving back at the same height with the hands apart: the right arm sweeps an arc
#    of radius ~0.28 m and pushes the box;
#  - going up over the box with horizontal forearms: pelvis tilted 34° (unreachable).
R_GUARDIA, Z_GUARDIA, INCL_GUARDIA = 0.18, 1.28, -1.2
MEDIO_ANCHO_GUARDIA = 0.13  # palms closer together in guard: elbows next to the trunk
RAMPA_CARGA = 0.4  # fraction of "levantar" in which the mass enters the model
BUSQUEDA_ENTREGA_S = 2.0  # bounded wait to transfer the weight to the table
VELOCIDAD_ENTREGA = 0.005  # reference descent during the search [m/s]
DESCENSO_ENTREGA_MAX = 0.01  # search limit [m]; it does not move the box directly

TAREAS = ("Feet", "CoM", "Palms", "Orientation", "Pelvis", "Posture")
CAMARA = dict(objetivo=(0.15, -0.15, 0.8), distancia=2.6, yaw=225, pitch=-25)
# Phases in which the hands must not touch the box (before the grip and after the release)
FASES_SIN_CAJA = ("inicio", "acercar", "retirar", "regresar", "volver", "final")
CAMARA_GUI = (2.6, 225, -25, [0.15, -0.15, 0.8])
CARPETA_RES = os.path.join(CARPETA_PROYECTO, "resultados")


def rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def suave(s):
    """Quintic profile h(s) (zero velocity and acceleration at both ends)."""
    s = float(np.clip(s, 0.0, 1.0))
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def interp_rot(R0, R1, h):
    """Geodesic interpolation of rotations: R0 exp(h log(R0^T R1))."""
    return R0 @ pin.exp3(h * pin.log3(R0.T @ R1))


# ============================================================================
# References: each phase gives, for s in [0, 1], the desired positions of both palms,
# their orientation and the desired pose of the box (if it is held).
# ============================================================================
def ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def palmas_de_caja(c, yaw, medio_ancho, incl=INCL_PALMA):
    """
    Palms on each side of a box with center c and orientation yaw. Desired palm orientation:
    Rz(yaw) Ry(incl), i.e. the palm normal (y axis) parallel to the y axis of the box; incl > 0
    tilts the forearm down, < 0 up.
    """
    R = rz(yaw)
    return ({"L": c + R @ [0, medio_ancho, 0], "R": c + R @ [0, -medio_ancho, 0]}, R @ ry(incl))


def construir_fases(palmas0, R_palmas0, dims):
    a, b, c_alto = dims
    libre, apretado = b / 2 + HOLGURA, b / 2 - APRIETE
    c_rec = np.array([X_CAJA, 0.0, ALTURA_RECOGER + c_alto / 2])
    z_ent = ALTURA_ENTREGAR + c_alto / 2
    c_arriba = np.r_[X_CAJA, 0.0, z_ent + ELEVACION]
    ajuste_entrega = {'dz': 0.0}

    def en_arco(yaw, z, r=X_CAJA):
        return np.r_[r * np.cos(yaw), r * np.sin(yaw), z]

    F = []

    def fase(nombre, etiqueta, titulo, texto, color, T, ref, fuerza=lambda s: 0.0, **extra):
        # fuerza(s): fraction of the nominal grip force in the phase
        F.append(
            dict(
                nombre=nombre,
                etiqueta=etiqueta,
                titulo=titulo,
                texto=texto,
                color=color,
                T=T,
                ref=ref,
                fuerza=fuerza,
                **extra,
            )
        )

    def lleno(s):
        return 1.0

    # ref(s) -> (palms {"L","R"}, R_palms {"L","R"}, centro_caja_des or None, yaw_des)
    def quieto(s):
        return palmas0, R_palmas0, None, None

    def acercar(s):
        h = suave(s)
        destino, R1 = palmas_de_caja(c_rec, 0.0, libre)
        return (
            {k: (1 - h) * palmas0[k] + h * destino[k] for k in "LR"},
            {k: interp_rot(R_palmas0[k], R1, h) for k in "LR"},
            None,
            None,
        )

    def apretar(s):
        m = (1 - suave(s)) * libre + suave(s) * apretado
        P, R = palmas_de_caja(c_rec, 0.0, m)
        return P, {"L": R, "R": R}, c_rec, 0.0

    def levantar(s):
        c = (1 - suave(s)) * c_rec + suave(s) * c_arriba
        P, R = palmas_de_caja(c, 0.0, apretado)
        return P, {"L": R, "R": R}, c, 0.0

    def girar(s):
        yaw = suave(s) * YAW_ENTREGAR
        c = en_arco(yaw, c_arriba[2], (1 - suave(s)) * X_CAJA + suave(s) * X_ENTREGA)
        P, R = palmas_de_caja(c, yaw, apretado)
        return P, {"L": R, "R": R}, c, yaw

    def bajar(s):
        z = (1 - suave(s)) * c_arriba[2] + suave(s) * (z_ent + 0.003 - ajuste_entrega['dz'])
        c = en_arco(YAW_ENTREGAR, z, X_ENTREGA)
        P, R = palmas_de_caja(c, YAW_ENTREGAR, apretado)
        return P, {"L": R, "R": R}, c, YAW_ENTREGAR

    def soltar(s):
        m = (1 - suave(s)) * apretado + suave(s) * libre
        c = en_arco(YAW_ENTREGAR, z_ent + 0.003 - ajuste_entrega['dz'], X_ENTREGA)
        P, R = palmas_de_caja(c, YAW_ENTREGAR, m)
        return P, {"L": R, "R": R}, None, None

    def retirar(s):
        # from next to the box (open palms, outside its sides) to the guard pose
        h = suave(s)
        r = (1 - h) * X_ENTREGA + h * R_GUARDIA
        z = (1 - h) * (z_ent + 0.003 - ajuste_entrega['dz']) + h * Z_GUARDIA
        incl = (1 - h) * INCL_PALMA + h * INCL_GUARDIA
        a = (1 - h) * libre + h * MEDIO_ANCHO_GUARDIA
        P, R = palmas_de_caja(en_arco(YAW_ENTREGAR, z, r), YAW_ENTREGAR, a, incl)
        return P, {"L": R, "R": R}, None, None

    def regresar(s):
        # turns back to the front in guard (the arm does not reach the box)
        yaw = (1 - suave(s)) * YAW_ENTREGAR
        P, R = palmas_de_caja(
            en_arco(yaw, Z_GUARDIA, R_GUARDIA), yaw, MEDIO_ANCHO_GUARDIA, INCL_GUARDIA
        )
        return P, {"L": R, "R": R}, None, None

    P_frente, R_frente = palmas_de_caja(
        en_arco(0.0, Z_GUARDIA, R_GUARDIA), 0.0, MEDIO_ANCHO_GUARDIA, INCL_GUARDIA
    )

    def volver(s):
        # back to the initial palm pose (smooth interpolation, no jumps)
        h = suave(s)
        return (
            {k: (1 - h) * P_frente[k] + h * palmas0[k] for k in "LR"},
            {k: interp_rot(R_frente, R_palmas0[k], h) for k in "LR"},
            None,
            None,
        )

    AZ, NA, MO, GR, VE = vis.AZUL, vis.NARANJA, [0.55, 0.1, 0.7], vis.GRIS, vis.VERDE
    fase(
        "inicio",
        "start",
        "Start: standing in front of the pickup table",
        f"Cardboard box on the table ({ALTURA_RECOGER:.2f} m); the HQP holds the posture",
        GR,
        1.0,
        quieto,
    )
    fase(
        "acercar",
        "approach",
        "Move the hands to the sides of the box",
        f"Task 3 (palms) lowers the hands to {100*HOLGURA:.0f} cm from the box: the robot "
        "squats by itself",
        AZ,
        3.5,
        acercar,
    )
    fase(
        "apretar",
        "grip",
        "Press the box between the palms",
        "The palms touch the box and the grip force J^T f rises to N",
        NA,
        1.5,
        apretar,
        fuerza=suave,
        tomar_al_final=True,
    )
    fase(
        "levantar",
        "lift",
        "Lift the box",
        "Only friction holds the box; its mass enters the model as a ramp",
        NA,
        2.0,
        levantar,
        fuerza=lleno,
        rampa_carga=True,
    )
    fase(
        "girar",
        "turn",
        f"Turn {abs(np.rad2deg(YAW_ENTREGAR)):.0f} degrees towards the " "delivery table",
        "The waist turns; the CoM (robot + box) stays fixed",
        MO,
        3.0,
        girar,
        fuerza=lleno,
    )
    fase(
        "bajar",
        "lower",
        f"Lower the box onto the delivery table ({ALTURA_ENTREGAR:.2f} m)",
        "The box is placed gently on the table",
        MO,
        2.0,
        bajar,
        fuerza=lleno,
        ajuste_entrega=ajuste_entrega,
    )
    fase(
        "soltar",
        "release",
        "Release: open the palms",
        "The box leaves the model as a ramp and the grip force goes down to 0",
        AZ,
        1.5,
        soltar,
        fuerza=lambda s: 1.0 - suave(s),
        soltar_al_inicio=True,
        rampa_descarga=True,
    )
    fase(
        "retirar",
        "retreat",
        "Move the hands away",
        "Hands in guard: high and near the chest, away from the box",
        AZ,
        2.5,
        retirar,
    )
    fase(
        "regresar",
        "turn back",
        "Turn back to the front",
        "The waist returns to the front without touching the delivered box",
        AZ,
        2.5,
        regresar,
    )
    fase(
        "volver",
        "return",
        "Return to the initial posture",
        "The palms return to their initial pose",
        GR,
        2.0,
        volver,
    )
    fase("final", "end", "FINISHED", "Box moved from one table to the other", VE, 1.0, quieto)
    destino = (en_arco(YAW_ENTREGAR, z_ent, X_ENTREGA), YAW_ENTREGAR)
    return F, c_rec, destino


# ============================================================================
def com_relativo(modelo):
    pies = modelo.feet()
    return modelo.com()[0][:2] - 0.5 * (pies["L"][0][:2] + pies["R"][0][:2])


def yaw_de(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def simular(robot, brazos, n):
    """n simulation steps; the arm PD is computed again at each step.
    Returns the averaged CoP (weighted by force) and the mean normal force."""
    acc, f_acc = np.zeros(2), 0.0
    for _ in range(n):
        brazos.aplicar()
        robot.step()
        cop, f = robot.cop()
        if cop is not None:
            acc += f * cop
            f_acc += f
    return (acc / f_acc if f_acc > 0 else None), f_acc / n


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
    ap.add_argument("--agarre", choices=("friccion", "restriccion"), default="friccion")
    ap.add_argument(
        "--apriete",
        type=float,
        default=2.0,
        help="grip force per palm, in multiples of N_min",
    )
    ap.add_argument(
        "--sin-carga-en-modelo",
        action="store_true",
        help="do not add the box to the model (comparison)",
    )
    ap.add_argument("--sufijo", default="", help="suffix for the figure names")
    ap.add_argument("--ki", type=float, default=KI_COM, help="gain of the outer CoM loop")
    args = ap.parse_args()
    gui = not args.sin_gui
    os.makedirs(CARPETA_RES, exist_ok=True)
    dims = almacen.DIMS_CAJA

    # ------------------------------------------------------------ scene
    robot = Robot(gui=gui, sim_dt=SIM_DT)
    c = robot.client
    robot.agarre_modelado = "friccion"
    modelo = Pin(robot.motor_names)  # reference model (inner loop)
    medido = Pin(robot.motor_names)  # model with the measured state
    qa0 = postura_nominal(robot.motor_names)
    ids_mano = {lado: [robot.link_ids[n] for n in GRIP_LINKS[lado]] for lado in "LR"}
    # "Rubber" hands. spinningFriction: friction against rotation about the contact normal.
    # Without it the box rotates freely about the axis that joins the palms (point contact);
    # a real palm has area and resists ~ mu N r (r ~ 3 cm).
    # The materials of wrists and forearms of the original model are kept.
    # The elbow keeps its material, but it does not count as palm contact.
    ids_material = sum(ids_mano.values(), []) + [
        robot.link_ids[f"{lado}_elbow_link"] for lado in ("left", "right")
    ]
    for lid in ids_material:
        p.changeDynamics(
            robot.body_id, lid, lateralFriction=1.0, spinningFriction=0.03, physicsClientId=c
        )

    mesas = list(almacen.crear_mesa(c, BORDE_MESA, ALTURA_RECOGER, 0.0))
    mesas += almacen.crear_mesa(
        c, BORDE_ENTREGA, ALTURA_ENTREGAR, YAW_ENTREGAR, color=(0.30, 0.45, 0.60, 1)
    )
    if gui:
        p.resetDebugVisualizerCamera(*CAMARA_GUI, physicsClientId=c)
    hud = vis.Overlay(c, activo=gui)

    modelo.update([0, 0, 0], [0, 0, 0, 1], qa0)
    z_planta = min(modelo.pose(f)[0][2] for f in SOLE_FRAMES.values())
    robot.set_initial([0, 0, -z_planta + 0.002], [0, 0, 0, 1], qa0)
    for _ in range(int(0.5 / SIM_DT)):
        robot.set_joints(qa0)
        robot.step()
    st = robot.get_state()
    modelo.update(st["xb"], st["quat_b"], st["qa"])
    pies0 = modelo.feet()
    com0 = modelo.com()[0]
    palmas0 = {k: modelo.pose(PALM_FRAMES[k])[0] for k in "LR"}
    R_palmas0 = {k: modelo.pose(PALM_FRAMES[k])[1] for k in "LR"}

    fases, c_rec, (c_destino, yaw_destino) = construir_fases(palmas0, R_palmas0, dims)
    caja = almacen.crear_caja(c, c_rec + [0, 0, 0.002], 0.0, dims, args.masa)
    robot.observar_objeto(caja, ids_mano)

    # Arms in torque control from here; the rest stays with position servos
    brazos = ControlBrazos(robot)
    ip = brazos.idx_pos
    for _ in range(int(0.3 / CONTROL_DT)):  # the box settles on the table
        st = robot.get_state()
        medido.update(st["xb"], st["quat_b"], st["qa"])
        brazos.referencia(qa0, np.zeros(len(qa0)), brazos.feedforward(medido, 0.0)[0])
        robot.set_joints_parcial(ip, qa0[ip])
        simular(robot, brazos, N_SUBSTEPS)
    mu = almacen.FRICCION_CAJA * 1.0
    n_min = args.masa * 9.81 / (2 * mu)
    n_apriete = args.apriete * n_min
    print(
        f"Box {args.masa:.1f} kg, mu = {mu:.2f}: minimum normal force per palm "
        f"N_min = m g / (2 mu) = {n_min:.1f} N; grip force {n_apriete:.1f} N"
    )

    # ------------------------------------------------------------ tasks
    t_pies = Task("Feet", "soporte", K_PIES).set_support(["L", "R"], pies0)
    t_com = Task("CoM", "com", K_COM, ejes="xy").set_reference(com0[:2])
    marcos = [PALM_FRAMES["L"], PALM_FRAMES["R"]]
    t_palmas = Task("Palms", "posiciones", K_PALMAS, frames=marcos)
    t_palmas.set_reference(np.r_[palmas0["L"], palmas0["R"]])
    t_ori = Task("Orientation", "orientaciones", K_ORI, frames=marcos)
    t_ori.set_reference([R_palmas0["L"], R_palmas0["R"]])
    t_pelvis = Task("Pelvis", "orientacion", K_PELVIS, frame=BASE_FRAME)
    t_pelvis.set_reference(modelo.pose(BASE_FRAME)[1])
    t_post = Task("Posture", "postura", K_POSTURA).set_reference(qa0)

    ctrl = Controlador(modelo.nv, dt=CONTROL_DT)
    robot.controlador_hqp = ctrl
    ctrl.add_limits(robot.q_min, robot.q_max, dq_max=np.minimum(robot.dq_max, 3.0))
    for t in (t_pies, t_com, t_palmas, t_ori, t_pelvis, t_post):
        ctrl.add_task(t)
    jerarquia = "  >  ".join(f"{i+1}) {n}" for i, n in enumerate(ctrl.task_names()))
    print("HQP hierarchy:", jerarquia)

    idx = {n: robot.motor_names.index(n) for n in robot.motor_names}
    claves = [
        "t",
        "fase",
        "com",
        "com_robot",
        "com_des",
        "cop",
        "margen_CoM",
        "margen_CoP",
        "error_soporte",
        "err_palmas_ref",
        "err_palmas_real",
        "caja",
        "caja_des",
        "yaw_caja",
        "yaw_des",
        "fn_L",
        "fn_R",
        "nc_L",
        "nc_R",
        "pelvis_z",
        "roll",
        "pitch",
        "tau",
        "lock_max",
        "masa_modelo",
        "q_viol",
        "f_apriete",
        "tau_g",
        "tau_ap",
        "n_malos",
        "qa_ref",
        "qa_med",
        "xb_ref",
        "xb_med",
    ] + ["w_" + n for n in TAREAS]
    log = {k: [] for k in claves}
    robot.log_control = log
    capturas, vistas = [], {}
    nombre_link = {v: k for k, v in robot.link_ids.items()}
    nombre_link[-1] = "pelvis"
    ids_mano_todos = set(sum(ids_mano.values(), []))
    contactos_malos = {}
    robot.contactos_malos = contactos_malos
    corr = np.zeros(2)
    t_global, caido = 0.0, False
    union = None
    tomada, carga_activa = False, False

    if args.servo in ('interpolado', 'coordinado'):
        robot.activar_interpolacion_posicion(CONTROL_DT)
    if args.servo == 'coordinado':
        brazos.activar_interpolacion_referencia(CONTROL_DT)
    robot.marcar_inicio_tarea()
    for i_fase, F in enumerate(fases, start=1):
        print(f"[{i_fase:2d}/{len(fases)}] {F['titulo']}")
        hud.texto(0, f"Phase 3 - step {i_fase}/{len(fases)}: {F['titulo']}", F["color"], 1.5)
        hud.texto(1, F["texto"], vis.GRIS, 1.15)
        hud.texto(4, "HQP (class 06): " + jerarquia, vis.GRIS, 1.0)
        if F.get("soltar_al_inicio"):
            confirmar_apoyo_caja(c, caja, mesas[2])
            if carga_activa and not F.get("rampa_descarga"):
                modelo.quitar_carga()
                medido.quitar_carga()
                carga_activa = False
            if union is not None:
                p.removeConstraint(union, physicsClientId=c)
                union = None
            robot.t_suelta = robot.t_fisico
            tomada = False
        if F.get("sin_palmas"):
            for n in ("Palms", "Orientation"):
                ctrl.remove_task(n)
            t_post.gain = 2.0
        N = int(round(F["T"] / CONTROL_DT))
        masa_descarga_inicio = medido.masa_carga
        buscar_apoyo = F['nombre'] == 'bajar' and args.servo != 'retenido'
        extra = int(round(BUSQUEDA_ENTREGA_S / CONTROL_DT)) if buscar_apoyo else 0
        apoyo_persistente = 0
        tiempo_transferencia = 0.0
        for k in range(N + extra):
            t0 = time.perf_counter()
            s, s_sig = min(k / max(N - 1, 1), 1.0), min((k + 1) / max(N - 1, 1), 1.0)
            if buscar_apoyo and k >= N:
                pts = p.getContactPoints(bodyA=caja, bodyB=mesas[2], physicsClientId=c)
                fuerza = sum(max(ct[9], 0.0) for ct in pts)
                apoyo_persistente = apoyo_persistente + 1 if fuerza >= 0.5 * args.masa * 9.81 else 0
                if apoyo_persistente >= 5:
                    print(
                        f"   Table support confirmed for 50 ms; extra reference descent "
                        f"{1000*F['ajuste_entrega']['dz']:.1f} mm"
                    )
                    break
                # When the box touches the table the weight is transferred with the grip still closed;
                # otherwise the hands would keep holding it.
                if fuerza >= 1.0 and medido.masa_carga > 0:
                    tiempo_transferencia += CONTROL_DT
                    fraccion = 1.0 - suave(tiempo_transferencia / 0.5)
                    pc, Rc = almacen.pose_caja(c, caja)
                    for modelo_carga in (modelo, medido):
                        modelo_carga.quitar_carga()
                        if fraccion > 0:
                            modelo_carga.poner_carga(masa_descarga_inicio * fraccion, pc, Rc, dims)
                    carga_activa = fraccion > 0
                if apoyo_persistente == 0 and (fuerza < 1.0 or medido.masa_carga == 0):
                    F['ajuste_entrega']['dz'] = min(
                        DESCENSO_ENTREGA_MAX,
                        F['ajuste_entrega']['dz'] + VELOCIDAD_ENTREGA * CONTROL_DT,
                    )
                args.descenso_entrega_m = F['ajuste_entrega']['dz']

            # 1. Measurement and outer balance loop
            st = robot.get_state()
            medido.update(st["xb"], st["quat_b"], st["qa"])
            err_rel = com_relativo(medido) - com_relativo(modelo)
            corr = np.clip(corr - args.ki * err_rel * CONTROL_DT, -CORR_MAX, CORR_MAX)

            # Load ramp: the box mass enters the model while it moves from the table to the
            # hands (start of "levantar"). Adding it at once gives an ankle torque peak
            # (the CoM task jumps 1.6 cm).
            if (
                F.get("rampa_carga")
                and tomada
                and not args.sin_carga_en_modelo
                and medido.masa_carga < args.masa
            ):
                frac = suave(s / RAMPA_CARGA)
                pos_caja, R_caja = almacen.pose_caja(c, caja)
                for m in (modelo, medido):
                    m.quitar_carga()
                    m.poner_carga(frac * args.masa, pos_caja, R_caja, dims)
                carga_activa = True
            # Unload ramp at release (removing it at once moves the CoM reference ~1.6 cm
            # in one step and the ankle gives a torque peak)
            if F.get("rampa_descarga") and carga_activa:
                frac = 1.0 - suave(min(s / RAMPA_CARGA, 1.0))
                pos_caja, R_caja = almacen.pose_caja(c, caja)
                for m in (modelo, medido):
                    m.quitar_carga()
                    if frac > 0:
                        m.poner_carga(frac * masa_descarga_inicio, pos_caja, R_caja, dims)
                carga_activa = frac > 0

            # 2. References
            P, Rp, c_des, yaw_des = F["ref"](s)
            P_sig = F["ref"](s_sig)[0]
            t_com.set_reference(com0[:2] + corr)
            if not F.get("sin_palmas"):
                ref = np.r_[P["L"], P["R"]]
                t_palmas.set_reference(ref, (np.r_[P_sig["L"], P_sig["R"]] - ref) / CONTROL_DT)
                t_ori.set_reference([Rp["L"], Rp["R"]])

            # 3. HQP and integration of the reference model
            dq = ctrl.get_control(modelo)
            modelo.integrate(dq, CONTROL_DT)

            # 4. Arms in torque (g + PD + J^T f), the rest with servos; simulation
            f_ap = n_apriete * F["fuerza"](s)
            tau_ff, tau_g, tau_ap = brazos.feedforward(medido, f_ap)
            brazos.referencia(modelo.qa, dq[6:], tau_ff)
            robot.set_joints_parcial(ip, modelo.qa[ip], dq[6:][ip])
            cop, fz = simular(robot, brazos, N_SUBSTEPS)

            # 5. Measurement
            st = robot.get_state()
            medido.update(st["xb"], st["quat_b"], st["qa"])
            com = medido.com()[0]
            pos_caja, R_caja = almacen.pose_caja(c, caja)
            # CoM of the robot alone (without the box) to compare
            com_robot = (medido.mass * com - medido.masa_carga * pos_caja) / (
                medido.mass - medido.masa_carga
            )
            poligono = medido.support_polygon()
            pies = medido.feet()
            rpy = np.array(p.getEulerFromQuaternion(st["quat_b"].tolist()))
            fp = almacen.fuerzas_palmas(c, robot.body_id, caja, ids_mano)
            # Unwanted contacts: robot against the tables, or the box touched by a
            # link that does not belong to the hands
            malos = [
                (nombre_link[ct[3]], "table")
                for m in mesas
                for ct in p.getContactPoints(bodyA=robot.body_id, bodyB=m, physicsClientId=c)
            ]
            malos += [
                (nombre_link[ct[3]], "box")
                for ct in p.getContactPoints(bodyA=robot.body_id, bodyB=caja, physicsClientId=c)
                if ct[3] not in ids_mano_todos or F["nombre"] in FASES_SIN_CAJA
            ]
            for clave in set(malos):
                if clave not in contactos_malos:
                    print(f"   ! unwanted contact t={t_global:.2f} s: {clave[0]} with {clave[1]}")
                contactos_malos[clave] = contactos_malos.get(clave, 0) + 1
            log["n_malos"].append(len(malos))
            log["qa_ref"].append(modelo.qa.copy())
            log["qa_med"].append(st["qa"].copy())
            log["xb_ref"].append(modelo.q[:3].copy())
            log["xb_med"].append(np.asarray(st["xb"]).copy())
            m_com = margen_en_poligono(com[:2], poligono)
            m_cop = margen_en_poligono(cop, poligono) if cop is not None else np.nan
            palmas_real = np.r_[medido.pose(PALM_FRAMES["L"])[0], medido.pose(PALM_FRAMES["R"])[0]]
            palmas_ref = np.r_[modelo.pose(PALM_FRAMES["L"])[0], modelo.pose(PALM_FRAMES["R"])[0]]
            des = np.r_[P["L"], P["R"]]

            log["t"].append(t_global)
            log["fase"].append(i_fase)
            log["com"].append(com)
            log["com_robot"].append(com_robot)
            log["com_des"].append(com0[:2] + corr)
            log["cop"].append(cop if cop is not None else [np.nan, np.nan])
            log["margen_CoM"].append(m_com)
            log["margen_CoP"].append(m_cop)
            log["error_soporte"].append(max(np.linalg.norm(pies[f][0] - pies0[f][0]) for f in pies))
            log["err_palmas_ref"].append(
                max(
                    np.linalg.norm(palmas_ref[:3] - des[:3]),
                    np.linalg.norm(palmas_ref[3:] - des[3:]),
                )
            )
            log["err_palmas_real"].append(
                max(
                    np.linalg.norm(palmas_real[:3] - des[:3]),
                    np.linalg.norm(palmas_real[3:] - des[3:]),
                )
            )
            log["caja"].append(pos_caja)
            log["yaw_caja"].append(yaw_de(R_caja))
            log["caja_des"].append(c_des if c_des is not None else [np.nan] * 3)
            log["yaw_des"].append(yaw_des if yaw_des is not None else np.nan)
            log["fn_L"].append(fp["L"][0])
            log["fn_R"].append(fp["R"][0])
            log["nc_L"].append(fp["L"][1])
            log["nc_R"].append(fp["R"][1])
            log["pelvis_z"].append(st["xb"][2])
            log["roll"].append(rpy[0])
            log["pitch"].append(rpy[1])
            tau = st["tau"].copy()
            tau[brazos.idx] = brazos.tau  # arms: commanded torque
            log["tau"].append(tau)
            log["f_apriete"].append(f_ap)
            log["tau_g"].append(tau_g)
            log["tau_ap"].append(tau_ap)
            log["masa_modelo"].append(medido.masa_carga)
            for n in TAREAS:
                log["w_" + n].append(ctrl.report[n]["norma_w"] if n in ctrl.report else np.nan)
            log["lock_max"].append(max(r["lock_error"] for r in ctrl.report.values()))
            log["q_viol"].append(
                max(0.0, np.max(robot.q_min - st["qa"]), np.max(st["qa"] - robot.q_max))
            )
            t_global += CONTROL_DT

            # 6. Display
            robot.dibujar_soporte(poligono, com)
            hud.marcadores(com, np.r_[com0[:2] + corr, com[2]], cop)
            if k % 5 == 0:
                hud.traza("caja", pos_caja, vis.NARANJA)
            if k % 10 == 0:
                hud.refrescar()
                e_caja = (100 * np.linalg.norm(pos_caja - c_des)) if c_des is not None else np.nan
                hud.texto(
                    2,
                    f"t = {t_global:4.1f} s   box: z = {pos_caja[2]:.3f} m, error "
                    f"= {e_caja:.1f} cm   palm force L/R = {fp['L'][0]:.0f} / "
                    f"{fp['R'][0]:.0f} N (minimum {n_min:.0f} N)",
                    vis.AZUL,
                    1.1,
                )
                color_bal = vis.VERDE if min(m_com, m_cop) > 0.01 else vis.ROJO
                hud.texto(
                    3,
                    f"Balance: CoM margin (robot+box) = {100*m_com:.1f} cm   "
                    f"CoP margin = {100*m_cop:.1f} cm   mass in the model: "
                    f"{medido.masa_carga:.1f} kg",
                    color_bal,
                    1.1,
                )
                hud.texto(
                    5,
                    "Slacks w: "
                    + "   ".join(
                        f"{n} {log['w_' + n][-1]:.0e}"
                        for n in TAREAS
                        if not np.isnan(log['w_' + n][-1])
                    ),
                    vis.GRIS,
                    1.0,
                )

            if st["xb"][2] < 0.5 or np.any(np.abs(rpy[:2]) > np.deg2rad(40)):
                print("Possible fall! The sequence stops.")
                hud.texto(0, "FALL DETECTED", vis.ROJO, 1.6)
                caido = True
                break
            if gui:
                time.sleep(max(0.0, CONTROL_DT - (time.perf_counter() - t0)))
        if caido:
            break
        if buscar_apoyo and apoyo_persistente < 5:
            raise RuntimeError(
                'No persistent support at delivery: search exhausted; the grip does not open'
            )

        # End of "apretar": the box is held
        if F.get("tomar_al_final"):
            # The box mass is added to the model in "levantar" (ramp), at the measured
            # box pose expressed in the palms of each model.
            confirmar_agarre(c, robot.body_id, caja, ids_mano, args.masa, mu)
            robot.t_agarre = robot.t_fisico
            tomada = True
            pos_caja, R_caja = almacen.pose_caja(c, caja)
            if args.agarre == "restriccion":
                id_l = robot.link_ids[PALM_LINKS["L"]]
                ls = p.getLinkState(robot.body_id, id_l, physicsClientId=c)
                inv_p, inv_q = p.invertTransform(ls[4], ls[5])
                rel_p, rel_q = p.multiplyTransforms(
                    inv_p,
                    inv_q,
                    pos_caja.tolist(),
                    p.getBasePositionAndOrientation(caja, physicsClientId=c)[1],
                )
                union = p.createConstraint(
                    robot.body_id,
                    id_l,
                    caja,
                    -1,
                    p.JOINT_FIXED,
                    [0, 0, 0],
                    rel_p,
                    [0, 0, 0],
                    rel_q,
                    [0, 0, 0, 1],
                    physicsClientId=c,
                )
            fp = almacen.fuerzas_palmas(c, robot.body_id, caja, ids_mano)
            print(
                f"   Box held: normal force L = {fp['L'][0]:.1f} N, R = {fp['R'][0]:.1f} N"
                f" (minimum {n_min:.1f} N)"
            )

        vistas[F["nombre"]] = dict(
            poligono=poligono,
            com=com,
            com_robot=com_robot,
            cop=cop,
            rect={f: rectangulo_pie(*pies[f]) for f in pies},
        )
        capturas.append(
            (
                f"{i_fase}) {F['etiqueta']}  t={t_global:.1f} s",
                vis.capturar(c, ancho=360, alto=300, gui=gui, **CAMARA),
            )
        )

    # ------------------------------------------------------------ results
    for k in log:
        log[k] = np.asarray(log[k], dtype=float)
    os.makedirs(CARPETA_RES, exist_ok=True)
    np.savez_compressed(os.path.join(CARPETA_RES, f"fase3_log{args.sufijo}.npz"), **log)
    pos_f, R_f = almacen.pose_caja(c, caja)
    final = dict(
        pos=pos_f,
        err=np.linalg.norm(pos_f - c_destino),
        err_yaw=np.rad2deg(abs(yaw_de(R_f) - yaw_destino)),
        incl=np.rad2deg(np.arccos(np.clip(R_f[2, 2], -1, 1))),
    )
    entrega = evaluar_entrega(robot, caja, mesas[2], c_destino, yaw_destino)
    final["ok"] = not caido and entrega["ok"]
    guardar_evaluacion(
        robot,
        CARPETA_RES,
        "fase3" + args.sufijo,
        log,
        tarea_completada=final["ok"],
        fallos_hqp=getattr(ctrl, "fallos", 0),
        contactos_no_deseados=sum(contactos_malos.values()),
        agarre=args.agarre,
        entrega=entrega,
        parametros=vars(args),
    )
    imprimir_resumen(log, caido, final, ctrl, robot, args, n_min, fases)
    rutas = graficas(log, fases, vistas, capturas, robot, n_min, args, mostrar=gui)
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


# ============================================================================
BRAZO = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_elbow_joint",
    "left_wrist_pitch_joint",
    "right_shoulder_pitch_joint",
    "right_elbow_joint",
]
PIERNA = ["left_knee_joint", "left_ankle_pitch_joint", "left_hip_pitch_joint", "torso_joint"]
PIERNA_RESUMEN = [
    f"{l}_{a}_joint"
    for a in ("hip_pitch", "hip_roll", "knee", "ankle_pitch")
    for l in ("left", "right")
] + ["torso_joint"]


def imprimir_resumen(log, caido, final, ctrl, robot, args, n_min, fases):
    i_carga = [i + 1 for i, F in enumerate(fases) if F["nombre"] in ("levantar", "girar", "bajar")]
    llevando = np.isin(log["fase"], i_carga)
    err_caja = np.linalg.norm(log["caja"] - log["caja_des"], axis=1)
    tau_rel = np.abs(log["tau"]) / robot.tau_max
    print("\n" + "=" * 70)
    print("RESULTS - Phase 3: pick up and transfer a box (standing)")
    print("=" * 70)
    print(
        f"Grasp: {'friction' if args.agarre == 'friccion' else 'constraint'}   box mass: {args.masa:.1f} kg   load in the model: "
        f"{'NO' if args.sin_carga_en_modelo else 'yes'}"
    )
    print(f"Robot without falling                     : {'yes' if not caido else 'NO'}")
    print(f"Box delivered on the table (< 5 cm)       : {'YES' if final['ok'] else 'NO'}")
    print(
        f"  final position {final['pos']}  error = {100*final['err']:.2f} cm, "
        f"yaw error = {final['err_yaw']:.1f}°, tilt = {final['incl']:.1f}°"
    )
    print("-- Grasp --")
    if llevando.any():
        print(
            f"Max box vs reference error (carrying)     : {100*np.nanmax(err_caja[llevando]):.2f} cm"
        )
        fmin = np.minimum(log['fn_L'], log['fn_R'])[llevando]
        print(
            f"Min normal force per palm (carrying)      : {fmin.min():.1f} N   "
            f"(N_min = m g / 2 mu = {n_min:.1f} N)"
        )
        print(f"Mean normal force per palm                : {fmin.mean():.1f} N")
    print("-- HQP tasks --")
    for n in TAREAS:
        print(f"Max slack w_{n:<12s} : {np.nanmax(log['w_' + n]):.2e}")
    print(
        f"Max palm error (reference model)          : {100*np.nanmax(log['err_palmas_ref']):.2f} cm"
    )
    print(f"Max support error (feet)                  : {1000*log['error_soporte'].max():.2f} mm")
    print(f"HQP numerical failures                    : {getattr(ctrl, 'fallos', 0)}")
    print("-- Balance (class 07) --")
    print(f"Min CoM margin (robot+box) in polygon     : {100*np.nanmin(log['margen_CoM']):.2f} cm")
    print(f"Min CoP margin in the polygon             : {100*np.nanmin(log['margen_CoP']):.2f} cm")
    if llevando.any():
        d = np.nanmean(np.linalg.norm(log["com"][llevando, :2] - log["cop"][llevando], axis=1))
        print(f"Mean |CoM - CoP| while carrying           : {100*d:.2f} cm")
    print(
        f"Pelvis: min z = {log['pelvis_z'].min():.3f} m   max tilt = "
        f"{np.rad2deg(max(np.abs(log['roll']).max(), np.abs(log['pitch']).max())):.1f}°"
    )
    print("-- Torques (fraction of the URDF maximum) --")
    print("   (summary of the 100 Hz log; the moving average is only for display)")
    print("   See *_actuadores.csv and *_diagnostico_torques.png for 500 Hz data.")
    tau_filt = gr.filtrar(np.abs(log["tau"]), ventana=int(round(0.1 / CONTROL_DT)))
    for n in BRAZO + PIERNA_RESUMEN:
        i = robot.motor_names.index(n)
        print(
            f"   {n:28s}: {100*tau_rel[:, i].max():5.1f} % inst.  "
            f"{100*tau_filt[:, i].max() / robot.tau_max[i]:5.1f} % (0.1 s)   "
            f"/ {robot.tau_max[i]:.0f} Nm"
        )
    e_q = np.abs(log["qa_ref"] - log["qa_med"])
    print(
        f"Max joint tracking error                  : {np.rad2deg(e_q.max()):.2f}° "
        f"(reference model vs robot)"
    )
    print(f"Joint limit violation                     : {log['q_viol'].max():.1e} rad")
    print("=" * 70)


def graficas(log, fases, vistas, capturas, robot, n_min, args, mostrar):
    plt = gr.preparar_matplotlib(mostrar)
    t, fz = log["t"], log["fase"]
    suf = args.sufijo
    pie_fases = "Phases: " + "   ".join(f"{i+1}) {F['etiqueta']}" for i, F in enumerate(fases))
    rutas = []

    def pie(fig):
        fig.text(0.5, 0.005, pie_fases, ha="center", fontsize=8, color="0.3", wrap=True)

    # 1. Box: position, orientation and grip forces ------------------------------
    fig, axs = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    for i, (eje, col) in enumerate(zip("xyz", ("tab:blue", "tab:orange", "tab:green"))):
        axs[0].plot(t, log["caja"][:, i], color=col, label=f"box {eje} measured")
        axs[0].plot(t, log["caja_des"][:, i], "--", color=col, label=f"{eje} desired")
    axs[0].set_ylabel("position [m]")
    axs[0].legend(loc="upper right", ncol=3, fontsize=8)
    axs[0].set_title(
        "Box: trajectory tracking and forces of the friction grasp", pad=16
    )
    axs[1].plot(t, np.rad2deg(log["yaw_caja"]), label="measured box yaw")
    axs[1].plot(t, np.rad2deg(log["yaw_des"]), "--", label="desired yaw")
    axs[1].set_ylabel("yaw [°]")
    axs[1].legend(loc="upper right")
    err = 100 * np.linalg.norm(log["caja"] - log["caja_des"], axis=1)
    axs[2].plot(t, err, color="k", label="box position error")
    axs[2].set_ylabel("[cm]")
    axs[2].legend(loc="upper right")
    axs[3].plot(t, gr.filtrar(log["fn_L"]), label="left palm")
    axs[3].plot(t, gr.filtrar(log["fn_R"]), label="right palm")
    axs[3].plot(t, log["f_apriete"], "k--", lw=1, label="commanded grip force")
    axs[3].axhline(n_min, color="r", ls="--", label=r"$N_{min} = mg/(2\mu)$")
    axs[3].set_ylabel("normal force [N]")
    axs[3].legend(loc="upper right")
    axs[3].set_xlabel("time [s]")
    for i, ax in enumerate(axs):
        gr.sombrear_fases(ax, t, fz, etiquetas=(i == 0))
    pie(fig)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    rutas.append(gr.guardar(fig, CARPETA_RES, f"fase3_1_caja{suf}.png"))

    # 2. Balance with load -----------------------------------------------------------
    fig, axs = plt.subplots(3, 1, figsize=(10, 8.5), sharex=True)
    for i, eje in enumerate("xy"):
        ax = axs[i]
        ax.plot(t, log["com"][:, i], color=gr.COLORES["com"], label=f"CoM {eje} robot + box")
        ax.plot(t, log["com_robot"][:, i], ":", color="tab:purple", label=f"CoM {eje} robot only")
        ax.plot(
            t,
            log["cop"][:, i],
            color=gr.COLORES["cop"],
            lw=0.5,
            alpha=0.4,
            label=f"CoP {eje} raw",
        )
        ax.plot(
            t,
            gr.filtrar(log["cop"][:, i]),
            color=gr.COLORES["cop"],
            label=f"CoP {eje} measured (filtered)",
        )
        ax.plot(t, log["com_des"][:, i], "--", color=gr.COLORES["com_des"], label="desired CoM")
        ax.set_ylabel(f"{eje} [m]")
        ax.legend(loc="upper right", ncol=2, fontsize=8)
    axs[0].set_title("Balance with load: the CoM of robot + box stays over the feet", pad=16)
    axs[2].plot(t, 100 * log["margen_CoM"], color=gr.COLORES["com"], label="CoM margin")
    axs[2].plot(
        t,
        100 * log["margen_CoP"],
        color=gr.COLORES["cop"],
        lw=0.5,
        alpha=0.4,
        label="raw CoP margin",
    )
    axs[2].plot(
        t,
        100 * gr.filtrar(log["margen_CoP"]),
        color=gr.COLORES["cop"],
        label="CoP margin (filtered)",
    )
    axs[2].axhline(0, color="k", ls="--", lw=1)
    axs[2].set_ylabel("margin [cm]")
    axs[2].legend(loc="upper right")
    axs[2].set_xlabel("time [s]")
    for i, ax in enumerate(axs):
        gr.sombrear_fases(ax, t, fz, etiquetas=(i == 0))
    pie(fig)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    rutas.append(gr.guardar(fig, CARPETA_RES, f"fase3_2_balance{suf}.png"))

    # 3. HQP ------------------------------------------------------------------------
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for n in TAREAS:
        axs[0].plot(t, log["w_" + n], label=f"$w$ {n}")
    axs[0].set_yscale("symlog", linthresh=1e-6)
    axs[0].set_ylabel(r"slack $\|w_i^*\|$")
    axs[0].legend(loc="upper right", ncol=3, fontsize=8)
    axs[0].set_title("HQP tasks: slacks and palm error", pad=16)
    axs[1].plot(t, 100 * log["err_palmas_ref"], label="reference model (HQP)")
    axs[1].plot(t, 100 * log["err_palmas_real"], label="real robot (PyBullet)")
    axs[1].set_ylabel("palm error [cm]")
    axs[1].legend(loc="upper right")
    axs[2].plot(t, log["pelvis_z"], color="tab:brown", label="pelvis height")
    axs[2].set_ylabel("[m]")
    axs[2].legend(loc="upper right")
    axs[2].set_xlabel("time [s]")
    for i, ax in enumerate(axs):
        gr.sombrear_fases(ax, t, fz, etiquetas=(i == 0))
    pie(fig)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    rutas.append(gr.guardar(fig, CARPETA_RES, f"fase3_3_tareas_hqp{suf}.png"))

    # 4. Torques ----------------------------------------------------------------------
    fig, axs = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for ax, grupo, titulo in ((axs[0], BRAZO, "Arms"), (axs[1], PIERNA, "Legs and waist")):
        for n in grupo:
            i = robot.motor_names.index(n)
            ax.plot(
                t,
                100 * np.abs(log["tau"][:, i]) / robot.tau_max[i],
                label=f"{n.replace('_joint', '')} (max {robot.tau_max[i]:.0f} Nm)",
            )
        ax.axhline(100, color="r", ls="--", lw=1)
        ax.set_ylabel("|torque| / maximum [%]")
        ax.legend(loc="upper right", ncol=2, fontsize=8)
        ax.set_title(titulo + " · 100 Hz log, unfiltered; 500 Hz data in the common diagnostics")
    axs[1].set_xlabel("time [s]")
    for i, ax in enumerate(axs):
        gr.sombrear_fases(ax, t, fz, etiquetas=(i == 0))
    pie(fig)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    rutas.append(gr.guardar(fig, CARPETA_RES, f"fase3_4_torques{suf}.png"))

    # 5. Snapshots ----------------------------------------------------------------------
    if capturas:
        cols = 5
        filas = int(np.ceil(len(capturas) / cols))
        fig, axs = plt.subplots(filas, cols, figsize=(3.4 * cols, 2.9 * filas))
        for ax in np.ravel(axs):
            ax.axis("off")
        for ax, (titulo, img) in zip(np.ravel(axs), capturas):
            ax.imshow(img)
            ax.set_title(titulo, fontsize=9)
        fig.suptitle("Phase 3: pick up the box and move it to the other table (end of each phase)")
        fig.tight_layout()
        rutas.append(gr.guardar(fig, CARPETA_RES, f"fase3_5_capturas{suf}.png"))
    return rutas


if __name__ == "__main__":
    raise SystemExit(ejecutar(main))
