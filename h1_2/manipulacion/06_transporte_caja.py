"""
Fase 5 (H1-2): tomar una caja, girar, caminar con ella y dejarla en otra mesa.

La caja (3 kg) llega a la mesa A, frente al robot. La mesa B está a ~1 m, a la
derecha del robot. El robot:
  1) toma la caja de pie (agarre por fricción, como la Fase 3: 04_agarrar_caja.py),
  2) gira -90° en el sitio con pasos (sin torcer la cintura: ../caminata/05_caminata_lip_mpc.py --giro),
  3) camina ~1 m hacia la mesa B con la caja (LIP + MPC, Fase 4),
  4) baja la caja sobre la mesa B, la suelta y retira las manos.

Todo con un solo controlador (clase 06, HQP sobre el modelo de referencia de Pinocchio):
  de pie   : Apoyo (6D x 2) > CoM > Palmas (posición) > Palmas (orientación) > Pelvis > Postura
  caminando: Apoyo > CoM (xyz, del LIP) > Pie libre > Palmas > Palmas (ori.) > Pelvis
             > Ori. pie > Postura
Diferencias con el agarre de pie y la caminata sin carga:
  - Marco de transporte: mientras camina, la caja va fija respecto del CoM planificado
    por el MPC y del yaw de la pelvis:  c_caja = [CoM_LIP_xy + Rz(psi) d, z_transporte],
    con su velocidad (dCoM_LIP + w x Rz d) como prealimentación. La caja se balancea con
    el cuerpo (el CoM se mueve ±12 cm de lado) y los brazos no tienen que compensarlo.
  - La masa de la caja está en el modelo (Pin.poner_carga): el LIP y el CoM son de
    robot + caja.
  - Sin la tarea de momento angular de la Fase 4: los brazos están ocupados con la caja
    (la Fase 4 también camina sin ella).
  - Pisadas: giro (pares de pasos alrededor del CoM) seguido de pasos rectos en la nueva
    dirección, en un solo plan del MPC (pisadas absolutas {"pos", "R"}).

Uso (entorno pibot, desde esta carpeta):
  python 06_transporte_caja.py
  python 06_transporte_caja.py --sin-gui
  python 06_transporte_caja.py --masa 5 --sufijo _5kg
  python 06_transporte_caja.py --giro 90           # mesa B a la izquierda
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

# Ganancias de las tareas del HQP
K_APOYO, K_COM, K_PALMAS, K_ORI = 5.0, 10.0, 5.0, 3.0
K_LIBRE, K_ORI_PIE, K_PELVIS, K_POSTURA = 10.0, 5.0, 4.0, 1.5
DQ_CINTURA = 0.5  # rapidez máxima de la cintura con la caja [rad/s]
K_BRAZOS = 10.0  # cintura y brazos bloqueados mientras camina con la caja

# Estación A (recogida): igual que la Fase 3
X_CAJA = 0.38  # centro de la caja respecto del eje del robot al tomarla [m]
BORDE_A = 0.26  # borde de la mesa A
ALTURA_A = 1.00
HOLGURA = 0.05  # palmas a 5 cm de la caja antes de apretar
APRIETE = 0.003  # la referencia de cada palma entra 3 mm en la caja
APRIETE_N = 3.0  # fuerza de apriete por palma = 3 N_min (caminando, 2 N_min no basta)
ELEVACION = 0.04  # la caja se levanta 4 cm sobre la mesa A
RAMPA_CARGA = 0.4  # fracción de la fase en que la masa entra/sale del modelo
# Estación B (entrega), al final de la caminata
ALTURA_B = 1.00
BORDE_B = 0.26  # borde de la mesa B respecto del eje del robot al llegar (= A)
# Guardia para retirar las manos (Fase 3): manos altas y cerca del pecho
R_GUARDIA, Z_GUARDIA, INCL_GUARDIA, MEDIO_ANCHO_GUARDIA = 0.18, 1.28, -1.2, 0.13

# Caminata (Fase 4)
GIRO, GIRO_PASO = -90.0, 22.5  # giro en el sitio [°] y giro por par de pasos [°]
N_PASOS, LARGO_PASO = 9, 0.12  # pasos rectos después del giro (el último junta los pies)
# Centro del giro atrás del CoM: girando sobre el CoM (a 26 cm del borde de la mesa A) el
# costado de la pelvis (ancha) choca con la tabla a -70°. Con el centro atrás, el robot se
# aleja de la mesa A mientras gira.
CENTRO_ATRAS = 0.0
ESTRECHAR = 0.0  # opción: juntar los pies en los pasos atrás (probado: empeora)
N_ATRAS, LARGO_ATRAS = 3, 0.10  # antes de girar: 3 pasos atrás (el robot retrocede 20 cm)
ALTURA_PASO = 0.05
T_INICIO, T_SS, T_DS, T_FINAL = 1.0, 1.0, 0.4, 2.0
BAJADA_COM = 0.09
MPC_DT, MPC_N = 0.05, 32
Q_Z, Q_V, R_JERK = 1.0, 0.0, 1e-6
MARGEN_ZMP = (0.04, 0.005)
BETA = 0.2
ZMP_ADENTRO = 0.015

TAREAS = (
    "Apoyo",
    "Brazos",
    "CoM",
    "Pie libre",
    "Palmas",
    "Ori. palmas",
    "Pelvis",
    "Ori. pie",
    "Mom. angular",
    "Postura",
)
FASES_SIN_CAJA = ("inicio", "acercar", "retirar", "volver", "final")
NOMBRE_PIE = {"L": "izq.", "R": "der."}
COLOR_PIE = {"L": [0.55, 0.1, 0.7], "R": [0.0, 0.65, 0.8]}
MORADO, VIOLETA = [0.45, 0.0, 0.55], [0.6, 0.3, 0.9]
CARPETA_RES = os.path.join(CARPETA_PROYECTO, "resultados")


# ============================================================================
# Utilidades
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
    """Punto v = (x, y, z) del marco local (origen O en el piso, yaw psi) al mundo."""
    v = np.asarray(v, float)
    return np.r_[np.asarray(O)[:2] + rz(psi)[:2, :2] @ v[:2], v[2]]


def palmas_de_caja(c, yaw, medio_ancho, incl=0.0):
    """Palmas a cada lado de una caja de centro c y orientación yaw (Fase 3)."""
    R = rz(yaw)
    return ({"L": c + R @ [0, medio_ancho, 0], "R": c + R @ [0, -medio_ancho, 0]}, R @ ry(incl))


def lista_giro(pies0, giro, delta, centro):
    """Giro en el sitio: pares de pisadas que rotan los pies alrededor de `centro`."""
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
    n_atras pasos hacia atrás (el último junta los pies: aleja el robot de la mesa A), giro
    en el sitio alrededor de `centro` (desplazado lo mismo hacia atrás) y luego n_rectos
    pasos en la nueva dirección (el último junta).
    estrechar: en los pasos hacia atrás cada pie se acerca eso al otro (en y). El H1-2 está
    de pie con los pies a 33 cm: caminando con la caja el CoM se balancea ±15 cm y el
    tobillo roll (±15°) de la pierna de apoyo llega a su límite. Más juntos, menos balanceo.
    """
    pies = {f: (np.asarray(pies0[f][0], float), np.asarray(pies0[f][1], float)) for f in "LR"}
    pasos = []
    atras = -np.asarray(pies0["L"][1])[:, 0]  # -x del robot
    lateral = np.asarray(pies0["L"][1])[:, 1]  # +y del robot
    adentro = (
        {"L": -estrechar * lateral, "R": estrechar * lateral}
        if n_atras
        else {"L": 0.0 * lateral, "R": 0.0 * lateral}
    )
    primero_giro = "L" if giro > 0 else "R"  # el último paso atrás es con el otro pie
    otro = "R" if primero_giro == "L" else "L"
    for k in range(1, n_atras + 1):
        f = otro if (n_atras - k) % 2 == 0 else primero_giro
        d = min(k, n_atras - 1) * largo_atras if n_atras > 1 else largo_atras
        pasos.append((f, {"pos": pies0[f][0] + d * atras + adentro[f], "R": pies0[f][1]}))
    retro = (max(n_atras - 1, 1) * largo_atras if n_atras else 0.0) * atras
    if n_atras:
        pies = {f: (pies[f][0] + retro + adentro[f], pies[f][1]) for f in "LR"}
        if n_atras == 1:  # un solo paso atrás: el otro pie lo alcanza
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
    """n pasos de física (el PD de los brazos en cada uno). CoP y fuerza en cada pie."""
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
# Programa principal
# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-gui", action="store_true")
    ap.add_argument(
        "--servo",
        choices=("interpolado", "retenido", "coordinado"),
        default="coordinado",
        help="coordinado (predeterminado): posición y referencias PD en torque; retenido: comparación anterior; interpolado: solo posición",
    )
    ap.add_argument("--masa", type=float, default=almacen.MASA_CAJA)
    ap.add_argument("--apriete", type=float, default=APRIETE_N, help="fuerza por palma / N_min")
    ap.add_argument("--giro", type=float, default=GIRO, help="giro en el sitio [°]")
    ap.add_argument("--giro-paso", type=float, default=GIRO_PASO)
    ap.add_argument(
        "--centro-atras",
        type=float,
        default=CENTRO_ATRAS,
        help="centro del giro detrás del CoM inicial [m]",
    )
    ap.add_argument("--atras", type=int, default=N_ATRAS, help="pasos hacia atrás")
    ap.add_argument("--largo-atras", type=float, default=LARGO_ATRAS)
    ap.add_argument(
        "--estrechar",
        type=float,
        default=ESTRECHAR,
        help="cada pie se acerca eso al otro en los pasos hacia atrás [m]",
    )
    ap.add_argument("--pasos", type=int, default=N_PASOS, help="pasos rectos después del giro")
    ap.add_argument("--largo", type=float, default=LARGO_PASO)
    ap.add_argument("--tss", type=float, default=T_SS)
    ap.add_argument("--tds", type=float, default=T_DS)
    ap.add_argument("--borde-b", type=float, default=BORDE_B)
    ap.add_argument(
        "--bajada", type=float, default=BAJADA_COM, help="cuánto baja la pelvis para caminar [m]"
    )
    ap.add_argument(
        "--peso-momento",
        type=float,
        default=0.3,
        help="peso del momento angular (0 = sin la tarea)",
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

    # ------------------------------------------------------------ escena y robot
    robot = Robot(gui=gui, sim_dt=SIM_DT, kp_tobillo=0.3)
    NOMBRES_MOTOR[:] = robot.motor_names
    c = robot.client
    robot.agarre_modelado = "friccion"
    modelo = Pin(robot.motor_names)
    medido = Pin(robot.motor_names)
    qa0 = postura_nominal(robot.motor_names)
    ids_mano = {lado: [robot.link_ids[n] for n in GRIP_LINKS[lado]] for lado in "LR"}
    # Preservar materiales de muñecas y antebrazos del modelo original.
    # El codo conserva su material, pero no se cuenta como contacto de palma.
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
            "Rojo: CoM (robot + caja)   Verde: CoM deseado   Morado: ZMP del MPC   "
            "Amarillo: CoP   Naranja: estela de la caja   Tecla F: camara fija / sigue al robot"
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

    # Plan de pisadas: giro + pasos rectos. La mesa B se pone al final del plan.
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
    # destino nominal: la caja queda respecto de los pies como estaba en la mesa A
    c_meta = np.r_[
        medio_fin[:2] + rz(giro)[:2, :2] @ (c_rec[:2] - medio0[:2]), ALTURA_B + c_caja / 2
    ]
    n_giro = len(lista_giro(pies0, giro, np.deg2rad(args.giro_paso), centro_giro)) if giro else 0
    print(
        f"Plan: {args.atras} pasos atrás ({100*max(args.atras-1,1)*args.largo_atras*(args.atras>0):.0f}"
        f" cm) + giro de {args.giro:.0f}° ({n_giro} pasos)"
        f" + {args.pasos} pasos de {100*args.largo:.0f} cm  ->  mesa B a "
        f"{np.linalg.norm(medio_fin[:2] - medio0[:2]):.2f} m;  duración de la caminata "
        f"{plan.duracion:.1f} s"
    )
    if gui:
        p.resetDebugVisualizerCamera(3.2, 200, -28, [0.2, -0.4, 0.7], physicsClientId=c)

    brazos = ControlBrazos(robot)
    ip = brazos.idx_pos
    for _ in range(int(0.3 / CONTROL_DT)):  # la caja se asienta en la mesa
        st = robot.get_state()
        medido.update(st["xb"], st["quat_b"], st["qa"])
        brazos.referencia(qa0, np.zeros(len(qa0)), brazos.feedforward(medido, 0.0)[0])
        robot.set_joints_parcial(ip, qa0[ip])
        simular(robot, brazos, N_SUBSTEPS)
    mu = almacen.FRICCION_CAJA
    n_min = args.masa * G / (2 * mu)
    n_apriete = args.apriete * n_min
    print(
        f"Caja {args.masa:.1f} kg: N_min = m g / (2 mu) = {n_min:.1f} N por palma; "
        f"se aprieta con {n_apriete:.1f} N"
    )

    # ------------------------------------------------------------ tareas
    t_apoyo = Task("Apoyo", "soporte", K_APOYO).set_support(["L", "R"], pies0)
    t_com_xy = Task("CoM", "com", K_COM, ejes="xy").set_reference(com0[:2])
    t_com_xyz = Task("CoM", "com", K_COM, ejes="xyz").set_reference(com0)
    marcos = [PALM_FRAMES["L"], PALM_FRAMES["R"]]
    t_palmas = Task("Palmas", "posiciones", K_PALMAS, frames=marcos)
    t_palmas.set_reference(np.r_[palmas0["L"], palmas0["R"]])
    t_ori = Task("Ori. palmas", "orientaciones", K_ORI, frames=marcos)
    t_ori.set_reference([R_palmas0["L"], R_palmas0["R"]])
    t_pelvis = Task("Pelvis", "orientacion", K_PELVIS, frame=BASE_FRAME).set_reference(R_pelvis0)
    t_libre = Task("Pie libre", "posicion", K_LIBRE, frame=SOLE_FRAMES["R"])
    t_ori_pie = Task("Ori. pie", "orientacion", K_ORI_PIE, frame=SOLE_FRAMES["R"])
    t_post = Task("Postura", "postura", K_POSTURA).set_reference(qa0)
    sup = [
        k
        for k, n in enumerate(robot.motor_names)
        if any(x in n for x in ("shoulder", "elbow", "wrist"))
    ]
    i_torso = [k for k, n in enumerate(robot.motor_names) if "torso" in n]
    t_brazos = Task("Brazos", "postura", K_BRAZOS, articulaciones=sup)
    # momento angular centroidal L -> 0 con la cintura (Fase 4: brazos y cintura); los
    # brazos están ocupados con la caja, la cintura gira el torso (+ brazos + caja)
    t_mom = Task(
        "Mom. angular", "momento", K_POSTURA, peso=args.peso_momento, articulaciones=i_torso
    )
    ctrl = Controlador(modelo.nv, dt=CONTROL_DT)
    robot.controlador_hqp = ctrl
    # Cintura lenta: cuando una pierna llega a un límite (tobillo roll ±15°), las tareas de
    # más prioridad (CoM, pelvis) usaban la cintura a 4 rad/s -> el torso con los brazos y
    # la caja giraba 40° en 0.2 s, el pie de apoyo resbalaba en yaw y la caja salía volando.
    dq_max = np.minimum(robot.dq_max, 4.0)
    dq_max[[k for k, n in enumerate(robot.motor_names) if "torso" in n]] = args.dq_cintura
    ctrl.add_limits(robot.q_min, robot.q_max, dq_max=dq_max)

    def pila(com_xyz, pie_libre=False, palmas=False):
        """
        De pie (CoM xy): Apoyo > CoM > Palmas > Ori. palmas > Pelvis > Postura (Fase 3).
        Llevando la caja (CoM xyz: preparar, caminar, dejar):
            Apoyo > Brazos (cintura + brazos bloqueados) > CoM > Pie libre > Pelvis
            > Ori. pie > Postura
        Por qué los brazos bloqueados y no las tareas de palmas: con un pie de apoyo, las
        tareas Apoyo + CoM + Pie libre + Pelvis + Ori. pie (18 filas) consumen las piernas
        y la base, y la solución de norma mínima del CoM también mueve los brazos. Las
        palmas (12 filas) quedan peleando por lo que sobra: su error crece paso a paso y
        al empezar un apoyo simple salta, los brazos se sacuden y la caja resbala. Con
        cintura y brazos fijos en la postura con la que se levantó la caja, la parte de
        arriba es un cuerpo rígido (robot + caja): la caja sigue a la pelvis (posición y
        yaw) y el CoM se controla solo con las piernas.
        """
        if not com_xyz:
            ctrl.tasks = [t_apoyo, t_com_xy, t_palmas, t_ori, t_pelvis, t_post]
        elif palmas:  # soltar: la altura del CoM queda fija y las palmas se abren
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

    # ------------------------------------------------------------ etapas
    # Cada etapa de pie da ref(s) -> dict(caja=centro deseado o None, psi=yaw de la caja,
    # palmas=(P, R) o None, com=xy o xyz). La de caminar se resuelve aparte (LIP + MPC).
    ctx = {}  # valores que se conocen al llegar a cada etapa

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

    d_caja = np.r_[c_rec[:2] - com0[:2]]  # caja respecto del CoM (marco del robot)

    # Altura de la caja: sube y baja con el CoM (dz). Al pasar a la pila de caminar el CoM z
    # queda fijado por la tarea CoM (las piernas ya no ayudan a las palmas): si la pelvis se
    # endereza 7 cm y la caja se queda a la misma altura, los brazos tienen que bajar, la
    # muñeca (pitch ±26°) llega a su límite en 0.2 s y la caja resbala. Con la caja fija
    # respecto del CoM, los brazos conservan la postura que tenían al levantarla.
    alt = {"dz": 0.0}

    def caja_transporte(com_xy, psi):
        return np.r_[com_xy[:2] + rz(psi)[:2, :2] @ d_caja, z_transporte + alt["dz"]]

    def ref_preparar(s):
        # Altura: la pelvis baja a la altura de la Fase 4 (pelvis inicial - BAJADA_COM). Con
        # los brazos adelante y la caja, "CoM 5 cm abajo" dejaba la pelvis 4 cm más baja,
        # rodillas 8° más flexionadas y el tobillo roll de la pierna libre en su límite
        # (±15°) al balancearse de lado: el pie libre se inclinaba y la punta tocaba el piso.
        z_obj = ctx["com_ini"][2] + (pelvis0_z - args.bajada) - ctx["pelvis_ini"]
        com, dcom = interpolate_vec(ctx["com_ini"], np.r_[com0[:2], z_obj], s, ctx["T"])
        alt["dz"] = com[2] - ctx["com_ini"][2]
        return dict(caja=caja_transporte(com, 0.0), psi=0.0, com=com, dcom=dcom)

    def ref_dejar(s):
        # Dejar la caja agachándose con los brazos bloqueados: las piernas bajan el CoM hasta
        # que la caja toca la mesa B (más simple y robusto que volver a las tareas de palmas:
        # al enderezarse con la caja adelante el tobillo pitch saturaba y el robot caía).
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
            titulo="Inicio frente a la mesa A",
            texto="Caja de 3 kg sobre la mesa A (1.00 m)",
        ),
        dict(
            nombre="acercar",
            T=3.5,
            ref=ref_acercar,
            fuerza=cero,
            color=AZ,
            titulo="Acercar las manos a la caja",
            texto="El robot se agacha solo (tarea Palmas)",
        ),
        dict(
            nombre="apretar",
            T=1.5,
            ref=ref_apretar,
            fuerza=suave,
            color=NA,
            tomar=True,
            titulo="Apretar la caja",
            texto="Fuerza de apriete J^T f hasta 2 N_min por palma",
        ),
        dict(
            nombre="levantar",
            T=2.0,
            ref=ref_levantar,
            fuerza=uno,
            color=NA,
            rampa_carga=True,
            titulo="Levantar la caja",
            texto="Su masa entra al modelo en rampa",
        ),
        dict(
            nombre="preparar",
            T=1.5,
            ref=ref_preparar,
            fuerza=uno,
            color=MO,
            com_xyz=True,
            titulo="Preparar la caminata",
            texto=f"El CoM (robot + caja) baja "
            f"{100*BAJADA_COM:.0f} cm; la caja queda fija respecto del CoM",
        ),
        dict(nombre="caminar", T=plan.duracion, fuerza=uno, color=MO, caminar=True),
        dict(
            nombre="dejar",
            T=2.0,
            ref=ref_dejar,
            fuerza=uno,
            color=MO,
            com_xyz=True,
            titulo="Dejar la caja sobre la mesa B",
            texto="Brazos bloqueados: las piernas bajan el CoM hasta apoyar la caja",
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
            titulo="Soltar la caja",
            texto="La masa sale del modelo en rampa y el apriete baja a 0",
        ),
        dict(
            nombre="retirar",
            T=2.5,
            ref=ref_retirar,
            fuerza=cero,
            color=AZ,
            titulo="Retirar las manos",
            texto="Manos en guardia, lejos de la caja",
        ),
        dict(
            nombre="volver",
            T=2.0,
            ref=ref_volver,
            fuerza=cero,
            color=GR,
            titulo="Volver a la postura inicial",
            texto="",
        ),
        dict(
            nombre="final",
            T=1.0,
            ref=ref_final,
            fuerza=cero,
            color=VE,
            titulo="TERMINADO",
            texto="Caja llevada de la mesa A a la mesa B: tomar, girar, caminar, dejar",
        ),
    ]

    # ------------------------------------------------------------ registro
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
        print(f"[{i_et:2d}/{len(etapas)}] {E['nombre']}")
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
                f"   LIP: z_c = {z_c:.3f} m (CoM de robot + caja), omega = "
                f"{np.sqrt(G / z_c):.2f} 1/s"
            )
            for sgi in plan.segmentos:
                if sgi["tipo"] == "SS":
                    hud.huella(f"plan_{sgi['paso']}", rectangulo_pie(*sgi["destino"]), VIOLETA)
        else:
            pila(E.get("com_xyz", False), palmas=E.get("palmas", False))
            hud.texto(0, f"Fase 5 - {i_et}/{len(etapas)}: {E['titulo']}", E["color"], 1.5)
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
            # cuánto bajar: altura medida de la caja (resbala ~1 cm al caminar) sobre la mesa
            ctx["baja"] = max(
                almacen.pose_caja(c, caja)[0][2] - (ALTURA_B + c_caja / 2) + 0.004, 0.0
            )
            print(f"   la caja está {100*ctx['baja']:.1f} cm sobre la mesa B: el CoM baja eso")
        if E["nombre"] == "soltar":
            confirmar_apoyo_caja(c, caja, mesas[2])
            robot.t_suelta = robot.t_fisico
            tomada = False
            # la caja quedó entre las palmas del modelo: se abren desde ahí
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

            # ---------------------------------------------- carga (rampas)
            if E.get("rampa_carga") and tomada:
                cambiar_carga(suave(s / RAMPA_CARGA))
                carga_activa = True
            if E.get("rampa_descarga") and carga_activa:
                frac = 1.0 - suave(min(s / RAMPA_CARGA, 1.0))
                cambiar_carga(frac)
                carga_activa = frac > 0

            # ---------------------------------------------- referencias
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
                        print(f"   QP del MPC sin solución en t = {t_global:.2f} s")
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
                # Marco de transporte: caja fija respecto del CoM del LIP y del yaw de la pelvis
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

            # ---------------------------------------------- HQP + modelo de referencia
            dq = ctrl.get_control(modelo)
            modelo.integrate(dq, CONTROL_DT)
            f_ap = n_apriete * E["fuerza"](s)
            brazos.referencia(modelo.qa, dq[6:], brazos.feedforward(medido, f_ap)[0])
            robot.set_joints_parcial(ip, modelo.qa[ip], dq[6:][ip])
            cop, fz_pie = simular(robot, brazos, N_SUBSTEPS)

            # ---------------------------------------------- medición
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
            # Deslizamiento de la caja en las manos: caja en el marco de las palmas
            pl, pr = medido.pose(PALM_FRAMES["L"]), medido.pose(PALM_FRAMES["R"])[0]
            rel = pl[1].T @ (pos_caja - 0.5 * (pl[0] + pr))
            if tomada and rel0 is None and E["nombre"] == "levantar":
                rel0 = rel
            desliz = np.linalg.norm(rel - rel0) if (rel0 is not None and tomada) else np.nan
            malos = [
                (nombre_link[ct[3]], "mesa " + "AABB"[i_m])
                for i_m, mz in enumerate(mesas)
                for ct in p.getContactPoints(bodyA=robot.body_id, bodyB=mz, physicsClientId=c)
            ]
            malos += [
                (nombre_link[ct[3]], "caja")
                for ct in p.getContactPoints(bodyA=robot.body_id, bodyB=caja, physicsClientId=c)
                if ct[3] not in ids_mano_todos or E["nombre"] in FASES_SIN_CAJA
            ]
            for clave in set(malos):
                if clave not in contactos_malos:
                    print(f"   ! contacto no deseado t={t_global:.2f} s: {clave[0]} con {clave[1]}")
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
                # inclinación del pie: (roll, pitch) de la planta en su propio marco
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
                    f"t = {t_global:4.1f} s   caja z = {pos_caja[2]:.3f} m   apriete "
                    f"L/R = {fp['L'][0]:.0f} / {fp['R'][0]:.0f} N (minimo {n_min:.0f} N)"
                    + (
                        f"   deslizamiento en las manos = {1000*desliz:.1f} mm"
                        if np.isfinite(desliz)
                        else ""
                    ),
                    vis.AZUL,
                    1.1,
                )
                hud.texto(
                    3,
                    f"Balance: margen CoP = {100*m_cop:.1f} cm   error CoM = "
                    f"{100*log['error_CoM'][-1]:.1f} cm   masa en el modelo = "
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
                print(f"¡Posible caída en t = {t_global:.2f} s! Se detiene la secuencia.")
                hud.texto(0, "CAIDA DETECTADA", vis.ROJO, 1.6)
                caido = True
                break
            if tomada and E["nombre"] != "apretar" and pos_caja[2] < 0.8:
                print(f"¡La caja se cayó de las manos en t = {t_global:.2f} s!")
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
                capturas.append((f"paso {sg['paso']}  t={t_global:.1f} s", captura(c, com, gui)))
        if caido:
            break
        if E.get("tomar"):
            confirmar_agarre(c, robot.body_id, caja, ids_mano, args.masa, mu)
            robot.t_agarre = robot.t_fisico
            tomada = True
            fp = almacen.fuerzas_palmas(c, robot.body_id, caja, ids_mano)
            print(
                f"   Caja tomada: fuerza normal L = {fp['L'][0]:.1f} N, R = {fp['R'][0]:.1f} N "
                f"(mínimo {n_min:.1f} N)"
            )
        if E["nombre"] in ("levantar", "caminar", "dejar", "final", "acercar"):
            capturas.append((f"{E['nombre']}  t={t_global:.1f} s", captura(c, com, gui)))

    # ------------------------------------------------------------ resultados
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
    print("Gráficas guardadas en:", CARPETA_RES)
    for r in rutas:
        print("   ", os.path.basename(r))
    if gui:
        import matplotlib.pyplot as plt

        print("\nCierra las ventanas de las gráficas y luego la de PyBullet para terminar.")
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
    """Registra el fin del vuelo planificado; el contacto se confirma aparte."""
    f = sg["libre"]
    pose = modelo.pose(SOLE_FRAMES[f])
    # Se conserva la pisada del plan, no la pose integrada.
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
            f"gira {giro:+.0f} grados"
            if abs(giro) > 0.5
            else f"avanza {100*np.linalg.norm(sg['destino'][0][:2]-sg['plan'][f][0][:2]):.0f} cm"
        )
        titulo = f"Paso {sg['paso']}/{n} con la caja: apoyo simple sobre el pie {NOMBRE_PIE[s]}"
        texto = (
            f"El pie {NOMBRE_PIE[f]} {mov}; la caja va fija respecto del CoM del LIP "
            "y del yaw de la pelvis"
        )
        color = COLOR_PIE[s]
    else:
        titulo = (
            f"Paso {sg['paso']}/{n}: doble apoyo"
            if 0 < sg["paso"] < n
            else (
                "Inicio de la caminata con la caja"
                if sg["paso"] == 0
                else "Ultimo doble apoyo: el MPC frena el CoM frente a la mesa B"
            )
        )
        texto = "El ZMP pasa de un pie al otro (LIP + MPC, clase 07)"
        color = vis.GRIS
    hud.texto(0, "Fase 5 - " + titulo, color, 1.5)
    hud.texto(1, texto, vis.GRIS, 1.15)


# ============================================================================
# Resumen y gráficas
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
    print("RESULTADOS - Fase 5: tomar la caja, girar, caminar y dejarla en la mesa B")
    print("=" * 72)
    print(f"Ciclo completo (sin caída, caja en la mesa B): {'sí' if final['ok'] else 'NO'}")
    print(
        f"Caja final: error de posición {100*final['err']:.1f} cm, yaw {final['err_yaw']:.1f}°, "
        f"inclinación {final['incl']:.1f}°  (sobre la mesa: {'sí' if final['sobre_mesa'] else 'no'})"
    )
    t_et = {n: CONTROL_DT * (et == i + 1).sum() for i, n in enumerate(nombres_et)}
    print(
        f"Tiempos: tomar {t_et['inicio']+t_et['acercar']+t_et['apretar']+t_et['levantar']:.1f} s"
        f", preparar {t_et['preparar']:.1f} s, caminar {t_et['caminar']:.1f} s, dejar "
        f"{sum(t_et[n] for n in nombres_et[6:]):.1f} s, total {log['t'][-1]:.1f} s"
    )
    if cam.any():
        d = np.linalg.norm(log["com"][cam][-1, :2] - log["com"][cam][0, :2])
        print(
            f"Pasos / recorrido del CoM / yaw final   : {len(pisadas)} / {100*d:.0f} cm / "
            f"{np.rad2deg(log['yaw'][-1]):.1f}°"
        )
    print(
        f"QP del MPC: tiempo medio / fallos       : {np.nanmean(log['mpc_ms']):.1f} ms / "
        f"{mpc.fallos if mpc else '-'}"
    )
    print("-- Caja --")
    print(
        f"Apriete mín. mientras la lleva (L / R)  : {np.nanmin(log['fn_L'][llevando]):.0f} / "
        f"{np.nanmin(log['fn_R'][llevando]):.0f} N  (N_min = {n_min:.1f} N)"
    )
    print(
        f"Deslizamiento máx. de la caja en manos  : {1000*np.nanmax(log['desliz']):.1f} mm "
        f"(caminando: {1000*np.nanmax(np.where(cam, log['desliz'], np.nan)):.1f} mm)"
    )
    e_caja = np.linalg.norm(log["caja"] - log["caja_des"], axis=1)
    print(
        f"Error máx. caja vs referencia (llevando): {100*np.nanmax(e_caja[llevando]):.1f} cm"
        f"   (caminando: {100*np.nanmax(e_caja[cam]):.1f} cm)"
    )
    print("-- Balance --")
    m_cop = log["margen_CoP"]
    print(
        f"Margen mín. CoP SIN FILTRO (todo/simple): {100*np.nanmin(m_cop):.2f} / "
        f"{100*np.nanmin(m_cop[simple]) if simple.any() else np.nan:.2f} cm"
    )
    print(
        f"Error máx. CoM xy (de pie / caminando)  : {100*log['error_CoM'][~cam].max():.2f} / "
        f"{100*log['error_CoM'][cam].max() if cam.any() else np.nan:.2f} cm"
    )
    print(f"Error máx. pies de apoyo                : {1000*log['error_soporte'].max():.1f} mm")
    print("-- Articulaciones --")
    filt = gr.filtrar(log["tau_rel"], int(round(0.1 / CONTROL_DT)))
    sat = (log["tau_rel"] > 0.95).any(axis=1)
    print(
        f"Torque > 95% del límite en el {100*sat.mean():.1f}% del tiempo "
        f"(caminando {100*sat[cam].mean() if cam.any() else 0:.1f}%)"
    )
    print("   articulación               pico inst. / media 0.1 s / tiempo > 95%")
    for j in np.argsort(-filt.max(0))[:6]:
        print(
            f"   {nombres[j]:26s} {100*log['tau_rel'][:, j].max():5.0f}% / "
            f"{100*filt[:, j].max():5.0f}% / {100*(log['tau_rel'][:, j] > 0.95).mean():4.1f}%"
        )
    print(
        f"Contactos no deseados                   : "
        f"{', '.join(f'{a} con {b} ({n})' for (a, b), n in malos.items()) or 'ninguno'}"
    )
    print(f"Fallas numéricas del HQP                : {getattr(ctrl, 'fallos', 0)}")
    print("=" * 72)


def graficas(log, etapas, pisadas, capturas, geo, n_min, sufijo, mostrar):
    plt = gr.preparar_matplotlib(mostrar)
    t = log["t"]
    et = log["etapa"].astype(int)
    nombres_et = [E["nombre"] for E in etapas]
    rutas = []
    C = gr.COLORES

    # ---- 1. Vista superior
    fig, ax = plt.subplots(figsize=(8.5, 8))
    for i, (esq, nom, col) in enumerate(
        zip(geo["mesas"], ("mesa A", "mesa B"), ("#c9a27e", "#8fb0d0"))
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
        label="ZMP planificado (MPC)",
    )
    ax.plot(log["com"][:, 0], log["com"][:, 1], color=C["com"], lw=1.5, label="CoM medido")
    ax.plot(
        log["caja"][:, 0], log["caja"][:, 1], color="tab:orange", lw=2.5, label="centro de la caja"
    )
    a, b = almacen.DIMS_CAJA[:2]
    for cc, yaw, ls, lab in (
        (geo["c_rec"], 0.0, "--", "caja al inicio"),
        (geo["c_meta"], geo["yaw_meta"], ":", "caja: destino"),
        (log["caja"][-1], log["yaw_caja"][-1], "-", "caja al final"),
    ):
        R = rz(yaw)[:2, :2]
        esq = cc[:2] + np.array([[-a, -b], [a, -b], [a, b], [-a, b]]) / 2 @ R.T
        ax.plot(*gr.rectangulo_cerrado(esq).T, color="tab:brown", ls=ls, lw=1.5, label=lab)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Vista superior: tomar en A, girar en el sitio, caminar y dejar en B")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    rutas.append(gr.guardar(fig, CARPETA_RES, f"fase5_1_vista_superior{sufijo}.png"))

    # ---- 2. Series de tiempo
    fig, axs = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
    desc = [E["nombre"] for E in etapas]
    for i, axx in enumerate(axs):
        gr.sombrear_fases(axx, t, et, etiquetas=(i == 0))
        gr.sombrear_apoyo(axx, t, log["apoyo"])
    axs[0].plot(t, log["caja"][:, 2], color="tab:orange", label="caja z (medida)")
    axs[0].plot(t, log["caja_des"][:, 2], "k--", lw=1, label="caja z (deseada)")
    axs[0].axhline(
        1.0 + almacen.DIMS_CAJA[2] / 2, color="0.5", ls=":", lw=1, label="caja apoyada en una mesa"
    )
    axs[0].set_ylabel("altura [m]")
    axs[0].legend(loc="lower right", ncol=3)
    axs[0].set_title("Caja: altura, apriete y deslizamiento en las manos")
    axs[1].plot(t, gr.filtrar(log["fn_L"], 5), color=C["pie_L"], label="palma izq.")
    axs[1].plot(t, gr.filtrar(log["fn_R"], 5), color=C["pie_R"], label="palma der.")
    axs[1].axhline(n_min, color="r", ls="--", lw=1, label=f"N_min = {n_min:.0f} N")
    axs[1].set_ylabel("fuerza normal [N]")
    axs[1].legend(loc="upper right", ncol=3)
    axs[2].plot(t, 1000 * log["desliz"], color="tab:brown")
    axs[2].set_ylabel("caja respecto de\nlas palmas [mm]")
    axs[3].plot(
        t, 100 * log["margen_CoP"], color=C["cop"], lw=0.5, alpha=0.4, label="margen CoP crudo"
    )
    axs[3].plot(
        t, 100 * gr.filtrar(log["margen_CoP"]), color=C["cop"], label="margen CoP (solo visual)"
    )
    axs[3].plot(t, 100 * log["error_CoM"], color=C["com"], label="error CoM xy")
    axs[3].axhline(0, color="k", lw=0.8)
    axs[3].set_ylabel("[cm]")
    axs[3].set_xlabel("t [s]")
    axs[3].legend(loc="upper right", ncol=2)
    fig.text(
        0.5,
        0.005,
        "Etapas: " + "   ".join(f"{i+1}) {d}" for i, d in enumerate(desc)),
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
    ax.set_ylabel("|torque| / límite [%] sin filtro")
    ax.set_xlabel("t [s]")
    ax.set_title("Las 6 más exigidas · log 100 Hz; datos 500 Hz en diagnóstico común")
    ax.legend(loc="upper left", ncol=3)
    rutas.append(gr.guardar(fig, CARPETA_RES, f"fase5_3_torques{sufijo}.png"))

    # ---- 4. Capturas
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
        fig.suptitle("Fase 5: tomar la caja, girar, caminar y dejarla en la mesa B")
        rutas.append(gr.guardar(fig, CARPETA_RES, f"fase5_4_capturas{sufijo}.png"))
    if not mostrar:
        plt.close("all")
    return rutas


NOMBRES_MOTOR = []

if __name__ == "__main__":
    raise SystemExit(ejecutar(main))
