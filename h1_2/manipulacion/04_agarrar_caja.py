"""
Fase 3 (H1-2): tomar una caja con las dos manos y llevarla a otra mesa (de pie).

La caja (3 kg) está en una mesa de 1.00 m frente al robot y debe dejarse en otra igual a
su derecha. El robot no camina: se agacha, aprieta la caja entre las palmas, la levanta,
gira la cintura y la deposita. La caja se sostiene solo por fricción (sin dedos ni uniones fijas).

Base teórica (igual que la Fase 2):
  - Clase 06: control cinemático jerárquico con HQP (ProxQP).
  - Clase 07: CoM, CoP y polígono de soporte como medidas de balance.
  - Agarre por fricción: 2 mu N >= m g con la caja quieta. No considera el giro de la
    caja ni su aceleración, por eso se aprieta con más fuerza.
  - Carga conocida: al tomar la caja, su masa e inercia se suman al modelo de
    Pinocchio (a las muñecas). Así la tarea del CoM controla el CoM de robot + caja y
    el robot se inclina hacia atrás para compensarla.
  - Brazos por torque (humanoide/brazos.py): tau = g(q) + Kp e + Kd de + J^T f. Un
    servo de posición no regula directamente la fuerza; J^T f aporta una fuerza
    nominal N = factor * N_min (factor 2 por defecto), sin realimentación de fuerza.

Jerarquía de tareas (de mayor a menor prioridad):
  1) Pies (6D x 2) > 2) CoM xy > 3) Palmas (posición, 2 x 3D) >
  4) Palmas (orientación) > 5) Pelvis (orientación) > 6) Postura

Uso (entorno pibot, desde esta carpeta):
  python 04_agarrar_caja.py                       # con ventana
  python 04_agarrar_caja.py --sin-gui
  python 04_agarrar_caja.py --masa 5              # caja más pesada
  python 04_agarrar_caja.py --apriete 1.2         # apretar solo 1.2 N_min
  python 04_agarrar_caja.py --sin-carga-en-modelo # comparación: el modelo ignora la caja
  python 04_agarrar_caja.py --agarre restriccion  # agarre ideal (unión fija), de respaldo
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

# Ganancias de las tareas
K_PIES, K_COM, K_PALMAS, K_ORI, K_PELVIS, K_POSTURA = 5.0, 10.0, 5.0, 3.0, 2.0, 1.0
# Lazo externo de balance (integral del error de CoM). Aquí va apagado: con la caja, KI = 2
# hace oscilar al robot y cae al girar. Se puede probar con --ki.
KI_COM, CORR_MAX = 0.0, 0.03

# Estación de trabajo
X_CAJA = 0.38  # distancia del eje del robot al centro de la caja al tomarla [m]
BORDE_MESA = 0.26  # distancia del eje del robot al borde de la mesa de recogida
X_ENTREGA = 0.40  # distancia al centro de la caja al dejarla [m]
BORDE_ENTREGA = 0.36  # borde de la mesa de entrega. A 0.26 m el codo derecho
# chocaba con ella al agacharse para tomar la caja.
INCL_PALMA = 0.0  # inclinación del antebrazo (giro sobre la normal de la
# palma; la cara de agarre sigue vertical). Con 0.5 rad los
# codos suben y los brazos tocan el borde de la caja.
ALTURA_RECOGER = 1.00  # mesa de recogida (frente). Con 0.90 m la pelvis baja a
# 0.76 m, las rodillas llegan a 300 Nm y los pies deslizan
# 15 mm; con 1.00 m: pelvis 0.82 m y deslizamiento ~5 mm.
ALTURA_ENTREGAR = 1.00  # mesa de entrega (derecha). Con 1.05 m las muñecas rozan
# la caja al retirarse.
YAW_ENTREGAR = np.deg2rad(-80)
HOLGURA = 0.05  # separación de cada palma a la caja antes de apretar [m]
APRIETE = 0.003  # la referencia de cada palma entra 3 mm en la caja [m]
# (la fuerza de apriete la pone J^T f, no este valor)
ELEVACION = 0.06  # altura extra al transportar sobre la mesa de entrega [m]
# Pose de "guardia" para girar de vuelta tras soltar la caja: manos altas y cerca del
# pecho, antebrazos casi verticales. Así todo el brazo queda más cerca del eje del robot
# (< 0.27 m) que la cara de la caja (0.28 m) y el giro no puede tocarla. Probado:
#  - retroceder a la misma altura con las manos separadas: el brazo derecho barre un
#    arco de radio ~0.28 m y empuja la caja;
#  - subir sobre la caja con antebrazos horizontales: pelvis inclinada 34° (inalcanzable).
R_GUARDIA, Z_GUARDIA, INCL_GUARDIA = 0.18, 1.28, -1.2
MEDIO_ANCHO_GUARDIA = 0.13  # palmas en guardia más juntas: codos pegados al tronco
RAMPA_CARGA = 0.4  # fracción de "levantar" en que la masa entra al modelo
BUSQUEDA_ENTREGA_S = 2.0  # espera acotada para transferir peso al destino
VELOCIDAD_ENTREGA = 0.005  # descenso de referencia durante búsqueda [m/s]
DESCENSO_ENTREGA_MAX = 0.01  # límite de búsqueda [m]; no mueve directamente la caja

TAREAS = ("Pies", "CoM", "Palmas", "Orientacion", "Pelvis", "Postura")
CAMARA = dict(objetivo=(0.15, -0.15, 0.8), distancia=2.6, yaw=225, pitch=-25)
# Fases en que las manos no deben tocar la caja (antes de tomarla y después de soltarla)
FASES_SIN_CAJA = ("inicio", "acercar", "retirar", "regresar", "volver", "final")
CAMARA_GUI = (2.6, 225, -25, [0.15, -0.15, 0.8])
CARPETA_RES = os.path.join(CARPETA_PROYECTO, "resultados")


def rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def suave(s):
    """Perfil quíntico h(s) (velocidad y aceleración nulas en los extremos)."""
    s = float(np.clip(s, 0.0, 1.0))
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def interp_rot(R0, R1, h):
    """Interpolación geodésica de rotaciones: R0 exp(h log(R0^T R1))."""
    return R0 @ pin.exp3(h * pin.log3(R0.T @ R1))


# ============================================================================
# Referencias: cada fase da, para s en [0, 1], las posiciones deseadas de las dos
# palmas, su orientación y la pose deseada de la caja (si la lleva).
# ============================================================================
def ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def palmas_de_caja(c, yaw, medio_ancho, incl=INCL_PALMA):
    """
    Palmas a cada lado de una caja con centro c y orientación yaw. Orientación deseada
    de las palmas: Rz(yaw) Ry(incl), es decir, la normal de la palma (eje y) paralela
    al eje y de la caja; incl > 0 inclina el antebrazo hacia abajo, < 0 hacia arriba.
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
        # fuerza(s): fracción de la fuerza de apriete nominal en la fase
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

    # ref(s) -> (palmas {"L","R"}, R_palmas {"L","R"}, centro_caja_des o None, yaw_des)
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
        # de junto a la caja (palmas abiertas, por fuera de sus lados) a la guardia
        h = suave(s)
        r = (1 - h) * X_ENTREGA + h * R_GUARDIA
        z = (1 - h) * (z_ent + 0.003 - ajuste_entrega['dz']) + h * Z_GUARDIA
        incl = (1 - h) * INCL_PALMA + h * INCL_GUARDIA
        a = (1 - h) * libre + h * MEDIO_ANCHO_GUARDIA
        P, R = palmas_de_caja(en_arco(YAW_ENTREGAR, z, r), YAW_ENTREGAR, a, incl)
        return P, {"L": R, "R": R}, None, None

    def regresar(s):
        # gira de vuelta al frente en guardia (el brazo no alcanza la caja)
        yaw = (1 - suave(s)) * YAW_ENTREGAR
        P, R = palmas_de_caja(
            en_arco(yaw, Z_GUARDIA, R_GUARDIA), yaw, MEDIO_ANCHO_GUARDIA, INCL_GUARDIA
        )
        return P, {"L": R, "R": R}, None, None

    P_frente, R_frente = palmas_de_caja(
        en_arco(0.0, Z_GUARDIA, R_GUARDIA), 0.0, MEDIO_ANCHO_GUARDIA, INCL_GUARDIA
    )

    def volver(s):
        # de vuelta a la pose inicial de las palmas (interpolación suave, sin saltos)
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
        "inicio",
        "Inicio: de pie frente a la mesa de recogida",
        f"Caja de carton en la mesa ({ALTURA_RECOGER:.2f} m); el HQP mantiene la postura",
        GR,
        1.0,
        quieto,
    )
    fase(
        "acercar",
        "acercar",
        "Acercar las manos a los lados de la caja",
        f"Tarea 3 (palmas) baja las manos a {100*HOLGURA:.0f} cm de la caja: el robot "
        "se agacha solo",
        AZ,
        3.5,
        acercar,
    )
    fase(
        "apretar",
        "apretar",
        "Apretar la caja entre las palmas",
        "Las palmas tocan la caja y la fuerza de apriete J^T f sube hasta N",
        NA,
        1.5,
        apretar,
        fuerza=suave,
        tomar_al_final=True,
    )
    fase(
        "levantar",
        "levantar",
        "Levantar la caja",
        "Solo la friccion sostiene la caja; su masa entra al modelo en rampa",
        NA,
        2.0,
        levantar,
        fuerza=lleno,
        rampa_carga=True,
    )
    fase(
        "girar",
        "girar",
        f"Girar {abs(np.rad2deg(YAW_ENTREGAR)):.0f} grados hacia la " "mesa de entrega",
        "La cintura gira; el CoM (robot + caja) se mantiene fijo",
        MO,
        3.0,
        girar,
        fuerza=lleno,
    )
    fase(
        "bajar",
        "bajar",
        f"Bajar la caja sobre la mesa de entrega ({ALTURA_ENTREGAR:.2f} m)",
        "La caja se apoya suavemente en la mesa",
        MO,
        2.0,
        bajar,
        fuerza=lleno,
        ajuste_entrega=ajuste_entrega,
    )
    fase(
        "soltar",
        "soltar",
        "Soltar: abrir las palmas",
        "La caja sale del modelo en rampa y la fuerza de apriete baja a 0",
        AZ,
        1.5,
        soltar,
        fuerza=lambda s: 1.0 - suave(s),
        soltar_al_inicio=True,
        rampa_descarga=True,
    )
    fase(
        "retirar",
        "retirar",
        "Retirar las manos",
        "Manos en guardia: altas y cerca del pecho, lejos de la caja",
        AZ,
        2.5,
        retirar,
    )
    fase(
        "regresar",
        "regresar",
        "Girar de vuelta al frente",
        "La cintura vuelve al frente sin tocar la caja entregada",
        AZ,
        2.5,
        regresar,
    )
    fase(
        "volver",
        "volver",
        "Volver a la postura inicial",
        "Las palmas vuelven a su pose inicial",
        GR,
        2.0,
        volver,
    )
    fase("final", "final", "TERMINADO", "Caja transferida de una mesa a la otra", VE, 1.0, quieto)
    destino = (en_arco(YAW_ENTREGAR, z_ent, X_ENTREGA), YAW_ENTREGAR)
    return F, c_rec, destino


# ============================================================================
def com_relativo(modelo):
    pies = modelo.feet()
    return modelo.com()[0][:2] - 0.5 * (pies["L"][0][:2] + pies["R"][0][:2])


def yaw_de(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def simular(robot, brazos, n):
    """n pasos de simulación; el PD de los brazos se recalcula en cada paso.
    Devuelve el CoP promediado (ponderado por fuerza) y la fuerza normal media."""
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
        help="coordinado (predeterminado): posición y referencias PD en torque; retenido: comparación anterior; interpolado: solo posición",
    )
    ap.add_argument("--masa", type=float, default=almacen.MASA_CAJA)
    ap.add_argument("--agarre", choices=("friccion", "restriccion"), default="friccion")
    ap.add_argument(
        "--apriete",
        type=float,
        default=2.0,
        help="fuerza de apriete por palma, en múltiplos de N_min",
    )
    ap.add_argument(
        "--sin-carga-en-modelo",
        action="store_true",
        help="no agrega la caja al modelo (comparación)",
    )
    ap.add_argument("--sufijo", default="", help="sufijo para los nombres de las figuras")
    ap.add_argument("--ki", type=float, default=KI_COM, help="ganancia del lazo externo de CoM")
    args = ap.parse_args()
    gui = not args.sin_gui
    os.makedirs(CARPETA_RES, exist_ok=True)
    dims = almacen.DIMS_CAJA

    # ------------------------------------------------------------ escena
    robot = Robot(gui=gui, sim_dt=SIM_DT)
    c = robot.client
    robot.agarre_modelado = "friccion"
    modelo = Pin(robot.motor_names)  # modelo de referencia (lazo interno)
    medido = Pin(robot.motor_names)  # modelo con el estado medido
    qa0 = postura_nominal(robot.motor_names)
    ids_mano = {lado: [robot.link_ids[n] for n in GRIP_LINKS[lado]] for lado in "LR"}
    # Manos "de goma". spinningFriction: fricción de giro alrededor de la normal del
    # contacto. Sin ella la caja rota libremente alrededor del eje que une las dos palmas
    # (contacto puntual); una palma real tiene área y resiste ~ mu N r (r ~ 3 cm).
    # Preservar materiales de muñecas y antebrazos del modelo original.
    # El codo conserva su material, pero no se cuenta como contacto de palma.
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

    # Brazos por torque desde aquí; el resto sigue con servo de posición
    brazos = ControlBrazos(robot)
    ip = brazos.idx_pos
    for _ in range(int(0.3 / CONTROL_DT)):  # la caja se asienta en la mesa
        st = robot.get_state()
        medido.update(st["xb"], st["quat_b"], st["qa"])
        brazos.referencia(qa0, np.zeros(len(qa0)), brazos.feedforward(medido, 0.0)[0])
        robot.set_joints_parcial(ip, qa0[ip])
        simular(robot, brazos, N_SUBSTEPS)
    mu = almacen.FRICCION_CAJA * 1.0
    n_min = args.masa * 9.81 / (2 * mu)
    n_apriete = args.apriete * n_min
    print(
        f"Caja {args.masa:.1f} kg, mu = {mu:.2f}: fuerza normal mínima por palma "
        f"N_min = m g / (2 mu) = {n_min:.1f} N; se aprieta con {n_apriete:.1f} N"
    )

    # ------------------------------------------------------------ tareas
    t_pies = Task("Pies", "soporte", K_PIES).set_support(["L", "R"], pies0)
    t_com = Task("CoM", "com", K_COM, ejes="xy").set_reference(com0[:2])
    marcos = [PALM_FRAMES["L"], PALM_FRAMES["R"]]
    t_palmas = Task("Palmas", "posiciones", K_PALMAS, frames=marcos)
    t_palmas.set_reference(np.r_[palmas0["L"], palmas0["R"]])
    t_ori = Task("Orientacion", "orientaciones", K_ORI, frames=marcos)
    t_ori.set_reference([R_palmas0["L"], R_palmas0["R"]])
    t_pelvis = Task("Pelvis", "orientacion", K_PELVIS, frame=BASE_FRAME)
    t_pelvis.set_reference(modelo.pose(BASE_FRAME)[1])
    t_post = Task("Postura", "postura", K_POSTURA).set_reference(qa0)

    ctrl = Controlador(modelo.nv, dt=CONTROL_DT)
    robot.controlador_hqp = ctrl
    ctrl.add_limits(robot.q_min, robot.q_max, dq_max=np.minimum(robot.dq_max, 3.0))
    for t in (t_pies, t_com, t_palmas, t_ori, t_pelvis, t_post):
        ctrl.add_task(t)
    jerarquia = "  >  ".join(f"{i+1}) {n}" for i, n in enumerate(ctrl.task_names()))
    print("Jerarquía HQP:", jerarquia)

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
        hud.texto(0, f"Fase 3 - paso {i_fase}/{len(fases)}: {F['titulo']}", F["color"], 1.5)
        hud.texto(1, F["texto"], vis.GRIS, 1.15)
        hud.texto(4, "HQP (clase 06): " + jerarquia, vis.GRIS, 1.0)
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
            for n in ("Palmas", "Orientacion"):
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
                        f"   Apoyo de entrega confirmado 50 ms; descenso adicional de referencia "
                        f"{1000*F['ajuste_entrega']['dz']:.1f} mm"
                    )
                    break
                # Al tocar la mesa se transfiere el peso con el agarre todavía cerrado; si no, las manos
                # siguen sosteniendo la caja.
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

            # 1. Medición y lazo externo de balance
            st = robot.get_state()
            medido.update(st["xb"], st["quat_b"], st["qa"])
            err_rel = com_relativo(medido) - com_relativo(modelo)
            corr = np.clip(corr - args.ki * err_rel * CONTROL_DT, -CORR_MAX, CORR_MAX)

            # Carga en rampa: la masa de la caja entra al modelo mientras pasa de la
            # mesa a las manos (al inicio de "levantar"). Meterla de golpe da un pico de
            # torque en el tobillo (la tarea del CoM salta 1.6 cm).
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
            # Descarga en rampa al soltar (quitarla de golpe mueve la referencia del CoM
            # ~1.6 cm en un paso y el tobillo da un pico de torque)
            if F.get("rampa_descarga") and carga_activa:
                frac = 1.0 - suave(min(s / RAMPA_CARGA, 1.0))
                pos_caja, R_caja = almacen.pose_caja(c, caja)
                for m in (modelo, medido):
                    m.quitar_carga()
                    if frac > 0:
                        m.poner_carga(frac * masa_descarga_inicio, pos_caja, R_caja, dims)
                carga_activa = frac > 0

            # 2. Referencias
            P, Rp, c_des, yaw_des = F["ref"](s)
            P_sig = F["ref"](s_sig)[0]
            t_com.set_reference(com0[:2] + corr)
            if not F.get("sin_palmas"):
                ref = np.r_[P["L"], P["R"]]
                t_palmas.set_reference(ref, (np.r_[P_sig["L"], P_sig["R"]] - ref) / CONTROL_DT)
                t_ori.set_reference([Rp["L"], Rp["R"]])

            # 3. HQP e integración del modelo de referencia
            dq = ctrl.get_control(modelo)
            modelo.integrate(dq, CONTROL_DT)

            # 4. Brazos por torque (g + PD + J^T f), resto con servos; simulación
            f_ap = n_apriete * F["fuerza"](s)
            tau_ff, tau_g, tau_ap = brazos.feedforward(medido, f_ap)
            brazos.referencia(modelo.qa, dq[6:], tau_ff)
            robot.set_joints_parcial(ip, modelo.qa[ip], dq[6:][ip])
            cop, fz = simular(robot, brazos, N_SUBSTEPS)

            # 5. Medición
            st = robot.get_state()
            medido.update(st["xb"], st["quat_b"], st["qa"])
            com = medido.com()[0]
            pos_caja, R_caja = almacen.pose_caja(c, caja)
            # CoM solo del robot (sin la caja) para comparar
            com_robot = (medido.mass * com - medido.masa_carga * pos_caja) / (
                medido.mass - medido.masa_carga
            )
            poligono = medido.support_polygon()
            pies = medido.feet()
            rpy = np.array(p.getEulerFromQuaternion(st["quat_b"].tolist()))
            fp = almacen.fuerzas_palmas(c, robot.body_id, caja, ids_mano)
            # Contactos no deseados: robot contra las mesas, o la caja tocada por un
            # eslabón que no es de las manos
            malos = [
                (nombre_link[ct[3]], "mesa")
                for m in mesas
                for ct in p.getContactPoints(bodyA=robot.body_id, bodyB=m, physicsClientId=c)
            ]
            malos += [
                (nombre_link[ct[3]], "caja")
                for ct in p.getContactPoints(bodyA=robot.body_id, bodyB=caja, physicsClientId=c)
                if ct[3] not in ids_mano_todos or F["nombre"] in FASES_SIN_CAJA
            ]
            for clave in set(malos):
                if clave not in contactos_malos:
                    print(f"   ! contacto no deseado t={t_global:.2f} s: {clave[0]} con {clave[1]}")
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
            tau[brazos.idx] = brazos.tau  # brazos: torque comandado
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

            # 6. Visualización
            robot.dibujar_soporte(poligono, com)
            hud.marcadores(com, np.r_[com0[:2] + corr, com[2]], cop)
            if k % 5 == 0:
                hud.traza("caja", pos_caja, vis.NARANJA)
            if k % 10 == 0:
                hud.refrescar()
                e_caja = (100 * np.linalg.norm(pos_caja - c_des)) if c_des is not None else np.nan
                hud.texto(
                    2,
                    f"t = {t_global:4.1f} s   caja: z = {pos_caja[2]:.3f} m, error "
                    f"= {e_caja:.1f} cm   fuerza palmas L/R = {fp['L'][0]:.0f} / "
                    f"{fp['R'][0]:.0f} N (minimo {n_min:.0f} N)",
                    vis.AZUL,
                    1.1,
                )
                color_bal = vis.VERDE if min(m_com, m_cop) > 0.01 else vis.ROJO
                hud.texto(
                    3,
                    f"Balance: margen CoM (robot+caja) = {100*m_com:.1f} cm   "
                    f"margen CoP = {100*m_cop:.1f} cm   masa en el modelo: "
                    f"{medido.masa_carga:.1f} kg",
                    color_bal,
                    1.1,
                )
                hud.texto(
                    5,
                    "Holguras w: "
                    + "   ".join(
                        f"{n} {log['w_' + n][-1]:.0e}"
                        for n in TAREAS
                        if not np.isnan(log['w_' + n][-1])
                    ),
                    vis.GRIS,
                    1.0,
                )

            if st["xb"][2] < 0.5 or np.any(np.abs(rpy[:2]) > np.deg2rad(40)):
                print("¡Posible caída! Se detiene la secuencia.")
                hud.texto(0, "CAIDA DETECTADA", vis.ROJO, 1.6)
                caido = True
                break
            if gui:
                time.sleep(max(0.0, CONTROL_DT - (time.perf_counter() - t0)))
        if caido:
            break
        if buscar_apoyo and apoyo_persistente < 5:
            raise RuntimeError(
                'Entrega sin apoyo persistente: búsqueda agotada; no se abre el agarre'
            )

        # Al final de "apretar": la caja queda tomada
        if F.get("tomar_al_final"):
            # La masa de la caja se agrega al modelo en "levantar" (rampa), en la pose
            # medida de la caja expresada en las palmas de cada modelo.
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
                f"   Caja tomada: fuerza normal L = {fp['L'][0]:.1f} N, R = {fp['R'][0]:.1f} N"
                f" (mínimo {n_min:.1f} N)"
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

    # ------------------------------------------------------------ resultados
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
    print("RESULTADOS - Fase 3: tomar y transferir una caja (de pie)")
    print("=" * 70)
    print(
        f"Agarre: {args.agarre}   masa caja: {args.masa:.1f} kg   carga en el modelo: "
        f"{'NO' if args.sin_carga_en_modelo else 'sí'}"
    )
    print(f"Robot sin caída                        : {'sí' if not caido else 'NO'}")
    print(f"Caja entregada en la mesa (< 5 cm)     : {'SÍ' if final['ok'] else 'NO'}")
    print(
        f"  posición final {final['pos']}  error = {100*final['err']:.2f} cm, "
        f"error yaw = {final['err_yaw']:.1f}°, inclinación = {final['incl']:.1f}°"
    )
    print("-- Agarre --")
    if llevando.any():
        print(
            f"Error máx. caja vs referencia (llevándola): {100*np.nanmax(err_caja[llevando]):.2f} cm"
        )
        fmin = np.minimum(log['fn_L'], log['fn_R'])[llevando]
        print(
            f"Fuerza normal mín. por palma (llevándola) : {fmin.min():.1f} N   "
            f"(N_min = m g / 2 mu = {n_min:.1f} N)"
        )
        print(f"Fuerza normal media por palma             : {fmin.mean():.1f} N")
    print("-- Tareas del HQP --")
    for n in TAREAS:
        print(f"Holgura máx. w_{n:<12s}           : {np.nanmax(log['w_' + n]):.2e}")
    print(
        f"Error máx. palmas (modelo de referencia): {100*np.nanmax(log['err_palmas_ref']):.2f} cm"
    )
    print(f"Error máx. de soporte (pies)            : {1000*log['error_soporte'].max():.2f} mm")
    print(f"Fallas numéricas del HQP                : {getattr(ctrl, 'fallos', 0)}")
    print("-- Balance (clase 07) --")
    print(f"Margen mín. CoM (robot+caja) en el polígono: {100*np.nanmin(log['margen_CoM']):.2f} cm")
    print(f"Margen mín. CoP en el polígono            : {100*np.nanmin(log['margen_CoP']):.2f} cm")
    if llevando.any():
        d = np.nanmean(np.linalg.norm(log["com"][llevando, :2] - log["cop"][llevando], axis=1))
        print(f"|CoM - CoP| medio llevando la caja        : {100*d:.2f} cm")
    print(
        f"Pelvis: z mín = {log['pelvis_z'].min():.3f} m   inclinación máx. = "
        f"{np.rad2deg(max(np.abs(log['roll']).max(), np.abs(log['pitch']).max())):.1f}°"
    )
    print("-- Torques (fracción del máximo del URDF) --")
    print("   (resumen del log a 100 Hz; la media móvil es solo visualización)")
    print("   Consultar *_actuadores.csv y *_diagnostico_torques.png para datos a 500 Hz.")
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
        f"Error máx. de seguimiento articular     : {np.rad2deg(e_q.max()):.2f}° "
        f"(modelo de referencia vs robot)"
    )
    print(f"Violación de límites articulares       : {log['q_viol'].max():.1e} rad")
    print("=" * 70)


def graficas(log, fases, vistas, capturas, robot, n_min, args, mostrar):
    plt = gr.preparar_matplotlib(mostrar)
    t, fz = log["t"], log["fase"]
    suf = args.sufijo
    pie_fases = "Fases: " + "   ".join(f"{i+1}) {F['etiqueta']}" for i, F in enumerate(fases))
    rutas = []

    def pie(fig):
        fig.text(0.5, 0.005, pie_fases, ha="center", fontsize=8, color="0.3", wrap=True)

    # 1. Caja: posición, orientación y fuerzas de agarre -------------------------
    fig, axs = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    for i, (eje, col) in enumerate(zip("xyz", ("tab:blue", "tab:orange", "tab:green"))):
        axs[0].plot(t, log["caja"][:, i], color=col, label=f"caja {eje} medida")
        axs[0].plot(t, log["caja_des"][:, i], "--", color=col, label=f"{eje} deseada")
    axs[0].set_ylabel("posición [m]")
    axs[0].legend(loc="upper right", ncol=3, fontsize=8)
    axs[0].set_title(
        "Caja: seguimiento de la trayectoria y fuerzas del agarre por fricción", pad=16
    )
    axs[1].plot(t, np.rad2deg(log["yaw_caja"]), label="yaw caja medido")
    axs[1].plot(t, np.rad2deg(log["yaw_des"]), "--", label="yaw deseado")
    axs[1].set_ylabel("yaw [°]")
    axs[1].legend(loc="upper right")
    err = 100 * np.linalg.norm(log["caja"] - log["caja_des"], axis=1)
    axs[2].plot(t, err, color="k", label="error de posición de la caja")
    axs[2].set_ylabel("[cm]")
    axs[2].legend(loc="upper right")
    axs[3].plot(t, gr.filtrar(log["fn_L"]), label="palma izquierda")
    axs[3].plot(t, gr.filtrar(log["fn_R"]), label="palma derecha")
    axs[3].plot(t, log["f_apriete"], "k--", lw=1, label="fuerza de apriete comandada")
    axs[3].axhline(n_min, color="r", ls="--", label=r"$N_{min} = mg/(2\mu)$")
    axs[3].set_ylabel("fuerza normal [N]")
    axs[3].legend(loc="upper right")
    axs[3].set_xlabel("tiempo [s]")
    for i, ax in enumerate(axs):
        gr.sombrear_fases(ax, t, fz, etiquetas=(i == 0))
    pie(fig)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    rutas.append(gr.guardar(fig, CARPETA_RES, f"fase3_1_caja{suf}.png"))

    # 2. Balance con carga -----------------------------------------------------------
    fig, axs = plt.subplots(3, 1, figsize=(10, 8.5), sharex=True)
    for i, eje in enumerate("xy"):
        ax = axs[i]
        ax.plot(t, log["com"][:, i], color=gr.COLORES["com"], label=f"CoM {eje} robot + caja")
        ax.plot(t, log["com_robot"][:, i], ":", color="tab:purple", label=f"CoM {eje} solo robot")
        ax.plot(
            t,
            log["cop"][:, i],
            color=gr.COLORES["cop"],
            lw=0.5,
            alpha=0.4,
            label=f"CoP {eje} crudo",
        )
        ax.plot(
            t,
            gr.filtrar(log["cop"][:, i]),
            color=gr.COLORES["cop"],
            label=f"CoP {eje} medido (filtrado)",
        )
        ax.plot(t, log["com_des"][:, i], "--", color=gr.COLORES["com_des"], label="CoM deseado")
        ax.set_ylabel(f"{eje} [m]")
        ax.legend(loc="upper right", ncol=2, fontsize=8)
    axs[0].set_title("Balance con carga: el CoM de robot + caja se mantiene sobre los pies", pad=16)
    axs[2].plot(t, 100 * log["margen_CoM"], color=gr.COLORES["com"], label="margen CoM")
    axs[2].plot(
        t,
        100 * log["margen_CoP"],
        color=gr.COLORES["cop"],
        lw=0.5,
        alpha=0.4,
        label="margen CoP crudo",
    )
    axs[2].plot(
        t,
        100 * gr.filtrar(log["margen_CoP"]),
        color=gr.COLORES["cop"],
        label="margen CoP (filtrado)",
    )
    axs[2].axhline(0, color="k", ls="--", lw=1)
    axs[2].set_ylabel("margen [cm]")
    axs[2].legend(loc="upper right")
    axs[2].set_xlabel("tiempo [s]")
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
    axs[0].set_ylabel(r"holgura $\|w_i^*\|$")
    axs[0].legend(loc="upper right", ncol=3, fontsize=8)
    axs[0].set_title("Tareas del HQP: holguras y error de las palmas", pad=16)
    axs[1].plot(t, 100 * log["err_palmas_ref"], label="modelo de referencia (HQP)")
    axs[1].plot(t, 100 * log["err_palmas_real"], label="robot real (PyBullet)")
    axs[1].set_ylabel("error palmas [cm]")
    axs[1].legend(loc="upper right")
    axs[2].plot(t, log["pelvis_z"], color="tab:brown", label="altura de la pelvis")
    axs[2].set_ylabel("[m]")
    axs[2].legend(loc="upper right")
    axs[2].set_xlabel("tiempo [s]")
    for i, ax in enumerate(axs):
        gr.sombrear_fases(ax, t, fz, etiquetas=(i == 0))
    pie(fig)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    rutas.append(gr.guardar(fig, CARPETA_RES, f"fase3_3_tareas_hqp{suf}.png"))

    # 4. Torques ----------------------------------------------------------------------
    fig, axs = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for ax, grupo, titulo in ((axs[0], BRAZO, "Brazos"), (axs[1], PIERNA, "Piernas y cintura")):
        for n in grupo:
            i = robot.motor_names.index(n)
            ax.plot(
                t,
                100 * np.abs(log["tau"][:, i]) / robot.tau_max[i],
                label=f"{n.replace('_joint', '')} (máx {robot.tau_max[i]:.0f} Nm)",
            )
        ax.axhline(100, color="r", ls="--", lw=1)
        ax.set_ylabel("|torque| / máximo [%]")
        ax.legend(loc="upper right", ncol=2, fontsize=8)
        ax.set_title(titulo + " · log 100 Hz sin filtro; auditoría 500 Hz en diagnóstico común")
    axs[1].set_xlabel("tiempo [s]")
    for i, ax in enumerate(axs):
        gr.sombrear_fases(ax, t, fz, etiquetas=(i == 0))
    pie(fig)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    rutas.append(gr.guardar(fig, CARPETA_RES, f"fase3_4_torques{suf}.png"))

    # 5. Capturas -----------------------------------------------------------------------
    if capturas:
        cols = 5
        filas = int(np.ceil(len(capturas) / cols))
        fig, axs = plt.subplots(filas, cols, figsize=(3.4 * cols, 2.9 * filas))
        for ax in np.ravel(axs):
            ax.axis("off")
        for ax, (titulo, img) in zip(np.ravel(axs), capturas):
            ax.imshow(img)
            ax.set_title(titulo, fontsize=9)
        fig.suptitle("Fase 3: tomar la caja y llevarla a la otra mesa (fin de cada fase)")
        fig.tight_layout()
        rutas.append(gr.guardar(fig, CARPETA_RES, f"fase3_5_capturas{suf}.png"))
    return rutas


if __name__ == "__main__":
    raise SystemExit(ejecutar(main))
