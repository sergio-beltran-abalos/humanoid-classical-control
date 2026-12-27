"""
Visualización del humanoide roboto_origin (atom01) en PyBullet con sliders.

Modos:
  cinematico (por defecto): base fija (pies a ras del suelo), las articulaciones se fijan
                            directamente con resetJointState (sin dinámica).
  dinamico:                 base flotante sobre el suelo, gravedad activa y
                            control de posición en cada articulación (PD de
                            PyBullet con los torques máximos del URDF).

Uso (con el entorno conda "pibot"):
  python 01_visualizar_humanoide.py
  python 01_visualizar_humanoide.py --modo dinamico
"""
import argparse
import os
import time

import pybullet as p
import pybullet_data

# Rutas relativas a este archivo (funciona sin importar desde dónde se ejecute)
CARPETA = os.path.dirname(os.path.abspath(__file__))
URDF_PATH = os.path.join(CARPETA, "urdf", "roboto_origin.urdf")

# Con q = 0, la planta de los pies está 0.757 m por debajo de base_link
ALTURA_BASE = 0.76
DT = 1.0 / 240.0


# ---------------------------------------------------------------------------
# Funciones auxiliares
# ---------------------------------------------------------------------------
def get_movable_joints(body_id):
    """Devuelve las articulaciones REVOLUTE/PRISMATIC con sus límites y torque máximo."""
    j_movibles = []
    for j in range(p.getNumJoints(body_id)):
        info = p.getJointInfo(body_id, j)
        if info[2] in (p.JOINT_REVOLUTE, p.JOINT_PRISMATIC):
            j_movibles.append({
                "indice": j,
                "nombre": info[1].decode(),
                "inferior": info[8],
                "superior": info[9],
                "torque_max": info[10],
            })
    return j_movibles


def imprimir_articulaciones(j_movibles):
    print(f"\nArticulaciones móviles: {len(j_movibles)}")
    print(f"{'idx':>3}  {'nombre':<26} {'inf':>7} {'sup':>7} {'tau_max':>8}")
    for j in j_movibles:
        print(f"{j['indice']:>3}  {j['nombre']:<26} {j['inferior']:>7.2f} "
              f"{j['superior']:>7.2f} {j['torque_max']:>8.1f}")


# Nombres en español para los sliders (el nombre del URDF va entre corchetes)
ETIQUETAS = {
    "thigh_yaw": "cadera yaw", "thigh_roll": "cadera roll", "thigh_pitch": "cadera pitch",
    "knee": "rodilla", "ankle_pitch": "tobillo pitch", "ankle_roll": "tobillo roll",
    "arm_pitch": "hombro pitch", "arm_roll": "hombro roll", "arm_yaw": "brazo yaw",
    "elbow_pitch": "codo", "elbow_yaw": "antebrazo yaw",
}


def etiqueta(nombre):
    if nombre == "torso_joint":
        return "cintura yaw [torso_joint]"
    lado = "IZQ" if nombre.startswith("left") else "DER"
    for clave, texto in ETIQUETAS.items():
        if clave in nombre:
            return f"{lado} {texto} [{nombre}]"
    return nombre


def make_joint_sliders(j_movibles):
    """Crea un slider por articulación, con valor inicial 0 (recortado a los límites)."""
    slider_ids = {}
    for j in j_movibles:
        q0 = min(max(0.0, j["inferior"]), j["superior"])
        slider_ids[j["indice"]] = p.addUserDebugParameter(
            etiqueta(j["nombre"]), j["inferior"], j["superior"], q0)
    return slider_ids


def read_slider_positions(slider_ids):
    return {jidx: p.readUserDebugParameter(sid) for jidx, sid in slider_ids.items()}


def apply_joint_positions_kinematic(body_id, qdict):
    """Fija las posiciones articulares directamente (sin dinámica)."""
    for jidx, q in qdict.items():
        p.resetJointState(body_id, jidx, q, targetVelocity=0.0)


def apply_joint_positions_dynamic(body_id, qdict, torques_max):
    """Envía referencias de posición al controlador PD interno de PyBullet."""
    indices = list(qdict.keys())
    p.setJointMotorControlArray(
        body_id, indices, p.POSITION_CONTROL,
        targetPositions=[qdict[j] for j in indices],
        forces=[torques_max[j] for j in indices],
    )


def set_base_link_pose(body_id, pos, orn):
    """Coloca base_link en (pos, orn) compensando el marco inercial de PyBullet."""
    pos_loc, orn_loc = p.getDynamicsInfo(body_id, -1)[3:5]
    pos_com, orn_com = p.multiplyTransforms(pos, orn, pos_loc, orn_loc)
    p.resetBasePositionAndOrientation(body_id, pos_com, orn_com)


def reiniciar_robot(body_id, j_movibles):
    set_base_link_pose(body_id, [0, 0, ALTURA_BASE], [0, 0, 0, 1])
    p.resetBaseVelocity(body_id, [0, 0, 0], [0, 0, 0])
    for j in j_movibles:
        p.resetJointState(body_id, j["indice"], 0.0, 0.0)


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modo", choices=["cinematico", "dinamico"], default="cinematico")
    args = parser.parse_args()
    base_fija = args.modo == "cinematico"

    p.connect(p.GUI)
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)  # panel "Params" (derecha) con sliders
    # Ocultar las 3 vistas previas de la izquierda (RGB, Depth, Segmentation Mask)
    p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(DT)

    p.loadURDF("plane.urdf")
    # En ambos modos los pies empiezan apoyados en el suelo. En modo cinemático la
    # base está fija en esa altura (no cae, aunque doble las rodillas).
    robot = p.loadURDF(
        URDF_PATH,
        [0, 0, ALTURA_BASE],
        useFixedBase=base_fija,
        flags=p.URDF_USE_INERTIA_FROM_FILE,
    )
    p.resetDebugVisualizerCamera(cameraDistance=2.0, cameraYaw=50, cameraPitch=-15,
                                 cameraTargetPosition=[0, 0, 0.6])

    j_movibles = get_movable_joints(robot)
    imprimir_articulaciones(j_movibles)
    torques_max = {j["indice"]: j["torque_max"] for j in j_movibles}

    slider_ids = make_joint_sliders(j_movibles)
    boton_reset = p.addUserDebugParameter("REINICIAR", 1, 0, 0)  # botón (min > max)
    clicks_reset = p.readUserDebugParameter(boton_reset)

    print(f"\nModo: {args.modo}. Mueve los sliders del panel. Cierra la ventana para salir.")
    try:
        while p.isConnected():
            # Botón de reinicio: su valor aumenta en 1 con cada clic
            clicks = p.readUserDebugParameter(boton_reset)
            if clicks != clicks_reset:
                clicks_reset = clicks
                reiniciar_robot(robot, j_movibles)

            q = read_slider_positions(slider_ids)
            if base_fija:
                apply_joint_positions_kinematic(robot, q)
                time.sleep(1.0 / 60.0)
            else:
                apply_joint_positions_dynamic(robot, q, torques_max)
                p.stepSimulation()
                time.sleep(DT)
    except p.error:
        pass  # la ventana se cerró
    finally:
        if p.isConnected():
            p.disconnect()


if __name__ == "__main__":
    main()
