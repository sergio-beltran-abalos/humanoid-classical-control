"""
Atom01 humanoid (roboto_origin) in PyBullet with one slider per joint.

Modes:
  cinematico (default): fixed base with the feet at ground level, joints are set
                        directly with resetJointState (no dynamics).
  dinamico:             floating base on the ground, gravity on and position
                        control on each joint (PyBullet PD with the URDF torque limits).

Usage (conda environment "pibot"):
  python 01_visualizar_humanoide.py
  python 01_visualizar_humanoide.py --modo dinamico
"""
import argparse
import os
import time

import pybullet as p
import pybullet_data

# Paths relative to this file, so it runs from any folder
CARPETA = os.path.dirname(os.path.abspath(__file__))
URDF_PATH = os.path.join(CARPETA, "urdf", "roboto_origin.urdf")

# With q = 0 the soles are 0.757 m below base_link
ALTURA_BASE = 0.76
DT = 1.0 / 240.0


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def get_movable_joints(body_id):
    """Return the REVOLUTE/PRISMATIC joints with their limits and maximum torque."""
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
    print(f"\nMovable joints: {len(j_movibles)}")
    print(f"{'idx':>3}  {'name':<26} {'inf':>7} {'sup':>7} {'tau_max':>8}")
    for j in j_movibles:
        print(f"{j['indice']:>3}  {j['nombre']:<26} {j['inferior']:>7.2f} "
              f"{j['superior']:>7.2f} {j['torque_max']:>8.1f}")


# Slider names (the URDF name goes in brackets)
ETIQUETAS = {
    "thigh_yaw": "hip yaw", "thigh_roll": "hip roll", "thigh_pitch": "hip pitch",
    "knee": "knee", "ankle_pitch": "ankle pitch", "ankle_roll": "ankle roll",
    "arm_pitch": "shoulder pitch", "arm_roll": "shoulder roll", "arm_yaw": "arm yaw",
    "elbow_pitch": "elbow", "elbow_yaw": "forearm yaw",
}


def etiqueta(nombre):
    if nombre == "torso_joint":
        return "waist yaw [torso_joint]"
    lado = "LEFT" if nombre.startswith("left") else "RIGHT"
    for clave, texto in ETIQUETAS.items():
        if clave in nombre:
            return f"{lado} {texto} [{nombre}]"
    return nombre


def make_joint_sliders(j_movibles):
    """Create one slider per joint, starting at 0 (clipped to the limits)."""
    slider_ids = {}
    for j in j_movibles:
        q0 = min(max(0.0, j["inferior"]), j["superior"])
        slider_ids[j["indice"]] = p.addUserDebugParameter(
            etiqueta(j["nombre"]), j["inferior"], j["superior"], q0)
    return slider_ids


def read_slider_positions(slider_ids):
    return {jidx: p.readUserDebugParameter(sid) for jidx, sid in slider_ids.items()}


def apply_joint_positions_kinematic(body_id, qdict):
    """Set the joint positions directly (no dynamics)."""
    for jidx, q in qdict.items():
        p.resetJointState(body_id, jidx, q, targetVelocity=0.0)


def apply_joint_positions_dynamic(body_id, qdict, torques_max):
    """Send position references to PyBullet's internal PD controller."""
    indices = list(qdict.keys())
    p.setJointMotorControlArray(
        body_id, indices, p.POSITION_CONTROL,
        targetPositions=[qdict[j] for j in indices],
        forces=[torques_max[j] for j in indices],
    )


def set_base_link_pose(body_id, pos, orn):
    """Place base_link at (pos, orn), compensating PyBullet's inertial frame."""
    pos_loc, orn_loc = p.getDynamicsInfo(body_id, -1)[3:5]
    pos_com, orn_com = p.multiplyTransforms(pos, orn, pos_loc, orn_loc)
    p.resetBasePositionAndOrientation(body_id, pos_com, orn_com)


def reiniciar_robot(body_id, j_movibles):
    set_base_link_pose(body_id, [0, 0, ALTURA_BASE], [0, 0, 0, 1])
    p.resetBaseVelocity(body_id, [0, 0, 0], [0, 0, 0])
    for j in j_movibles:
        p.resetJointState(body_id, j["indice"], 0.0, 0.0)


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modo", choices=["cinematico", "dinamico"], default="cinematico")
    args = parser.parse_args()
    base_fija = args.modo == "cinematico"

    p.connect(p.GUI)
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)  # "Params" panel (right) with sliders
    # Hide the 3 previews on the left (RGB, Depth, Segmentation Mask)
    p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(DT)

    p.loadURDF("plane.urdf")
    # In both modes the feet start on the ground. In kinematic mode the base is
    # fixed at that height (it does not fall, even if the knees bend).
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
    boton_reset = p.addUserDebugParameter("RESET", 1, 0, 0)  # button (min > max)
    clicks_reset = p.readUserDebugParameter(boton_reset)

    print(f"\nMode: {args.modo}. Move the sliders in the panel. Close the window to exit.")
    try:
        while p.isConnected():
            # Reset button: its value goes up by 1 with each click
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
        pass  # the window was closed
    finally:
        if p.isConnected():
            p.disconnect()


if __name__ == "__main__":
    main()
