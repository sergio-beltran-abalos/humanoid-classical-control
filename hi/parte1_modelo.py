# =============================================================================
# Hi humanoid - Part 1: floating-base model  (topic 6.4)
#
# 1) Loads the Hi (25 joints + floating base: nq = 32, nv = 31) in Pinocchio and PyBullet, and
#    shows its operational points in the scene: soles (green), hands (orange), center of mass
#    (blue) and its projection on the ground.
# 2) Checks the model:
#      - forward kinematics: the robot moves (squat, waist, arms) and the spheres computed with
#        Pinocchio must stay on the hands and feet of the robot drawn by PyBullet
#      - Jacobian with floating base (nu = [^W v_B, ^W w_B, dq]) vs finite differences
#      - dynamics: M(q) symmetric and positive definite; in free fall the CoM accelerates with g
# 3) Physical test: the robot stands with gravity and joint PD control during 4 s.
#    Passed if it does not fall, the feet do not slide and the CoM stays over the feet.
#
# Run:   python parte1_modelo.py             (with window)
#        python parte1_modelo.py --sin-gui   (results only)
# =============================================================================

# %% Libraries
import os
import sys
import numpy as np
import pinocchio as pin
import pybullet as p

from hi_robot import HiRobot, SOLE_CORNERS
import control as ctl
import visual as vis

USE_GUI = "--sin-gui" not in sys.argv
np.set_printoptions(precision=4, suppress=True, linewidth=160)
CARPETA = os.path.dirname(os.path.abspath(__file__))
RESULTADOS = os.path.join(CARPETA, "resultados")
os.makedirs(RESULTADOS, exist_ok=True)
rng = np.random.default_rng(0)


# %% =========================================================================
# 1. Model and operational points
# ============================================================================
robot = HiRobot(use_gui=USE_GUI, gravedad=0.0, dt_sim=1/400)     # first without gravity
escena = vis.Escena(USE_GUI)
model, data = robot.model, robot.data
print(f"Hi: nq = {robot.nq}, nv = {robot.nv}, actuated joints = {robot.na}, mass = {robot.mass:.2f} kg")
masas = sorted(((model.inertias[i].mass, model.names[i]) for i in range(1, model.njoints)), reverse=True)
print("Heaviest bodies:", ", ".join(f"{n} ({m:.2f} kg)" for m, n in masas[:4]))

qj0 = robot.postura_nominal()
quat0 = np.array([0., 0., 0., 1.])
pos0 = robot.base_sobre_piso(qj0, quat0)
q0 = robot.pin_q_from_state(pos0, quat0, qj0)
robot.update(q0)
robot.set_pybullet_state(pos0, quat0, qj0)
com0, _ = robot.com(q0)

PUNTOS = {"l_sole": vis.VERDE, "r_sole": vis.VERDE, "l_hand": vis.NARANJA, "r_hand": vis.NARANJA}
ETIQUETAS = {"l_sole": "left foot", "r_sole": "right foot", "l_hand": "left hand", "r_hand": "right hand", "com": "CoM"}
marcadores = {f: escena.esfera(robot.pose(f).translation, 0.018, color) for f, color in PUNTOS.items()}
marcadores["com"] = escena.esfera(com0, 0.025, vis.AZUL)
id_proy = escena.esfera([com0[0], com0[1], 0.004], 0.012, vis.AZUL)        # CoM projection on the ground

def mostrar_puntos(q):
    """ Place the spheres where Pinocchio computes feet, hands and CoM for the configuration q """
    robot.update(q)
    puntos = {f: robot.pose(f).translation.copy() for f in PUNTOS}
    puntos["com"] = robot.com(q)[0]
    for f, x in puntos.items():
        escena.mover(marcadores[f], x)
        escena.texto(f, ETIQUETAS[f], x + [0, 0.03, 0.03], (0, 0, 0.8) if f == "com" else (0.1, 0.1, 0.1), 1.2)
    escena.mover(id_proy, [puntos["com"][0], puntos["com"][1], 0.004])
    return puntos

for f, x in mostrar_puntos(q0).items():
    print(f"  {ETIQUETAS[f]:10s} at {x}")
esquinas = np.vstack([robot.pose(f).act(c)[:2] for f in ["l_sole", "r_sole"] for c in SOLE_CORNERS])
x_lim, y_lim = (esquinas[:, 0].min(), esquinas[:, 0].max()), (esquinas[:, 1].min(), esquinas[:, 1].max())
poligono = [[x_lim[1], y_lim[1]], [x_lim[0], y_lim[1]], [x_lim[0], y_lim[0]], [x_lim[1], y_lim[0]]]
escena.poligono("soporte", poligono, (0.1, 0.6, 0.1))
escena.camara(1.3, 60, -15, [0.0, 0.0, 0.42])
escena.cartel("Part 1: model of the Hi (25 DoF + floating base)", "green: soles | orange: hands | blue: CoM",
              "green rectangle: support polygon", (0, 0, 0), z=1.0)
print(f"CoM: {com0}  (height {com0[2]:.3f} m), support polygon x {np.round(x_lim, 3)}, y {np.round(y_lim, 3)}")
escena.capturar("Operational points")
escena.esperar(4.0)


# %% =========================================================================
# 2. Model check
# ============================================================================
# 2.1 Forward kinematics: Pinocchio vs PyBullet.
# The robot (no gravity, only drawn: no dynamics) goes smoothly through several postures with
# the feet on the ground: it squats, turns the waist, moves arms and head. The (floating) base
# goes up and down with the squat. PyBullet draws the robot; the spheres go where Pinocchio
# computes feet, hands and CoM: if the model is right, they stay on the hands and feet.
def postura(sentadilla=0.0, **cambios):
    """ Nominal posture + squat (hip -d, knee +2d, ankle -d: flat foot) + changes """
    qj = qj0.copy()
    for s in "lr":
        qj[robot.idx[f"{s}_hip_pitch_joint"]] -= sentadilla
        qj[robot.idx[f"{s}_hip_calf_joint"]] += 2*sentadilla
        qj[robot.idx[f"{s}_ankle_pitch_joint"]] -= sentadilla
    for nombre, valor in cambios.items():
        qj[robot.idx[nombre + "_joint"]] = valor
    return np.clip(qj, robot.q_min, robot.q_max)

POSTURAS = [
    ("squats and stretches the arms", postura(0.3, l_shoulder_pitch=-1.0, r_shoulder_pitch=-1.0, l_elbow=-0.5, r_elbow=-0.5)),
    ("turns the waist and the head to the left", postura(0.15, waist_yaw=0.5, head_yaw=0.6, l_shoulder_pitch=-0.6,
                                                          r_shoulder_pitch=-1.2, r_elbow=-1.0)),
    ("lifts the right arm", postura(0.0, waist_yaw=-0.4, head_yaw=-0.5, r_shoulder_pitch=-2.6, r_elbow=-0.6)),
    ("opens the arms", postura(0.2, l_shoulder_roll=1.2, r_shoulder_roll=-1.2, l_elbow=-0.2, r_elbow=-0.2)),
    ("returns to the initial posture", qj0),
]
T_MOV, FPS = 1.5, 30
err_fk, qj_ini = 0.0, qj0
for i, (accion, qj_fin) in enumerate(POSTURAS):
    for k in range(int(T_MOV*FPS) + 1):
        qj, _ = ctl.minimo_jerk(qj_ini, qj_fin, k/FPS, T_MOV)
        bp = robot.base_sobre_piso(qj, quat0)                                  # feet on the ground
        robot.set_pybullet_state(bp, quat0, qj)
        q = robot.pin_q_from_state(bp, quat0, qj)
        mostrar_puntos(q)
        robot.update(q)
        err_k = 0.0
        for nombre, idx in robot.link_ids.items():                           # all the links
            x_pb = np.array(p.getLinkState(robot.robot_id, idx, computeForwardKinematics=True)[4])
            err_k = max(err_k, np.linalg.norm(x_pb - data.oMf[model.getFrameId(nombre)].translation))
        err_fk = max(err_fk, err_k)
        if k % 3 == 0:
            escena.cartel(f"Forward kinematics check: {accion}",
                          "robot = PyBullet  |  spheres = computed with Pinocchio",
                          f"they must match: difference {1e3*err_k:.4f} mm -> {'MATCH' if err_k < 1e-4 else 'NO match'}",
                          (0, 0.55, 0) if err_k < 1e-4 else (0.85, 0, 0), z=1.0)
        escena.esperar(1/FPS)
    if i in (0, 2):
        escena.capturar(f"Pinocchio vs PyBullet: {accion}")
    qj_ini = qj_fin
    escena.esperar(0.5)
print(f"\nForward kinematics ({len(POSTURAS)} motions, {len(robot.link_ids)} links): maximum error {err_fk:.1e} m")

# 2.2 Jacobian with floating base vs finite differences: x(q + nu dt) - x(q) ≈ J nu dt
q = robot.pin_q_from_state(pos0, quat0, qj0 + rng.normal(0, 0.2, robot.na))
bp, bq, qj = robot.state_from_pin_q(q)
nu = rng.normal(size=robot.nv)
dt = 1e-6
robot.update(q)
J = {f: robot.jacobian(f, q) for f in PUNTOS}
x0 = {f: robot.pose(f).translation.copy() for f in PUNTOS}
c_ini, Jcom = robot.com(q)
q2 = robot.pin_q_from_state(*robot.integrate_state(bp, bq, qj, nu, dt))
robot.update(q2)
err_J = max(np.linalg.norm((robot.pose(f).translation - x0[f])/dt - J[f][:3] @ nu) for f in PUNTOS)
err_Jcom = np.linalg.norm((robot.com(q2)[0] - c_ini)/dt - Jcom @ nu)
print(f"Jacobians (feet, hands) vs finite differences: error {err_J:.1e} m/s;  CoM Jacobian: {err_Jcom:.1e} m/s")

# 2.3 Dynamics: M dv + h = S^T tau + J^T f.  Without contacts or torques (free fall): dv = -M^-1 h
M, h = robot.dinamica(q0, np.zeros(robot.nv))
eig = np.linalg.eigvalsh(M)
Jcom_pin = pin.jacobianCenterOfMass(model, data, q0)        # Jacobian in Pinocchio coordinates
acc_com = Jcom_pin @ np.linalg.solve(M, -h)
print(f"M(q): {M.shape}, symmetric: {np.allclose(M, M.T)}, eigenvalues in [{eig.min():.2e}, {eig.max():.2f}] (> 0)")
print(f"Free fall: CoM acceleration = {acc_com}  (it must be [0, 0, -9.81])")


# %% =========================================================================
# 3. Physical test: standing with gravity and PD control
# ============================================================================
p.setGravity(0, 0, -9.81)
for s in "lr":
    p.changeDynamics(robot.robot_id, robot.link_ids[f"{s}_ankle_roll_link"], lateralFriction=1.0, spinningFriction=0.02)
KP = np.r_[[0.05]*12, [0.3]*13]
robot.set_pybullet_state(pos0, quat0, qj0)                      # standing on the ground again
mostrar_puntos(q0)
pies0 = {f: robot.pose(f).translation.copy() for f in ["l_sole", "r_sole"]}
escena.camara(1.3, 60, -15, [0.0, 0.0, 0.42])
max_desliz, max_incl, dentro_siempre = 0.0, 0.0, True
for k in range(int(4.0*400)):
    ctl.enviar_a_motores(robot, qj0, np.zeros(robot.na), KP)
    p.stepSimulation()
    if k % 4 == 0:
        bpm, bqm, qjm, _ = robot.get_pybullet_state()
        qm = robot.pin_q_from_state(bpm, bqm, qjm)
        c = mostrar_puntos(qm)["com"]                           # the spheres follow the robot
        dentro = x_lim[0] <= c[0] <= x_lim[1] and y_lim[0] <= c[1] <= y_lim[1]
        dentro_siempre &= dentro
        max_desliz = max(max_desliz, *(np.linalg.norm(robot.pose(f).translation - pies0[f]) for f in pies0))
        max_incl = max(max_incl, np.rad2deg(np.abs(p.getEulerFromQuaternion(bqm)[:2]).max()))
        if k % 40 == 0:
            escena.cartel("Physical test: standing with gravity (PD control)", f"t = {k/400:.1f} s of 4 s",
                          f"tilt {max_incl:.2f} degrees | CoM over the feet: {'YES' if dentro else 'NO'}",
                          (0, 0, 0.6), z=1.0)
        escena.esperar(0.01)
cumple = max_incl < 2 and max_desliz < 0.005 and dentro_siempre
escena.cartel("Physical test: " + ("PASS" if cumple else "NOT passed"),
              f"max tilt {max_incl:.2f} degrees, max slip {1e3*max_desliz:.1f} mm", "", (0, 0.55, 0) if cumple else (0.85, 0, 0), z=1.0)
escena.capturar("Standing with gravity, t = 4 s")
print(f"\nStanding with gravity (4 s): max tilt {max_incl:.2f} degrees, foot slip {1e3*max_desliz:.2f} mm, "
      f"CoM always over the feet: {'YES' if dentro_siempre else 'NO'} -> {'PASS' if cumple else 'FAIL'}")
escena.guardar_capturas(os.path.join(RESULTADOS, "parte1_capturas.png"), "Part 1: model of the Hi", columnas=2)
escena.esperar(3.0)
robot.desconectar()
