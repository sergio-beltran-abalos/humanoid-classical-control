# =============================================================================
# Proyecto humanoide Hi - Parte 1: modelo con base flotante  (tema 6.4)
#
# 1) Carga el Hi (25 articulaciones + base flotante: nq = 32, nv = 31) en Pinocchio y
#    PyBullet, y muestra en la escena sus puntos operacionales: plantas de los pies
#    (verde), manos (naranja), centro de masa (azul) y su proyección en el piso.
# 2) Verifica el modelo:
#      - cinemática directa: el robot se mueve (sentadilla, cintura, brazos) y las esferas
#        calculadas con Pinocchio deben quedar sobre manos y pies del robot dibujado por PyBullet
#      - Jacobiano con base flotante (nu = [^W v_B, ^W w_B, dq]) vs diferencias finitas
#      - dinámica: M(q) simétrica y definida positiva; en caída libre el CdM acelera con g
# 3) Prueba física: el robot de pie con gravedad y control PD articular durante 4 s.
#    Se cumple si no se cae, los pies no deslizan y el CdM queda sobre los pies.
#
# Ejecutar:   python parte1_modelo.py             (con ventana)
#             python parte1_modelo.py --sin-gui   (solo cálculo)
# =============================================================================

# %% Librerías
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
# 1. Modelo y puntos operacionales
# ============================================================================
robot = HiRobot(use_gui=USE_GUI, gravedad=0.0, dt_sim=1/400)     # primero sin gravedad
escena = vis.Escena(USE_GUI)
model, data = robot.model, robot.data
print(f"Hi: nq = {robot.nq}, nv = {robot.nv}, articulaciones actuadas = {robot.na}, masa = {robot.mass:.2f} kg")
masas = sorted(((model.inertias[i].mass, model.names[i]) for i in range(1, model.njoints)), reverse=True)
print("Cuerpos más pesados:", ", ".join(f"{n} ({m:.2f} kg)" for m, n in masas[:4]))

qj0 = robot.postura_nominal()
quat0 = np.array([0., 0., 0., 1.])
pos0 = robot.base_sobre_piso(qj0, quat0)
q0 = robot.pin_q_from_state(pos0, quat0, qj0)
robot.update(q0)
robot.set_pybullet_state(pos0, quat0, qj0)
com0, _ = robot.com(q0)

PUNTOS = {"l_sole": vis.VERDE, "r_sole": vis.VERDE, "l_hand": vis.NARANJA, "r_hand": vis.NARANJA}
ETIQUETAS = {"l_sole": "pie izq", "r_sole": "pie der", "l_hand": "mano izq", "r_hand": "mano der", "com": "CdM"}
marcadores = {f: escena.esfera(robot.pose(f).translation, 0.018, color) for f, color in PUNTOS.items()}
marcadores["com"] = escena.esfera(com0, 0.025, vis.AZUL)
id_proy = escena.esfera([com0[0], com0[1], 0.004], 0.012, vis.AZUL)        # proyección del CdM en el piso

def mostrar_puntos(q):
    """ Pone las esferas donde Pinocchio calcula pies, manos y CdM para la configuración q """
    robot.update(q)
    puntos = {f: robot.pose(f).translation.copy() for f in PUNTOS}
    puntos["com"] = robot.com(q)[0]
    for f, x in puntos.items():
        escena.mover(marcadores[f], x)
        escena.texto(f, ETIQUETAS[f], x + [0, 0.03, 0.03], (0, 0, 0.8) if f == "com" else (0.1, 0.1, 0.1), 1.2)
    escena.mover(id_proy, [puntos["com"][0], puntos["com"][1], 0.004])
    return puntos

for f, x in mostrar_puntos(q0).items():
    print(f"  {ETIQUETAS[f]:8s} en {x}")
esquinas = np.vstack([robot.pose(f).act(c)[:2] for f in ["l_sole", "r_sole"] for c in SOLE_CORNERS])
x_lim, y_lim = (esquinas[:, 0].min(), esquinas[:, 0].max()), (esquinas[:, 1].min(), esquinas[:, 1].max())
poligono = [[x_lim[1], y_lim[1]], [x_lim[0], y_lim[1]], [x_lim[0], y_lim[0]], [x_lim[1], y_lim[0]]]
escena.poligono("soporte", poligono, (0.1, 0.6, 0.1))
escena.camara(1.3, 60, -15, [0.0, 0.0, 0.42])
escena.cartel("Parte 1: modelo del Hi (25 GDL + base flotante)", "verde: plantas | naranja: manos | azul: CdM",
              "rectangulo verde: poligono de soporte", (0, 0, 0), z=1.0)
print(f"CdM: {com0}  (altura {com0[2]:.3f} m), polígono de soporte x {np.round(x_lim, 3)}, y {np.round(y_lim, 3)}")
escena.capturar("Puntos operacionales")
escena.esperar(4.0)


# %% =========================================================================
# 2. Verificación del modelo
# ============================================================================
# 2.1 Cinemática directa: Pinocchio vs PyBullet.
# El robot (sin gravedad, solo se dibuja: no hay dinámica) pasa suavemente por varias posturas
# con los pies en el piso: se agacha, gira la cintura, mueve brazos y cabeza. La base (flotante)
# sube y baja con la sentadilla. PyBullet dibuja el robot; las esferas van donde Pinocchio calcula
# pies, manos y CdM: si el modelo está bien, las esferas quedan pegadas a las manos y pies.
def postura(sentadilla=0.0, **cambios):
    """ Postura nominal + sentadilla (cadera -d, rodilla +2d, tobillo -d: pie plano) + cambios """
    qj = qj0.copy()
    for s in "lr":
        qj[robot.idx[f"{s}_hip_pitch_joint"]] -= sentadilla
        qj[robot.idx[f"{s}_hip_calf_joint"]] += 2*sentadilla
        qj[robot.idx[f"{s}_ankle_pitch_joint"]] -= sentadilla
    for nombre, valor in cambios.items():
        qj[robot.idx[nombre + "_joint"]] = valor
    return np.clip(qj, robot.q_min, robot.q_max)

POSTURAS = [
    ("se agacha y estira los brazos", postura(0.3, l_shoulder_pitch=-1.0, r_shoulder_pitch=-1.0, l_elbow=-0.5, r_elbow=-0.5)),
    ("gira la cintura y la cabeza a la izquierda", postura(0.15, waist_yaw=0.5, head_yaw=0.6, l_shoulder_pitch=-0.6,
                                                          r_shoulder_pitch=-1.2, r_elbow=-1.0)),
    ("levanta el brazo derecho", postura(0.0, waist_yaw=-0.4, head_yaw=-0.5, r_shoulder_pitch=-2.6, r_elbow=-0.6)),
    ("abre los brazos", postura(0.2, l_shoulder_roll=1.2, r_shoulder_roll=-1.2, l_elbow=-0.2, r_elbow=-0.2)),
    ("vuelve a la postura inicial", qj0),
]
T_MOV, FPS = 1.5, 30
err_fk, qj_ini = 0.0, qj0
for i, (accion, qj_fin) in enumerate(POSTURAS):
    for k in range(int(T_MOV*FPS) + 1):
        qj, _ = ctl.minimo_jerk(qj_ini, qj_fin, k/FPS, T_MOV)
        bp = robot.base_sobre_piso(qj, quat0)                                  # pies sobre el piso
        robot.set_pybullet_state(bp, quat0, qj)
        q = robot.pin_q_from_state(bp, quat0, qj)
        mostrar_puntos(q)
        robot.update(q)
        err_k = 0.0
        for nombre, idx in robot.link_ids.items():                           # todos los eslabones
            x_pb = np.array(p.getLinkState(robot.robot_id, idx, computeForwardKinematics=True)[4])
            err_k = max(err_k, np.linalg.norm(x_pb - data.oMf[model.getFrameId(nombre)].translation))
        err_fk = max(err_fk, err_k)
        if k % 3 == 0:
            escena.cartel(f"Verificacion de la cinematica directa: {accion}",
                          "robot = PyBullet  |  esferas = calculadas con Pinocchio",
                          f"deben coincidir: diferencia {1e3*err_k:.4f} mm -> {'COINCIDEN' if err_k < 1e-4 else 'NO coinciden'}",
                          (0, 0.55, 0) if err_k < 1e-4 else (0.85, 0, 0), z=1.0)
        escena.esperar(1/FPS)
    if i in (0, 2):
        escena.capturar(f"Pinocchio vs PyBullet: {accion}")
    qj_ini = qj_fin
    escena.esperar(0.5)
print(f"\nCinemática directa ({len(POSTURAS)} movimientos, {len(robot.link_ids)} eslabones): error máximo {err_fk:.1e} m")

# 2.2 Jacobiano con base flotante vs diferencias finitas: x(q + nu dt) - x(q) ≈ J nu dt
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
print(f"Jacobianos (pies, manos) vs diferencias finitas: error {err_J:.1e} m/s;  Jacobiano del CdM: {err_Jcom:.1e} m/s")

# 2.3 Dinámica: M dv + h = S^T tau + J^T f.  Sin contactos ni torques (caída libre): dv = -M^-1 h
M, h = robot.dinamica(q0, np.zeros(robot.nv))
eig = np.linalg.eigvalsh(M)
Jcom_pin = pin.jacobianCenterOfMass(model, data, q0)        # Jacobiano en coordenadas de Pinocchio
acc_com = Jcom_pin @ np.linalg.solve(M, -h)
print(f"M(q): {M.shape}, simétrica: {np.allclose(M, M.T)}, valores propios en [{eig.min():.2e}, {eig.max():.2f}] (> 0)")
print(f"Caída libre: aceleración del CdM = {acc_com}  (debe ser [0, 0, -9.81])")


# %% =========================================================================
# 3. Prueba física: de pie con gravedad y control PD
# ============================================================================
p.setGravity(0, 0, -9.81)
for s in "lr":
    p.changeDynamics(robot.robot_id, robot.link_ids[f"{s}_ankle_roll_link"], lateralFriction=1.0, spinningFriction=0.02)
KP = np.r_[[0.05]*12, [0.3]*13]
robot.set_pybullet_state(pos0, quat0, qj0)                      # de vuelta de pie sobre el piso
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
        c = mostrar_puntos(qm)["com"]                           # las esferas siguen al robot
        dentro = x_lim[0] <= c[0] <= x_lim[1] and y_lim[0] <= c[1] <= y_lim[1]
        dentro_siempre &= dentro
        max_desliz = max(max_desliz, *(np.linalg.norm(robot.pose(f).translation - pies0[f]) for f in pies0))
        max_incl = max(max_incl, np.rad2deg(np.abs(p.getEulerFromQuaternion(bqm)[:2]).max()))
        if k % 40 == 0:
            escena.cartel("Prueba fisica: de pie con gravedad (control PD)", f"t = {k/400:.1f} s de 4 s",
                          f"inclinacion {max_incl:.2f} grados | CdM sobre los pies: {'SI' if dentro else 'NO'}",
                          (0, 0, 0.6), z=1.0)
        escena.esperar(0.01)
cumple = max_incl < 2 and max_desliz < 0.005 and dentro_siempre
escena.cartel("Prueba fisica: " + ("CUMPLIDA" if cumple else "NO cumplida"),
              f"inclinacion max {max_incl:.2f} grados, deslizamiento max {1e3*max_desliz:.1f} mm", "", (0, 0.55, 0) if cumple else (0.85, 0, 0), z=1.0)
escena.capturar("De pie con gravedad, t = 4 s")
print(f"\nDe pie con gravedad (4 s): inclinación máx {max_incl:.2f} grados, deslizamiento de los pies {1e3*max_desliz:.2f} mm, "
      f"CdM siempre sobre los pies: {'SI' if dentro_siempre else 'NO'} -> {'CUMPLE' if cumple else 'NO CUMPLE'}")
escena.guardar_capturas(os.path.join(RESULTADOS, "parte1_capturas.png"), "Parte 1: modelo del Hi", columnas=2)
escena.esperar(3.0)
robot.desconectar()
