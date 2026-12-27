"""
Phase 2 (H1-2): balance of the Unitree H1-2 with hierarchical kinematic control (HQP).

Same test as with the Atom01, with the dimensions of the H1-2.

Based on class 06 (redundant robots: hierarchies with HQP), class 07 (simplified models:
balance measures, CoM, CoP and support polygon) and notebooks 06b-2/3/5 (kinematic control
of the Laikago).

Task hierarchy (highest to lowest priority):
    1) Feet (6D x 2)  >  2) CoM (xyz)  >  3) Pelvis (orientation)  >  4) Posture

Two loops:
  Inner loop (kinematic, as in notebook 06b-2): the HQP is solved on a Pinocchio
  reference model whose full configuration (base + joints) is integrated with dq.
  Those angles (and dq) are sent to the servos.
  Outer loop (balance): the real CoM is measured with respect to the real feet and an
  integrator corrects the CoM reference to remove that error.

In PyBullet:
  - Top: phase number and name, what it does, live metrics and the hierarchy.
  - Red sphere (ground) + red line: measured CoM. Green sphere: desired CoM.
  - Yellow sphere: CoP measured from the contact forces. Blue lines: support polygon.
    Red trace on the ground: CoM path. Orange traces: hands.

At the end the metrics are printed, and the plots are saved in resultados/ and opened
(with --sin-gui they are only saved).

Usage (pibot environment):
  python 03_equilibrio_hqp.py
  python 03_equilibrio_hqp.py --sin-gui
"""

import argparse
import os
import time

import numpy as np
import pybullet as p

from humanoide import Robot, Pin, postura_nominal
from humanoide.metricas import guardar_evaluacion
from humanoide.seguridad import ejecutar
from humanoide.config import CARPETA_PROYECTO, BASE_FRAME, SOLE_FRAMES, HAND_LINKS, FOOT_X
from humanoide.control import Task, Controlador, interpolate_vec
from humanoide.modelo import margen_en_poligono, rectangulo_pie
from humanoide import visual as vis
from humanoide import graficas as gr

np.set_printoptions(precision=4, suppress=True)

SIM_DT = 0.002  # physics simulation step [s]
CONTROL_DT = 0.01  # controller period [s]
N_SUBSTEPS = int(round(CONTROL_DT / SIM_DT))

# Task gains (inner loop)
K_PIES, K_COM, K_PELVIS, K_POSTURA = 5.0, 10.0, 5.0, 2.0
# Outer loop: integrator of the measured CoM error (x, y only) and its limit.
# Tested: KI = 0 to 2 works; KI = 5 becomes unstable (servo delay).
KI_COM = 2.0
CORR_MAX = 0.03

# Demo parameters
BAJADA_COM = 0.10  # how far the CoM goes down [m] (Atom01: 6 cm; H1-2 ankle -0.9 rad)
FRACCION_LATERAL = 0.85  # fraction of the distance to the center of each foot
TAREAS = ("Feet", "CoM", "Pelvis", "Posture")
CARPETA_RES = os.path.join(CARPETA_PROYECTO, "resultados")


# ============================================================================
# Demo definition
# ============================================================================
def postura_brazos(motor_names, qa_base, levantar):
    """Posture with the arms forward (levantar in [0, 1]) and the waist turned."""
    q = qa_base.copy()
    for i, n in enumerate(motor_names):
        if "shoulder_pitch" in n:
            q[i] = -1.2 * levantar  # negative shoulder pitch: arm forward
        elif "elbow" in n:
            q[i] = qa_base[i] + 0.6 * levantar
        elif n == "torso_joint":
            q[i] = 0.4 * levantar
    return q


def construir_fases(com0, pies0, qa0, motor_names):
    """
    Each phase: dict with name, short label (plots), title and explanation
    (PyBullet), color, duration and ref(s, T) -> (com_des, dcom_des, qa_des).
    """
    off_x = 0.5 * (FOOT_X[0] + FOOT_X[1])  # sole center: 4.4 cm ahead of the ankle
    com_L, com_R = com0.copy(), com0.copy()
    com_L[:2] = com0[:2] + FRACCION_LATERAL * (pies0["L"][0][:2] + [off_x, 0] - com0[:2])
    com_R[:2] = com0[:2] + FRACCION_LATERAL * (pies0["R"][0][:2] + [off_x, 0] - com0[:2])
    com_abajo = com0 - [0, 0, BAJADA_COM]
    qa_brazos = postura_brazos(motor_names, qa0, 1.0)
    dy = 100 * (com_L[1] - com0[1])

    def mover(a, b):
        return lambda s, T: (*interpolate_vec(a, b, s, T), qa0)

    def quieto(a):
        return lambda s, T: (a, np.zeros(3), qa0)

    def postura(a, b):
        return lambda s, T: (com0, np.zeros(3), interpolate_vec(a, b, s, T)[0])

    AZ, MO, NA, GR, VE = vis.AZUL, [0.55, 0.1, 0.7], vis.NARANJA, vis.GRIS, vis.VERDE
    F = []

    def fase(nombre, etiqueta, titulo, texto, color, T, ref):
        F.append(
            dict(
                nombre=nombre,
                etiqueta=etiqueta,
                titulo=titulo,
                texto=texto,
                color=color,
                T=T,
                ref=ref,
            )
        )

    fase(
        "estabilizar",
        "start",
        "Start: standing, both feet fixed",
        "The HQP holds the CoM and the nominal posture",
        GR,
        1.0,
        quieto(com0),
    )
    fase(
        "agacharse",
        "squat",
        f"Squat: lower the CoM {100*BAJADA_COM:.0f} cm",
        "Task 2 (CoM z) goes down; task 1 keeps the feet fixed",
        AZ,
        2.0,
        mover(com0, com_abajo),
    )
    fase(
        "subir",
        "rise",
        "Rise: CoM back to the initial height",
        "Task 2 (CoM z) goes up with quintic interpolation",
        AZ,
        2.0,
        mover(com_abajo, com0),
    )
    fase(
        "com_a_pie_izq",
        "CoM->left",
        f"Shift the weight to the left foot (CoM y +{dy:.1f} cm)",
        "The red sphere moves over the left foot; the CoP (yellow) follows it",
        MO,
        2.0,
        mover(com0, com_L),
    )
    fase(
        "mantener_izq",
        "over left",
        "Weight on the left foot",
        "Preparation to lift the right foot (Phase 3)",
        MO,
        1.0,
        quieto(com_L),
    )
    fase(
        "com_a_pie_der",
        "CoM->right",
        f"Shift the weight to the right foot (CoM y -{dy:.1f} cm)",
        "The CoM crosses from one foot to the other inside the blue polygon",
        MO,
        3.0,
        mover(com_L, com_R),
    )
    fase(
        "mantener_der",
        "over right",
        "Weight on the right foot",
        "Preparation to lift the left foot (Phase 3)",
        MO,
        1.0,
        quieto(com_R),
    )
    fase(
        "com_al_centro",
        "CoM->center",
        "CoM back to the center",
        "The CoM returns to the middle of the feet",
        MO,
        2.0,
        mover(com_R, com0),
    )
    fase(
        "brazos_arriba",
        "arms",
        "Arms forward + waist turn",
        "Only task 4 (posture) changes; the legs compensate to hold the CoM",
        NA,
        2.0,
        postura(qa0, qa_brazos),
    )
    fase(
        "brazos_abajo",
        "arms down",
        "Arms down + waist to the front",
        "Task 4 returns to the nominal posture",
        NA,
        2.0,
        postura(qa_brazos, qa0),
    )
    fase(
        "final",
        "end",
        "FINISHED",
        "All phases completed without falling",
        VE,
        1.0,
        quieto(com0),
    )
    return F


# ============================================================================
# Main program
# ============================================================================
def com_relativo(modelo):
    """CoM relative to the midpoint of the soles (xy plane)."""
    pies = modelo.feet()
    return modelo.com()[0][:2] - 0.5 * (pies["L"][0][:2] + pies["R"][0][:2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-gui", action="store_true")
    ap.add_argument("--servo", choices=("interpolado", "retenido"), default="interpolado")
    ap.add_argument("--sufijo", default="")
    args = ap.parse_args()
    gui = not args.sin_gui
    os.makedirs(CARPETA_RES, exist_ok=True)

    # ------------------------------------------------------------ initialization
    robot = Robot(gui=gui, sim_dt=SIM_DT)
    modelo = Pin(robot.motor_names)  # reference model (inner loop)
    medido = Pin(robot.motor_names)  # model with the state measured in PyBullet
    qa0 = postura_nominal(robot.motor_names)
    if gui:
        p.resetDebugVisualizerCamera(2.3, -130, -22, [0, 0.0, 0.75], physicsClientId=robot.client)
    hud = vis.Overlay(robot.client, activo=gui)

    modelo.update([0, 0, 0], [0, 0, 0, 1], qa0)
    z_planta = min(modelo.pose(f)[0][2] for f in SOLE_FRAMES.values())
    robot.set_initial([0, 0, -z_planta + 0.002], [0, 0, 0, 1], qa0)
    for _ in range(int(0.5 / SIM_DT)):  # settling
        robot.set_joints(qa0)
        robot.step()

    st = robot.get_state()
    modelo.update(
        st["xb"], st["quat_b"], st["qa"]
    )  # do not mix the measured base with nominal joints
    pies0 = modelo.feet()
    com0 = modelo.com()[0]
    print(f"Initial CoM: {com0}  |  foot L: {pies0['L'][0]}  |  foot R: {pies0['R'][0]}")

    # ------------------------------------------------------------ tasks
    tarea_pies = Task("Feet", "soporte", K_PIES).set_support(["L", "R"], pies0)
    tarea_com = Task("CoM", "com", K_COM, ejes="xyz").set_reference(com0)
    tarea_pelvis = Task("Pelvis", "orientacion", K_PELVIS, frame=BASE_FRAME)
    tarea_pelvis.set_reference(modelo.pose(BASE_FRAME)[1])
    tarea_postura = Task("Posture", "postura", K_POSTURA).set_reference(qa0)

    ctrl = Controlador(modelo.nv, dt=CONTROL_DT)
    robot.controlador_hqp = ctrl
    ctrl.add_limits(robot.q_min, robot.q_max, dq_max=np.minimum(robot.dq_max, 6.0))
    for t in (tarea_pies, tarea_com, tarea_pelvis, tarea_postura):
        ctrl.add_task(t)
    jerarquia = "  >  ".join(f"{i+1}) {n}" for i, n in enumerate(ctrl.task_names()))
    print("HQP hierarchy:", jerarquia)

    # ------------------------------------------------------------ control loop
    fases = construir_fases(com0, pies0, qa0, robot.motor_names)
    ids_mano = [robot.link_ids[n] for n in HAND_LINKS.values()]
    log = {
        k: []
        for k in [
            "t",
            "fase",
            "com",
            "com_des",
            "cop",
            "err_com_rel",
            "corr",
            "error_CoM_xy",
            "error_CoM_z",
            "error_soporte",
            "margen_CoM",
            "margen_CoP",
            "roll",
            "pitch",
            "lock_max",
            "joint_margin",
            "q_cmd_viol",
            "q_real_viol",
            "error_postura",
            "qa",
            "fz",
        ]
        + ["w_" + n for n in TAREAS]
    }
    robot.log_control = log
    vistas, capturas = {}, []
    corr = np.zeros(2)  # outer loop correction (x, y)
    t_global, caido = 0.0, False
    margen_cop = np.nan

    if args.servo == 'interpolado':
        robot.activar_interpolacion_posicion(CONTROL_DT)
    robot.marcar_inicio_tarea()
    for i_fase, F in enumerate(fases, start=1):
        print(f"[{i_fase:2d}/{len(fases)}] {F['titulo']}")
        hud.texto(0, f"Phase 2 - step {i_fase}/{len(fases)}: {F['titulo']}", F["color"], 1.5)
        hud.texto(1, F["texto"], vis.GRIS, 1.15)
        hud.texto(4, "HQP (class 06), priorities: " + jerarquia, vis.GRIS, 1.05)
        N = int(round(F["T"] / CONTROL_DT))
        for k in range(N):
            t0 = time.perf_counter()

            # 1. Measurement and outer balance loop
            st = robot.get_state()
            medido.update(st["xb"], st["quat_b"], st["qa"])
            err_rel = com_relativo(medido) - com_relativo(modelo)
            corr = np.clip(corr - KI_COM * err_rel * CONTROL_DT, -CORR_MAX, CORR_MAX)

            # 2. Phase references (+ balance correction)
            com_des, dcom_des, qa_des = F["ref"](k / max(N - 1, 1), F["T"])
            tarea_com.set_reference(com_des + np.r_[corr, 0.0], dcom_des)
            tarea_postura.set_reference(qa_des)

            # 3. HQP on the reference model and kinematic integration
            dq = ctrl.get_control(modelo)
            modelo.integrate(dq, CONTROL_DT)

            # 4. Servo command and simulation (CoP averaged over the sub-steps)
            robot.set_joints(modelo.qa, dq[6:])
            cop, fz = robot.step_con_cop(N_SUBSTEPS)

            # 5. Measurement and metrics
            st = robot.get_state()
            medido.update(st["xb"], st["quat_b"], st["qa"])
            com = medido.com()[0]
            poligono = medido.support_polygon()
            pies = medido.feet()
            rpy = np.array(p.getEulerFromQuaternion(st["quat_b"].tolist()))
            margen_com = margen_en_poligono(com[:2], poligono)
            margen_cop = margen_en_poligono(cop, poligono) if cop is not None else np.nan

            log["t"].append(t_global)
            log["fase"].append(i_fase)
            log["com"].append(com)
            log["com_des"].append(com_des)
            log["cop"].append(cop if cop is not None else [np.nan, np.nan])
            log["fz"].append(fz)
            log["err_com_rel"].append(np.linalg.norm(err_rel))
            log["corr"].append(corr.copy())
            log["error_CoM_xy"].append(np.linalg.norm(com[:2] - com_des[:2]))
            log["error_CoM_z"].append(abs(com[2] - com_des[2]))
            log["error_soporte"].append(max(np.linalg.norm(pies[f][0] - pies0[f][0]) for f in pies))
            log["margen_CoM"].append(margen_com)
            log["margen_CoP"].append(margen_cop)
            log["roll"].append(rpy[0])
            log["pitch"].append(rpy[1])
            for n in TAREAS:
                log["w_" + n].append(ctrl.report[n]["norma_w"])
            log["lock_max"].append(max(r["lock_error"] for r in ctrl.report.values()))
            log["joint_margin"].append(
                np.min(np.minimum(st["qa"] - robot.q_min, robot.q_max - st["qa"]))
            )
            log["q_cmd_viol"].append(
                max(0.0, np.max(robot.q_min - modelo.qa), np.max(modelo.qa - robot.q_max))
            )
            log["q_real_viol"].append(
                max(0.0, np.max(robot.q_min - st["qa"]), np.max(st["qa"] - robot.q_max))
            )
            log["error_postura"].append(np.linalg.norm(qa_des - st["qa"]))
            log["qa"].append(st["qa"])
            t_global += CONTROL_DT

            # 6. PyBullet display
            robot.dibujar_soporte(poligono, com)
            hud.marcadores(com, com_des + np.r_[corr, 0.0], cop)
            if k % 5 == 0:
                hud.traza("com", [com[0], com[1], 0.003], vis.ROJO)
                if F["nombre"].startswith("brazos"):
                    for j, idm in enumerate(ids_mano):
                        pos = p.getLinkState(robot.body_id, idm, physicsClientId=robot.client)[4]
                        hud.traza(f"mano{j}", pos, vis.NARANJA)
            if k % 10 == 0:
                hud.refrescar()
                hud.texto(
                    2,
                    f"t = {t_global:4.1f} s   CoM xy error = "
                    f"{100*log['error_CoM_xy'][-1]:.2f} cm   CoM z = {com[2]:.3f} m   "
                    f"support error = {1000*log['error_soporte'][-1]:.1f} mm",
                    vis.AZUL,
                    1.15,
                )
                color_bal = vis.VERDE if min(margen_com, margen_cop) > 0.01 else vis.ROJO
                hud.texto(
                    3,
                    f"Balance (class 07): CoM margin = {100*margen_com:.1f} cm   "
                    f"CoP margin = {100*margen_cop:.1f} cm   (> 0: inside the "
                    f"polygon)",
                    color_bal,
                    1.15,
                )
                hud.texto(
                    5,
                    "Slacks w (0 = task achieved): "
                    + "   ".join(f"{n} {log['w_' + n][-1]:.0e}" for n in TAREAS)
                    + f"   lock {log['lock_max'][-1]:.0e}",
                    vis.GRIS,
                    1.05,
                )

            if st["xb"][2] < 0.6 or np.any(np.abs(rpy[:2]) > np.deg2rad(40)):
                print("Possible fall! The sequence stops.")
                hud.texto(0, "FALL DETECTED", vis.ROJO, 1.6)
                caido = True
                break
            if gui:
                time.sleep(max(0.0, CONTROL_DT - (time.perf_counter() - t0)))
        if caido:
            break

        # Times for the top view and the snapshots (end of each phase)
        vistas[F["nombre"]] = dict(
            rect={f: rectangulo_pie(*pies[f]) for f in pies},
            poligono=poligono,
            com=com,
            com_des=com_des,
            cop=cop,
        )
        capturas.append(
            (f"{i_fase}) {F['etiqueta']}  t={t_global:.1f} s", vis.capturar(robot.client, gui=gui))
        )

    # ------------------------------------------------------------ results
    for k in log:
        log[k] = np.asarray(log[k], dtype=float)
    np.savez_compressed(
        os.path.join(CARPETA_RES, 'fase2_log' + args.sufijo + '.npz'),
        motor_names=robot.motor_names,
        **log,
    )
    guardar_evaluacion(
        robot,
        CARPETA_RES,
        'fase2' + args.sufijo,
        log,
        tarea_completada=not caido,
        fallos_hqp=getattr(ctrl, 'fallos', 0),
        parametros=vars(args),
    )
    imprimir_resumen(log, caido, fases, ctrl)
    rutas = graficas(log, fases, vistas, capturas, robot, mostrar=gui, sufijo=args.sufijo)
    print("Plots saved in:", CARPETA_RES)
    for r in rutas:
        print("   ", os.path.basename(r))

    if gui:
        import matplotlib.pyplot as plt

        print("\nClose the plot windows and then the PyBullet window to finish.")
        plt.show()
        try:
            while p.isConnected(robot.client):
                robot.set_joints(modelo.qa)
                robot.step(N_SUBSTEPS)
                hud.refrescar()
                time.sleep(CONTROL_DT)
        except p.error:
            pass
    robot.close()
    return int(caido)


# ============================================================================
# Summary and plots
# ============================================================================
def imprimir_resumen(log, caido, fases, ctrl):
    print("\n" + "=" * 66)
    print("RESULTS - Phase 2: balance with HQP")
    print("=" * 66)
    print(f"Full sequence (no fall)               : {'yes' if not caido else 'NO'}")
    print(f"Simulated time                        : {log['t'][-1]:.2f} s")
    print("-- HQP tasks --")
    print(
        f"Max CoM xy error (task 2)             : {100*log['error_CoM_xy'].max():.2f} cm"
        f"   (mean {100*log['error_CoM_xy'].mean():.2f} cm)"
    )
    print(f"Max CoM z error (task 2)              : {100*log['error_CoM_z'].max():.2f} cm")
    print(f"Max support error (task 1, feet)      : {1000*log['error_soporte'].max():.2f} mm")
    print(
        f"Max pelvis tilt (task 3)              : "
        f"{np.rad2deg(max(np.abs(log['roll']).max(), np.abs(log['pitch']).max())):.2f}°"
    )
    for n in TAREAS:
        print(f"Max slack w_{n:<8s} : {log['w_' + n].max():.2e}")
    print(f"Max HQP lock error                    : {log['lock_max'].max():.1e}")
    print("-- Balance (class 07) --")
    print(f"Min CoM margin in support polygon     : {100*np.nanmin(log['margen_CoM']):.2f} cm")
    print(f"Min CoP margin in support polygon     : {100*np.nanmin(log['margen_CoP']):.2f} cm")
    print("-- Joints --")
    print(f"Min joint margin                      : {np.rad2deg(log['joint_margin'].min()):.1f}°")
    print(
        f"Limit violation (command / real)      : {log['q_cmd_viol'].max():.1e} / "
        f"{log['q_real_viol'].max():.1e} rad"
    )
    print(f"HQP numerical failures                : {getattr(ctrl, 'fallos', 0)}")
    print("=" * 66)


def graficas(log, fases, vistas, capturas, robot, mostrar, sufijo=''):
    def guardar(fig, nombre):
        return gr.guardar(fig, CARPETA_RES, nombre.replace('.png', sufijo + '.png'))

    plt = gr.preparar_matplotlib(mostrar)
    t, fz = log["t"], log["fase"]
    nombres = [f"{i+1}) {F['etiqueta']}" for i, F in enumerate(fases)]
    pie_fases = "Phases: " + "   ".join(nombres)
    rutas = []

    def pie(fig):
        fig.text(0.5, 0.005, pie_fases, ha="center", fontsize=8, color="0.3", wrap=True)

    # 1. CoM tracking -------------------------------------------------------
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for i, (ax, eje) in enumerate(zip(axs, "xyz")):
        ax.plot(t, log["com"][:, i], color=gr.COLORES["com"], label=f"CoM {eje} measured")
        ax.plot(
            t, log["com_des"][:, i], "--", color=gr.COLORES["com_des"], label=f"CoM {eje} desired"
        )
        if i < 2:
            ax.plot(t, log["cop"][:, i], color=gr.COLORES["cop"], lw=0.6, alpha=0.35)
            ax.plot(
                t,
                gr.filtrar(log["cop"][:, i]),
                color=gr.COLORES["cop"],
                lw=1.4,
                label=f"CoP {eje} measured (filtered)",
            )
        ax.set_ylabel(f"{eje} [m]")
        ax.legend(loc="upper right", ncol=3)
        gr.sombrear_fases(ax, t, fz, etiquetas=(i == 0))
    axs[0].set_title("Task 2 (CoM): measured vs desired position, and measured CoP", pad=16)
    axs[-1].set_xlabel("time [s]")
    pie(fig)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    rutas.append(guardar(fig, "fase2_1_com.png"))

    # 2. Top view -----------------------------------------------------------
    claves = [
        k for k in ("estabilizar", "mantener_izq", "mantener_der", "brazos_arriba") if k in vistas
    ]
    titulos = {
        "estabilizar": "Start",
        "mantener_izq": "Weight on left foot",
        "mantener_der": "Weight on right foot",
        "brazos_arriba": "Arms forward",
    }
    fig, axs = plt.subplots(1, len(claves), figsize=(3.6 * len(claves), 4.4), squeeze=False)
    for ax, kname in zip(axs[0], claves):
        v = vistas[kname]
        pol = gr.rectangulo_cerrado(v["poligono"])
        ax.fill(pol[:, 1], pol[:, 0], color="0.85", label="support polygon")
        for f, col in (("L", gr.COLORES["pie_L"]), ("R", gr.COLORES["pie_R"])):
            r = gr.rectangulo_cerrado(v["rect"][f])
            ax.plot(r[:, 1], r[:, 0], color=col, lw=2, label=f"foot {f}")
        ax.plot(log["com"][:, 1], log["com"][:, 0], color=gr.COLORES["com"], lw=0.6, alpha=0.4)
        ax.plot(v["com"][1], v["com"][0], "*", ms=14, color=gr.COLORES["com"], label="CoM")
        ax.plot(
            v["com_des"][1],
            v["com_des"][0],
            "x",
            ms=10,
            mew=2,
            color=gr.COLORES["com_des"],
            label="desired CoM",
        )
        if v["cop"] is not None:
            ax.plot(v["cop"][1], v["cop"][0], "o", ms=7, color=gr.COLORES["cop"], label="CoP")
        ax.set_title(titulos[kname])
        ax.set_xlabel("y [m]")
        ax.set_aspect("equal")
        ax.invert_xaxis()
        ax.set_xlim(0.24, -0.24)
        ax.set_ylim(-0.12, 0.2)
    axs[0][0].set_ylabel("x [m]")
    h, l = axs[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6)
    fig.suptitle("Top view: the CoM and the CoP must stay inside the support polygon")
    fig.tight_layout(rect=[0, 0.07, 1, 0.95])
    rutas.append(guardar(fig, "fase2_2_vista_superior.png"))

    # 3. HQP tasks: errors and slacks ----------------------------------------
    fig, axs = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    axs[0].plot(t, 100 * log["error_CoM_xy"], label=r"$\|x_{cm,xy}-x_{cm,xy,d}\|$")
    axs[0].plot(t, 100 * log["error_CoM_z"], label=r"$|z_{cm}-z_{cm,d}|$")
    axs[0].set_ylabel("CoM error [cm]")
    axs[0].legend(loc="upper right")
    axs[0].set_title("HQP tasks: measured errors and optimal slacks", pad=16)
    axs[1].plot(t, 1000 * log["error_soporte"], color="k", label="maximum foot error")
    axs[1].set_ylabel("support error [mm]")
    axs[1].legend(loc="upper right")
    for n in TAREAS:
        axs[2].plot(t, log["w_" + n], label=f"$w$ {n}")
    axs[2].set_yscale("symlog", linthresh=1e-6)
    axs[2].set_ylabel(r"slack $\|w_i^*\|$")
    axs[2].legend(loc="upper right", ncol=4)
    axs[3].semilogy(t, np.maximum(log["lock_max"], 1e-14), color="tab:gray")
    axs[3].set_ylabel(r"$\|J_i\dot q-(\dot e_i^*-w_i^*)\|$")
    axs[3].set_xlabel("time [s]")
    for i, ax in enumerate(axs):
        gr.sombrear_fases(ax, t, fz, etiquetas=(i == 0))
    pie(fig)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    rutas.append(guardar(fig, "fase2_3_tareas_hqp.png"))

    # 4. Balance --------------------------------------------------------------
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axs[0].plot(t, 100 * log["margen_CoM"], color=gr.COLORES["com"], label="CoM margin")
    axs[0].plot(t, 100 * log["margen_CoP"], color=gr.COLORES["cop"], lw=0.6, alpha=0.35)
    axs[0].plot(
        t,
        100 * gr.filtrar(log["margen_CoP"]),
        color=gr.COLORES["cop"],
        label="CoP margin (filtered; raw signal in light color)",
    )
    axs[0].axhline(0, color="k", lw=1, ls="--")
    axs[0].set_ylabel("margin [cm]")
    axs[0].legend(loc="upper right")
    axs[0].set_title("Balance: distance to the edge of the support polygon (> 0 = inside)", pad=16)
    axs[1].plot(t, log["com"][:, 1], color=gr.COLORES["com"], label="CoM y")
    axs[1].plot(t, log["cop"][:, 1], color=gr.COLORES["cop"], lw=0.6, alpha=0.35)
    axs[1].plot(t, gr.filtrar(log["cop"][:, 1]), color=gr.COLORES["cop"], label="CoP y (filtered)")
    axs[1].set_ylabel("y [m]")
    axs[1].legend(loc="upper right")
    axs[2].plot(t, np.rad2deg(log["roll"]), label="roll")
    axs[2].plot(t, np.rad2deg(log["pitch"]), label="pitch")
    axs[2].set_ylabel("pelvis [°]")
    axs[2].legend(loc="upper right")
    axs[2].set_xlabel("time [s]")
    for i, ax in enumerate(axs):
        gr.sombrear_fases(ax, t, fz, etiquetas=(i == 0))
    pie(fig)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    rutas.append(guardar(fig, "fase2_4_balance.png"))

    # 5. Joints ---------------------------------------------------------------
    sel = [
        "left_hip_pitch_joint",
        "left_knee_joint",
        "left_ankle_pitch_joint",
        "left_hip_roll_joint",
        "right_hip_roll_joint",
        "torso_joint",
        "left_shoulder_pitch_joint",
    ]
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for n in sel:
        axs[0].plot(
            t, np.rad2deg(log["qa"][:, robot.motor_names.index(n)]), label=n.replace("_joint", "")
        )
    axs[0].set_ylabel("angle [°]")
    axs[0].legend(loc="upper right", ncol=4)
    axs[0].set_title("Joints: angles, posture error (task 4) and limits", pad=16)
    axs[1].plot(
        t,
        log["error_postura"],
        color="tab:brown",
        label=r"$\|q_a^*-q_a\|$ (task 4, lowest priority)",
    )
    axs[1].set_ylabel("[rad]")
    axs[1].legend(loc="upper right")
    axs[2].plot(t, np.rad2deg(log["joint_margin"]), label="minimum distance to a limit")
    axs[2].axhline(0, color="k", lw=1, ls="--")
    axs[2].set_ylabel("[°]")
    axs[2].legend(loc="upper right")
    axs[2].set_xlabel("time [s]")
    for i, ax in enumerate(axs):
        gr.sombrear_fases(ax, t, fz, etiquetas=(i == 0))
    pie(fig)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    rutas.append(guardar(fig, "fase2_5_articulaciones.png"))

    # 6. Snapshots ------------------------------------------------------------
    if capturas:
        cols = 4
        filas = int(np.ceil(len(capturas) / cols))
        fig, axs = plt.subplots(filas, cols, figsize=(2.6 * cols, 3.2 * filas))
        for ax in np.ravel(axs):
            ax.axis("off")
        for ax, (titulo, img) in zip(np.ravel(axs), capturas):
            ax.imshow(img)
            ax.set_title(titulo, fontsize=9)
        fig.suptitle("Phase 2: balance with HQP (snapshot at the end of each phase)")
        fig.tight_layout()
        rutas.append(guardar(fig, "fase2_6_capturas.png"))
    return rutas


if __name__ == "__main__":
    raise SystemExit(ejecutar(main))
