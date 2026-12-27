"""Marcha con el LIPM y el ZMP, resuelta con control cinemático de cuerpo completo.

    pisadas -> ZMP -> CoM (LIPM/DCM) -> control de cuerpo completo

Tareas: pies, torso (z y orientación), CoM (x, y) y balanceo de brazos. La marcha se
calcula entera y después se reproduce en PyBullet.

Uso:
    python sim_walk_lipm.py                 # con ventana
    python sim_walk_lipm.py --headless      # solo métricas
    python sim_walk_lipm.py --cycles 12
    python sim_walk_lipm.py --once          # reproduce una sola vez
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

import pi_plus_lipm as plip
import pi_plus_pin as ppin
import pi_plus_robot as ppr
import pi_plus_wbc as pwbc

DT = 1.0 / 240.0
# Pasos de control (240 Hz) que se avanzan por cada fotograma reproducido.  La
# trayectoria ya esta calculada: esto solo fija a que velocidad se reproduce.
STEPS_PER_FRAME = 4
# El poligono de apoyo y el HUD se redibujan cada DRAW_EVERY fotogramas.
DRAW_EVERY = 2

# Fila de la tarea de base: [x, y, z, rot_x, rot_y, rot_z].  Con LIPM el CoM fija
# x,y -> desactivamos esas filas y dejamos z + orientacion.
BASE_MASK = np.array([False, False, True, True, True, True])


# ---------------------------------------------------------------------------
# 1) Calculo de la marcha (Pinocchio + ProxQP, sin PyBullet)
# ---------------------------------------------------------------------------
def plan_walk(cycles, T, step_len, step_height, w_com, k_com,
              wbc_factory=None, verbose=True, com_planner=None):
    """Calcula la marcha completa y devuelve las trayectorias.

    wbc_factory : controlador de cuerpo completo (por defecto, QP ponderado)
    com_planner : generador de CoM y ZMP (por defecto, patrón analítico). Se llama como
                  com_planner(plan, z_c, com0, dt, t_end) y devuelve PL, PR, B, Z y com
    verbose     : imprime el resumen de la planificación
    """
    model, data = ppin.build_model()
    names = ppin.joint_names(model)
    ids = ppin.joint_ids(model)
    nj = len(names)
    wbc = (wbc_factory or pwbc.WholeBodyController)(model, data, dt=DT)

    qj = np.array([ppr.DEFAULT_ANGLES.get(n, 0.0) for n in names])
    # El plan se calcula con el origen del link raíz (Pinocchio) y base_hist se devuelve
    # con su centro de masa (PyBullet). Ver pi_plus_pin.base_com_lever.
    dz = ppin.base_com_lever(model)[2]
    dz_vec = np.array([0.0, 0.0, dz])
    base_pos = np.array([0.0, 0.0, ppr.START_HEIGHT]) - dz_vec
    base_quat = np.array([0.0, 0.0, 0.0, 1.0])

    q = ppin.q_from_state(model, base_pos, base_quat, qj, ids)
    ppin.update_kinematics(model, data, q)
    pL0, R_L = ppin.frame_pose(data, wbc.fL)
    pR0, R_R = ppin.frame_pose(data, wbc.fR)
    com0 = ppin.com_position(model, data, q)
    z_c = float(com0[2])          # ahora si: CoM real sobre el piso -> omega real
    if verbose:
        print(f"Pies iniciales: L={pL0.round(3)}  R={pR0.round(3)}")
        print(f"CoM inicial: {com0.round(3)}   (z_c={z_c:.3f} m, "
              f"omega={plip.omega_from(z_c):.2f} rad/s)")
        print(f"  convencion de base: frame a {ppr.START_HEIGHT - dz:.5f} m "
              f"(CoM a {ppr.START_HEIGHT:.5f} m);  desfase = {1000 * dz:.2f} mm")

    # --- Plan de pasos + ZMP + CoM (patron analitico LIPM, o MPC) ---
    plan = plip.WalkPlan(pL0, pR0, base_pos, T=T, step_len=step_len,
                         step_height=step_height)
    extra = {}
    if com_planner is None:
        PL, PR, B, Z = plan.build(DT, cycles * T)
        com_ref, _, _ = plip.reference_com(Z, DT, z_c, com0[:2])
    else:
        out = com_planner(plan, z_c, com0, DT, cycles * T)
        PL, PR, B, Z = out["PL"], out["PR"], out["B"], out["Z"]
        com_ref = out["com"]
        extra = {k: v for k, v in out.items()
                 if k not in ("PL", "PR", "B", "Z", "com")}
    if verbose:
        print(f"Marcha: v={plan.v:.3f} m/s  (T={T}s, paso={step_len}m)  |  "
              f"ZMP y oscila {Z[:, 1].max() - Z[:, 1].min():.3f} m")

    # --- Tarea de swing de brazos (blanda, no toca los pies) ---
    arm_mask = np.array([any(k in nm for k in ("shoulder", "upper_arm", "elbow", "wrist"))
                         for nm in names])
    q_arm_rest = np.array([ppr.DEFAULT_ANGLES.get(n, 0.0) for n in names])
    i_l_sh = names.index("l_shoulder_pitch_joint")
    i_r_sh = names.index("r_shoulder_pitch_joint")
    i_l_el = names.index("l_elbow_joint")
    i_r_el = names.index("r_elbow_joint")
    i_head = names.index("head_pitch_joint")

    def arm_posture(t):
        qa = q_arm_rest.copy()
        s = math.sin(2 * math.pi * t / T)
        qa[i_l_sh] = -0.45 * s
        qa[i_r_sh] = 0.45 * s
        qa[i_l_el] = 0.35 + 0.15 * s
        qa[i_r_el] = 0.35 - 0.15 * s
        qa[i_head] = 0.10
        return qa, arm_mask, 5.0

    N = len(com_ref)
    base_hist = np.zeros((N, 3))
    quat_hist = np.zeros((N, 4))
    qj_hist = np.zeros((N, nj))
    com_hist = np.zeros((N, 3))
    pL_hist = np.zeros((N, 3))
    pR_hist = np.zeros((N, 3))
    err_L = np.zeros(N)
    err_R = np.zeros(N)

    # --- Bucle de control (identico al de clase) ---
    for k in range(N):
        q = ppin.q_from_state(model, base_pos, base_quat, qj, ids)
        base_ref = np.array([B[k][0], 0.0, ppr.START_HEIGHT]) - dz_vec
        com_k = np.array([com_ref[k, 0], com_ref[k, 1], z_c])
        v = wbc.solve(q, (PL[k], PR[k]), (R_L, R_R), base_ref, np.eye(3),
                      posture=arm_posture(k * DT),
                      com=(com_k, w_com, k_com),
                      base_mask=BASE_MASK)
        base_pos, base_quat, qj = ppin.integrate(model, base_pos, base_quat, qj, v, DT)

        # Medicion real (FK de lo que realmente se logro).
        q = ppin.q_from_state(model, base_pos, base_quat, qj, ids)
        ppin.update_kinematics(model, data, q)
        pL, _ = ppin.frame_pose(data, wbc.fL)
        pR, _ = ppin.frame_pose(data, wbc.fR)

        base_hist[k] = base_pos + dz_vec   # centro de masa (PyBullet)
        quat_hist[k] = base_quat
        qj_hist[k] = qj
        pL_hist[k] = pL
        pR_hist[k] = pR
        com_hist[k] = ppin.com_position(model, data, q)
        err_L[k] = np.linalg.norm(pL - PL[k])
        err_R[k] = np.linalg.norm(pR - PR[k])

    # --- Contacto y poligono de apoyo (para dibujar y para el ZMP) ---
    gz = float(pL0[2])
    contact_L = PL[:, 2] < gz + 0.005
    contact_R = PR[:, 2] < gz + 0.005
    # ZMP que corresponde al CoM logrado: debe quedar dentro del polígono de apoyo.
    zmp_imp = plip.implied_zmp(com_hist[:, :2], DT, z_c)
    inside = np.zeros(N, dtype=bool)
    inside_impl = np.zeros(N, dtype=bool)
    for k in range(N):
        rects = []
        for cxy, on in ((pL_hist[k][:2], contact_L[k]), (pR_hist[k][:2], contact_R[k])):
            if on:
                rects.append(plip.foot_rect(cxy))
        hull = plip.support_polygon(rects)
        inside[k] = plip.point_in_convex(Z[k], hull)
        inside_impl[k] = plip.point_in_convex(zmp_imp[k], hull)

    res = {
        "names": names, "N": N, "T": T, "z_c": z_c, "cycles": cycles,
        "PL": PL, "PR": PR, "B": B, "Z": Z, "com_ref": com_ref,
        "base_hist": base_hist, "quat_hist": quat_hist, "qj_hist": qj_hist,
        "com_hist": com_hist, "pL_hist": pL_hist, "pR_hist": pR_hist,
        "err_L": err_L, "err_R": err_R, "contact_L": contact_L,
        "contact_R": contact_R, "inside": inside, "inside_impl": inside_impl,
        "zmp_imp": zmp_imp, "v": plan.v,
    }
    res.update(extra)
    return res


# ---------------------------------------------------------------------------
# 2) Metricas (lo que se pide vs lo que se logra)
# ---------------------------------------------------------------------------
def report(p):
    """Imprime los errores de pies, CoM y ZMP."""
    N, T, z_c = p["N"], p["T"], p["z_c"]
    Z, com_ref, com_hist = p["Z"], p["com_ref"], p["com_hist"]
    worst_feet = max(p["err_L"].max(), p["err_R"].max())
    zmp_imp = plip.implied_zmp(com_hist[:, :2], DT, z_c)
    s = int(T / DT)     # se mide en regimen (sin el primer ciclo)
    ce = np.linalg.norm(com_hist[s:, :2] - com_ref[s:, :2], axis=1)
    ze = np.linalg.norm(zmp_imp[s:] - Z[s:], axis=1)
    print(f"\nMarcha calculada ({N} pasos, {p['cycles']} ciclos).")
    print(f"  Error maximo de pies:   {worst_feet * 1000:6.1f} mm")
    print(f"  Error de CoM (regimen): {ce.max() * 1000:6.1f} mm max / "
          f"{ce.mean() * 1000:.1f} mm medio")
    print(f"  Error de ZMP (regimen): {ze.max() * 1000:6.1f} mm max / "
          f"{np.median(ze) * 1000:.1f} mm mediana")
    print(f"  Altura del CoM z_c:     {com_hist[s:, 2].min():.3f}..{com_hist[s:, 2].max():.3f} m "
          f"(constante -> LIPM valido)")
    print(f"  Avance de la base:      {p['base_hist'][-1, 0]:.3f} m")
    print(f"  ZMP dentro del poligono: {100.0 * p['inside'].mean():.0f}% del tiempo")
    print(f"  ZMP IMPLICITO (el del CoM logrado) dentro del poligono: "
          f"{100.0 * p['inside_impl'].mean():.0f}% del tiempo")
    if "sat" in p:
        print(f"  ZMP del MPC en el borde del pie (saturado): "
              f"{100.0 * p['sat'].mean():.0f}% del tiempo")
    if "n_adj" in p:
        print(f"  Ajuste de pasos por capture point: {p['n_adj']} correcciones, "
              f"max {np.asarray(p['adj_max']).max() * 1000:.0f} mm")


# ---------------------------------------------------------------------------
# 3) Replay en PyBullet (solo dibujo)
# ---------------------------------------------------------------------------
def replay(p, once=False):
    """Reproduce la marcha ya calculada en la ventana de PyBullet.

    Si once=False (por defecto) repite la marcha en bucle hasta que se cierre la
    ventana o se pulse Ctrl+C.
    """
    import pybullet as pbuf

    names, N = p["names"], p["N"]
    base_hist, quat_hist, qj_hist = p["base_hist"], p["quat_hist"], p["qj_hist"]
    PL, PR, Z, com_ref = p["PL"], p["PR"], p["Z"], p["com_ref"]
    pL_hist, pR_hist, com_hist = p["pL_hist"], p["pR_hist"], p["com_hist"]
    contact_L, contact_R, inside_hist = p["contact_L"], p["contact_R"], p["inside"]

    # --- PyBullet ---
    cid = ppr.connect(gui=True)
    pbuf.setGravity(0, 0, 0)
    ppr.setup_world(gravity=0.0)
    robot = ppr.load_robot(base_pos=tuple(base_hist[0]), fixed_base=False)
    pb_index = {pbuf.getJointInfo(robot, i)[1].decode(): i
                for i in range(pbuf.getNumJoints(robot))}

    pbuf.resetDebugVisualizerCamera(1.1, 45, -12, [base_hist[0, 0], 0, 0.3])
    pbuf.configureDebugVisualizer(pbuf.COV_ENABLE_RENDERING, 1)

    # --- Marcadores en el piso ---
    #   ZMP: verde si esta dentro del poligono de apoyo, rojo si esta fuera.
    #   CoM: azul.
    zmp_marker = pbuf.createMultiBody(
        baseVisualShapeIndex=pbuf.createVisualShape(
            pbuf.GEOM_SPHERE, radius=0.014, rgbaColor=[0.0, 0.9, 0.0, 1.0]))
    com_marker = pbuf.createMultiBody(
        baseVisualShapeIndex=pbuf.createVisualShape(
            pbuf.GEOM_SPHERE, radius=0.014, rgbaColor=[0.2, 0.4, 1.0, 1.0]))
    # -1 = "crear nuevo": en los siguientes fotogramas se reutiliza el id.
    text_id = -1

    def draw_rect(rect_ids, rect, color, z=0.003):
        """Contorno de una huella (4 aristas) reutilizando los ids."""
        for i in range(4):
            a, b = rect[i], rect[(i + 1) % 4]
            rect_ids[i] = pbuf.addUserDebugLine(
                [a[0], a[1], z], [b[0], b[1], z], color, lineWidth=3.0,
                lifeTime=0, replaceItemUniqueId=rect_ids[i])

    foot_ids = [[-1, -1, -1, -1], [-1, -1, -1, -1]]
    print("Reproduciendo la marcha LIPM/ZMP... Ctrl+C para salir.")
    print("  ZMP: verde = dentro del poligono de apoyo  |  rojo = fuera")
    print("  Poligono: huellas de los pies en contacto (verde) vs en vuelo (gris)\n")

    try:
        while pbuf.isConnected(cid):
            frame = 0
            for k in range(0, N, STEPS_PER_FRAME):
                bx = float(base_hist[k, 0])
                pbuf.resetBasePositionAndOrientation(robot, base_hist[k], quat_hist[k])
                for i, nm in enumerate(names):
                    pbuf.resetJointState(robot, pb_index[nm], float(qj_hist[k, i]))

                # CoM y ZMP se mueven cada fotograma (2 llamadas baratas).
                pbuf.resetBasePositionAndOrientation(
                    zmp_marker, [Z[k, 0], Z[k, 1], 0.004], [0, 0, 0, 1])
                pbuf.resetBasePositionAndOrientation(
                    com_marker, [com_hist[k, 0], com_hist[k, 1], 0.004], [0, 0, 0, 1])

                inside = bool(inside_hist[k])
                if frame % DRAW_EVERY == 0:
                    # Poligono de apoyo: huellas de los pies en contacto.
                    for rect_ids, cxy, on in (
                            (foot_ids[0], pL_hist[k][:2], contact_L[k]),
                            (foot_ids[1], pR_hist[k][:2], contact_R[k])):
                        col = [0.0, 0.9, 0.0, 1.0] if on else [0.4, 0.4, 0.4, 1.0]
                        draw_rect(rect_ids, plip.foot_rect(cxy), col)
                    pbuf.changeVisualShape(
                        zmp_marker, -1,
                        rgbaColor=[0.0, 0.9, 0.0, 1.0] if inside
                        else [1.0, 0.0, 0.0, 1.0])

                    # HUD: estado + errores (tarea pedida vs lograda).
                    hud = (f"ZMP: {'DENTRO' if inside else 'FUERA'}   "
                           f"err pies L={p['err_L'][k] * 1000:.1f} "
                           f"R={p['err_R'][k] * 1000:.1f} mm   "
                           f"err CoM="
                           f"{np.linalg.norm(com_hist[k, :2] - com_ref[k]) * 1000:.1f} mm")
                    text_id = pbuf.addUserDebugText(
                        hud, [bx - 0.30, 0.0, 0.85], textColorRGB=[1, 1, 1],
                        textSize=1.1, lifeTime=0, replaceItemUniqueId=text_id)
                    pbuf.resetDebugVisualizerCamera(1.1, 45, -12, [bx, 0, 0.3])

                if k % 120 < STEPS_PER_FRAME:
                    ce = np.linalg.norm(com_hist[k, :2] - com_ref[k])
                    print(f"  t={k * DT:5.2f}s  x={bx:.3f}  "
                          f"ZMP={'dentro' if inside else 'FUERA '}  "
                          f"err_pies={max(p['err_L'][k], p['err_R'][k]) * 1000:4.1f}mm  "
                          f"err_CoM={ce * 1000:4.1f}mm")
                frame += 1
                time.sleep(DT * STEPS_PER_FRAME)

            if once:
                break
            print("  (repitiendo la marcha: cierra la ventana o Ctrl+C para salir)")
    except KeyboardInterrupt:
        pass
    finally:
        if pbuf.isConnected(cid):
            pbuf.disconnect()


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Marcha LIPM/ZMP del PI Plus")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--cycles", type=float, default=6.0)
    ap.add_argument("--T", type=float, default=1.5, help="periodo del ciclo [s]")
    ap.add_argument("--step", type=float, default=0.08, help="largo de paso [m]")
    ap.add_argument("--height", type=float, default=0.04, help="altura de levante [m]")
    ap.add_argument("--w-com", type=float, default=1000.0)
    ap.add_argument("--k-com", type=float, default=30.0)
    ap.add_argument("--once", action="store_true",
                    help="reproducir una sola vez (por defecto repite en bucle)")
    args = ap.parse_args()

    print("Calculando la marcha (Pinocchio + ProxQP)...")
    p = plan_walk(args.cycles, args.T, args.step, args.height,
                  args.w_com, args.k_com)
    report(p)

    if args.headless:
        return
    replay(p, once=args.once)


if __name__ == "__main__":
    main()
