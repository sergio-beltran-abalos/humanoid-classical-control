"""El PI Plus de pie, controlado por torque.

La base está libre y solo la sostienen las fuerzas de contacto. Los torques salen
del QP de pi_plus_dyn.TorqueWBC.

Uso:
    python sim_torque_stand.py --check          # verifica modelo y torques
    python sim_torque_stand.py --headless       # 6 s de pie, con métricas
    python sim_torque_stand.py                  # con ventana
    python sim_torque_stand.py --push 0.25      # empujón a la base [m/s]
    python sim_torque_stand.py --tau-max 5      # con menos torque disponible
"""

from __future__ import annotations

import argparse
import time

import numpy as np

# proxsuite va antes de numpy (ver pi_plus_pin)
try:  # pragma: no cover
    import proxsuite  # noqa: F401
except Exception:  # pragma: no cover
    pass

import pybullet as pbuf
import pybullet_data

import pi_plus_dyn as pdyn
import pi_plus_lipm as plip
import pi_plus_pin as ppin
import pi_plus_robot as ppr

DT = 1.0 / 240.0
G = 9.81
DRAW_EVERY = 4

# La postura cubre las 24 articulaciones: las piernas también necesitan realimentación.


# ---------------------------------------------------------------------------
# 1) Escena
# ---------------------------------------------------------------------------
def montar(args):
    """Carga el robot, con las inercias del URDF, y el piso."""
    cid = ppr.connect(gui=not args.headless)
    if not args.headless and cid < 0:
        print("  (no se pudo abrir la GUI: se sigue en modo DIRECT)")
        cid = ppr.connect(gui=False)
        args.headless = True
    pbuf.setTimeStep(DT)
    pbuf.setAdditionalSearchPath(pybullet_data.getDataPath())
    pbuf.setGravity(0.0, 0.0, -args.gravity)
    plane = pbuf.loadURDF("plane.urdf")
    pbuf.setPhysicsEngineParameter(numSolverIterations=100,
                                   deterministicOverlappingPairs=1)

    # inercias del URDF, no de las mallas
    flags = pbuf.URDF_USE_INERTIA_FROM_FILE if args.inertia_file else 0
    robot = pbuf.loadURDF(ppr.build_pybullet_urdf(),
                          [0.0, 0.0, ppr.START_HEIGHT], useFixedBase=False,
                          flags=flags)

    link2idx = ppr.link_map(robot)
    foot_links = {}
    for nm in ("l_ankle_roll_link", "r_ankle_roll_link"):
        idx = link2idx[nm]
        foot_links[nm] = idx
        pbuf.changeDynamics(robot, idx, lateralFriction=args.friction,
                            spinningFriction=0.05, rollingFriction=0.0,
                            restitution=0.0)
    pbuf.setPhysicsEngineParameter(enableConeFriction=1)

    # Pose "de pie" del fabricante; el resto de joints a 0.
    jmap = ppr.joint_map(robot)

    # PyBullet no lee el amortiguamiento del URDF (ver pi_plus_robot.joint_damping).
    damp = ppr.joint_damping()
    for nm, d in damp.items():
        if nm in jmap:
            pbuf.changeDynamics(robot, jmap[nm], jointDamping=d)

    for nm, ang in ppr.DEFAULT_ANGLES.items():
        if nm in jmap:
            pbuf.resetJointState(robot, jmap[nm], ang)
    pbuf.resetBasePositionAndOrientation(robot, [0, 0, ppr.START_HEIGHT],
                                         [0, 0, 0, 1])
    pbuf.resetBaseVelocity(robot, [0, 0, 0], [0, 0, 0])
    pbuf.resetDebugVisualizerCamera(1.1, 45, -12, [0, 0, 0.3])
    pbuf.configureDebugVisualizer(pbuf.COV_ENABLE_RENDERING, 1)
    h, d = asentar(robot, plane, args)
    print(f"  Base colocada a z={h:.5f} m (CoM) para que la suela quede a "
          f"{1000 * args.gap:.1f} mm del piso (medido: {1000 * d:.1f} mm antes)")
    return cid, robot, plane, foot_links


def asentar(robot, plane, args, h0=None):
    """Apoya la suela en el piso, midiendo la distancia con getClosestPoints."""
    h0 = ppr.START_HEIGHT if h0 is None else h0
    g = args.gravity
    pbuf.setGravity(0, 0, 0)                 # que no se caiga mientras medimos
    pbuf.resetBasePositionAndOrientation(robot, [0, 0, h0], [0, 0, 0, 1])
    pbuf.resetBaseVelocity(robot, [0, 0, 0], [0, 0, 0])
    pbuf.stepSimulation()
    cps = pbuf.getClosestPoints(robot, plane, 1.0)
    d = min((c[8] for c in cps), default=None)
    if d is None:
        print("  (no se pudo medir la suela; se usa START_HEIGHT)")
        pbuf.setGravity(0, 0, -g)
        return h0, float("nan")
    h = h0 + (args.gap - d)
    pbuf.resetBasePositionAndOrientation(robot, [0, 0, h], [0, 0, 0, 1])
    pbuf.resetBaseVelocity(robot, [0, 0, 0], [0, 0, 0])
    pbuf.stepSimulation()
    pbuf.setGravity(0, 0, -g)
    return h, d


# ---------------------------------------------------------------------------
# 2) Lectura del estado real
# ---------------------------------------------------------------------------
def leer_estado(robot, model, ids, pb_ids):
    """Estado medido (q, nu, base_com, base_quat), en la convención de Pinocchio."""
    return pdyn.estado_pybullet(model, pbuf, robot, ids, pb_ids)


# ---------------------------------------------------------------------------
# 3) Verificaciones (modelo dinamico y actuador de par)
# ---------------------------------------------------------------------------
def verificar(robot, plane, model, data, ids, pb_ids, args):
    """Compara masa, CoM y dinámica con PyBullet, y prueba el control por torque."""
    q, nu, _, _ = pdyn.estado_pybullet(model, pbuf, robot, ids, pb_ids)
    chk = pdyn.check_vs_pybullet(pbuf, robot, model, data, q)
    print("  --- Dinamica DIRECTA (un paso de PyBullet vs Pinocchio) ---")
    dd = pdyn.verificar_dinamica_directa(pbuf, robot, model, data, pb_ids, DT)

    # --- el actuador de par funciona? -----------------------------------
    jmap = ppr.joint_map(robot)
    jt = jmap["l_calf_joint"]
    jname = pbuf.getJointInfo(robot, jt)[1].decode()
    v0 = pbuf.getJointState(robot, jt)[1]
    pbuf.setGravity(0, 0, 0)                     # aislar: sin gravedad
    for i in pb_ids:
        pbuf.resetJointState(robot, i, 0.0, targetVelocity=0.0)
    pbuf.setJointMotorControlArray(robot, pb_ids, pbuf.VELOCITY_CONTROL,
                                   targetVelocities=[0.0] * len(pb_ids),
                                   forces=[0.0] * len(pb_ids))
    T = 2.0
    for _ in range(20):
        pbuf.setJointMotorControlArray(robot, pb_ids, pbuf.TORQUE_CONTROL,
                                       forces=[T if i == jt else 0.0
                                               for i in pb_ids])
        pbuf.stepSimulation()
    v1 = pbuf.getJointState(robot, jt)[1]
    pbuf.setGravity(0, 0, -args.gravity)
    print(f"  --- Actuador: par {T:+.1f} N*m en {jname} -> dq {v0:+.4f} a "
          f"{v1:+.4f} rad/s: TORQUE_CONTROL "
          f"{'funciona' if abs(v1) > 1e-3 else 'NO tiene efecto'} ---")

    # restaurar la pose de pie
    for nm, ang in ppr.DEFAULT_ANGLES.items():
        if nm in jmap:
            pbuf.resetJointState(robot, jmap[nm], ang)
    pbuf.resetBasePositionAndOrientation(robot, [0, 0, ppr.START_HEIGHT],
                                         [0, 0, 0, 1])
    pbuf.resetBaseVelocity(robot, [0, 0, 0], [0, 0, 0])
    return chk, (dd["peor"] < 2e-2 and abs(v1) > 1e-3)


# ---------------------------------------------------------------------------
# 4) Simulacion
# ---------------------------------------------------------------------------
def simular(args):
    model, data = ppin.build_model()
    ids = ppin.joint_ids(model)
    names = ppin.joint_names(model)
    cid, robot, plane, foot_links = montar(args)

    jmap = ppr.joint_map(robot)
    pb_ids = [jmap[nm] for nm in names]

    # Límites de torque del URDF. PyBullet recorta lo que los supere.
    tl = np.array([pbuf.getJointInfo(robot, int(i))[10] for i in pb_ids], float)
    if args.tau_max > 0:
        tl = np.minimum(tl, args.tau_max)

    if args.check:
        ok = verificar(robot, plane, model, data, ids, pb_ids, args)
        pbuf.disconnect()
        print(f"\n  {'Verificacion correcta.' if ok[1] else 'REVISAR: algo no coincide.'}")
        return None

    mass = float(ppin.total_mass(model))
    wbc = pdyn.TorqueWBC(model, data, dt=DT, mu=args.mu, tau_max=tl,
                         damping=np.r_[np.zeros(6),
                                       [ppr.joint_damping().get(nm, 0.0)
                                        for nm in names]],
                         w_com=args.w_com, w_orn=args.w_orn, w_post=args.w_post,
                         w_f=args.w_f, w_tau=args.w_tau,
                         kp_com=args.kp_com, kd_com=args.kd_com,
                         kp_orn=args.kp_orn, kd_orn=args.kd_orn,
                         kp_foot=args.kp_foot, kd_foot=args.kd_foot)

    # --- referencias: congelar el estado inicial -------------------------
    q0, nu0, _, _ = leer_estado(robot, model, ids, pb_ids)
    ppin.update_kinematics(model, data, q0)
    com0 = ppin.com_position(model, data, q0)
    pL0, RL0 = ppin.frame_pose(data, wbc.fL)
    pR0, RR0 = ppin.frame_pose(data, wbc.fR)
    _, RB0 = ppin.frame_pose(data, wbc.fB)
    qj0 = ppin.qj_from_q(model, q0, ids)
    mask = np.ones(len(ids), bool)     # postura: todos los joints (sin esto las
    # piernas no tienen realimentacion de posicion y la base libre se desploma)

    print(f"\nPI Plus de pie, control por torque")
    print(f"  masa {mass:.2f} kg (peso {mass * G:.0f} N)   mu={args.mu:.2f}   "
          f"tau_max: piernas {tl.max():.0f} N*m, brazos/cabeza {tl.min():.0f} N*m "
          f"(del URDF)")
    print(f"  CoM inicial: ({com0[0]:+.3f}, {com0[1]:+.3f}, {com0[2]:.3f}) m")
    print(f"  pies: L({pL0[0]:+.3f},{pL0[1]:+.3f})  R({pR0[0]:+.3f},{pR0[1]:+.3f})")
    print(f"  poligono de apoyo (pies unidos) cubre el CoM? "
          f"{plip.point_in_convex(com0[:2], plip.support_polygon([plip.foot_rect(pL0[:2]), plip.foot_rect(pR0[:2])]))}")

    fdL = pdyn.FootDes(p=pL0, R=RL0)
    fdR = pdyn.FootDes(p=pR0, R=RR0)

    total = int(round(args.secs / DT))
    pbuf.setJointMotorControlArray(robot, pb_ids, pbuf.VELOCITY_CONTROL,
                                   targetVelocities=[0.0] * len(pb_ids),
                                   forces=[0.0] * len(pb_ids))

    mk = {}
    if not args.headless:
        def ball(rgb, rad=0.013):
            return pbuf.createMultiBody(baseVisualShapeIndex=pbuf.createVisualShape(
                pbuf.GEOM_SPHERE, radius=rad, rgbaColor=list(rgb) + [1.0]))
        mk["cop"] = ball([1.0, 0.2, 0.0])
        mk["com"] = ball([0.2, 0.4, 1.0])
        mk["qcp"] = ball([0.4, 1.0, 0.4])
        mk["tid"] = -1

    rec = {k: np.zeros(total) for k in
           ("z", "x", "y", "tau_abs", "fz", "res", "mu_uso", "dcom", "copx",
            "copy", "qcopx", "qcppy", "fzq")}
    com_a = np.zeros((total, 3))
    cop_ok = np.zeros(total, bool)
    cop_in = np.zeros(total, bool)
    fallo = None
    push_len = max(1, int(args.push_dur / DT))
    t0 = time.time()

    for k in range(total):
        q, nu, bpos, bquat = leer_estado(robot, model, ids, pb_ids)

        sol = wbc.solve(q, nu, (True, True), (fdL, fdR),
                        com_des=(com0, np.zeros(3)), orn_des=RB0,
                        posture=(qj0, mask))
        if sol is None:
            print(f"  *** el QP fallo en t={k * DT:.2f}s ***")
            total = k
            break
        tau = sol["tau"]

        # --- empujon real sobre la base --------------------------------
        if args.push != 0.0 and int(round(args.push_t / DT)) <= k < \
                int(round(args.push_t / DT)) + push_len:
            Fp = mass * args.push / args.push_dur
            # La fuerza se aplica en el centro de masa de la base para no añadir un momento.
            pbuf.applyExternalForce(robot, -1, [Fp, 0, 0], list(bpos),
                                    pbuf.WORLD_FRAME)

        pbuf.setJointMotorControlArray(robot, pb_ids, pbuf.TORQUE_CONTROL,
                                       forces=[float(x) for x in tau])
        pbuf.stepSimulation()

        # --- medir ------------------------------------------------------
        fzq = sol["fz"]
        copqw = np.zeros(2)
        if fzq > 1e-6:
            copqw = ((pL0[:2] + sol["cop_L"]) * sol["f"][2]
                     + (pR0[:2] + sol["cop_R"]) * sol["f"][8]) / fzq
        cop, fz, links = pdyn.medir_contacto(pbuf, robot, plane,
                                             set(foot_links.values()))
        com, pL, pR = None, None, None
        cq, cqnu, cbpos, cbquat = q, nu, bpos, bquat
        com = ppin.com_position(model, data, q)      # (data quedo al dia)
        rec["z"][k], rec["x"][k], rec["y"][k] = cbpos[2], cbpos[0], cbpos[1]
        rec["fz"][k] = fz
        rec["fzq"][k] = fzq
        rec["tau_abs"][k] = float(np.abs(tau).max())
        rec["res"][k] = float(np.abs(sol["res_base"]).max())
        rec["mu_uso"][k] = sol["mu_uso"]
        rec["dcom"][k] = float(np.linalg.norm(com[:2] - com0[:2]))
        com_a[k] = com
        rec["qcopx"][k], rec["qcppy"][k] = copqw
        if cop is not None:
            rec["copx"][k], rec["copy"][k] = cop
            cop_ok[k] = True
            rects = [plip.foot_rect(pL0[:2]), plip.foot_rect(pR0[:2])]
            cop_in[k] = plip.point_in_convex(cop, plip.support_polygon(rects))

        if args.dbg and k % 120 == 0:
            cps = pbuf.getContactPoints(robot, plane)
            pen = min([c[8] for c in cps], default=0.0)
            dqj = np.array([pbuf.getJointState(robot, i)[0] for i in pb_ids],
                           float) - qj0
            jw = int(np.argmax(np.abs(dqj)))
            st = [pbuf.getJointState(robot, i) for i in pb_ids]
            print(f"    dbg t={k * DT:5.2f} z={cbpos[2]:.4f} comz={com[2]:.4f} "
                  f"pen={pen * 1000:6.2f}mm tau={np.abs(tau).max():5.2f} "
                  f"fz={fz:6.1f} fz_qp={fzq:6.1f} desvio={names[jw]:22s} "
                  f"q={st[jw][0]:+7.3f} v={st[jw][1]:+7.3f}")

        if not args.headless and k % DRAW_EVERY == 0:
            if cop is not None:
                pbuf.resetBasePositionAndOrientation(mk["cop"], [cop[0], cop[1], 0.004],
                                                     [0, 0, 0, 1])
                pbuf.changeVisualShape(mk["cop"], -1, rgbaColor=(
                    [1, .2, 0, 1] if cop_in[k] else [.6, 0, 0, 1]))
            pbuf.resetBasePositionAndOrientation(mk["com"], [com[0], com[1], 0.004],
                                                 [0, 0, 0, 1])
            pbuf.resetBasePositionAndOrientation(mk["qcp"], [copqw[0], copqw[1], 0.006],
                                                 [0, 0, 0, 1])
            est = "DE PIE" if cbpos[2] > 0.30 else "CAIDO"
            mk["tid"] = pbuf.addUserDebugText(
                f"{est}   t={k * DT:5.2f} s   z={cbpos[2]:.3f} m   "
                f"tau_max={np.abs(tau).max():5.1f} Nm   "
                f"pies={100 * fz / (mass * G):3.0f}% del peso   "
                f"CoP={'dentro' if cop_in[k] else 'FUERA'}",
                [-0.45, 0.0, 0.9], textColorRGB=[1, 1, 1], textSize=1.0,
                lifeTime=0, replaceItemUniqueId=mk["tid"])
            pbuf.resetDebugVisualizerCamera(1.1, 45, -12, [cbpos[0], 0, 0.30])
        elif args.headless and k % 120 == 0:
            print(f"  t={k * DT:5.2f}s  z={cbpos[2]:.3f}  dCoM={np.linalg.norm(com[:2] - com0[:2]) * 1000:5.1f} mm"
                  f"  tau={np.abs(tau).max():5.1f} Nm  pies={100 * fz / (mass * G):3.0f}%"
                  f"  CoP={'dentro' if cop_in[k] else ('FUERA' if cop_ok[k] else '  -  ')}")

        if not args.headless and not args.gui_test:
            espera = t0 + (k + 1) * DT - time.time()
            if espera > 0:
                time.sleep(espera)
        if args.gui_test and k >= 240:
            print("  (--gui-test: se cierra solo)")
            total = k + 1
            break
        if cbpos[2] < 0.30:
            fallo = k * DT
            print(f"  *** CAIDA en t={fallo:.2f}s (z={cbpos[2]:.3f} m) ***")
            total = k + 1
            break

    if not args.headless and pbuf.isConnected(cid):
        pbuf.disconnect()
    return dict(rec={k: v[:total] for k, v in rec.items()}, com=com_a[:total],
                cop_ok=cop_ok[:total], cop_in=cop_in[:total], total=total,
                mass=mass, com0=com0, fallo=fallo, q0=q0, tl=tl)


# ---------------------------------------------------------------------------
# 5) Reporte
# ---------------------------------------------------------------------------
def report(args, r):
    rec, total, mass = r["rec"], r["total"], r["mass"]
    if total == 0:
        print("\n  (sin datos)")
        return
    print("\n--- Resultados ---")
    print(f"  Duracion simulada: {total * DT:.2f} s"
          + (f"   se cayo en t={r['fallo']:.2f} s" if r["fallo"] else "   sin caida"))
    print(f"  Peso sobre los PIES: {100 * rec['fz'].mean() / (mass * G):5.1f}%  "
          f"(debe ser ~100%)")
    print(f"  El QP planifico Fz = {rec['fzq'].mean():5.1f} N  vs  medido "
          f"{rec['fz'].mean():5.1f} N   (peso {mass * G:.1f} N)")
    print(f"  Altura de la base: {rec['z'].min():.4f} .. {rec['z'].max():.4f} m  "
          f"(inicial {ppr.START_HEIGHT:.4f})")
    print(f"  Deriva de la base: x {rec['x'][-1] - rec['x'][0]:+.4f} m   "
          f"y {rec['y'][-1] - rec['y'][0]:+.4f} m")
    print(f"  Deriva del CoM (xy): {1000 * rec['dcom'].max():.1f} mm max  /  "
          f"{1000 * rec['dcom'].mean():.1f} mm medio")
    print(f"  Par de los 24 joints: {rec['tau_abs'].max():6.2f} N*m max  /  "
          f"{rec['tau_abs'].mean():.2f} medio  (limite del URDF {r['tl'].max():.0f})")
    print(f"  Margen de friccion usado |Ft|/(mu*Fz): {rec['mu_uso'].max():.3f} max"
          f"  (>1 = el QP se paso del cono)")
    print(f"  Residuo de las 6 ecuaciones de la base flotante: "
          f"{rec['res'].max():.2e}  (deberia ser ~0)")
    ok = r["cop_ok"]
    if ok.any():
        print(f"  CoP medible en {100 * ok.mean():.0f}% de los instantes")
        print(f"  CoP dentro de la huella: {100 * r['cop_in'][ok].mean():.0f}%  "
              f"")
        sel = ok & (rec["fzq"] > 1.0)
        if sel.any():
            e = np.linalg.norm(np.stack([rec["copx"][sel] - rec["qcopx"][sel],
                                         rec["copy"][sel] - rec["qcppy"][sel]],
                                        axis=1), axis=1) * 1000
            print(f"  |CoP medido - CoP del QP|: {e.max():6.1f} mm max / "
                  f"{np.median(e):.1f} mm mediana")
    else:
        print("  CoP: nunca hubo contacto medible (los pies no cargan peso)")
    if args.push != 0.0:
        print(f"  Empujon real: {args.push:.2f} m/s en t={args.push_t:.2f} s")


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(
        description="PI Plus de pie, controlado por torque")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--secs", type=float, default=6.0)
    ap.add_argument("--check", action="store_true",
                    help="verifica modelo y actuador y sale")
    ap.add_argument("--inertia-file", action="store_true", default=True)
    ap.add_argument("--no-inertia-file", dest="inertia_file", action="store_false",
                    help="no usar URDF_USE_INERTIA_FROM_FILE (para ver la diferencia)")
    ap.add_argument("--gravity", type=float, default=9.81)
    ap.add_argument("--gap", type=float, default=0.002,
                    help="holgura de la suela sobre el piso al empezar [m]")
    ap.add_argument("--friction", type=float, default=1.0,
                    help="coeficiente de friccion lateral de los pies en PyBullet")
    ap.add_argument("--mu", type=float, default=0.7,
                    help="mu del cono de friccion del QP")
    ap.add_argument("--tau-max", type=float, default=0.0,
                    help="tope ADICIONAL a |tau| del QP [N*m]; 0 = usar los "
                         "<limit effort> del URDF (piernas 20, brazos 10, cabeza 3)")
    # pesos del QP
    ap.add_argument("--w-com", type=float, default=1e4)
    ap.add_argument("--w-orn", type=float, default=1e3)
    ap.add_argument("--w-post", type=float, default=1e-2)
    ap.add_argument("--w-f", type=float, default=1e-3)
    ap.add_argument("--w-tau", type=float, default=1e-6)
    ap.add_argument("--kp-com", type=float, default=30.0)
    ap.add_argument("--kd-com", type=float, default=12.0)
    ap.add_argument("--kp-orn", type=float, default=100.0)
    ap.add_argument("--kd-orn", type=float, default=20.0)
    ap.add_argument("--kp-foot", type=float, default=100.0)
    ap.add_argument("--kd-foot", type=float, default=20.0)
    # perturbacion
    ap.add_argument("--push", type=float, default=0.0, help="empujon real [m/s]")
    ap.add_argument("--push-t", type=float, default=2.0)
    ap.add_argument("--push-dur", type=float, default=0.05)
    ap.add_argument("--dbg", action="store_true")
    ap.add_argument("--gui-test", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    r = simular(args)
    if r is not None:
        report(args, r)


if __name__ == "__main__":
    main()
