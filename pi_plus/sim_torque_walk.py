"""Torque-controlled walk of the PI Plus, with a floating base and ground contact.

The plan (footsteps, ZMP and CoM) comes from sim_walk_lipm.plan_walk. At each step the QP of
pi_plus_dyn.TorqueWBC computes the 24 torques and the contact forces. The swing foot receives
no force and follows the planned trajectory.

Usage:
    python sim_torque_walk.py --headless            # 4 cycles (6 s), with metrics
    python sim_torque_walk.py                       # with window
    python sim_torque_walk.py --check               # check the criteria
    python sim_torque_walk.py --analytic            # LIPM plan instead of MPC
    python sim_torque_walk.py --push 0.10           # push while walking [m/s]

Settings with the largest effect:
  --substeps 4     with a single substep the foot sank up to 10 mm.
  --suav-pie 9     the foot velocity jumps at lift-off and at touchdown; smoothing its
                   acceleration keeps the torque from saturating.
  --ff-com         without the CoM acceleration as feedforward there is an error of
                   ~45 mm.

Limitations:
  - While walking it resists pushes of ~0.10 m/s; with 0.15 m/s it falls, because the
    footsteps are fixed.
  - If the QP has no solution at a step, the previous torque is kept.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

# proxsuite goes before numpy (see pi_plus_pin)
try:  # pragma: no cover
    import proxsuite  # noqa: F401
except Exception:  # pragma: no cover
    pass

import pybullet as pbuf
import pybullet_data

import pi_plus_dyn as pdyn
import pi_plus_lipm as plip
import pi_plus_mpc as pmpc
import pi_plus_pin as ppin
import pi_plus_robot as ppr
import sim_walk_lipm as swl

DT = swl.DT
G = 9.81
DRAW_EVERY = 4


# ---------------------------------------------------------------------------
# 1) Plan derivatives and force distribution
# ---------------------------------------------------------------------------
def suavizar(P, n):
    """Moving average of n samples (odd).

    Used on the accelerations: differentiating twice at 240 Hz amplifies the noise a lot.
    """
    if n <= 1:
        return P
    n = n if n % 2 else n + 1
    w = np.ones(n) / n
    m = n // 2
    Q = np.empty_like(P)
    for i in range(P.shape[1]):
        col = np.r_[np.full(m, P[0, i]), P[:, i], np.full(m, P[-1, i])]
        Q[:, i] = np.convolve(col, w, mode="valid")
    return Q


def derivadas(P, dt, suav=0):
    """Velocity and acceleration of a trajectory (N,3) by central finite differences."""
    P = np.asarray(P, float)
    V = np.zeros_like(P)
    A = np.zeros_like(P)
    if P.shape[0] < 3:
        return V, A
    V[1:-1] = (P[2:] - P[:-2]) / (2.0 * dt)
    V[0] = (P[1] - P[0]) / dt
    V[-1] = (P[-1] - P[-2]) / dt
    A[1:-1] = (P[2:] - 2.0 * P[1:-1] + P[:-2]) / (dt * dt)
    A[0], A[-1] = A[1], A[-2]
    return V, suavizar(A, suav)


def reparto_fuerza(stance, peso):
    """Nominal contact forces: the weight shared between the feet in support."""
    f = np.zeros(12)
    idx = [i for i, on in enumerate(stance) if on]
    if not idx:
        idx = [0, 1]
    for i in idx:
        f[6 * i + 2] = peso / len(idx)
    return f


def fz_real(pbuf, robot, plane, idx_pies, nsub):
    """Measured (CoP, Fz, links), corrected for the substeps.

    With numSubSteps > 1 PyBullet returns the force divided by the number of substeps.
    """
    cop, fz, links = pdyn.medir_contacto(pbuf, robot, plane, idx_pies)
    return cop, fz * nsub, links


# ---------------------------------------------------------------------------
# 2) Scene
# ---------------------------------------------------------------------------
def montar(args, p):
    """Load the robot and the ground and place it at the first instant of the plan."""
    cid = ppr.connect(gui=not args.headless)
    if not args.headless and cid < 0:
        print("  (the GUI could not be opened: continuing in DIRECT mode)")
        cid = ppr.connect(gui=False)
        args.headless = True
    pbuf.setTimeStep(DT)
    pbuf.setAdditionalSearchPath(pybullet_data.getDataPath())
    pbuf.setGravity(0.0, 0.0, -args.gravity)
    plane = pbuf.loadURDF("plane.urdf")
    pkw = dict(numSolverIterations=100, deterministicOverlappingPairs=1,
               contactERP=args.erp)
    if args.substeps > 1:
        pkw["numSubSteps"] = args.substeps
    pbuf.setPhysicsEngineParameter(**pkw)

    base0 = np.array(p["base_hist"][0], float)
    flags = pbuf.URDF_USE_INERTIA_FROM_FILE if args.inertia_file else 0
    robot = pbuf.loadURDF(ppr.build_pybullet_urdf(), list(base0), [0, 0, 0, 1],
                          useFixedBase=False, flags=flags)

    jmap = ppr.joint_map(robot)
    for nm, ang in zip(p["names"], np.asarray(p["qj_hist"][0], float)):
        if nm in jmap:
            pbuf.resetJointState(robot, jmap[nm], float(ang))
    pbuf.resetBasePositionAndOrientation(robot, list(base0), [0, 0, 0, 1])
    pbuf.resetBaseVelocity(robot, [0, 0, 0], [0, 0, 0])

    # PyBullet does not read the damping from the URDF (see pi_plus_robot.joint_damping).
    for nm, d in ppr.joint_damping().items():
        if nm in jmap:
            pbuf.changeDynamics(robot, jmap[nm], jointDamping=d)

    link2idx = ppr.link_map(robot)
    foot_links = {}
    for nm in ("l_ankle_roll_link", "r_ankle_roll_link"):
        idx = link2idx[nm]
        foot_links[nm] = idx
        pbuf.changeDynamics(robot, idx, lateralFriction=args.friction,
                            spinningFriction=0.05, rollingFriction=0.0,
                            restitution=0.0)
    pbuf.setPhysicsEngineParameter(enableConeFriction=1)

    # Height of the sole: it is measured because the mesh stays 1.4 mm above the ground and the
    # contact would be intermittent.
    pbuf.setGravity(0, 0, 0)
    pbuf.stepSimulation()
    d0 = min((c[8] for c in pbuf.getClosestPoints(robot, plane, 1.0)), default=0.0)
    pbuf.setGravity(0, 0, -args.gravity)
    base0[2] -= (d0 - args.gap)         # leave the sole --gap above the ground
    pbuf.resetBasePositionAndOrientation(robot, list(base0), [0, 0, 0, 1])
    pbuf.resetBaseVelocity(robot, [0, 0, 0], [0, 0, 0])

    pbuf.resetDebugVisualizerCamera(1.4, 45, -12, [base0[0], 0, 0.3])
    pbuf.configureDebugVisualizer(pbuf.COV_ENABLE_RENDERING, 1)
    return cid, robot, plane, foot_links, d0


# ---------------------------------------------------------------------------
# 3) Torque-level simulation
# ---------------------------------------------------------------------------
def simular(args, p):
    model, data = ppin.build_model()
    names = p["names"]
    ids = ppin.joint_ids(model)
    cid, robot, plane, foot_links, d0 = montar(args, p)

    jmap = ppr.joint_map(robot)
    pb_ids = [jmap[nm] for nm in names]

    # Torque limits of the URDF. PyBullet clips whatever exceeds them.
    tl = np.array([pbuf.getJointInfo(robot, int(i))[10] for i in pb_ids], float)
    if args.tau_max > 0:
        tl = np.minimum(tl, args.tau_max)

    mass = float(ppin.total_mass(model))
    peso = mass * G
    damp = np.r_[np.zeros(6),
                 [ppr.joint_damping().get(nm, 0.0) for nm in names]]
    wbc = pdyn.TorqueWBC(model, data, dt=DT, mu=args.mu, tau_max=tl, damping=damp,
                         w_com=args.w_com, w_orn=args.w_orn, w_post=args.w_post,
                         w_f=args.w_f, w_tau=args.w_tau,
                         kp_com=args.kp_com, kd_com=args.kd_com,
                         kp_orn=args.kp_orn, kd_orn=args.kd_orn,
                         kp_foot=args.kp_foot, kd_foot=args.kd_foot,
                         kp_post=args.kp_post, kd_post=args.kd_post)

    # Plan sampled at 240 Hz, lowered by the gap between the sole and the ground.
    zf = d0 - args.gap
    N = int(p["N"])
    PL = np.asarray(p["PL"], float).copy()
    PR = np.asarray(p["PR"], float).copy()
    PL[:, 2] -= zf
    PR[:, 2] -= zf
    # The foot height is h sin(pi u): its velocity jumps at lift-off and at touchdown. The acceleration
    # is smoothed so that the QP does not ask for huge forces in a single step.
    if args.suav_pie > 0:
        VL, AL = derivadas(PL, DT, suav=args.suav_pie)
        VR, AR = derivadas(PR, DT, suav=args.suav_pie)
    else:
        VL, _ = derivadas(PL, DT)
        VR, _ = derivadas(PR, DT)
        AL, AR = np.zeros_like(PL), np.zeros_like(PR)
    contact_L = np.asarray(p["contact_L"], bool)
    contact_R = np.asarray(p["contact_R"], bool)
    qj_plan = np.asarray(p["qj_hist"], float)
    # joint velocities of the plan (feedforward of the posture)
    VQJ = np.zeros_like(qj_plan)
    VQJ[1:-1] = (qj_plan[2:] - qj_plan[:-2]) / (2.0 * DT)
    VQJ[0] = (qj_plan[1] - qj_plan[0]) / DT
    mask = np.ones(len(names), bool)        # posture: the 24 joints
    base0 = np.array(p["base_hist"][0], float)

    # x, y: LIPM pattern. z: the height given by the planned posture, which varies ~8 mm; with a
    # constant height the CoM task fights the posture task.
    com_xy = np.asarray(p["com_ref"], float)
    com_plan = np.zeros((N, 3))
    dzv = ppin.base_com_lever(model)
    for k in range(N):
        # base_hist is the center of mass of the base; Pinocchio needs the link origin.
        qk = ppin.q_from_state(model, np.asarray(p["base_hist"][k], float) - dzv,
                               [0.0, 0.0, 0.0, 1.0], qj_plan[k], ids)
        ppin.update_kinematics(model, data, qk)
        com_plan[k] = ppin.com_position(model, data, qk)
    com_ref = np.c_[com_xy, com_plan[:, 2] - zf]
    VCOM, ACOM = derivadas(com_ref, DT, suav=args.suav)
    z_c = float(p["z_c"]) - zf

    total = N if args.secs <= 0 else min(N, int(round(args.secs / DT)))

    print("\nTorque-controlled walk of the PI Plus")
    print(f"  mass {mass:.2f} kg (weight {peso:.0f} N)   mu={args.mu:.2f}   "
          f"tau_max: legs {tl.max():.0f} N*m, arms {tl.min():.0f} N*m "
          f"(from the URDF)")
    print(f"  plan: {N} steps of {DT * 1000:.2f} ms ({N * DT:.2f} s)   "
          f"v={p['v']:.3f} m/s   z_c={p['z_c']:.3f} m   "
          f"omega={plip.omega_from(p['z_c']):.2f} rad/s")
    print(f"  initial support: L={'yes' if contact_L[0] else 'no'} "
          f"R={'yes' if contact_R[0] else 'no'}   "
          f"CoM plan[0]={com_ref[0].round(3)}  v_plan[0]={VCOM[0].round(3)}")
    print(f"  CoM height of the plan (its kinematics): "
          f"{1000 * com_ref[:, 2].min():.1f} .. {1000 * com_ref[:, 2].max():.1f} mm "
          f" (initial z_c {1000 * z_c:.1f} mm)")
    print(f"  |a_CoM| of the plan per axis (x,y,z): "
          f"{1000 * np.abs(ACOM[:, 0]).max():.0f} / "
          f"{1000 * np.abs(ACOM[:, 1]).max():.0f} / "
          f"{1000 * np.abs(ACOM[:, 2]).max():.0f} mm/s^2 "
          f"(feedforward of the CoM task)")
    if args.dbg:
        print("  dbg: t, z, contact, tau_max, measured fz / QP fz, CoM err")

    pbuf.setJointMotorControlArray(robot, pb_ids, pbuf.VELOCITY_CONTROL,
                                   targetVelocities=[0.0] * len(pb_ids),
                                   forces=[0.0] * len(pb_ids))

    # It starts with the velocity of the plan: the walk is periodic and from rest the robot tips over
    # to the side opposite to the stance foot (see it with --v0 0).
    dqj0 = (np.asarray(qj_plan[1], float) - np.asarray(qj_plan[0], float)) / DT
    for c, i in enumerate(pb_ids):
        pbuf.resetJointState(robot, int(i), float(qj_plan[0][c]),
                             targetVelocity=float(dqj0[c]))
    pbuf.resetBaseVelocity(robot, [args.v0 * VCOM[0, 0], args.v0 * VCOM[0, 1], 0.0],
                           [0.0, 0.0, 0.0])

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
           ("z", "x", "y", "tau_abs", "fz", "fzq", "res", "mu_uso", "ecom",
            "efootL", "efootR", "copx", "copy", "qcopx", "qcppy",
            "comx", "comy", "comz", "ecom3")}
    nbad = 0
    cop_ok = np.zeros(total, bool)
    cop_in = np.zeros(total, bool)
    tau_all = np.zeros((total, len(names)))
    en_apoyo = np.zeros((total, 2), bool)
    fallo = None
    t0 = time.time()
    kfin = 0
    idx_pies = set(foot_links.values())     # medir_contacto expects indices, not a dict
    tau_prev = np.zeros(len(names))

    for k in range(total):
        q, nu, bpos, bquat = pdyn.estado_pybullet(model, pbuf, robot, ids, pb_ids)

        stance = (bool(contact_L[k]), bool(contact_R[k]))
        fdL = pdyn.FootDes(p=PL[k], v=VL[k], a_ff=np.r_[AL[k], np.zeros(3)])
        fdR = pdyn.FootDes(p=PR[k], v=VR[k], a_ff=np.r_[AR[k], np.zeros(3)])
        fnom = reparto_fuerza(stance, mass * (G + ACOM[k, 2]))

        sol = wbc.solve(q, nu, stance, (fdL, fdR),
                        com_des=(com_ref[k], VCOM[k]), orn_des=np.eye(3),
                        posture=(qj_plan[k], mask), f_nom=fnom,
                        a_com_ff=args.ff_com * ACOM[k],
                        posture_dq=VQJ[k])
        if sol is None:
            print(f"  *** the QP failed at t={k * DT:.2f}s ***")
            break
        tau = sol["tau"]
        rb = float(np.abs(sol["res_base"]).max())
        ok_qp = rb <= 1e-6
        if not ok_qp:
            inf = sol["info"]
            nbad += 1
            if nbad <= 5:
                print(f"  QP without solution at t={k * DT:.2f}s: res_base={rb:.3g} "
                      f"status={getattr(inf, 'status', '?')} "
                      f"iter={getattr(inf, 'iter', -1)}")
            # A torque that does not satisfy the dynamics is not applied: the one of
            # the previous step is kept and the QP metrics are marked as not valid.
            tau = tau_prev
            for kk in ("res", "fzq", "mu_uso", "qcopx", "qcppy"):
                rec[kk][k] = np.nan
        else:
            rec["res"][k] = rb
        tau_prev = tau
        pbuf.setJointMotorControlArray(robot, pb_ids, pbuf.TORQUE_CONTROL,
                                       forces=tau)

        # real forward push (impulse = m * dv on the base, at its CoM)
        t_now = k * DT
        if args.push != 0.0 and 0.0 <= t_now - args.push_t < args.push_dur:
            Fp = mass * args.push / args.push_dur
            pbuf.applyExternalForce(robot, -1, [Fp, 0.0, 0.0], bpos,
                                    pbuf.WORLD_FRAME)

        pbuf.stepSimulation()

        # --- measurements -----------------------------------
        cop, fz, _links = fz_real(pbuf, robot, plane, idx_pies, args.substeps)
        cq, cqnu, cbpos, cbquat = pdyn.estado_pybullet(model, pbuf, robot, ids, pb_ids)
        ppin.update_kinematics(model, data, cq)
        com = ppin.com_position(model, data, cq)
        pL, _ = ppin.frame_pose(data, wbc.fL)
        pR, _ = ppin.frame_pose(data, wbc.fR)

        rec["z"][k], rec["x"][k], rec["y"][k] = cbpos[2], cbpos[0], cbpos[1]
        rec["comx"][k], rec["comy"][k], rec["comz"][k] = com
        rec["tau_abs"][k] = float(np.abs(tau).max())
        tau_all[k] = tau
        rec["fz"][k] = fz
        if ok_qp:
            rec["fzq"][k] = sol["fz"]
            rec["res"][k] = float(np.abs(sol["res_base"]).max())
            rec["mu_uso"][k] = sol["mu_uso"]
        rec["ecom"][k] = float(np.linalg.norm(com[:2] - com_ref[k][:2]))
        rec["ecom3"][k] = float(np.linalg.norm(com - com_ref[k]))
        rec["efootL"][k] = float(np.linalg.norm(pL - PL[k]))
        rec["efootR"][k] = float(np.linalg.norm(pR - PR[k]))
        # CoP planned by the QP: both feet combined by their Fz (in double support the
        # real CoP is the weighted mean of both, not that of a single foot)
        fzqL, fzqR = sol["f"][2], sol["f"][8]
        if ok_qp and fzqL + fzqR > 1e-9:
            copq = ((PL[k][:2] + sol["cop_L"]) * fzqL
                    + (PR[k][:2] + sol["cop_R"]) * fzqR) / (fzqL + fzqR)
            rec["qcopx"][k], rec["qcppy"][k] = copq
        en_apoyo[k] = stance

        # the measured CoP, drawn on the foot that supports it
        cop_rel = None
        if cop is not None:
            rec["copx"][k], rec["copy"][k] = cop
            cop_ok[k] = True
            ref = PL[k][:2] if stance[0] else PR[k][:2]
            cop_rel = cop - ref
            # support polygon: the feet in contact according to the plan
            pts = [PL[k][:2] if i == 0 else PR[k][:2]
                   for i, on in enumerate(stance) if on]
            if not pts:
                pts = [PL[k][:2], PR[k][:2]]
            rects = [plip.foot_rect(q2) for q2 in pts]
            cop_in[k] = plip.point_in_convex(cop, plip.support_polygon(rects))

        kfin = k + 1

        if args.dbg and k % max(1, args.dbg_n) == 0:
            fzp = pdyn.carga_por_pie(pbuf, robot, plane, foot_links)
            fzL = fzp.get("l_ankle_roll_link", (0.0,))[0] * args.substeps
            fzR = fzp.get("r_ankle_roll_link", (0.0,))[0] * args.substeps
            dqj = np.asarray([pbuf.getJointState(robot, int(i))[0]
                              for i in pb_ids], float) - qj_plan[k]
            jw = int(np.argmax(np.abs(dqj)))
            cps_xy = ("-" if cop is None else
                      f"({1000 * cop[0]:+6.1f},{1000 * cop[1]:+6.1f})")
            dmin, lmin = 9.9, -1
            for c in pbuf.getClosestPoints(robot, plane, 0.06):
                if c[8] < dmin:
                    dmin = c[8]
                    lmin = c[3] if c[1] == robot else c[4]
            ncon = len(pbuf.getContactPoints(robot, plane))
            lname = ("?" if lmin < 0 else
                     pbuf.getJointInfo(robot, lmin)[12].decode().replace("_link", ""))
            Jc_ = pdyn.com_jac_native(model, data, q, mass)
            vz = float(Jc_[2] @ nu)
            az_ff = float(args.ff_com * ACOM[k, 2])
            az_p = float(args.kp_com * (com_ref[k][2] - com[2]))
            az_d = float(args.kd_com * (VCOM[k][2] - vz))
            print(f"    dbg t={k * DT:5.2f} support="
                  f"{'LR'[not stance[0]] if sum(stance) == 1 else 'both'} "
                  f"tau={np.abs(tau).max():6.2f} "
                  f"fzL={fzL:6.1f} fzR={fzR:6.1f} "
                  f"fzQPL={sol['f'][2]:6.1f} fzQPR={sol['f'][8]:6.1f} "
                  f"eCoM=({1000 * (com[0] - com_ref[k][0]):+5.1f},"
                  f"{1000 * (com[1] - com_ref[k][1]):+5.1f})mm "
                  f"comz={1000 * com[2]:6.1f}/{1000 * com_ref[k][2]:6.1f} "
                  f"h_sole={1000 * dmin:+5.1f}({lname},n={ncon}) "
                  f"az=({az_ff:+.1f}{az_p:+.1f}{az_d:+.1f}) vz={vz:+.2f}/{VCOM[k, 2]:+.2f} "
                  f"CoP={cps_xy} worst={names[jw]}({dqj[jw]:+.2f})")

        if not args.headless and k % DRAW_EVERY == 0:
            if cop is not None:
                pbuf.resetBasePositionAndOrientation(mk["cop"], [cop[0], cop[1], 0.004],
                                                     [0, 0, 0, 1])
                pbuf.changeVisualShape(mk["cop"], -1, rgbaColor=(
                    [1, .2, 0, 1] if cop_in[k] else [.6, 0, 0, 1]))
            pbuf.resetBasePositionAndOrientation(mk["com"], [com[0], com[1], 0.004],
                                                 [0, 0, 0, 1])
            pbuf.resetBasePositionAndOrientation(mk["qcp"], [rec["qcopx"][k],
                                                 rec["qcppy"][k], 0.006], [0, 0, 0, 1])
            est = "WALKING" if cbpos[2] > 0.30 else "FALLEN"
            mk["tid"] = pbuf.addUserDebugText(
                f"{est}  t={k * DT:5.2f} s  z={cbpos[2]:.3f} m  "
                f"tau_max={np.abs(tau).max():4.1f} Nm  "
                f"feet={100 * fz / peso:3.0f}% weight  "
                f"eCoM={1000 * rec['ecom'][k]:4.1f} mm  "
                f"CoP={'inside' if cop_in[k] else ('OUTSIDE' if cop_ok[k] else '-')}",
                [-0.7, 0.0, 1.0], textColorRGB=[1, 1, 1], textSize=1.0,
                lifeTime=0, replaceItemUniqueId=mk["tid"])
            pbuf.resetDebugVisualizerCamera(1.4, 45, -12, [cbpos[0], 0, 0.30])

        if not args.headless and not args.gui_test:
            espera = t0 + (k + 1) * DT - time.time()
            if espera > 0:
                time.sleep(espera)
        if args.gui_test and k >= 240:
            print("  (--gui-test: closes by itself)")
            break
        if cbpos[2] < 0.30:
            fallo = k * DT
            print(f"  *** FALL at t={fallo:.2f}s (z={cbpos[2]:.3f} m) ***")
            break

    if not args.headless and pbuf.isConnected(cid):
        pbuf.disconnect()
    return dict(rec={k: v[:kfin] for k, v in rec.items()}, total=kfin,
                cop_ok=cop_ok[:kfin], cop_in=cop_in[:kfin],
                en_apoyo=en_apoyo[:kfin], mass=mass, peso=peso, fallo=fallo,
                tl=tl, tau_all=tau_all[:kfin], names=names, nbad=nbad,
                com_ref=com_ref[:kfin])


# ---------------------------------------------------------------------------
# 4) Report
# ---------------------------------------------------------------------------
def report(args, p, r):
    rec, total, mass, peso = r["rec"], r["total"], r["mass"], r["peso"]
    tau_all, names, tl = r["tau_all"], r["names"], np.asarray(r["tl"], float)
    N = int(p["N"])
    if total == 0:
        print("\n  (no data)")
        return
    print("\n--- Results ---")
    print(f"  Simulated steps: {total}/{N} ({total * DT:.2f} s of "
          f"{N * DT:.2f} s)" + (f"   fell at t={r['fallo']:.2f} s"
                                if r["fallo"] else "   no fall"))
    print(f"  Weight on the FEET: {100 * rec['fz'].max() / peso:.1f}% max  /  "
          f"{100 * rec['fz'].mean() / peso:.1f}% mean   (it must be ~100%)")
    peor = sorted(np.argsort(rec["fz"])[::-1][:3])
    print("      the 3 peaks of Fz (landings): " + "   ".join(
        f"t={i * DT:.2f}s {100 * rec['fz'][i] / peso:.0f}%"
        for i in peor))
    # The single-step peak comes from the impact of the foot with the ground; the mean of 4 steps
    # (17 ms) is also reported.
    fz4 = np.convolve(rec["fz"], np.ones(4) / 4.0, mode="same")
    print(f"      Mean Fz over 17 ms: {100 * fz4.max() / peso:.0f}% max   "
          f"(the 1-step peak comes from the impact with the ground)")
    print(f"  The QP planned Fz = {np.nanmax(rec['fzq']):.1f} N max  vs  measured "
          f"{rec['fz'].max():.1f} N   (weight {peso:.1f} N)")
    print(f"  Base height: {rec['z'].min():.3f} .. {rec['z'].max():.3f} m "
          f"(plan {p['base_hist'][0][2]:.3f})")
    print(f"  Base advance: x {rec['x'][-1] - rec['x'][0]:+.3f} m "
          f"(plan {(N - 1) * DT * p['v']:+.3f} m)   "
          f"y {rec['y'][-1] - rec['y'][0]:+.3f} m")
    print(f"  CoM error (real vs plan): {1000 * rec['ecom'].max():6.1f} mm max "
          f" / {1000 * rec['ecom'].mean():5.1f} mm mean   (x,y only: the one that "
          f"decides the balance)")
    print(f"      with z included: {1000 * rec['ecom3'].max():6.1f} mm max  / "
          f"{1000 * rec['ecom3'].mean():5.1f} mm mean   (z follows the "
          f"squat of the plan)")
    print(f"  Left FOOT error: {1000 * rec['efootL'].max():6.1f} mm max  /  "
          f"right: {1000 * rec['efootR'].max():6.1f} mm max")
    print(f"  Torque of the 24 joints: {rec['tau_abs'].max():6.2f} N*m max  /  "
          f"{rec['tau_abs'].mean():.2f} mean  (URDF {tl.max():.0f})")
    ta = np.abs(tau_all)
    sat = ta >= 0.999 * tl[None, :]
    ij = np.unravel_index(int(np.argmax(ta)), ta.shape)
    print(f"      the largest is {names[ij[1]]} at t={ij[0] * DT:.2f}s "
          f"({100 * ta[ij] / tl[ij[1]]:.0f}% of its limit)")
    if sat.any():
        js = sorted({names[j] for j in np.unique(np.nonzero(sat)[1])})
        print(f"      joints that reach their limit: {', '.join(js)}"
              f"   ({100 * sat.any(1).mean():.1f}% of the steps)")
    print(f"  Friction margin used |Ft|/(mu*Fz): {np.nanmax(rec['mu_uso']):.3f} max"
          f"  (>1 = the QP left the cone)")
    print(f"  Residual of the 6 equations of the floating base: "
          f"{np.nanmax(rec['res']):.2e}  (it should be ~0)")
    if r["nbad"]:
        print(f"  {r['nbad']} steps ({100 * r['nbad'] / total:.1f}%) with an infeasible "
              f"QP: the QP torque was not applied there (the previous one was "
              f"kept) and those QP metrics are left out")
    okr = r["cop_ok"]
    ok = okr & np.isfinite(rec["qcopx"]) & np.isfinite(rec["qcppy"])
    if ok.any():
        print(f"  CoP measurable in {100 * okr.mean():.0f}% of the instants")
        print(f"  CoP inside the footprint of the stance foot: "
              f"{100 * r['cop_in'][ok].mean():.0f}%")
        dcop = 1000 * np.hypot(rec["copx"] - rec["qcopx"],
                               rec["copy"] - rec["qcppy"])[ok]
        print(f"  |measured CoP - QP CoP|: {dcop.max():6.1f} mm max / "
              f"{np.median(dcop):4.1f} mm median")
    else:
        print("  CoP: not measurable (the robot does not touch the ground)")


# ---------------------------------------------------------------------------
# 4b) Automatic check (--check)
# ---------------------------------------------------------------------------
def verificar(args, p, r):
    """Acceptance criteria of the walk. Returns 1 if any of them fails."""
    rec, total, peso = r["rec"], r["total"], r["peso"]
    N = int(p["N"])
    tau_all = np.abs(r["tau_all"])
    tl = np.asarray(r["tl"], float)[None, :]
    okc = []

    def add(nombre, ok, valor):
        okc.append(bool(ok))
        print(f"   [{'OK ' if ok else 'BAD'}] {nombre:38s} {valor}")

    print("\n--- Acceptance criteria ---")
    add("does not fall", r["fallo"] is None,
        f"{total}/{N} steps, {total * DT:.2f} s of {N * DT:.2f} s")
    if r["fallo"] is not None:
        print(f"\n  CHECK: it fell at t={r['fallo']:.2f} s\n")
        return False

    fz = 100.0 * rec["fz"] / peso
    add("weight on the feet ~100%", 90.0 <= fz.mean() <= 110.0,
        f"{fz.mean():6.1f}% mean")
    add("CoM error (x,y) < 15 mm (mean)", 1000 * rec["ecom"].mean() < 15.0,
        f"{1000 * rec['ecom'].mean():6.1f} mm mean  "
        f"({1000 * rec['ecom'].max():.1f} mm max)")
    fin = np.isfinite(rec["qcopx"])
    add("CoP inside the footprint >= 90%",
        r["cop_in"][fin].mean() >= 0.90,
        f"{100 * r['cop_in'][fin].mean():6.0f}% of the measurable instants")
    add("residual of the base dynamics < 1e-5",
        np.nanmax(rec["res"]) < 1e-5, f"{np.nanmax(rec['res']):.1e}")
    add("friction margin <= 1 (inside the cone)",
        np.nanmax(rec["mu_uso"]) <= 1.0, f"{np.nanmax(rec['mu_uso']):.3f} max")
    sobre = tau_all - tl
    add("torque inside the URDF limits",
        float(sobre.max()) <= 1e-6,
        f"{tau_all.max():5.2f} of {tl.max():.0f} N*m"
        + ("" if sobre.max() <= 0 else f"  (exceeded in "
           f"{100 * (sobre > 0).any(1).mean():.1f}% of the steps)"))
    add("the QP is never infeasible",
        r["nbad"] <= max(1, int(0.01 * total)),
        f"{r['nbad']} step(s) of {total}"
        + ("" if not r["nbad"] else "  (the previous torque was kept there)"))

    print(f"\n  {'All checks passed.' if all(okc) else 'CHECK: something does not match.'}\n")
    return all(okc)


# ---------------------------------------------------------------------------
# 4c) Export of the time series (for the plots)
# ---------------------------------------------------------------------------
def guardar(args, p, r):
    """Save the time series to a .npz; they are drawn in another process."""
    from pathlib import Path

    rec = r["rec"]
    peso = r["peso"]
    cref = r["com_ref"]
    out = Path(args.dump).with_suffix(".npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    k = r["total"]
    np.savez(
        out,
        t=DT * np.arange(k), dt=DT, peso=peso, mass=r["mass"],
        # tracking (mm)
        ecom=1000.0 * rec["ecom"], ecom3=1000.0 * rec["ecom3"],
        ex=1000.0 * (rec["comx"] - cref[:, 0]),
        ey=1000.0 * (rec["comy"] - cref[:, 1]),
        ez=1000.0 * (rec["comz"] - cref[:, 2]),
        efootL=1000.0 * rec["efootL"], efootR=1000.0 * rec["efootR"],
        com=1000.0 * np.c_[rec["comx"], rec["comy"], rec["comz"]],
        com_ref=1000.0 * cref,
        # contact
        fz=100.0 * rec["fz"] / peso, fzq=100.0 * rec["fzq"] / peso,
        mu=rec["mu_uso"], cop_in=r["cop_in"], cop_ok=r["cop_ok"],
        copx=1000.0 * rec["copx"], copy=1000.0 * rec["copy"],
        qcopx=1000.0 * rec["qcopx"], qcppy=1000.0 * rec["qcppy"],
        # torque
        tau=rec["tau_abs"], tl=np.asarray(r["tl"], float),
        tau_all=r["tau_all"], names=np.asarray(r["names"]),
        # base and plan
        base=1000.0 * np.c_[rec["x"], rec["y"], rec["z"]],
        PL=1000.0 * p["PL"][:k], PR=1000.0 * p["PR"][:k],
        en_apoyo=r["en_apoyo"], res=rec["res"], nbad=r["nbad"],
    )
    print(f"\n  Time series saved to: {out}")
    if args.plot:
        import subprocess
        from pathlib import Path as _P

        plotter = _P(__file__).resolve().parent / "plot_torque_walk.py"
        subprocess.run([sys.executable, str(plotter), str(out)], check=False)
    return out


# ---------------------------------------------------------------------------
# 5) CLI
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Torque-controlled walk of the PI Plus")
    ap.add_argument("--headless", action="store_true")
    # --- plan (same as in sim_mpc_walk) ---
    ap.add_argument("--cycles", type=float, default=4.0)
    ap.add_argument("--T", type=float, default=1.5)
    ap.add_argument("--step", type=float, default=0.08)
    ap.add_argument("--height", type=float, default=0.025,
                    help="swing foot height [m].  0.025 (not 0.04 as in the "
                         "kinematic scripts) because with torque the landing is a "
                         "real impact: 0.04 was measured to double the Fz peak")
    ap.add_argument("--plan-w-com", type=float, default=1000.0)
    ap.add_argument("--plan-k-com", type=float, default=30.0)
    ap.add_argument("--analytic", action="store_true",
                    help="plan with the analytic LIPM/DCM pattern (without MPC)")
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--n-sub", type=int, default=12)
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--w-rate", type=float, default=100.0)
    ap.add_argument("--w-zmp", type=float, default=10000.0)
    # --- disturbance ---
    ap.add_argument("--push", type=float, default=0.0)
    ap.add_argument("--push-t", type=float, default=2.2)
    ap.add_argument("--push-dur", type=float, default=0.05)
    ap.add_argument("--adjust", action="store_true")
    ap.add_argument("--k-adj", type=float, default=1.0)
    ap.add_argument("--adj-max", type=float, default=0.25)
    ap.add_argument("--adj-max-y", type=float, default=0.05)
    ap.add_argument("--freeze", type=float, default=0.6)
    # --- QP of the torque WBC ---
    ap.add_argument("--mu", type=float, default=0.7,
                    help="mu of the friction cone of the QP")
    ap.add_argument("--tau-max", type=float, default=0.0,
                    help="EXTRA limit on |tau| [N*m]; 0 = use the URDF")
    ap.add_argument("--w-com", type=float, default=1e4)
    ap.add_argument("--w-orn", type=float, default=1e3)
    ap.add_argument("--w-post", type=float, default=1.0)
    ap.add_argument("--w-f", type=float, default=1e-2)
    ap.add_argument("--w-tau", type=float, default=1e-6)
    ap.add_argument("--kp-com", type=float, default=30.0)
    ap.add_argument("--kd-com", type=float, default=12.0)
    ap.add_argument("--ff-com", type=float, default=1.0,
                    help="1 = use the feedforward acceleration of the plan in the "
                         "CoM task (without it there is an error of ~45 mm); "
                         "0 = PD only, to see the effect")
    ap.add_argument("--suav", type=int, default=9,
                    help="samples (odd) of the moving average for the 2nd derivative of "
                         "the CoM reference; 1 = no smoothing")
    ap.add_argument("--suav-pie", type=int, default=9,
                    help="samples of the moving average for the feedforward "
                         "acceleration of the feet; 0 = no foot feedforward")
    ap.add_argument("--kp-orn", type=float, default=100.0)
    ap.add_argument("--kd-orn", type=float, default=20.0)
    ap.add_argument("--kp-foot", type=float, default=100.0)
    ap.add_argument("--kd-foot", type=float, default=20.0)
    ap.add_argument("--kp-post", type=float, default=25.0)
    ap.add_argument("--kd-post", type=float, default=8.0)
    # --- physics ---
    ap.add_argument("--gap", type=float, default=0.0,
                    help="lower the base at the start [m] to settle the sole")
    ap.add_argument("--gravity", type=float, default=9.81)
    ap.add_argument("--erp", type=float, default=0.2,
                    help="contact ERP (0.2 = PyBullet).  Raising it makes the "
                         "ground stiffer: without it the foot sinks up to 10 mm "
                         "and the robot bounced at each transition")
    ap.add_argument("--substeps", type=int, default=4,
                    help="physics substeps per control step.  4 removes the "
                         "contact chatter: with 1 the foot sank "
                         "up to 10 mm and the robot bounced (Fz 390%% of the weight "
                         "and CoM 15 mm); with 4, Fz 165%% and CoM 5 mm")
    ap.add_argument("--friction", type=float, default=1.0,
                    help="lateral friction coefficient of the feet in PyBullet")
    ap.add_argument("--inertia-file", dest="inertia_file", action="store_true",
                    default=True)
    ap.add_argument("--no-inertia-file", dest="inertia_file",
                    action="store_false",
                    help="do not use URDF_USE_INERTIA_FROM_FILE")
    ap.add_argument("--secs", type=float, default=0.0,
                    help="stop the simulation after N s (0 = the whole plan)")
    ap.add_argument("--v0", type=float, default=1.0,
                    help="0 = start from rest (it falls); 1 = start with "
                         "the velocity of the plan (over the cycle)")
    ap.add_argument("--dbg", action="store_true")
    ap.add_argument("--dbg-n", type=int, default=60,
                    help="how many steps between --dbg prints")
    ap.add_argument("--gui-test", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--check", action="store_true",
                    help="check mode: headless, 1 cycle, and checks the "
                         "acceptance criteria (exit code 1 if any fails)")
    ap.add_argument("--dump", type=str, default="",
                    help="save the time series of the CoM, the contact and "
                         "the torques to a .npz")
    ap.add_argument("--plot", action="store_true",
                    help="with --dump, run plot_torque_walk.py in ANOTHER process "
                         "(PyBullet and matplotlib clash in the same process)")
    args = ap.parse_args()
    if args.check:
        args.headless = True
        if args.cycles == 4.0:          # the default value: 1 cycle is enough
            args.cycles = 1.0

    push = None if args.push == 0.0 else (args.push, args.push_t)
    adjust = ({"k": args.k_adj, "max": args.adj_max, "max_y": args.adj_max_y,
               "freeze": args.freeze} if args.adjust else False)
    hook = None
    if not args.analytic:
        hook = pmpc.make_hook(push=push, adjust=adjust, n_sub=args.n_sub,
                              horizon=args.horizon, margin=args.margin,
                              w_rate=args.w_rate, w_zmp=args.w_zmp)

    print("Computing the walk (Pinocchio + ProxQP)...")
    p = swl.plan_walk(args.cycles, args.T, args.step, args.height,
                      args.plan_w_com, args.plan_k_com, com_planner=hook,
                      verbose=True)
    r = simular(args, p)
    report(args, p, r)
    if args.dump:
        guardar(args, p, r)
    if args.check:
        sys.exit(0 if verificar(args, p, r) else 1)


if __name__ == "__main__":
    main()
