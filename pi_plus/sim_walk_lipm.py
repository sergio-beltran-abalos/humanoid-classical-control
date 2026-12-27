"""Walk with the LIPM and the ZMP, solved with kinematic whole-body control.

    footsteps -> ZMP -> CoM (LIPM/DCM) -> whole-body control

Tasks: feet, torso (z and orientation), CoM (x, y) and arm swing. The whole walk is computed
first and then played in PyBullet.

Usage:
    python sim_walk_lipm.py                 # with window
    python sim_walk_lipm.py --headless      # metrics only
    python sim_walk_lipm.py --cycles 12
    python sim_walk_lipm.py --once          # play only once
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
# Control steps (240 Hz) advanced per played frame.  The trajectory is already
# computed: this only sets the playback speed.
STEPS_PER_FRAME = 4
# The support polygon and the HUD are redrawn every DRAW_EVERY frames.
DRAW_EVERY = 2

# Rows of the base task: [x, y, z, rot_x, rot_y, rot_z].  With the LIPM the CoM sets
# x,y -> those rows are off and z + orientation remain.
BASE_MASK = np.array([False, False, True, True, True, True])


# ---------------------------------------------------------------------------
# 1) Computation of the walk (Pinocchio + ProxQP, without PyBullet)
# ---------------------------------------------------------------------------
def plan_walk(cycles, T, step_len, step_height, w_com, k_com,
              wbc_factory=None, verbose=True, com_planner=None):
    """Compute the whole walk and return the trajectories.

    wbc_factory : whole-body controller (by default, weighted QP)
    com_planner : CoM and ZMP generator (by default, analytic pattern). It is called as
                  com_planner(plan, z_c, com0, dt, t_end) and returns PL, PR, B, Z and com
    verbose     : prints the planning summary
    """
    model, data = ppin.build_model()
    names = ppin.joint_names(model)
    ids = ppin.joint_ids(model)
    nj = len(names)
    wbc = (wbc_factory or pwbc.WholeBodyController)(model, data, dt=DT)

    qj = np.array([ppr.DEFAULT_ANGLES.get(n, 0.0) for n in names])
    # The plan is computed with the origin of the root link (Pinocchio) and base_hist is returned
    # with its center of mass (PyBullet). See pi_plus_pin.base_com_lever.
    dz = ppin.base_com_lever(model)[2]
    dz_vec = np.array([0.0, 0.0, dz])
    base_pos = np.array([0.0, 0.0, ppr.START_HEIGHT]) - dz_vec
    base_quat = np.array([0.0, 0.0, 0.0, 1.0])

    q = ppin.q_from_state(model, base_pos, base_quat, qj, ids)
    ppin.update_kinematics(model, data, q)
    pL0, R_L = ppin.frame_pose(data, wbc.fL)
    pR0, R_R = ppin.frame_pose(data, wbc.fR)
    com0 = ppin.com_position(model, data, q)
    z_c = float(com0[2])          # real CoM above the ground -> real omega
    if verbose:
        print(f"Initial feet: L={pL0.round(3)}  R={pR0.round(3)}")
        print(f"Initial CoM: {com0.round(3)}   (z_c={z_c:.3f} m, "
              f"omega={plip.omega_from(z_c):.2f} rad/s)")
        print(f"  base convention: frame at {ppr.START_HEIGHT - dz:.5f} m "
              f"(CoM at {ppr.START_HEIGHT:.5f} m);  offset = {1000 * dz:.2f} mm")

    # --- Step plan + ZMP + CoM (analytic LIPM pattern, or MPC) ---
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
        print(f"Walk: v={plan.v:.3f} m/s  (T={T}s, step={step_len}m)  |  "
              f"ZMP y range {Z[:, 1].max() - Z[:, 1].min():.3f} m")

    # --- Arm swing task (soft, it does not affect the feet) ---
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

    # --- Control loop (same as in class) ---
    for k in range(N):
        q = ppin.q_from_state(model, base_pos, base_quat, qj, ids)
        base_ref = np.array([B[k][0], 0.0, ppr.START_HEIGHT]) - dz_vec
        com_k = np.array([com_ref[k, 0], com_ref[k, 1], z_c])
        v = wbc.solve(q, (PL[k], PR[k]), (R_L, R_R), base_ref, np.eye(3),
                      posture=arm_posture(k * DT),
                      com=(com_k, w_com, k_com),
                      base_mask=BASE_MASK)
        base_pos, base_quat, qj = ppin.integrate(model, base_pos, base_quat, qj, v, DT)

        # Real measurement (FK of what was actually achieved).
        q = ppin.q_from_state(model, base_pos, base_quat, qj, ids)
        ppin.update_kinematics(model, data, q)
        pL, _ = ppin.frame_pose(data, wbc.fL)
        pR, _ = ppin.frame_pose(data, wbc.fR)

        base_hist[k] = base_pos + dz_vec   # center of mass (PyBullet)
        quat_hist[k] = base_quat
        qj_hist[k] = qj
        pL_hist[k] = pL
        pR_hist[k] = pR
        com_hist[k] = ppin.com_position(model, data, q)
        err_L[k] = np.linalg.norm(pL - PL[k])
        err_R[k] = np.linalg.norm(pR - PR[k])

    # --- Contact and support polygon (to draw and for the ZMP) ---
    gz = float(pL0[2])
    contact_L = PL[:, 2] < gz + 0.005
    contact_R = PR[:, 2] < gz + 0.005
    # ZMP of the achieved CoM: it must stay inside the support polygon.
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
# 2) Metrics (requested vs achieved)
# ---------------------------------------------------------------------------
def report(p):
    """Print the errors of feet, CoM and ZMP."""
    N, T, z_c = p["N"], p["T"], p["z_c"]
    Z, com_ref, com_hist = p["Z"], p["com_ref"], p["com_hist"]
    worst_feet = max(p["err_L"].max(), p["err_R"].max())
    zmp_imp = plip.implied_zmp(com_hist[:, :2], DT, z_c)
    s = int(T / DT)     # measured in steady state (without the first cycle)
    ce = np.linalg.norm(com_hist[s:, :2] - com_ref[s:, :2], axis=1)
    ze = np.linalg.norm(zmp_imp[s:] - Z[s:], axis=1)
    print(f"\nWalk computed ({N} steps, {p['cycles']} cycles).")
    print(f"  Maximum feet error:       {worst_feet * 1000:6.1f} mm")
    print(f"  CoM error (steady state): {ce.max() * 1000:6.1f} mm max / "
          f"{ce.mean() * 1000:.1f} mm mean")
    print(f"  ZMP error (steady state): {ze.max() * 1000:6.1f} mm max / "
          f"{np.median(ze) * 1000:.1f} mm median")
    print(f"  CoM height z_c:           {com_hist[s:, 2].min():.3f}..{com_hist[s:, 2].max():.3f} m "
          f"(constant -> valid LIPM)")
    print(f"  Base advance:             {p['base_hist'][-1, 0]:.3f} m")
    print(f"  ZMP inside the polygon:   {100.0 * p['inside'].mean():.0f}% of the time")
    print(f"  IMPLICIT ZMP (of the achieved CoM) inside the polygon: "
          f"{100.0 * p['inside_impl'].mean():.0f}% of the time")
    if "sat" in p:
        print(f"  MPC ZMP at the edge of the foot (saturated): "
              f"{100.0 * p['sat'].mean():.0f}% of the time")
    if "n_adj" in p:
        print(f"  Step adjustment by capture point: {p['n_adj']} corrections, "
              f"max {np.asarray(p['adj_max']).max() * 1000:.0f} mm")


# ---------------------------------------------------------------------------
# 3) Replay in PyBullet (drawing only)
# ---------------------------------------------------------------------------
def replay(p, once=False):
    """Play the computed walk in the PyBullet window.

    If once=False (default) the walk repeats in a loop until the window is closed or Ctrl+C is
    pressed.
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

    # --- Markers on the ground ---
    #   ZMP: green if it is inside the support polygon, red if it is outside.
    #   CoM: blue.
    zmp_marker = pbuf.createMultiBody(
        baseVisualShapeIndex=pbuf.createVisualShape(
            pbuf.GEOM_SPHERE, radius=0.014, rgbaColor=[0.0, 0.9, 0.0, 1.0]))
    com_marker = pbuf.createMultiBody(
        baseVisualShapeIndex=pbuf.createVisualShape(
            pbuf.GEOM_SPHERE, radius=0.014, rgbaColor=[0.2, 0.4, 1.0, 1.0]))
    # -1 = "create new": the id is reused in the following frames.
    text_id = -1

    def draw_rect(rect_ids, rect, color, z=0.003):
        """Outline of a footprint (4 edges) reusing the ids."""
        for i in range(4):
            a, b = rect[i], rect[(i + 1) % 4]
            rect_ids[i] = pbuf.addUserDebugLine(
                [a[0], a[1], z], [b[0], b[1], z], color, lineWidth=3.0,
                lifeTime=0, replaceItemUniqueId=rect_ids[i])

    foot_ids = [[-1, -1, -1, -1], [-1, -1, -1, -1]]
    print("Playing the LIPM/ZMP walk... Ctrl+C to exit.")
    print("  ZMP: green = inside the support polygon  |  red = outside")
    print("  Polygon: footprints of the feet in contact (green) vs in swing (gray)\n")

    try:
        while pbuf.isConnected(cid):
            frame = 0
            for k in range(0, N, STEPS_PER_FRAME):
                bx = float(base_hist[k, 0])
                pbuf.resetBasePositionAndOrientation(robot, base_hist[k], quat_hist[k])
                for i, nm in enumerate(names):
                    pbuf.resetJointState(robot, pb_index[nm], float(qj_hist[k, i]))

                # CoM and ZMP move every frame (2 cheap calls).
                pbuf.resetBasePositionAndOrientation(
                    zmp_marker, [Z[k, 0], Z[k, 1], 0.004], [0, 0, 0, 1])
                pbuf.resetBasePositionAndOrientation(
                    com_marker, [com_hist[k, 0], com_hist[k, 1], 0.004], [0, 0, 0, 1])

                inside = bool(inside_hist[k])
                if frame % DRAW_EVERY == 0:
                    # Support polygon: footprints of the feet in contact.
                    for rect_ids, cxy, on in (
                            (foot_ids[0], pL_hist[k][:2], contact_L[k]),
                            (foot_ids[1], pR_hist[k][:2], contact_R[k])):
                        col = [0.0, 0.9, 0.0, 1.0] if on else [0.4, 0.4, 0.4, 1.0]
                        draw_rect(rect_ids, plip.foot_rect(cxy), col)
                    pbuf.changeVisualShape(
                        zmp_marker, -1,
                        rgbaColor=[0.0, 0.9, 0.0, 1.0] if inside
                        else [1.0, 0.0, 0.0, 1.0])

                    # HUD: state + errors (requested vs achieved).
                    hud = (f"ZMP: {'INSIDE' if inside else 'OUTSIDE'}   "
                           f"feet err L={p['err_L'][k] * 1000:.1f} "
                           f"R={p['err_R'][k] * 1000:.1f} mm   "
                           f"CoM err="
                           f"{np.linalg.norm(com_hist[k, :2] - com_ref[k]) * 1000:.1f} mm")
                    text_id = pbuf.addUserDebugText(
                        hud, [bx - 0.30, 0.0, 0.85], textColorRGB=[1, 1, 1],
                        textSize=1.1, lifeTime=0, replaceItemUniqueId=text_id)
                    pbuf.resetDebugVisualizerCamera(1.1, 45, -12, [bx, 0, 0.3])

                if k % 120 < STEPS_PER_FRAME:
                    ce = np.linalg.norm(com_hist[k, :2] - com_ref[k])
                    print(f"  t={k * DT:5.2f}s  x={bx:.3f}  "
                          f"ZMP={'inside' if inside else 'OUTSIDE'}  "
                          f"err_feet={max(p['err_L'][k], p['err_R'][k]) * 1000:4.1f}mm  "
                          f"err_CoM={ce * 1000:4.1f}mm")
                frame += 1
                time.sleep(DT * STEPS_PER_FRAME)

            if once:
                break
            print("  (repeating the walk: close the window or press Ctrl+C to exit)")
    except KeyboardInterrupt:
        pass
    finally:
        if pbuf.isConnected(cid):
            pbuf.disconnect()


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="LIPM/ZMP walk of the PI Plus")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--cycles", type=float, default=6.0)
    ap.add_argument("--T", type=float, default=1.5, help="cycle period [s]")
    ap.add_argument("--step", type=float, default=0.08, help="step length [m]")
    ap.add_argument("--height", type=float, default=0.04, help="lift height [m]")
    ap.add_argument("--w-com", type=float, default=1000.0)
    ap.add_argument("--k-com", type=float, default=30.0)
    ap.add_argument("--once", action="store_true",
                    help="play only once (by default it repeats in a loop)")
    args = ap.parse_args()

    print("Computing the walk (Pinocchio + ProxQP)...")
    p = plan_walk(args.cycles, args.T, args.step, args.height,
                  args.w_com, args.k_com)
    report(p)

    if args.headless:
        return
    replay(p, once=args.once)


if __name__ == "__main__":
    main()
