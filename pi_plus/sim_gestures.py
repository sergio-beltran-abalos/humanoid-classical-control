"""Gestures with fixed feet: waving, looking to the sides and raising the arms.

Usage:
    python sim_gestures.py              # with window
    python sim_gestures.py --headless   # tracking error only
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pybullet as p

import pi_plus_gestures as pg
import pi_plus_pin as ppin
import pi_plus_robot as ppr
import pi_plus_wbc as pwbc

DT = 1.0 / 240.0


def main() -> None:
    ap = argparse.ArgumentParser(description="Gestures of the PI Plus")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--loops", type=float, default=1.0)
    args = ap.parse_args()

    model, data = ppin.build_model()
    ids = ppin.joint_ids(model)
    names = ppin.joint_names(model)
    wbc = pwbc.WholeBodyController(model, data, dt=DT)

    cid = ppr.connect(gui=not args.headless)
    p.setGravity(0, 0, 0)
    ppr.setup_world(gravity=0.0)
    robot = ppr.load_robot(base_pos=(0, 0, ppr.START_HEIGHT), fixed_base=False)
    pb_index = {p.getJointInfo(robot, i)[1].decode(): i
                for i in range(p.getNumJoints(robot))}

    qj = np.array([ppr.DEFAULT_ANGLES.get(n, 0.0) for n in names])
    base_pos = np.array([0.0, 0.0, ppr.START_HEIGHT])
    base_quat = np.array([0.0, 0.0, 0.0, 1.0])

    # Fixed pose of the feet and the base (the robot does not move around: it only gestures).
    q = ppin.q_from_state(model, base_pos, base_quat, qj, ids)
    ppin.update_kinematics(model, data, q)
    pL, R_L = ppin.frame_pose(data, wbc.fL)
    pR, R_R = ppin.frame_pose(data, wbc.fR)

    gestures = pg.Gestures(names)
    print(f"Sequence: {', '.join(n for n, _, _ in gestures.segments)}  "
          f"(total {gestures.total:.1f}s)")

    def apply(t):
        """One control step at time t. Returns the max error of the gesture joints (rad)."""
        q_tgt, mask, w_post = gestures.pose(t)
        q = ppin.q_from_state(model, base_pos, base_quat, qj, ids)
        v = wbc.solve(q, (pL, pR), (R_L, R_R), base_pos, np.eye(3),
                      posture=(q_tgt, mask, w_post))
        base_pos_n, base_quat_n, qj_n = ppin.integrate(model, base_pos, base_quat, qj, v, DT)

        p.resetBasePositionAndOrientation(robot, base_pos_n, base_quat_n)
        for nm, theta in zip(names, qj_n):
            p.resetJointState(robot, pb_index[nm], float(theta))
        return base_pos_n, base_quat_n, qj_n, q_tgt, mask

    n = int(args.loops * gestures.total / DT)

    if args.headless:
        # The error is measured in steady state (last 45% of each gesture), not at the start.
        worst = 0.0
        for k in range(n):
            t = k * DT
            base_pos, base_quat, qj, q_tgt, mask = apply(t)
            tt = t % gestures.total
            for _, start, dur in gestures.segment_bounds():
                if start <= tt < start + dur and (tt - start) > 0.55 * dur:
                    worst = max(worst, float(np.abs((qj - q_tgt)[mask]).max()))
        print(f"Headless OK ({args.loops} loop(s), {n} steps).")
        print(f"  Max error of the gesture joints (steady state): {worst * 1000:.0f} mrad")
        p.disconnect()
        return

    p.resetDebugVisualizerCamera(1.3, 55, -12, [0.05, 0, 0.35])
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
    print("Playing the gestures... Ctrl+C to exit.\n")
    last = None
    try:
        k = 0
        while p.isConnected(cid):
            base_pos, base_quat, qj, q_tgt, mask = apply(k * DT)
            lbl = gestures.label(k * DT)
            if lbl != last:
                print(f"  t={k * DT:5.2f}s  -> {lbl}")
                last = lbl
            k += 1
            time.sleep(DT)
    except KeyboardInterrupt:
        pass
    finally:
        if p.isConnected(cid):
            p.disconnect()


if __name__ == "__main__":
    main()
