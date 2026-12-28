# Analysis and Limitations

All results come from PyBullet simulation. This page compares them with the theory and lists the
next steps.

## What the theory predicts and what was measured

**Capture step (Atom01).** In the LIP model the capture point moves away from the foot as
e^(ωT). With ω = 3.97 1/s and a step of 0.45 s, the distance grows about 6 times while the foot is
in the air. The robot took a step in 17 of the 40 random pushes:

| Capture point at touchdown | Cases | Recovered |
| :--- | :---: | :---: |
| Within reach of the leg | 2 | 2 |
| Out of reach (by 0.6 to 26 cm) | 15 | 0 |

The outcome depends on step duration and leg reach, which is why adding the step changes the total
only from 24 to 25 of 40.

**Maximum push without stepping (Atom01).** The LIP predicts that the ankle can absorb an impulse
J ≤ m·ω·d, where d is the distance to the edge of the foot. This simple rule was right in **35 of 40**
cases. Four of the five differences are diagonal pushes, where the model is optimistic.

**Controller comparison (Atom01).** The three controllers resisted every push below 11 N·s. Above
that, their success rates (60 to 68%) have overlapping 95% intervals, so 40 trials do not separate
them.

**Pushes while walking (PI Plus).** The MPC can move the ZMP only up to the edge of the foot. A push
of 0.25 m/s needs more than that, and the robot recovers only when the next footstep is also
adjusted. This was tested in the kinematic simulation. Torque-controlled walking uses fixed
footsteps and handles pushes of about 0.10 m/s.

**Walking speed.** Foot size and ankle torque limit how far the center of pressure can move, so the
robots walk at 4 to 7 cm/s. On the H1-2 at least one joint is above 95% of its torque limit during
17% of the walk.

## Scope

- **State feedback:** the controllers use the exact position and velocity from the simulator. A
  physical robot would need state estimation.
- **H1-2 grasp:** the hands are flat palms and the box is held only by friction. The grip force is
  feedforward, so it varies during the motion (minimum of 7 N while walking, against 18.4 N in the
  static calculation).
- **Hi box lifting:** the controller regulates height and estimates mass. The orientation of the box
  is not controlled, so it tilts forward.
- **Sample size:** 20 or 40 trials per case, reported with 95% intervals.

## Next steps

1. Faster capture steps, or an earlier decision to step.
2. Footstep positions as variables inside the MPC (Herdt et al., 2010).
3. Footstep adjustment in the torque-controlled walk of the PI Plus.
4. Closed-loop grip force on the H1-2.
5. Sensor noise and delays in the benchmark.
6. Reinforcement learning on top of the Atom01 controller to adjust the capture step, tested with the
   same 40 pushes.
