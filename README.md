# Humanoid Classical Control: HQP, LIP + MPC, Capture Point and Torque Control

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](environment.yml)
[![PyBullet](https://img.shields.io/badge/Simulation-PyBullet-2EA043?style=flat-square)](#getting-started)
[![Pinocchio](https://img.shields.io/badge/Dynamics-Pinocchio-0076A8?style=flat-square)](#1-checking-the-model)
[![Robots](https://img.shields.io/badge/Robots-Atom01%20%7C%20PI%20Plus%20%7C%20Hi%20%7C%20H1--2-1F2937?style=flat-square)](CREDITS.md)

A humanoid has no motor that moves its body directly. It can only push on the ground with its feet, and those feet are small. This project works with that limitation on **four humanoid robots** in PyBullet, using model-based control only: first standing, then walking, taking pushes, kicking a ball and carrying a box.

<p align="center">
  <img src="assets/box_transport.gif" alt="H1-2 carrying a box to another table" width="48%" />
  <img src="assets/kick.gif" alt="Atom01 kicking a ball into the goal" width="48%" />
</p>

---

## Key Results

| Task | Robot | Result |
| :--- | :---: | :--- |
| Walking with random friction and initial yaw | H1-2 | **20 of 20** walks without falling |
| Walking with random friction and initial yaw | Atom01 | **17 of 20** walks without falling |
| Predicting if the ankle can stop a push | Atom01 | A one-line formula was right in **35 of 40** pushes |
| Torque-controlled walking | PI Plus | 6 s without falling, median CoP error of about 3 mm |
| Avoid a cone and kick the ball | Atom01 | Goal, foot speed of 3.5 m/s |
| Lift a box of unknown mass | Hi | Estimated 1.46 kg, real mass 1.50 kg |
| Find the ball with the camera, walk and kick | Hi | Goal, reaches the ball within about 5 mm |
| Pick up a 3 kg box, turn, walk and put it on another table | H1-2 | Placed 3.4 cm from the target |

All results come from simulation.

---

## 1. Checking the model

The position and orientation of the body are six coordinates without a motor. Only the contact forces $f_i$ can change them:

```math
M(q)\,\dot v + h(q,v) = S^T\tau + \sum_i J_i^T f_i
```

Every controller here depends on this model, so I first compared Pinocchio with the simulator. On the PI Plus, gravity $g(q)$ and the joint inertia matrix $M(q)$ match to about 1e-11. The base position needs a conversion: PyBullet gives the center of mass of the base link and Pinocchio uses the link origin, and on this robot they are **56 mm** apart.

**Code:** `atom01/02`, `h1_2/caminata/02`, `pi_plus/check_dyn.py`, `pi_plus/check_convencion.py`, `hi/parte1`

## 2. Standing without moving the feet

The robot has to move its body and arms while the feet stay still. I sorted the tasks by priority (feet, center of mass, pelvis, posture) and solved them one by one, so that a task never disturbs the ones above it (hierarchical QP):

```math
\min_{\dot q}\ \|J_k\dot q - v_k\|^2 \quad \text{keeping tasks } 1,\dots,k-1
```

While swaying and squatting, the H1-2 follows its horizontal center of mass with a maximum error of **3.4 mm**.

On the PI Plus I compared it with a single weighted QP. In normal walking they are almost the same. When two tasks conflict, the hierarchical one keeps the feet still and the weighted one moves them.

**Code:** `atom01/03` and `04`, `h1_2/manipulacion/03`, `hi/parte2`, `pi_plus/compare_qp_hqp.py`

## 3. Walking

To walk, the center of mass has to leave the support foot. The linear inverted pendulum (LIP) describes this motion with the ZMP $z$, the point where the ground pushes back, which must stay inside the foot:

```math
\ddot c = \omega^2 (c - z), \qquad \omega=\sqrt{g/h}
```

A model predictive controller (MPC) plans the center of mass with that condition, and the whole-body controller from the previous section follows it.

<p align="center">
  <img src="assets/walking.gif" alt="Atom01 walking with LIP and MPC" width="55%" />
</p>

The robots walk slowly, at 4 to 7 cm/s, because the foot size and the ankle torque limit how far the ZMP can move.

**Code:** `atom01/05`, `h1_2/caminata/05`, `hi/parte3`, `pi_plus/sim_walk_lipm.py`, `pi_plus/sim_mpc_walk.py`

## 4. Taking a push

A push changes the velocity of the center of mass. The capture point $\xi$ tells where the robot would have to step to stop:

```math
\xi = c + \dot c/\omega, \qquad \xi(t)-z = e^{\omega t}\,(\xi_0-z)
```

If $\xi$ stays inside the foot, the ankle can stop the robot. This gives a simple limit for the push, $J \le m\omega d$, where $d$ is the distance to the edge of the foot. I tested it with 40 random pushes from 7 to 15 N·s on the Atom01, and it was right in **35**.

If $\xi$ leaves the foot, the robot has to take a step. That step lasts 0.45 s, and in that time the distance grows **6 times**. The robot stepped in 17 of the pushes: it recovered in the 2 where the capture point was still within reach of the leg, and fell in the 15 where it was not.

<p align="center">
  <img src="assets/push_recovery.gif" alt="Atom01 taking a capture step after a push" width="55%" />
</p>

For this reason, adding the step did not improve the total:

| Controller | Without falling |
| :--- | :---: |
| No DCM control | 27 of 40 |
| DCM, ankle only | 24 of 40 |
| DCM and capture step | 25 of 40 |

These differences are too small to say that one controller is better. A faster step would help more.

**Code:** `atom01/06_empujones_dcm.py`, `benchmark/`

## 5. Controlling the contact forces

Up to here the motors received positions and the contact forces were a consequence. On the PI Plus, a QP computes joint torques and contact forces together, with two conditions per foot: do not slip and do not tip over.

```math
|f_{x}|,|f_{y}| \le \mu f_z, \qquad \text{CoP inside the sole}
```

On the Hi I removed the second condition to see its effect: after a push, the robot falls.

<p align="center">
  <img src="assets/torque_walking.gif" alt="PI Plus walking with torque control" width="48%" />
  <img src="assets/unknown_mass_box.gif" alt="Hi lifting a box of unknown mass" width="48%" />
</p>

**Code:** `pi_plus/pi_plus_dyn.py`, `pi_plus/sim_torque_walk.py`, `hi/parte4`

## 6. Tasks

- **Kick (Atom01):** the footsteps around the cone and the kick come from trajectory optimization, and a TV-LQR follows the kick on one foot.
- **Force and unknown mass (Hi):** pushes a wall with 20 N while moving the hand up (measured 19.6 to 20.3 N), and lifts a box while estimating its mass.
- **Vision (Hi):** finds the ball with the camera (IBVS and PBVS), walks to it and kicks.
- **Box transport (H1-2):** the hands are flat palms, so only friction holds the box while the robot turns and walks.

**Code:** `atom01/07`, `hi/parte4` to `parte6`, `hi/mision_futbol.py`, `h1_2/manipulacion/`

---

## Benchmark and Next Steps

<p align="center">
  <img src="benchmark/resultados/robustez.png" alt="Robustness benchmark results" width="85%" />
</p>

The next things I would try:

- A faster capture step, or deciding earlier to take it.
- Letting the MPC choose where to step, not only how to move the center of mass.
- Reinforcement learning on top of this controller to adjust the capture step, tested with the same 40 pushes.

Limitations and more detail in [`docs/analysis.md`](docs/analysis.md). The course topics behind each part are in [`docs/course_topics.md`](docs/course_topics.md).

---

## Getting Started

```bash
conda env create -f environment.yml
conda activate pibot
python descargar_modelos.py            # URDFs of Atom01, PI Plus and Hi
```

```bash
cd atom01
python 06_empujones_dcm.py             # with the simulation window
python 06_empujones_dcm.py --sin-gui   # results and plots only
```

In `pi_plus/` the option is `--headless`. Each script starts with a short description and its options. Tested on Windows 11 with Python 3.11. File names, variable names and command-line options are in Spanish (`--sin-gui` means "no window").

```text
atom01/      model, balance, walking, pushes and kick
h1_2/        caminata/ (walking) and manipulacion/ (manipulation)
hi/          force control, adaptive control, vision and soccer mission
pi_plus/     controller comparison and torque control
benchmark/   repeated trials with random conditions
docs/        analysis and course topics
```

---

## Context

This was a project for the Advanced Robotics course (MT5305) at the University of Engineering and Technology (UTEC), Lima, Peru, 2026-II. This repository has my part: the classical control of the four robots, the simulations and the benchmark. My teammates worked on reinforcement learning in their own repository, which is not included here.

- **Author:** Sergio Edmundo Beltran Abalos
- **Robot models, licenses and references:** [`CREDITS.md`](CREDITS.md)
