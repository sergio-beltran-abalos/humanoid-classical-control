# Humanoid Classical Control: HQP, LIP + MPC, Capture Point and Torque Control

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](environment.yml)
[![PyBullet](https://img.shields.io/badge/Simulation-PyBullet-2EA043?style=flat-square)](#getting-started)
[![Pinocchio](https://img.shields.io/badge/Dynamics-Pinocchio-0076A8?style=flat-square)](#1-is-the-model-right)
[![Robots](https://img.shields.io/badge/Robots-Atom01%20%7C%20PI%20Plus%20%7C%20Hi%20%7C%20H1--2-1F2937?style=flat-square)](CREDITS.md)

> Model-based control of **four humanoid robots** in PyBullet, from standing still to walking, recovering from pushes, kicking a ball and carrying a box. The question behind it: **how far does classical control go on a humanoid, and what sets the limit?**

<p align="center">
  <img src="assets/box_transport.gif" alt="H1-2 carrying a box to another table" width="48%" />
  <img src="assets/kick.gif" alt="Atom01 kicking a ball into the goal" width="48%" />
</p>

All results come from PyBullet simulation.

---

## Key Results

| Task | Robot | Result |
| :--- | :---: | :--- |
| Walking with random friction and initial yaw | H1-2 | **20 of 20** walks without falling |
| Walking with random friction and initial yaw | Atom01 | **17 of 20** walks without falling |
| Torque-controlled walking | PI Plus | 6 s without falling, median CoP error of about 3 mm |
| Avoid a cone and kick the ball | Atom01 | Goal, foot speed of 3.5 m/s |
| Lift a box of unknown mass | Hi | Estimated 1.46 kg, real mass 1.50 kg |
| Find the ball with the camera, walk and kick | Hi | Goal, reaches the ball within about 5 mm |
| Pick up a 3 kg box, turn, walk and put it on another table | H1-2 | Placed 3.4 cm from the target |

---

## My Contribution

This repository contains my part of the work: the **classical control** of the four robots, the simulations and the benchmark. The course project also had a reinforcement learning part, done by my teammates in their own repository. It is not included here.

---

## 1. Is the model right?

A humanoid has a floating base: six coordinates without a motor that only move through the contact forces.

```math
M(q)\,\dot v + h(q,v) = S^T\tau + \sum_i J_i^T f_i
```

Before controlling anything, I compared the Pinocchio model with the simulator. On the PI Plus, gravity $g(q)$ and the joint inertia matrix $M(q)$ match to about 1e-11. One detail matters a lot: PyBullet places the base at its center of mass and Pinocchio at the link origin. On this robot they are **56 mm** apart.

**Code:** `atom01/02`, `h1_2/caminata/02`, `pi_plus/check_dyn.py`, `pi_plus/check_convencion.py`, `hi/parte1`

## 2. Standing and moving the body

The robot has more joints than tasks, so tasks are sorted by priority: feet first, then center of mass, pelvis and posture. Each level is solved without making the previous ones worse (hierarchical QP).

```math
\min_{\dot q}\ \|J_k\dot q - v_k\|^2 \quad \text{keeping tasks } 1,\dots,k-1
```

While swaying and squatting, the H1-2 tracks its horizontal center of mass with a maximum error of **3.4 mm**. In normal walking, the hierarchical and the weighted QP behave almost the same on the PI Plus. The difference appears when tasks conflict: the hierarchical one keeps the feet still and the weighted one does not.

**Code:** `atom01/03` and `04`, `h1_2/manipulacion/03`, `hi/parte2`, `pi_plus/compare_qp_hqp.py`

## 3. Walking

Walking uses the linear inverted pendulum (LIP). The center of mass accelerates away from the ZMP, and the ZMP must stay inside the support foot.

```math
\ddot c = \omega^2 (c - z), \qquad \omega=\sqrt{g/h}
```

A model predictive controller (MPC) plans the motion of the center of mass and the whole-body controller tracks it.

<p align="center">
  <img src="assets/walking.gif" alt="Atom01 walking with LIP and MPC" width="55%" />
</p>

**Code:** `atom01/05`, `h1_2/caminata/05`, `hi/parte3`, `pi_plus/sim_walk_lipm.py`, `pi_plus/sim_mpc_walk.py`

## 4. Push recovery

The capture point is where the robot would have to step to come to a stop:

```math
\xi = c + \dot c/\omega, \qquad \xi(t)-z = e^{\omega t}\,(\xi_0-z)
```

If it stays inside the foot, the ankle is enough. If it leaves, the robot must take a step, and while the foot is in the air $\xi$ moves away exponentially. On the Atom01 a step takes 0.45 s, and in that time the distance grows **6 times**.

<p align="center">
  <img src="assets/push_recovery.gif" alt="Atom01 taking a capture step after a push" width="55%" />
</p>

I tested 40 random pushes, from 7 to 15 N·s, with three controllers:

| Controller | Without falling |
| :--- | :---: |
| No DCM control | 27 of 40 |
| DCM, ankle only | 24 of 40 |
| DCM and capture step | 25 of 40 |

The three perform similarly, and the theory explains the limit. The robot took a step in 17 cases. When the capture point was within reach of the leg it always recovered (2 of 2); when it was out of reach it never did (0 of 15). A simple LIP rule, $J \le m\omega d$, predicted the ankle-only result in **35 of 40** pushes.

**Code:** `atom01/06_empujones_dcm.py`, `benchmark/`

## 5. Controlling with torques

Up to here the motors received positions. On the PI Plus, a QP computes joint torques and contact forces together, with two conditions per foot: do not slip and do not tip over.

```math
|f_{x}|,|f_{y}| \le \mu f_z, \qquad \text{CoP inside the sole}
```

On the Hi, the same idea without the second condition makes the foot tip and the robot falls.

<p align="center">
  <img src="assets/torque_walking.gif" alt="PI Plus walking with torque control" width="48%" />
  <img src="assets/unknown_mass_box.gif" alt="Hi lifting a box of unknown mass" width="48%" />
</p>

**Code:** `pi_plus/pi_plus_dyn.py`, `pi_plus/sim_torque_walk.py`, `hi/parte4`

## 6. Useful tasks

- **Kick (Atom01):** footsteps around the cone and the kick come from trajectory optimization, tracked with TV-LQR.
- **Force and adaptive control (Hi):** pushes a wall with 20 N while moving the hand up (measured 19.6 to 20.3 N), and lifts a box while estimating its mass.
- **Visual servoing (Hi):** finds the ball with the camera (IBVS and PBVS), walks to it and kicks.
- **Box transport (H1-2):** holds the box only by friction between flat palms while turning and walking.

**Code:** `atom01/07`, `hi/parte4` to `parte6`, `hi/mision_futbol.py`, `h1_2/manipulacion/`

---

## Benchmark and Analysis

<p align="center">
  <img src="benchmark/resultados/robustez.png" alt="Robustness benchmark results" width="85%" />
</p>

- **Push recovery** is limited by step duration and leg reach: a capture step works only if it is faster than $e^{\omega T}$.
- **Pushes while walking** require moving the next footstep, not only the ZMP.
- **Walking speed** (4 to 7 cm/s) is limited by foot size and ankle torque.

Theory against measurements, scope and next steps in [`docs/analysis.md`](docs/analysis.md). The course topics behind each part are in [`docs/course_topics.md`](docs/course_topics.md).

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

- **Course:** Advanced Robotics (MT5305), University of Engineering and Technology (UTEC), Lima, Peru, 2026-II
- **Author of this part:** Sergio Edmundo Beltran Abalos
- **Robot models, licenses and references:** [`CREDITS.md`](CREDITS.md)
