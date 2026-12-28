# Humanoid Classical Control: HQP, LIP + MPC, Capture Point and Torque Control

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](environment.yml)
[![PyBullet](https://img.shields.io/badge/Simulation-PyBullet-2EA043?style=flat-square)](#getting-started)
[![Pinocchio](https://img.shields.io/badge/Dynamics-Pinocchio-0076A8?style=flat-square)](#1-checking-the-model)
[![Robots](https://img.shields.io/badge/Robots-Atom01%20%7C%20PI%20Plus%20%7C%20Hi%20%7C%20H1--2-1F2937?style=flat-square)](CREDITS.md)

A humanoid has no motor that moves its body directly. It can only push on the ground with its feet, and those feet are small. This project works with that limitation on **four humanoid robots** in PyBullet, using model-based control only. It starts with a robot standing still and ends with one that finds a ball with its camera, walks to it and kicks it into the goal.

<p align="center">
  <img src="assets/soccer_mission.gif" alt="Hi finding a ball with its camera, walking to it and kicking" width="48%" />
  <img src="assets/box_transport.gif" alt="H1-2 carrying a box to another table" width="48%" />
</p>
<p align="center"><em>Left: Hi looks for the ball, walks and kicks (inset: its own camera). Right: H1-2 carries a 3 kg box held only by friction.</em></p>

---

## Key Results

| Task | Robot | Result |
| :--- | :---: | :--- |
| Find the ball with the camera, walk and kick | Hi | Goal, stops less than 1 cm from the planned position |
| Follow a moving ball with the camera | Hi | 7.0 px of error, the theory predicts 7.2 px |
| Pick up a 3 kg box, turn, walk and put it on another table | H1-2 | Placed 3.4 cm from the target |
| Walking with random friction and initial yaw | H1-2 | **20 of 20** walks without falling |
| Walking with random friction and initial yaw | Atom01 | **17 of 20** walks without falling |
| Predicting if the ankle can stop a push | Atom01 | A one-line formula was right in **35 of 40** pushes |
| Torque-controlled walking | PI Plus | 6 s without falling, median CoP error of about 3 mm |
| Avoid a cone and kick the ball | Atom01 | Goal, foot speed of 3.5 m/s |
| Lift a box of unknown mass | Hi | Estimated 1.46 kg, real mass 1.50 kg |

All results come from simulation. Some GIFs are sped up.

---

## 1. Checking the model

The position and orientation of the body are six coordinates without a motor. Only the contact forces $f_i$ can change them:

```math
M(q)\,\dot v + h(q,v) = S^T\tau + \sum_i J_i^T f_i
```

Every controller here depends on this model, so I first compared Pinocchio with the simulator. On the PI Plus, gravity $g(q)$ and the joint inertia matrix $M(q)$ match to about 1e-11. The base position needs a conversion: PyBullet gives the center of mass of the base link and Pinocchio uses the link origin, and on this robot they are **56 mm** apart.

**Code:** `atom01/02`, `h1_2/caminata/02`, `pi_plus/check_dyn.py`, `pi_plus/check_convencion.py`, `hi/parte1`

## 2. Moving the body with the feet still

The robot has more joints than it needs for one task, so it can do several at once. I sorted them by priority (feet, center of mass, pelvis, posture) and solved them one by one, so that a task never disturbs the ones above it (hierarchical QP):

```math
\min_{\dot q}\ \|J_k\dot q - v_k\|^2 \quad \text{keeping tasks } 1,\dots,k-1
```

<p align="center">
  <img src="assets/reach_and_box.gif" alt="Hi reaching two targets and moving a box with its feet still" width="48%" />
</p>

While the Hi reaches two targets and moves a box to a table, its feet slide 1.5 mm at most. On the PI Plus I compared this method with a single weighted QP. In normal walking they are almost the same. When two tasks conflict, the hierarchical one keeps the feet still and the weighted one moves them.

**Code:** `atom01/03` and `04`, `h1_2/manipulacion/03`, `hi/parte2`, `pi_plus/compare_qp_hqp.py`

## 3. Walking

To walk, the center of mass has to leave the support foot. The linear inverted pendulum (LIP) describes this motion with the ZMP $z$, the point where the ground pushes back, which must stay inside the foot:

```math
\ddot c = \omega^2 (c - z), \qquad \omega=\sqrt{g/h}
```

The body always accelerates away from the ZMP, so the robot has to move the ZMP before it moves the body. A model predictive controller (MPC) plans both 1 to 1.6 s ahead, and the whole-body controller follows the plan.

<p align="center">
  <img src="assets/walking.gif" alt="Atom01 walking with LIP and MPC" width="48%" />
  <img src="assets/stairs.gif" alt="Hi climbing three steps" width="48%" />
</p>

The robots walk slowly, at 4 to 7 cm/s, because the foot size and the ankle torque limit how far the ZMP can move. The LIP assumes a constant height, but with steps of 3 cm it still works: the Hi climbs three of them.

**Code:** `atom01/05`, `h1_2/caminata/05`, `hi/parte3`, `pi_plus/sim_walk_lipm.py`, `pi_plus/sim_mpc_walk.py`

## 4. Taking a push

A push changes the velocity of the center of mass. The capture point $\xi$ is where the robot would have to step to stop:

```math
\xi = c + \dot c/\omega, \qquad \dot\xi = \omega\,(\xi - z)
```

The second equation is unstable: any distance between $\xi$ and the ZMP grows. The controller moves the ZMP further than $\xi$ to push it back towards its reference $\xi_r$:

```math
z = \xi - \frac{\dot\xi_r}{\omega} + \frac{k}{\omega}(\xi-\xi_r) \quad\Rightarrow\quad \dot e = -k\,e, \qquad e=\xi-\xi_r
```

<p align="center">
  <img src="assets/push_walking.gif" alt="Hi pushed while walking, without and with balance control" width="70%" />
</p>
<p align="center"><em>Same walk and same sideways push. Without this law the robot falls.</em></p>

This only works while the ZMP it asks for is inside the foot. For a robot standing still that gives a simple limit for the push, $J \le m\omega d$, where $d$ is the distance to the edge of the foot. I tested it with 40 random pushes from 7 to 15 N·s on the Atom01, and it was right in **35**.

Beyond that limit the robot has to take a step. The step lasts 0.45 s, and in that time the distance grows $e^{\omega t}$, about **6 times**. The robot stepped in 17 of the pushes: it recovered in the 2 where the capture point was still within reach of the leg, and fell in the 15 where it was not.

<p align="center">
  <img src="assets/push_recovery.gif" alt="Atom01 taking a capture step after a push" width="48%" />
</p>

For this reason, adding the step did not improve the total:

| Controller (Atom01, standing) | Without falling |
| :--- | :---: |
| No DCM control | 27 of 40 |
| DCM, ankle only | 24 of 40 |
| DCM and capture step | 25 of 40 |

These differences are too small to say that one controller is better. A faster step would help more.

**Code:** `atom01/06_empujones_dcm.py`, `hi/parte3`, `benchmark/`

## 5. Controlling the contact forces

Up to here the motors received positions and the contact forces were a consequence. Now a QP computes joint torques and contact forces together, with two conditions per foot: do not slip and do not tip over.

```math
|f_{x}|,|f_{y}| \le \mu f_z, \qquad \text{CoP inside the sole}
```

On the Hi I removed the second condition to see its effect: after a push, the robot falls.

<p align="center">
  <img src="assets/torque_walking.gif" alt="PI Plus walking with torque control" width="48%" />
  <img src="assets/wall_force.gif" alt="Hi pushing a wall with 20 N while moving the hand up" width="48%" />
</p>

**Pushing a wall.** With forces inside the QP, the hand can control force in one direction and position in the others. An integral term removes the error between the desired force $f_d$ and the measured one:

```math
f_{cmd} = f_d + K_I\int (f_d - f)\,dt
```

The Hi pushes with 20 N while the hand moves 8 cm up. The measured force stays between 19.6 and 20.3 N.

**Lifting a box of unknown mass.** If the model does not include the box, the arms only hold their own weight and the box stays on the table. The controller uses the height error $e$ of the hands to correct the mass in the model:

```math
\dot{\hat m} = \gamma\,(\dot e + \lambda e)
```

<p align="center">
  <img src="assets/unknown_mass.gif" alt="Hi lifting a box of unknown mass, without and with adaptation" width="70%" />
</p>

The estimate reaches 1.46 kg for a box of 1.50 kg, and the height error goes to zero. I checked this law in simulation only; I do not have a stability proof for it.

**Code:** `pi_plus/pi_plus_dyn.py`, `pi_plus/sim_torque_walk.py`, `hi/parte4`

## 6. Using the camera

The Hi has a camera in its head. The ball is found by color and its position in the image is $s$. The goal is to keep it at the center $s^*$. For a ball at rest, the interaction matrix $L_s$ relates the camera velocity $v_c$ to its motion in the image, so the error can be made to decay exponentially (image-based visual servoing, IBVS):

```math
\dot s = L_s v_c, \qquad v_c = -\lambda L_s^{+}(s-s^*) \quad\Rightarrow\quad \dot e = -\lambda e
```

With the depth $Z$ the same image gives the ball in 3D, $p = Z (x, y, 1)$, and the hand goes to it with the same kind of law (position-based, PBVS).

<p align="center">
  <img src="assets/visual_servoing.gif" alt="Hi centering a ball in its camera and touching it" width="48%" />
</p>

The law predicts how long it takes to center the ball and how much error is left when the ball moves, so both can be checked:

| Test ($\lambda = 3$ 1/s) | Theory | Measured |
| :--- | :---: | :---: |
| Error from 30 px to 2 px | 0.90 s | 0.87 s |
| Error from 61 px to 2 px | 1.14 s | 1.10 s |
| Error from 48 px to 2 px | 1.06 s | 0.97 s |
| Ball moving in a circle, remaining error | 7.2 px | 7.0 px |

**Code:** `hi/parte6_servocontrol_visual.py`

## 7. Planning a kick

During the kick the robot stands on one foot and has about a second to swing the other leg, so I planned the whole motion with an optimizer. It looks for the motion with the least effort that respects the dynamics and the contact of the support foot, and that hits the ball at 3.5 m/s or more:

```math
\min_{x,u}\ \sum_k \ell(x_k,u_k) \quad \text{s.t.}\quad x_{k+1}=f(x_k,u_k),\ \ \text{friction, CoP and torque limits},\ \ v_{toe}\ge 3.5
```

The plan alone is not enough: replayed in open loop, the robot falls and misses the ball. A time-varying LQR (TV-LQR) corrects the deviations from the plan, and with it the robot scores:

```math
u = u_{ref} - K(t)\,(x - x_{ref})
```

<p align="center">
  <img src="assets/kick.gif" alt="Atom01 kicking a ball into the goal" width="48%" />
</p>

The footsteps around the cone are also optimized. I solved the same kick with two methods, direct transcription and iLQR, to compare them.

**Code:** `atom01/07_optimizacion_trayectoria.py`, `hi/parte5`

## 8. Putting it together

- **Soccer mission (Hi):** the camera finds the ball, its 3D position defines the footsteps, the robot walks while looking at the ball, switches to torque control and kicks with a plan computed from what it saw.
- **Box transport (H1-2):** the hands are flat palms, so friction has to hold the weight. Each palm needs at least $N = mg/(2\mu) = 18.4$ N; the controller asks for 55 N to have a margin while turning and walking.

**Code:** `hi/mision_futbol.py`, `h1_2/manipulacion/`

---

## Benchmark and Next Steps

<p align="center">
  <img src="benchmark/resultados/robustez.png" alt="Robustness benchmark results" width="85%" />
</p>

The next things I would try:

- A faster capture step, or deciding earlier to take it.
- Letting the MPC choose where to step, not only how to move the center of mass.
- Reinforcement learning (RL) to decide the capture step.

**Why RL, and where.** Standing, walking and planned motions already work with a model, so I would not replace them. The weak point is the recovery from strong pushes: in 15 of 40 the capture point was out of reach when the foot landed, and the robot fell in all of them. My controller starts the step only when the capture point leaves the feet, always with the same duration, and uses a model with constant height that does not use the arms. A policy trained with many random pushes could learn when to step, how fast, and how to use the rest of the body.

I would keep the current controller underneath and let the policy choose only the time and place of the step. The controller would still keep the ZMP command inside the foot and the joints within their limits, which a policy alone does not guarantee. The same 40 pushes would show if it really helps: the number to beat is 27 of 40.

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

This was a project for the Advanced Robotics course (MT5305) at the University of Engineering and Technology (UTEC), Lima, Peru, 2026-II.

- **Author:** Sergio Edmundo Beltran Abalos
- **Robot models, licenses and references:** [`CREDITS.md`](CREDITS.md)
