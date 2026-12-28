# Course Topics

Section numbers follow the Advanced Robotics syllabus (MT5305, UTEC). The last column shows what
goes beyond the course material.

| Topic | Where | Beyond the course |
| :--- | :--- | :--- |
| 6.4 Floating base: kinematics, Jacobians, dynamics | `atom01/02`, `h1_2/caminata/02`, `pi_plus/check_dyn.py`, `hi/parte1` | Base conversion between PyBullet (center of mass) and Pinocchio (link origin) |
| 6.4.5 Simplified models: LIP | `atom01/05`, `h1_2/caminata/05`, `pi_plus/pi_plus_lipm.py`, `hi/marcha.py` | Variable-height pendulum for the jump in `hi/parte5` |
| 6.5 Redundant robots, task priority | `atom01/03` and `04`, `h1_2/`, `pi_plus/pi_plus_hqp.py`, `hi/parte2` | Hierarchical QP with inequalities; angular momentum task on the H1-2 |
| 6.5.5 Redundancy at the dynamic level | `pi_plus/pi_plus_dyn.py`, `hi/parte4` | Torque QP with friction and center of pressure per foot |
| 6.6.3 LQR and 6.6.4 MPC | `atom01/humanoide/lip_mpc.py`, `pi_plus/pi_plus_mpc.py`, `hi/parte3` | Footstep adjustment with the capture point |
| 6.7 Trajectory optimization | `atom01/07`, `hi/parte5` | Kick tracking with TV-LQR and comparison with iLQR |
| 6.2.3 Adaptive control | `hi/parte4` (box of unknown mass) | |
| 6.3 Force control | `hi/parte4` (wall and impedance) | |
| 6.9 Visual servoing: IBVS and PBVS | `hi/parte6`, `hi/mision_futbol.py` | |
| 6.10.3 Parameter identification | `hi/parte4` (box mass) | |
