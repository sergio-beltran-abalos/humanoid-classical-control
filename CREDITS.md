# Credits

## Robot models

The URDF files and meshes are not mine.

| Robot | Manufacturer | Source | License | Included here? |
| :--- | :--- | :--- | :--- | :--- |
| H1-2 | Unitree | [unitree_ros](https://github.com/unitreerobotics/unitree_ros) | BSD-3-Clause ([copy](h1_2/urdf/h1_2_description/LICENSE_unitree_ros)) | Yes |
| Atom01 | RoboParty | [roboto_origin](https://github.com/Roboparty/roboto_origin) | CERN-OHL-W-2.0 (hardware) | No, downloaded |
| PI Plus | HighTorque Robotics | [HT_Robot_URDF](https://github.com/HighTorque-Robotics/HT_Robot_URDF) | Not stated | No, downloaded |
| Hi | HighTorque Robotics | [HT_Robot_URDF](https://github.com/HighTorque-Robotics/HT_Robot_URDF) | Not stated | No, downloaded |

`descargar_modelos.py` downloads the last three from their repositories. The H1-2 URDF was adapted
from the original so that PyBullet can load it.

## Libraries

PyBullet, Pinocchio, ProxSuite (ProxQP), CasADi with IPOPT, NumPy, SciPy and Matplotlib.

## References

- S. Kajita et al., "Biped walking pattern generation by using preview control of zero-moment point", ICRA 2003.
- S. Kajita et al., "Resolved momentum control: humanoid motion planning based on the linear and angular momentum", IROS 2003.
- P.-B. Wieber, "Trajectory free linear model predictive control for stable walking in the presence of strong perturbations", Humanoids 2006.
- J. Pratt et al., "Capture point: a step toward humanoid push recovery", Humanoids 2006.
- J. Englsberger et al., "Bipedal walking control based on capture point dynamics", IROS 2011.
- A. Herdt et al., "Online walking motion generation with automatic footstep placement", Advanced Robotics, 2010.
- B. Siciliano and J.-J. Slotine, "A general framework for managing multiple tasks in highly redundant robotic systems", ICAR 1991.
- A. Escande, N. Mansard and P.-B. Wieber, "Hierarchical quadratic programming: fast online humanoid-robot motion generation", IJRR, 2014.
- R. Deits and R. Tedrake, "Footstep planning on uneven terrain with mixed-integer convex optimization", Humanoids 2014.
- S. Kajita et al., *Introduction to Humanoid Robotics*, Springer, 2014.
