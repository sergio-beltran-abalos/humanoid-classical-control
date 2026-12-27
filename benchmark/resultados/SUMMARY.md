# Robustness benchmark

## Atom01 standing: random push, 7 to 15 N·s

| Controller | Successes | Rate | 95% interval | Aborted |
|---|---:|---:|---:|---:|
| No DCM control | 27/40 | 68% | 52 to 80% | 0 |
| DCM, ankle only | 24/40 | 60% | 45 to 74% | 0 |
| DCM and capture step | 25/40 | 62% | 47 to 76% | 0 |

- Same condition, only "No DCM control" survives: 3; only "DCM, ankle only" survives: 0
- Same condition, only "No DCM control" survives: 3; only "DCM and capture step" survives: 1
- Same condition, only "DCM, ankle only" survives: 0; only "DCM and capture step" survives: 1

## Walking: initial yaw ±2° and friction 0.6 to 1.0

| Controller | Successes | Rate | 95% interval | Aborted |
|---|---:|---:|---:|---:|
| Atom01 (8 steps) | 17/20 | 85% | 64 to 95% | 0 |
| H1-2 (10 steps) | 20/20 | 100% | 84 to 100% | 0 |


Success = finishing the sequence without falling or aborting. Simulation only (PyBullet). Conditions and seed are in `benchmark.py`.
