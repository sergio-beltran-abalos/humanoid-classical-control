"""
Robustness benchmark: repeat the simulations with random conditions and count the falls.

A single run that works does not say how reliable a controller is. The conditions are fixed
first (with a seed) and then every controller runs with those same conditions, so the
comparison between controllers is paired.

Tests:
  empujones     Atom01 standing (06_empujones_dcm.py). Direction 0-360°, impulse 7-15 N s,
                time 3.0-3.5 s, friction 0.6-1.0. Three controllers.
  atom_marcha   Atom01, 05_caminata_lip_mpc.py. Initial yaw ±2°, friction 0.6-1.0.
  h1_marcha     H1-2, 05_caminata_lip_mpc.py. Same conditions.

Success = the whole sequence ends and the script does not detect a fall or abort. It does not
measure the quality of the walk or the other validation criteria of each script.

The scripts are not modified: they are loaded as modules and only the ground friction and the
initial yaw change. Plots and snapshots are skipped. Each result is saved as soon as it ends; if
the run is interrupted, running it again continues where it stopped.

Usage (conda environment "pibot"):
  python benchmark/benchmark.py                          # everything
  python benchmark/benchmark.py --ensayo empujones       # only one test
  python benchmark/benchmark.py --n 2 --salida prueba    # short run
"""
import argparse
import contextlib
import importlib.util
import io
import json
import multiprocessing as mp
import os
import sys
import tempfile
import time

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
SCRIPTS = {"empujones": (os.path.join(RAIZ, "atom01"), "06_empujones_dcm.py"),
           "atom_marcha": (os.path.join(RAIZ, "atom01"), "05_caminata_lip_mpc.py"),
           "h1_marcha": (os.path.join(RAIZ, "h1_2", "caminata"), "05_caminata_lip_mpc.py")}
MODOS = ("sin_dcm", "tobillo", "paso")
N_DEFECTO = {"empujones": 40, "atom_marcha": 20, "h1_marcha": 20}
SEMILLA = 0


class Terminado(BaseException):
    """Stops main() once the result is known (before the plots)."""


def condiciones(ensayo, n):
    """Conditions fixed before simulating. Both walking tests share the same ones."""
    if ensayo == "empujones":
        rng = np.random.default_rng([SEMILLA, 1])
        base = [dict(angulo=float(rng.uniform(0, 360)), impulso=float(rng.uniform(7, 15)),
                     instante=float(rng.uniform(3.0, 3.5)), friccion=float(rng.uniform(0.6, 1.0)))
                for _ in range(n)]
        return [dict(c, i=i, modo=m) for i, c in enumerate(base) for m in MODOS]
    rng = np.random.default_rng([SEMILLA, 2])
    return [dict(i=i, giro=float(rng.uniform(-2, 2)), friccion=float(rng.uniform(0.6, 1.0)))
            for i in range(n)]


def cargar(ensayo, friccion, giro):
    """Load the script and apply the ground friction and the initial yaw (degrees)."""
    import pinocchio as pin
    import pybullet as p
    carpeta, nombre = SCRIPTS[ensayo]
    sys.path.insert(0, carpeta)
    os.chdir(carpeta)
    spec = importlib.util.spec_from_file_location("ensayo", os.path.join(carpeta, nombre))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    original = mod.Robot

    def robot_modificado(*a, **k):
        r = original(*a, **k)
        p.changeDynamics(r.plane_id, -1, lateralFriction=friccion, physicsClientId=r.client)
        poner = r.set_initial
        q_giro = p.getQuaternionFromEuler([0, 0, np.deg2rad(giro)])

        def set_initial(xb, quat_b, qa):
            # product in double precision: p.multiplyTransforms rounds (~1e-8) and the H1-2 walk is so
            # sensitive that this alone changes the outcome
            quat = (pin.Quaternion(np.asarray(q_giro)) * pin.Quaternion(np.asarray(quat_b, float))
                    ).coeffs()
            return poner(xb, quat, qa)
        r.set_initial = set_initial
        return r
    mod.Robot = robot_modificado
    return mod


def correr(tarea):
    ensayo, c = tarea
    t0 = time.perf_counter()
    salida = dict(ensayo=ensayo, **c)
    texto = io.StringIO()
    try:
        with contextlib.redirect_stdout(texto), tempfile.TemporaryDirectory(
                ignore_cleanup_errors=True) as tmp:
            mod = cargar(ensayo, c["friccion"], c.get("giro", 0.0))
            mod.CARPETA_RES = tmp
            if ensayo == "empujones":
                a = np.deg2rad(c["angulo"])
                mod.DIRECCIONES["azar"] = np.array([np.cos(a), np.sin(a), 0.0])
                r = mod.simular(c["modo"], [(c["instante"], "azar", c["impulso"])], gui=False,
                                t_despues=3.0, verbose=False)
                salida.update(exito=not r["caido"], pasos=len(r["pasos"]),
                              t_final=float(r["log"]["t"][-1]))
            else:
                mod.captura = lambda *a, **k: None

                def resumen(log, caido, plan, ctrl, mpc, pisadas, *resto):
                    com = np.asarray(log["com"])
                    salida.update(exito=not bool(caido), pasos=len(pisadas),
                                  avance_cm=float(100 * (com[-1, 0] - com[0, 0])),
                                  t_final=float(log["t"][-1]))
                    raise Terminado
                mod.imprimir_resumen = resumen
                sys.argv = [SCRIPTS[ensayo][1], "--sin-gui"]
                try:
                    mod.main()
                except Terminado:
                    pass
            os.chdir(AQUI)
    except Exception as e:             # the script aborts: it counts as a failure and is recorded
        os.chdir(AQUI)
        salida.update(exito=False, error=f"{type(e).__name__}: {e}"[:200])
    salida["segundos"] = round(time.perf_counter() - t0, 1)
    return salida


def leer(archivo):
    if not os.path.exists(archivo):
        return []
    with open(archivo, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensayo", nargs="+", choices=list(SCRIPTS), default=list(SCRIPTS))
    ap.add_argument("--n", type=int, default=None, help="conditions per test")
    ap.add_argument("--procesos", type=int, default=4)
    ap.add_argument("--salida", default="resultados", help="folder inside benchmark/")
    args = ap.parse_args()
    carpeta = os.path.join(AQUI, args.salida)
    os.makedirs(carpeta, exist_ok=True)
    # one thread per process: the result does not depend on how many cores are free
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    for ensayo in args.ensayo:
        archivo = os.path.join(carpeta, ensayo + ".jsonl")
        hechas = {(r["i"], r.get("modo")) for r in leer(archivo)}
        tareas = [(ensayo, c) for c in condiciones(ensayo, args.n or N_DEFECTO[ensayo])
                  if (c["i"], c.get("modo")) not in hechas]
        t0 = time.perf_counter()
        print(f"{ensayo}: {len(tareas)} pending, {len(hechas)} already done", flush=True)
        if not tareas:
            continue
        with mp.get_context("spawn").Pool(args.procesos, maxtasksperchild=1) as pool, \
                open(archivo, "a", encoding="utf-8") as f:
            for r in pool.imap_unordered(correr, tareas, chunksize=1):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
        print(f"{ensayo}: finished in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
