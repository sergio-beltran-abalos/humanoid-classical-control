"""
Benchmark de robustez: repite las simulaciones con condiciones al azar y cuenta caídas.

Una sola corrida que "sale bien" no dice qué tan confiable es un controlador. Aquí se fijan
primero las condiciones (con semilla) y luego se corre cada controlador con esas mismas
condiciones, así la comparación entre controladores es pareada.

Ensayos:
  empujones     Atom01 de pie (06_empujones_dcm.py). Dirección 0-360°, impulso 7-15 N s,
                instante 3.0-3.5 s, fricción 0.6-1.0. Tres controladores.
  atom_marcha   Atom01, 05_caminata_lip_mpc.py. Giro inicial ±2°, fricción 0.6-1.0.
  h1_marcha     H1-2, 05_caminata_lip_mpc.py. Mismas condiciones.

Éxito = termina toda la secuencia sin que el script detecte una caída ni aborte. No mide la
calidad de la marcha ni los demás criterios de validación de cada script.

Los scripts no se modifican: se cargan como módulos y solo se cambian la fricción del piso y el
giro inicial. Se omiten gráficas y capturas. Cada resultado se guarda al terminar; si se corta,
al volver a correrlo continúa donde quedó.

Uso (entorno conda "pibot"):
  python benchmark/benchmark.py                          # todo
  python benchmark/benchmark.py --ensayo empujones       # solo uno
  python benchmark/benchmark.py --n 2 --salida prueba    # prueba corta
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
    """Corta main() cuando ya se conoce el resultado (antes de las gráficas)."""


def condiciones(ensayo, n):
    """Condiciones fijadas antes de simular. Las dos marchas comparten las mismas."""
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
    """Carga el script y le aplica la fricción del piso y el giro inicial (grados)."""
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
            # producto en doble precisión: p.multiplyTransforms redondea (~1e-8) y la marcha del
            # H1-2 es tan sensible que eso basta para cambiar el desenlace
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
    except Exception as e:             # el script aborta: cuenta como fallo y se anota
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
    ap.add_argument("--n", type=int, default=None, help="condiciones por ensayo")
    ap.add_argument("--procesos", type=int, default=4)
    ap.add_argument("--salida", default="resultados", help="carpeta dentro de benchmark/")
    args = ap.parse_args()
    carpeta = os.path.join(AQUI, args.salida)
    os.makedirs(carpeta, exist_ok=True)
    # un hilo por proceso: el resultado no depende de cuántos núcleos haya libres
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
        print(f"{ensayo}: {len(tareas)} pendientes, {len(hechas)} ya hechas", flush=True)
        if not tareas:
            continue
        with mp.get_context("spawn").Pool(args.procesos, maxtasksperchild=1) as pool, \
                open(archivo, "a", encoding="utf-8") as f:
            for r in pool.imap_unordered(correr, tareas, chunksize=1):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
        print(f"{ensayo}: listo en {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
