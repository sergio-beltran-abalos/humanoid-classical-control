"""Compara tres generadores de marcha ante el mismo empujón:

    lazo abierto         patrón analítico del LIPM
    MPC                  mueve el ZMP dentro del pie de apoyo
    MPC + capture point  además mueve la siguiente pisada

Las pisadas y el control de cuerpo completo son iguales en los tres. Se mide el
desvío del CoM, cuánto tiempo queda el ZMP dentro del apoyo, cuántas veces se
satura y cuánto cambia el paso.

Uso:
    python compare_mpc_dcm.py
    python compare_mpc_dcm.py --push 0.25 --push-t 2.2 --cycles 3
    python compare_mpc_dcm.py --no-plot
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

import pi_plus_lipm as plip
import pi_plus_mpc as pmpc
import sim_walk_lipm as swl

DT = swl.DT
HERE = Path(__file__).resolve().parent
FIGS = HERE / "figs"

CASOS = (
    ("ff", "LAZO ABIERTO (analitico)"),
    ("mpc", "MPC (ZMP feedback)"),
    ("cp", "MPC + capture point"),
)

# Metricas que se guardan en el npz (y que pinta plot_mpc_dcm.py)
CLAVES = ("desvio_max", "desvio_fin", "pies_max", "zmp_dentro", "zmp_fuera",
          "sat", "adj_max", "n_adj")


# ---------------------------------------------------------------------------
def correr(push, adjust, ff, args):
    hook = pmpc.make_hook(push=push, adjust=adjust, ff=ff, n_sub=args.n_sub,
                          horizon=args.horizon, margin=args.margin,
                          w_rate=args.w_rate, w_zmp=args.w_zmp)
    return swl.plan_walk(args.cycles, args.T, args.step, args.height,
                         args.w_com, args.k_com, com_planner=hook,
                         verbose=False)


def cajas(p, k):
    """AABB (lo(2), hi(2)) de cada pie en contacto en el paso k."""
    out = []
    for hist, on in ((p["pL_hist"], p["contact_L"]),
                     (p["pR_hist"], p["contact_R"])):
        if on[k]:
            r = plip.foot_rect(hist[k][:2])
            out.append((r.min(axis=0), r.max(axis=0)))
    return out


def distancia_fuera(pt, cajas_k):
    """Distancia de `pt` al poligono de apoyo (0 si esta dentro)."""
    if not cajas_k:
        return 0.0
    d = min(np.hypot(max(lo[0] - pt[0], 0.0, pt[0] - hi[0]),
                     max(lo[1] - pt[1], 0.0, pt[1] - hi[1]))
            for lo, hi in cajas_k)
    return float(d)


def limites_caja(p):
    """(lo(N,2), hi(N,2)) caja envolvente del apoyo en cada instante."""
    lo = np.full((p["N"], 2), np.nan)
    hi = np.full((p["N"], 2), np.nan)
    for k in range(p["N"]):
        b = cajas(p, k)
        if b:
            lo[k] = np.min([x[0] for x in b], axis=0)
            hi[k] = np.max([x[1] for x in b], axis=0)
    return lo, hi


def metricas(p, com_nom, k_push):
    """Numeros de una marcha, medidos despues del empujon."""
    com = p["com_hist"][:, :2]
    desvio = np.linalg.norm(com - com_nom, axis=1) * 1000.0
    zmp_imp = plip.implied_zmp(com, DT, p["z_c"])
    fuera = np.array([distancia_fuera(zmp_imp[k], cajas(p, k))
                      for k in range(p["N"])]) * 1000.0
    sat = np.asarray(p.get("sat", np.zeros(p["N"], dtype=bool)))
    pies = np.maximum(p["err_L"], p["err_R"]) * 1000.0
    return {
        "desvio_max": float(desvio[k_push:].max()),
        "desvio_fin": float(desvio[-1]),
        "pies_max": float(pies[k_push:].max()),
        "zmp_dentro": float(100.0 * p["inside_impl"].mean()),
        "zmp_fuera": float(fuera[k_push:].max()),
        "sat": float(100.0 * sat.mean()),
        "adj_max": float(np.max(p.get("adj_max", 0.0))) * 1000.0,
        "n_adj": int(p.get("n_adj", 0)),
    }


def tabla(m, push):
    filas = [
        ("Desvio del CoM vs nominal (max) [mm]", "desvio_max"),
        ("Desvio del CoM vs nominal (final) [mm]", "desvio_fin"),
        ("Error maximo de pies [mm]", "pies_max"),
        ("ZMP implicito dentro del poligono [%]", "zmp_dentro"),
        ("ZMP implicito fuera (max) [mm]", "zmp_fuera"),
        ("ZMP planificado saturado [%]", "sat"),
        ("Ajuste maximo de paso [mm]", "adj_max"),
        ("Correcciones de paso", "n_adj"),
    ]
    cortas = ("lazo abierto", "MPC", "MPC+CP")
    ancho = max(len(t) for t, _ in filas) + 2
    col = max(len(c) for c in cortas) + 2
    cab = " " * ancho + "".join(f"{c:>{col}}" for c in cortas)
    out = [f"Empujon: {push:+.2f} m/s al CoM", cab, "-" * len(cab)]
    for etq, clave in filas:
        vals = "".join(f"{float(m[c[0]][clave]):>{col}.1f}" for c in CASOS)
        out.append(f"{etq:<{ancho}}{vals}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Analitico vs MPC vs MPC+capture point")
    ap.add_argument("--cycles", type=float, default=3.0)
    ap.add_argument("--T", type=float, default=1.5)
    ap.add_argument("--step", type=float, default=0.08)
    ap.add_argument("--height", type=float, default=0.04)
    ap.add_argument("--w-com", type=float, default=1000.0)
    ap.add_argument("--k-com", type=float, default=30.0)
    ap.add_argument("--push", type=float, default=0.25, help="empujon [m/s]")
    ap.add_argument("--push-t", type=float, default=2.2, help="instante [s]")
    ap.add_argument("--adj-max", type=float, default=0.25, help="tope del paso [m]")
    ap.add_argument("--adj-max-y", type=float, default=0.05)
    ap.add_argument("--k-adj", type=float, default=1.0)
    ap.add_argument("--freeze", type=float, default=0.6)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--n-sub", type=int, default=12)
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--w-rate", type=float, default=100.0)
    ap.add_argument("--w-zmp", type=float, default=10000.0)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    push = None if args.push == 0.0 else (args.push, args.push_t)
    k_push = 0 if push is None else int(round(args.push_t / DT))
    adjust = {"k": args.k_adj, "max": args.adj_max, "max_y": args.adj_max_y,
              "freeze": args.freeze}

    print("1/4  marcha nominal (patron analitico)...")
    p_nom = swl.plan_walk(args.cycles, args.T, args.step, args.height,
                          args.w_com, args.k_com, verbose=False)
    com_nom = p_nom["com_ref"][:, :2]
    res = {}
    print("2/4  lazo abierto con empujon...")
    res["ff"] = correr(push, False, True, args)
    print("3/4  MPC con empujon (pasos fijos)...")
    res["mpc"] = correr(push, False, False, args)
    print("4/4  MPC + capture point con empujon...")
    res["cp"] = correr(push, True, False, args)

    m = {c: metricas(res[c], com_nom, k_push) for c, _ in CASOS}
    print("\n" + "=" * 78)
    print(tabla(m, 0.0 if push is None else push[0]))
    print("=" * 78)
    print("'ZMP implicito dentro' es el % de tiempo en que el robot no se")
    print("caeria.  El lazo abierto y el MPC sin mover los pies se salen del pie;")
    print("moviendo el pie (capture point) el ZMP vuelve a caer dentro del apoyo.\n")

    # --- datos para el grafico ---
    FIGS.mkdir(exist_ok=True)
    datos = {"t": np.arange(p_nom["N"]) * DT, "k_push": k_push,
             "push": np.array([0.0 if push is None else push[0]])}
    lo_n, hi_n = limites_caja(p_nom)
    lo_c, hi_c = limites_caja(res["cp"])
    datos.update(box_lo_nom=lo_n[:, 0], box_hi_nom=hi_n[:, 0],
                 box_lo_cp=lo_c[:, 0], box_hi_cp=hi_c[:, 0],
                 PLx_nom=p_nom["PL"][:, 0], PRx_nom=p_nom["PR"][:, 0],
                 PLx_cp=res["cp"]["PL"][:, 0], PRx_cp=res["cp"]["PR"][:, 0],
                 zmp_x_nom=p_nom["Z"][:, 0])
    for c, _etq in CASOS:
        p = res[c]
        d = p["com_hist"][:, :2] - com_nom
        datos[f"dev_x_{c}"] = d[:, 0] * 1000.0
        datos[f"dev_n_{c}"] = np.linalg.norm(d, axis=1) * 1000.0
        datos[f"zmp_x_{c}"] = p["Z"][:, 0]
    datos["met"] = np.array([[m[c_k][k] for k in CLAVES] for c_k, _ in CASOS])
    datos["met_names"] = np.array(CLAVES)
    datos["casos"] = np.array([c for c, _ in CASOS])
    np.savez(FIGS / "mpc_vs_dcm.npz", **datos)
    print(f"Datos guardados en figs/mpc_vs_dcm.npz")

    if not args.no_plot:
        script = HERE / "plot_mpc_dcm.py"
        print(f"Generando grafico (proceso aparte): {script.name}")
        subprocess.run([sys.executable, str(script)], cwd=HERE, check=False)


if __name__ == "__main__":
    main()
