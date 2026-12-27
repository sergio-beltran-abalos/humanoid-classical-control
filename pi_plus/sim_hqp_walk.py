"""Marcha LIPM/ZMP con el control jerárquico (HQP).

Usa la misma planificación que sim_walk_lipm.py; solo cambia el control de cuerpo
completo.

Uso:
    python sim_hqp_walk.py                  # con ventana
    python sim_hqp_walk.py --headless       # solo métricas
    python sim_hqp_walk.py --vs             # compara con el QP ponderado
    python sim_hqp_walk.py --cycles 12
    python sim_hqp_walk.py --once           # reproduce una sola vez
"""

from __future__ import annotations

import argparse

import numpy as np

import pi_plus_hqp as phqp
import pi_plus_lipm as plip
import sim_walk_lipm as swl

DT = swl.DT


# ---------------------------------------------------------------------------
def key_metrics(p) -> dict:
    """Resumen numerico de una marcha (pies, CoM, ZMP, avance)."""
    N, T, z_c = p["N"], p["T"], p["z_c"]
    s = int(T / DT)                     # regimen: sin el primer ciclo
    com_hist, com_ref, Z = p["com_hist"], p["com_ref"], p["Z"]
    zmp = plip.implied_zmp(com_hist[:, :2], DT, z_c)
    ce = np.linalg.norm(com_hist[s:, :2] - com_ref[s:, :2], axis=1)
    ze = np.linalg.norm(zmp[s:] - Z[s:], axis=1)
    return {
        "pies": max(p["err_L"].max(), p["err_R"].max()) * 1000.0,
        "pies_med": max(p["err_L"].mean(), p["err_R"].mean()) * 1000.0,
        "com": float(ce.max()) * 1000.0,
        "com_med": float(ce.mean()) * 1000.0,
        "zmp": float(ze.max()) * 1000.0,
        "zmp_med": float(np.median(ze)) * 1000.0,
        "dentro": 100.0 * float(p["inside"].mean()),
        "avance": float(p["base_hist"][-1, 0]),
    }


def tabla(a: dict, b: dict, nom_a="QP ponderado", nom_b="HQP jerarquico") -> str:
    filas = [
        ("Error pies max [mm]", "pies", 1),
        ("Error pies medio [mm]", "pies_med", 1),
        ("Error CoM max [mm]", "com", 1),
        ("Error CoM medio [mm]", "com_med", 2),
        ("Error ZMP max [mm]", "zmp", 1),
        ("Error ZMP mediana [mm]", "zmp_med", 1),
        ("ZMP dentro [%]", "dentro", 0),
        ("Avance de la base [m]", "avance", 3),
    ]
    out = [f"  {'metrica':<24} {nom_a:>14} {nom_b:>14}"]
    out.append("  " + "-" * 54)
    for etiqueta, k, dec in filas:
        out.append(f"  {etiqueta:<24} {a[k]:>14.{dec}f} {b[k]:>14.{dec}f}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Marcha LIPM/ZMP con WBC jerarquico (HQP + espacio nulo)")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--cycles", type=float, default=6.0)
    ap.add_argument("--T", type=float, default=1.5, help="periodo del ciclo [s]")
    ap.add_argument("--step", type=float, default=0.08, help="largo de paso [m]")
    ap.add_argument("--height", type=float, default=0.04, help="altura de levante [m]")
    ap.add_argument("--w-com", type=float, default=1000.0)
    ap.add_argument("--k-com", type=float, default=30.0)
    ap.add_argument("--probe", action="store_true",
                    help="medir tambien la fuga de la tarea de pies (mas lento)")
    ap.add_argument("--order", default=",".join(phqp.ORDEN_DEFECTO),
                    help="orden de prioridad, de mas a menos: "
                         "com,pies,base,postura (por defecto) o p.ej. "
                         "pies,base,com,postura para ver la diferencia")
    ap.add_argument("--vs", action="store_true",
                    help="calcular tambien el QP ponderado y comparar metricas")
    ap.add_argument("--once", action="store_true",
                    help="reproducir una sola vez (por defecto repite en bucle)")
    args = ap.parse_args()
    order = tuple(x.strip() for x in args.order.split(",") if x.strip())

    print(f"Calculando la marcha con HQP (Pinocchio + proyeccion al espacio nulo).\n"
          f"  Prioridad (de mas a menos): {' > '.join(order)}")
    holder = {}

    def factory(model, data, dt):
        ctrl = phqp.HierarchicalQP(model, data, dt=dt, order=order)
        if args.probe:
            probed = phqp.PriorityProbe(ctrl, model, data)
            holder["probe"] = probed
            return probed
        holder["hqp"] = ctrl
        return ctrl

    p = swl.plan_walk(args.cycles, args.T, args.step, args.height,
                      args.w_com, args.k_com, wbc_factory=factory)
    swl.report(p)

    if "hqp" in holder:
        print(holder["hqp"].summary())
    if "probe" in holder:
        print(holder["probe"].summary())

    if args.vs:
        print("\nCalculando la misma marcha con el QP ponderado (para comparar)...")
        q = swl.plan_walk(args.cycles, args.T, args.step, args.height,
                          args.w_com, args.k_com, verbose=False)
        print()
        print(tabla(key_metrics(q), key_metrics(p)))

    if args.headless:
        return
    swl.replay(p, once=args.once)


if __name__ == "__main__":
    main()
