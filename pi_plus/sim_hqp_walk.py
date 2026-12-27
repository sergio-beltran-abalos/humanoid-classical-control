"""LIPM/ZMP walk with the hierarchical control (HQP).

It uses the same planning as sim_walk_lipm.py; only the whole-body control changes.

Usage:
    python sim_hqp_walk.py                  # with window
    python sim_hqp_walk.py --headless       # metrics only
    python sim_hqp_walk.py --vs             # compare with the weighted QP
    python sim_hqp_walk.py --cycles 12
    python sim_hqp_walk.py --once           # play only once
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
    """Numeric summary of one walk (feet, CoM, ZMP, advance)."""
    N, T, z_c = p["N"], p["T"], p["z_c"]
    s = int(T / DT)                     # steady state: without the first cycle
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


def tabla(a: dict, b: dict, nom_a="weighted QP", nom_b="hierarchical HQP") -> str:
    filas = [
        ("Max feet error [mm]", "pies", 1),
        ("Mean feet error [mm]", "pies_med", 1),
        ("Max CoM error [mm]", "com", 1),
        ("Mean CoM error [mm]", "com_med", 2),
        ("Max ZMP error [mm]", "zmp", 1),
        ("Median ZMP error [mm]", "zmp_med", 1),
        ("ZMP inside [%]", "dentro", 0),
        ("Base advance [m]", "avance", 3),
    ]
    out = [f"  {'metric':<24} {nom_a:>14} {nom_b:>14}"]
    out.append("  " + "-" * 54)
    for etiqueta, k, dec in filas:
        out.append(f"  {etiqueta:<24} {a[k]:>14.{dec}f} {b[k]:>14.{dec}f}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(
        description="LIPM/ZMP walk with hierarchical WBC (HQP + null space)")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--cycles", type=float, default=6.0)
    ap.add_argument("--T", type=float, default=1.5, help="cycle period [s]")
    ap.add_argument("--step", type=float, default=0.08, help="step length [m]")
    ap.add_argument("--height", type=float, default=0.04, help="lift height [m]")
    ap.add_argument("--w-com", type=float, default=1000.0)
    ap.add_argument("--k-com", type=float, default=30.0)
    ap.add_argument("--probe", action="store_true",
                    help="also measure the leak of the feet task (slower)")
    ap.add_argument("--order", default=",".join(phqp.ORDEN_DEFECTO),
                    help="priority order, from highest to lowest: "
                         "com,pies,base,postura (default) or e.g. "
                         "pies,base,com,postura to see the difference")
    ap.add_argument("--vs", action="store_true",
                    help="also compute the weighted QP and compare the metrics")
    ap.add_argument("--once", action="store_true",
                    help="play only once (by default it repeats in a loop)")
    args = ap.parse_args()
    order = tuple(x.strip() for x in args.order.split(",") if x.strip())

    print(f"Computing the walk with the HQP (Pinocchio + null space projection).\n"
          f"  Priority (highest to lowest): {' > '.join(order)}")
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
        print("\nComputing the same walk with the weighted QP (to compare)...")
        q = swl.plan_walk(args.cycles, args.T, args.step, args.height,
                          args.w_com, args.k_com, verbose=False)
        print()
        print(tabla(key_metrics(q), key_metrics(p)))

    if args.headless:
        return
    swl.replay(p, once=args.once)


if __name__ == "__main__":
    main()
