"""Marcha generada por MPC, con ajuste de pisadas por capture point.

    pisadas -> región de apoyo -> MPC -> CoM -> control de cuerpo completo

Es una simulación cinemática: el movimiento se calcula y luego se reproduce.

Uso:
    python sim_mpc_walk.py                               # marcha sin empujón
    python sim_mpc_walk.py --headless
    python sim_mpc_walk.py --push 0.25 --push-t 2.2      # el ZMP se satura
    python sim_mpc_walk.py --push 0.25 --adjust          # se recupera con el paso
    python sim_mpc_walk.py --push 0.25 --ff              # lazo abierto
"""

from __future__ import annotations

import argparse


import pi_plus_mpc as pmpc
import sim_walk_lipm as swl

DT = swl.DT


def main() -> None:
    ap = argparse.ArgumentParser(description="Marcha del PI Plus con MPC")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--cycles", type=float, default=6.0)
    ap.add_argument("--T", type=float, default=1.5, help="periodo del ciclo [s]")
    ap.add_argument("--step", type=float, default=0.08, help="largo de paso [m]")
    ap.add_argument("--height", type=float, default=0.04, help="altura de levante [m]")
    ap.add_argument("--w-com", type=float, default=1000.0)
    ap.add_argument("--k-com", type=float, default=30.0)
    ap.add_argument("--once", action="store_true")
    # --- MPC ---
    ap.add_argument("--horizon", type=int, default=32, help="pasos de MPC [0.05 s]")
    ap.add_argument("--n-sub", type=int, default=12, help="pasos de control por MPC")
    ap.add_argument("--margin", type=float, default=0.02, help="margen del poligono [m]")
    ap.add_argument("--w-rate", type=float, default=100.0, help="suavidad del ZMP")
    ap.add_argument("--w-zmp", type=float, default=10000.0,
                    help="peso de seguir el ZMP de referencia (nominal)")
    # --- perturbacion y recuperacion ---
    ap.add_argument("--push", type=float, default=0.0,
                    help="empujon hacia delante [m/s] (0 = marcha nominal)")
    ap.add_argument("--push-t", type=float, default=2.2, help="instante del empujon [s]")
    ap.add_argument("--adjust", action="store_true",
                    help="ajustar los pasos con el capture point")
    ap.add_argument("--ff", action="store_true",
                    help="lazo abierto (patron analitico sin feedback): el caso malo")
    ap.add_argument("--k-adj", type=float, default=1.0, help="ganancia del ajuste")
    ap.add_argument("--adj-max", type=float, default=0.25, help="tope del ajuste en x [m]")
    ap.add_argument("--adj-max-y", type=float, default=0.05, help="tope en y [m]")
    ap.add_argument("--freeze", type=float, default=0.6,
                    help="fraccion del vuelo tras la cual ya no se corrige el paso")
    args = ap.parse_args()

    push = None if args.push == 0.0 else (args.push, args.push_t)
    adjust = ({"k": args.k_adj, "max": args.adj_max, "max_y": args.adj_max_y,
               "freeze": args.freeze} if args.adjust else False)

    print("Calculando la marcha con MPC (Pinocchio + ProxQP)...")
    if push is not None:
        print(f"  Empujon: {push[0]:+.2f} m/s en t={push[1]:.2f} s"
              f"  |  ajuste de pasos: {'SI' if args.adjust else 'NO'}")
    p = swl.plan_walk(args.cycles, args.T, args.step, args.height,
                      args.w_com, args.k_com,
                      com_planner=pmpc.make_hook(
                          push=push, adjust=adjust, ff=args.ff,
                          n_sub=args.n_sub, horizon=args.horizon,
                          margin=args.margin, w_rate=args.w_rate,
                          w_zmp=args.w_zmp))
    swl.report(p)

    if args.headless:
        return
    swl.replay(p, once=args.once)


if __name__ == "__main__":
    main()
