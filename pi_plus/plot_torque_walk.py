"""Gráficas de la caminata por torque.

Lee los datos que guarda
    python sim_torque_walk.py --headless --dump figs/torque_walk.npz
y dibuja el error del CoM, la fuerza vertical en los pies, el CoP medido y el
planificado, el uso de la fricción, los torques y el movimiento de la base.

Uso:
    python plot_torque_walk.py [datos.npz] [salida.png]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import proxsuite  # noqa: F401  (carga una DLL que matplotlib/Pillow necesitan
                  #             para escribir PNG en este entorno)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    npz = sys.argv[1] if len(sys.argv) > 1 else "figs/torque_walk.npz"
    out = sys.argv[2] if len(sys.argv) > 2 else "figs/torque_walk.png"

    # Si no hay datos, los genera: lanzar el sim es otro proceso, asi que no
    # choca con matplotlib.  Asi este script se puede correr solo.
    if not Path(npz).exists():
        import subprocess
        from pathlib import Path as _P

        sim = _P(__file__).resolve().parent / "sim_torque_walk.py"
        print(f"No hay {npz}: generando los datos con {sim.name} --headless...")
        subprocess.run([sys.executable, str(sim), "--headless", "--dump", npz],
                       check=True, cwd=sim.parent)

    d = np.load(npz)
    t = d["t"]
    dt = float(d["dt"])
    peso = float(d["peso"])
    fig, ax = plt.subplots(3, 2, figsize=(13.5, 11), constrained_layout=True)
    fig.suptitle("Caminata del PI Plus por torque "
                 "(base flotante)", fontsize=13)

    # ---- 1) error de seguimiento del CoM ----------------------------------
    a = ax[0, 0]
    a.plot(t, d["ex"], lw=1.2, label="x")
    a.plot(t, d["ey"], lw=1.2, label="y")
    a.plot(t, d["ez"], lw=1.0, alpha=0.8, label="z")
    a.plot(t, d["ecom"], lw=1.8, color="k",
           label="|error| en x,y  (el que decide el equilibrio)")
    a.axhspan(-10, 10, color="tab:green", alpha=0.12, lw=0)
    a.axhline(0, color="k", lw=0.6)
    a.set_title(f"1) Error de seguimiento del CoM\n"
                f"x,y: medio {d['ecom'].mean():.1f} mm, max {d['ecom'].max():.1f} mm"
                f"  |  con z: max {d['ecom3'].max():.1f} mm")
    a.set_xlabel("tiempo [s]")
    a.set_ylabel("real - plan [mm]")
    a.legend(ncol=2, fontsize=8)
    a.grid(alpha=0.3)

    # ---- 2) fuerza vertical ------------------------------------------------
    a = ax[0, 1]
    a.plot(t, d["fz"], lw=1.0, color="tab:blue", label="medida (PyBullet)")
    a.plot(t, d["fzq"], lw=1.0, color="tab:orange", alpha=0.8,
           label="la que pide el QP")
    fz4 = np.convolve(np.nan_to_num(d["fz"]), np.ones(4) / 4.0, mode="same")
    a.plot(t, fz4, lw=1.6, color="tab:green", alpha=0.9,
           label="medida, media de 17 ms")
    a.axhline(100, color="k", lw=1.2, ls="--", label="100% = el peso")
    a.set_title(f"2) Fuerza vertical sobre los pies  "
                f"(media {d['fz'].mean():.1f}% del peso)\n"
                f"el pico de 1 paso es rigidez del contacto; "
                f"el QP pide <= {np.nanmax(d['fzq']):.0f}%")
    a.set_xlabel("tiempo [s]")
    a.set_ylabel("Fz [% del peso]")
    a.set_ylim(0, min(800, max(400, np.nanpercentile(d["fz"], 99.9) * 1.2)))
    a.legend(fontsize=8)
    a.grid(alpha=0.3)

    # ---- 3) CoP ------------------------------------------------------------
    a = ax[1, 0]
    a.plot(t, d["copx"], lw=1.0, color="tab:blue", label="medido")
    a.plot(t, d["qcopx"], lw=1.0, color="tab:orange", alpha=0.85,
           label="del QP")
    a.plot(t, d["PL"][:, 0], lw=0.8, color="0.6", ls=":", label="pie izq (x)")
    a.set_title("3) CoP en x: medido vs QP vs la huella del pie")
    a.set_xlabel("tiempo [s]")
    a.set_ylabel("x [mm]")
    a.legend(fontsize=8, ncol=3)
    a.grid(alpha=0.3)

    a = ax[1, 1]
    a.plot(t, d["copy"], lw=1.0, color="tab:blue", label="medido")
    a.plot(t, d["qcppy"], lw=1.0, color="tab:orange", alpha=0.85,
           label="del QP")
    # limites de la huella de cada pie (y) cuando esta en apoyo
    for pie, col in (("PL", "tab:red"), ("PR", "tab:purple")):
        a.plot(t, d[pie][:, 1], lw=0.8, color=col, ls=":",
               label=f"{pie} (y)")
    a.set_title("3b) CoP en y: el que decide el vuelco lateral")
    a.set_xlabel("tiempo [s]")
    a.set_ylabel("y [mm]")
    a.legend(fontsize=8, ncol=4)
    a.grid(alpha=0.3)

    # ---- 4) friccion -------------------------------------------------------
    a = ax[2, 0]
    a.plot(t, d["mu"], lw=1.0, color="tab:red")
    a.axhline(1.0, color="k", lw=1.2, ls="--", label="desliza (margen 1)")
    a.set_title(f"4) Margen de friccion |Ft|/(mu*Fz)  "
                f"(max {np.nanmax(d['mu']):.3f})")
    a.set_xlabel("tiempo [s]")
    a.set_ylabel("margen (1 = al limite)")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)

    # ---- 5) par ------------------------------------------------------------
    a = ax[2, 1]
    tl = float(d["tl"].max())
    a.plot(t, d["tau"], lw=1.2, color="tab:blue",
           label="|par| max de los 24 joints")
    a.axhline(tl, color="tab:red", lw=1.2, ls="--",
              label=f"limite del URDF ({tl:.0f} N*m)")
    # el joint mas cargado de toda la corrida
    ta = np.abs(d["tau_all"])
    ij = np.unravel_index(int(np.argmax(ta)), ta.shape)
    nm = str(d["names"][ij[1]])
    a.annotate(f"el mayor: {nm}\n{ta[ij]:.1f} N*m en t={t[ij[0]]:.2f} s "
               f"({100 * ta[ij] / tl:.0f}% del limite)",
               xy=(t[ij[0]], ta[ij]), xytext=(0.30, 0.42),
               textcoords="axes fraction", fontsize=8.5,
               bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.6",
                         alpha=0.9),
               arrowprops=dict(arrowstyle="->", lw=0.9))
    a.set_title(f"5) Par de los joints  (max {d['tau'].max():.2f} N*m, "
                f"medio {d['tau'].mean():.2f})")
    a.set_xlabel("tiempo [s]")
    a.set_ylabel("|par| [N*m]")
    a.set_ylim(0, tl * 1.3)
    a.legend(fontsize=8, loc="upper right")
    a.grid(alpha=0.3)

    fig.savefig(out, dpi=130)
    plt.close(fig)

    # ---------------------------------------------------------------------
    # El resumen numerico de la misma corrida, al lado del PNG.
    # ---------------------------------------------------------------------
    print(f"Tablero guardado en: {out}")
    print(f"  error de CoM x,y: {d['ecom'].mean():6.2f} mm medio / "
          f"{d['ecom'].max():6.2f} mm max   (con z: {d['ecom3'].max():.2f} max)")
    print(f"  pie izq/der    : {d['efootL'].max():6.2f} mm / "
          f"{d['efootR'].max():6.2f} mm (max)")
    print(f"  Fz sobre el pie: {d['fz'].mean():6.1f}% del peso medio  "
          f"({d['fz'].max():.0f}% de pico en 1 paso)")
    ok = d["cop_ok"] & np.isfinite(d["qcopx"])
    print(f"  CoP dentro     : {100 * d['cop_in'][ok].mean():5.0f}% de los "
          f"instantes medibles")
    dcop = np.hypot(d["copx"] - d["qcopx"], d["copy"] - d["qcppy"])[ok]
    print(f"  |CoP QP - real|: {np.median(dcop):6.1f} mm mediana / "
          f"{dcop.max():6.1f} mm max")
    print(f"  friccion       : {np.nanmax(d['mu']):6.3f} max (1 = desliza)")
    print(f"  par            : {d['tau'].max():6.2f} de {tl:.0f} N*m")
    print(f"  altura de base : {d['base'][:, 2].min():6.1f} .. "
          f"{d['base'][:, 2].max():.1f} mm")
    print(f"  avance base x  : {d['base'][-1, 0] - d['base'][0, 0]:+6.1f} mm")
    if int(d["nbad"]):
        print(f"  Aviso: {int(d['nbad'])} paso(s) con el QP infactible")


if __name__ == "__main__":
    main()
