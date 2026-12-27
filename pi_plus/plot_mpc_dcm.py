"""Dibuja la comparación de compare_mpc_dcm.py (figs/mpc_vs_dcm.npz -> .png).

Uso:
    python plot_mpc_dcm.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import proxsuite  # noqa: F401  (cargar antes de matplotlib)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
FIGS = HERE / "figs"
NPZ = FIGS / "mpc_vs_dcm.npz"
OUT = FIGS / "mpc_vs_dcm.png"

EST = {
    "ff": dict(color="#7f7f7f", lw=1.5, ls=":", label="lazo abierto (analitico)"),
    "mpc": dict(color="#ff7f0e", lw=1.5, ls="--", label="MPC (ZMP feedback)"),
    "cp": dict(color="#2ca02c", lw=1.8, ls="-", label="MPC + capture point"),
}


def main() -> None:
    d = np.load(NPZ)
    t = d["t"]
    k_push = int(d["k_push"])
    t_push = t[k_push]
    v_push = float(d["push"][0])

    fig, ax = plt.subplots(2, 3, figsize=(16.5, 8.5))
    fig.suptitle(f"PI Plus — empujon de {v_push:+.2f} m/s al CoM en t={t_push:.2f} s: "
                 f"patron analitico vs MPC vs MPC + capture point", fontsize=13)

    def marca(a):
        a.axvline(t_push, color="k", lw=1.0, alpha=0.6)
        a.axvspan(0, t_push, color="0.93", zorder=0)
        a.grid(alpha=0.3)

    # 1) Desvio del CoM en la direccion del empujon --------------------------
    a = ax[0, 0]
    for c in ("ff", "mpc", "cp"):
        a.plot(t, d[f"dev_x_{c}"], **EST[c])
    marca(a)
    a.set_title("Desvio del CoM en x respecto a la marcha nominal")
    a.set_ylabel("mm")
    a.set_xlabel("t [s]")
    a.legend(fontsize=8)

    # 2) Norma del desvio (escala log: el lazo abierto diverge) --------------
    a = ax[0, 1]
    for c in ("ff", "mpc", "cp"):
        a.semilogy(t, np.maximum(d[f"dev_n_{c}"], 1e-3), **EST[c])
    marca(a)
    a.set_title("Norma del desvio del CoM (log)")
    a.set_ylabel("mm")
    a.set_xlabel("t [s]")

    # 3) ZMP planificado contra los limites del apoyo ------------------------
    a = ax[0, 2]
    a.fill_between(t, d["box_lo_nom"], d["box_hi_nom"], color="0.75", alpha=0.7,
                   label="apoyo nominal (caja)")
    a.fill_between(t, d["box_lo_cp"], d["box_hi_cp"], color="#2ca02c", alpha=0.18,
                   label="apoyo con capture point")
    a.plot(t, d["zmp_x_nom"], color="#1f77b4", lw=1.2, label="ZMP analitico")
    a.plot(t, d["zmp_x_mpc"], **EST["mpc"])
    a.plot(t, d["zmp_x_cp"], **EST["cp"])
    marca(a)
    a.set_title("ZMP planificado vs poligono de apoyo en x")
    a.set_ylabel("m")
    a.set_xlabel("t [s]")
    a.legend(fontsize=7)

    # 4) Pies: el paso largo del capture point ------------------------------
    a = ax[1, 0]
    a.plot(t, d["PLx_nom"], color="0.6", lw=1.2, label="pie izq. nominal")
    a.plot(t, d["PRx_nom"], color="0.35", lw=1.2, label="pie der. nominal")
    a.plot(t, d["PLx_cp"], color="#2ca02c", lw=1.4, ls="-", label="pie izq. con CP")
    a.plot(t, d["PRx_cp"], color="#17becf", lw=1.4, ls="-", label="pie der. con CP")
    marca(a)
    a.set_title("Pisadas: el capture point alarga el paso")
    a.set_ylabel("x [m]")
    a.set_xlabel("t [s]")
    a.legend(fontsize=7)

    # 5) Barras: ZMP implicito dentro del poligono --------------------------
    a = ax[1, 1]
    nombres = ["lazo\nabierto", "MPC", "MPC +\ncapture point"]
    met = d["met"]
    claves = [str(x) for x in d["met_names"]]
    dentro = met[:, claves.index("zmp_dentro")]
    b = a.bar(nombres, dentro, color=[EST[c]["color"] for c in ("ff", "mpc", "cp")])
    a.bar_label(b, fmt="%.0f%%", fontsize=9)
    a.set_ylim(0, 112)
    a.set_title("Tiempo con el ZMP implicito DENTRO del apoyo\n(= el robot no se cae)")
    a.set_ylabel("%")
    a.grid(alpha=0.3, axis="y")

    # 6) Resumen de magnitudes ----------------------------------------------
    a = ax[1, 2]
    a.axis("off")
    pasos = [("desvio_max", "desvio CoM max [mm]"),
             ("desvio_fin", "desvio CoM final [mm]"),
             ("zmp_fuera", "ZMP fuera del pie [mm]"),
             ("sat", "ZMP saturado [%]"),
             ("adj_max", "paso alargado [mm]")]
    lineas = [f"empujon: {v_push:+.2f} m/s en t={t_push:.2f} s", ""]
    for i, etq_larga in enumerate(("lazo abierto", "MPC", "MPC + capture point")):
        lineas.append(f"{etq_larga}:")
        for clave, etq in pasos:
            lineas.append(f"   {etq:<24}{met[i, claves.index(clave)]:10.1f}")
        lineas.append("")
    a.text(0.0, 0.98, "\n".join(lineas), family="monospace", fontsize=9.0, va="top")

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT, dpi=130)
    print(f"Grafico guardado en {OUT}")


if __name__ == "__main__":
    main()
