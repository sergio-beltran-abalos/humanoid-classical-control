"""Dibuja la comparación de compare_qp_hqp.py (figs/qp_vs_hqp.npz -> .png).

Uso:
    python plot_qp_vs_hqp.py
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
NPZ = FIGS / "qp_vs_hqp.npz"
OUT = FIGS / "qp_vs_hqp.png"

C_QP = "#d62728"     # rojo  -> QP ponderado
C_HQ = "#1f77b4"     # azul  -> HQP jerarquico
# El HQP va a trazos para que se vea cuando las dos curvas coinciden (que es
# justo lo que se quiere comprobar).
EST_QP = dict(color=C_QP, lw=1.6, ls="-")
EST_HQ = dict(color=C_HQ, lw=1.6, ls="--")


def main() -> None:
    d = np.load(NPZ)
    t, s = d["t"], int(d["s"])

    fig, ax = plt.subplots(2, 3, figsize=(16.5, 8.5))
    fig.suptitle("PI Plus — marcha LIPM/ZMP:  QP ponderado (rojo)  vs  "
                 "HQP jerarquico + espacio nulo (azul)", fontsize=13)

    def sombra(a):
        """Marca el primer ciclo: no cuenta como regimen permanente."""
        a.axvspan(0, t[s], color="0.85", zorder=0)
        a.grid(alpha=0.3)

    # 1) Error de pies -------------------------------------------------------
    a = ax[0, 0]
    a.plot(t, d["feet_qp"], label="QP ponderado", **EST_QP)
    a.plot(t, d["feet_hq"], label="HQP", **EST_HQ)
    a.set_title("Error de pies (max de L y R)")
    a.set_ylabel("mm")
    sombra(a)
    a.legend(fontsize=8)

    # 2) Error de CoM --------------------------------------------------------
    a = ax[0, 1]
    a.plot(t, d["com_qp"], **EST_QP)
    a.plot(t, d["com_hq"], **EST_HQ)
    a.set_title("Error de CoM (x,y) vs LIPM")
    a.set_ylabel("mm")
    sombra(a)

    # 3) Error de ZMP --------------------------------------------------------
    a = ax[0, 2]
    a.plot(t, d["zmp_qp"], **EST_QP)
    a.plot(t, d["zmp_hq"], **EST_HQ)
    a.set_title("Error de ZMP implicito vs el de referencia")
    a.set_ylabel("mm")
    sombra(a)

    # 4) fuga de la tarea de mas prioridad -----------------------------------
    a = ax[1, 0]
    a.plot(t, d["leak_qp"], label="QP ponderado (tira de los pies)", **EST_QP)
    a.plot(t, d["leak_hq"], label="HQP (jerarquia exacta)", **EST_HQ)
    a.set_title("Fuga de la tarea de pies:  ||Jc v - k e||")
    a.set_ylabel("mm/s")
    a.set_xlabel("t [s]")
    sombra(a)
    a.legend(fontsize=8)

    # 5) Resumen en barras ---------------------------------------------------
    a = ax[1, 1]
    etiquetas = ["pies max", "CoM max", "ZMP mediana"]
    x = np.arange(len(etiquetas))
    bar = d["bar"]
    b1 = a.bar(x - 0.2, bar[0], 0.4, color=C_QP, label="QP ponderado")
    b2 = a.bar(x + 0.2, bar[1], 0.4, color=C_HQ, label="HQP")
    a.bar_label(b1, fmt="%.2f", fontsize=7)
    a.bar_label(b2, fmt="%.2f", fontsize=7)
    a.set_xticks(x, etiquetas, fontsize=9)
    a.set_ylabel("mm")
    a.set_title(f"Resumen (regimen).  ZMP dentro del poligono: "
                f"QP {d['inside'][0]:.0f}%  vs  HQP {d['inside'][1]:.0f}%")
    a.grid(alpha=0.3, axis="y")
    a.legend(fontsize=8)

    # 6) Tabla --------------------------------------------------------------
    a = ax[1, 2]
    a.axis("off")
    a.text(0.0, 0.98, "\n".join(str(d["texto"]).splitlines()),
           family="monospace", fontsize=8.6, va="top")

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT, dpi=130)
    print(f"Grafico guardado en {OUT}")


if __name__ == "__main__":
    main()
