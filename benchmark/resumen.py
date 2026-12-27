"""
Summarize the results of benchmark.py: Markdown table and success rate plot.

The interval is the 95 % Wilson interval: with few trials the rate is approximate and the interval
says by how much. To compare controllers it also counts the cases where, under the same condition,
one survives and the other does not.

Usage: python benchmark/resumen.py
"""
import argparse
import os

import numpy as np

from benchmark import AQUI, leer

GRUPOS = [
    ("Atom01 standing: random push, 7 to 15 N·s",
     [("empujones", "sin_dcm", "No DCM control"), ("empujones", "tobillo", "DCM, ankle only"),
      ("empujones", "paso", "DCM and capture step")]),
    ("Walking: initial yaw ±2° and friction 0.6 to 1.0",
     [("atom_marcha", None, "Atom01 (8 steps)"), ("h1_marcha", None, "H1-2 (10 steps)")])]
AZUL, TINTA, TINTA_2, REJILLA, FONDO = "#257de0", "#191919", "#666666", "#e6e6e6", "#ffffff"


def wilson(k, n, z=1.96):
    f = k / n
    centro = (f + z * z / (2 * n)) / (1 + z * z / n)
    medio = z * np.sqrt(f * (1 - f) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centro - medio), min(1.0, centro + medio)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default="resultados")
    carpeta = os.path.join(AQUI, ap.parse_args().salida)
    datos = {e: leer(os.path.join(carpeta, e + ".jsonl"))
             for e in ("empujones", "atom_marcha", "h1_marcha")}
    lineas, filas = ["# Robustness benchmark", ""], []
    for titulo, casos in GRUPOS:
        lineas += [f"## {titulo}", "", "| Controller | Successes | Rate | 95% interval | Aborted |",
                   "|---|---:|---:|---:|---:|"]
        grupo = []
        for e, modo, nombre in casos:
            r = [x for x in datos[e] if modo is None or x["modo"] == modo]
            if not r:
                continue
            k, n = sum(x["exito"] for x in r), len(r)
            lo, hi = wilson(k, n)
            ab = sum("error" in x for x in r)
            lineas.append(f"| {nombre} | {k}/{n} | {100*k/n:.0f}% | {100*lo:.0f} to {100*hi:.0f}% | {ab} |")
            grupo.append((nombre, k, n, lo, hi, {x["i"]: x["exito"] for x in r}))
        lineas.append("")
        for a in range(len(grupo)):
            for b in range(a + 1, len(grupo)):
                A, B = grupo[a], grupo[b]
                comunes = A[5].keys() & B[5].keys()
                if titulo.startswith("Walking") and "Atom01" in A[0]:
                    continue                                     # different robots: they are not compared
                lineas.append(f"- Same condition, only \"{A[0]}\" survives: "
                              f"{sum(A[5][i] and not B[5][i] for i in comunes)}; only \"{B[0]}\" survives: "
                              f"{sum(B[5][i] and not A[5][i] for i in comunes)}")
        lineas.append("")
        filas.append((titulo, grupo))
    lineas += ["Success = finishing the sequence without falling or aborting. Simulation only (PyBullet). "
               "Conditions and seed are in `benchmark.py`.", ""]
    with open(os.path.join(carpeta, "SUMMARY.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lineas))
    print("\n".join(lineas))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"]})
    fig, ejes = plt.subplots(len(filas), 1, figsize=(8.6, 5.4), sharex=True, facecolor=FONDO)
    for ax, (titulo, grupo) in zip(np.atleast_1d(ejes), filas):
        ax.set_facecolor(FONDO)
        for y, (nombre, k, n, lo, hi, _) in enumerate(grupo):
            ax.plot([100 * lo, 100 * hi], [y, y], color=AZUL, lw=2, alpha=0.45, solid_capstyle="round")
            ax.plot(100 * k / n, y, "o", ms=10, color=AZUL, mec=FONDO, mew=2, clip_on=False, zorder=3)
            ax.text(106, y, f"{k} of {n}", va="center", color=TINTA, fontsize=10.5)
        ax.set_yticks(range(len(grupo)), [g[0] for g in grupo], color=TINTA, fontsize=10.5)
        ax.set_ylim(len(grupo) - 0.4, -0.6)
        ax.set_xlim(0, 104)
        ax.set_xticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
        ax.tick_params(length=0, labelcolor=TINTA_2, axis="x")
        ax.tick_params(length=0, axis="y")
        ax.grid(axis="x", color=REJILLA, lw=1)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(titulo, loc="left", color=TINTA, fontsize=11.5, fontweight="semibold", pad=8)
    fig.text(0.015, 0.02, "Dot: trials finished without falling. Line: 95% confidence interval. "
                          "PyBullet simulation.", color=TINTA_2, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 0.93, 1), h_pad=2.2)
    fig.savefig(os.path.join(carpeta, "robustez.png"), dpi=170, facecolor=FONDO)


if __name__ == "__main__":
    main()
