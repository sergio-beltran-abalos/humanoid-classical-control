"""
Gráficas de resultados con las métricas usadas en clase.

Métricas (nombres como en el notebook 06b-5 y las notas de las clases 06 y 07):
  error_CoM_xy   ||x_cm,xy - x_cm,xy,d||                      tarea CoM
  error_soporte  máximo error de posición de los pies de apoyo  tarea de soporte
  w_<tarea>      holgura óptima del HQP (incumplimiento de cada tarea; 0 = cumplida)
  lock_max       ||J_i dq - (de_i - w_i*)||: verificación de que dq respeta los
                 óptimos de los niveles superiores
  margen_CoM     distancia del CoM proyectado al borde del polígono de soporte
                 (> 0 dentro): criterio de balance estático
  margen_CoP     igual para el CoP medido con las fuerzas de contacto (clase 07):
                 si el CoP llega al borde, el pie empieza a rotar
  roll, pitch    orientación de la base
  joint_margin   mínima distancia a un límite articular; q_*_viol = violaciones
"""
import os

import numpy as np

COLORES = {"com": "tab:red", "com_des": "tab:green", "cop": "goldenrod",
           "soporte": "tab:blue", "pie_L": "tab:purple", "pie_R": "tab:cyan"}


def preparar_matplotlib(mostrar):
    import matplotlib
    if not mostrar:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "legend.fontsize": 8,
                         "axes.titlesize": 11})
    return plt


def sombrear_fases(ax, t, fases, etiquetas=False, descripciones=None):
    """Sombras alternadas por fase y (opcional) el número de fase arriba."""
    cambios = [0] + [i for i in range(1, len(t)) if fases[i] != fases[i - 1]] + [len(t) - 1]
    for j in range(len(cambios) - 1):
        a, b = t[cambios[j]], t[cambios[j + 1]]
        if j % 2:
            ax.axvspan(a, b, color="0.93", zorder=0)
        if etiquetas:
            ax.text((a + b) / 2, 1.02, str(j + 1), transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=8, color="0.3")
    return cambios


def filtrar(x, ventana=15):
    """Media móvil (centrada) para ver la tendencia de señales ruidosas como el CoP."""
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    k = np.ones(ventana) / ventana
    izq, der = ventana // 2, ventana - 1 - ventana // 2
    # En los extremos se repite el valor del borde (rellenar con ceros inventaría saltos)
    out = np.column_stack([np.convolve(np.pad(np.nan_to_num(c, nan=np.nanmean(c)),
                                              (izq, der), mode="edge"), k, mode="valid")
                           for c in x.T])
    return out.squeeze()


def rectangulo_cerrado(pts):
    pts = np.asarray(pts)
    return np.vstack([pts, pts[:1]])


def guardar(fig, carpeta, nombre):
    os.makedirs(carpeta, exist_ok=True)
    ruta = os.path.join(carpeta, nombre)
    fig.savefig(ruta, dpi=120, bbox_inches="tight")
    return ruta


# Apoyo: 0 = doble, 1 = simple sobre el pie izquierdo, 2 = simple sobre el pie derecho
COLOR_APOYO = {1: "#e4d4f4", 2: "#cfeff4"}
NOMBRE_APOYO = {0: "doble apoyo", 1: "apoyo simple (pie izq.)", 2: "apoyo simple (pie der.)"}


def sombrear_apoyo(ax, t, apoyo, etiquetas=False):
    """Sombrea los intervalos de apoyo simple; opcionalmente escribe 'paso k' arriba."""
    apoyo = np.asarray(apoyo)
    cambios = [0] + [i for i in range(1, len(t)) if apoyo[i] != apoyo[i - 1]] + [len(t) - 1]
    k = 0
    for j in range(len(cambios) - 1):
        a, b, tipo = t[cambios[j]], t[cambios[j + 1]], int(apoyo[cambios[j]])
        if tipo in COLOR_APOYO:
            ax.axvspan(a, b, color=COLOR_APOYO[tipo], zorder=0, lw=0)
            k += 1
            if etiquetas:
                ax.text((a + b) / 2, 1.02, f"paso {k}", transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom", fontsize=8, color="0.3")


def leyenda_apoyo(fig, y=0.005):
    from matplotlib.patches import Patch
    h = [Patch(facecolor="white", edgecolor="0.6", label=NOMBRE_APOYO[0])] + \
        [Patch(color=COLOR_APOYO[k], label=NOMBRE_APOYO[k]) for k in (1, 2)]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, y))


def zmp_lip(t, com, ventana=15, g=9.81):
    """
    ZMP estimado con el modelo de la clase 07 (dinámica centroidal sin variación del
    momento angular):  p_zmp = x_cm - z_cm / (z_cm'' + g) * x_cm''   (para x e y).
    La aceleración se obtiene derivando dos veces el CoM medido (filtrado).
    """
    com = np.asarray(com, float)
    dt = np.gradient(t)
    c = filtrar(com, ventana)
    acc = np.gradient(np.gradient(c, axis=0) / dt[:, None], axis=0) / dt[:, None]
    acc = filtrar(acc, ventana)
    return c[:, :2] - (c[:, 2:3] / (acc[:, 2:3] + g)) * acc[:, :2]
