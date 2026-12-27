"""
Result plots with the metrics used in class.

Metrics (names as in notebook 06b-5 and the notes of classes 06 and 07):
  error_CoM_xy   ||x_cm,xy - x_cm,xy,d||                      CoM task
  error_soporte  maximum position error of the stance feet      support task
  w_<task>       optimal HQP slack (how far each task is from its goal; 0 = achieved)
  lock_max       ||J_i dq - (de_i - w_i*)||: check that dq respects the optima of the
                 higher levels
  margen_CoM     distance from the projected CoM to the edge of the support polygon
                 (> 0 inside): static balance criterion
  margen_CoP     same for the CoP measured with the contact forces (class 07):
                 if the CoP reaches the edge, the foot starts to rotate
  roll, pitch    base orientation
  joint_margin   minimum distance to a joint limit; q_*_viol = violations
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
    """Alternating shading per phase and (optional) the phase number on top."""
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
    """Centered moving average to see the trend of noisy signals such as the CoP."""
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    k = np.ones(ventana) / ventana
    izq, der = ventana // 2, ventana - 1 - ventana // 2
    # The edge value is repeated at both ends (padding with zeros would create jumps)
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


# Support: 0 = double, 1 = single on the left foot, 2 = single on the right foot
COLOR_APOYO = {1: "#e4d4f4", 2: "#cfeff4"}
NOMBRE_APOYO = {0: "double support", 1: "single support (left foot)", 2: "single support (right foot)"}


def sombrear_apoyo(ax, t, apoyo, etiquetas=False):
    """Shade the single support intervals; optionally write 'step k' on top."""
    apoyo = np.asarray(apoyo)
    cambios = [0] + [i for i in range(1, len(t)) if apoyo[i] != apoyo[i - 1]] + [len(t) - 1]
    k = 0
    for j in range(len(cambios) - 1):
        a, b, tipo = t[cambios[j]], t[cambios[j + 1]], int(apoyo[cambios[j]])
        if tipo in COLOR_APOYO:
            ax.axvspan(a, b, color=COLOR_APOYO[tipo], zorder=0, lw=0)
            k += 1
            if etiquetas:
                ax.text((a + b) / 2, 1.02, f"step {k}", transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom", fontsize=8, color="0.3")


def leyenda_apoyo(fig, y=0.005):
    from matplotlib.patches import Patch
    h = [Patch(facecolor="white", edgecolor="0.6", label=NOMBRE_APOYO[0])] + \
        [Patch(color=COLOR_APOYO[k], label=NOMBRE_APOYO[k]) for k in (1, 2)]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, y))


def zmp_lip(t, com, ventana=15, g=9.81):
    """
    ZMP estimated with the class 07 model (centroidal dynamics with constant angular
    momentum):  p_zmp = x_cm - z_cm / (z_cm'' + g) * x_cm''   (for x and y).
    The acceleration is the second derivative of the measured CoM (filtered).
    """
    com = np.asarray(com, float)
    dt = np.gradient(t)
    c = filtrar(com, ventana)
    acc = np.gradient(np.gradient(c, axis=0) / dt[:, None], axis=0) / dt[:, None]
    acc = filtrar(acc, ventana)
    return c[:, :2] - (c[:, 2:3] / (acc[:, 2:3] + g)) * acc[:, :2]
