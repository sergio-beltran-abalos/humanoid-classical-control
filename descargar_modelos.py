"""
Descarga los modelos (URDF y mallas) de Atom01, PI Plus y Hi desde los repositorios de sus
fabricantes. El H1-2 ya viene en este repositorio.

No se incluyen aquí porque tienen otra licencia o no indican ninguna (ver CREDITS.md). Se usa
siempre el mismo commit de cada repositorio, el que se probó con estos scripts.

Uso:
    python descargar_modelos.py            # los tres
    python descargar_modelos.py atom01     # solo uno: atom01, pi_plus o hi
"""
import os
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

AQUI = os.path.dirname(os.path.abspath(__file__))
HIGHTORQUE = ("https://raw.githubusercontent.com/HighTorque-Robotics/HT_Robot_URDF/"
              "5675b9aa238d5c0431bd376f9fc708308c617d7b/")
ROBOPARTY = ("https://raw.githubusercontent.com/Roboparty/roboto_origin/"
             "d94afba45ef029c5f77a268751ee638cc64c84d0/modules/rpo_hardware/V2.0/"
             "roboto_origin_mechanic/03_URDF/")
# robot: (dirección, carpeta local, archivo URDF)
MODELOS = {
    "atom01": (ROBOPARTY, "atom01", "urdf/roboto_origin.urdf"),
    "pi_plus": (HIGHTORQUE + "pi_plus_24dof/", "pi_plus/robot_urdf/pi_plus_24dof",
                "urdf/pi_plus_24dof.urdf"),
    "hi": (HIGHTORQUE + "hi_25dof/", "hi/robot_urdf/hi_25dof", "urdf/hi_25dof.urdf"),
}


def bajar(url, destino):
    """Descarga un archivo si todavía no existe."""
    if os.path.exists(destino):
        return
    os.makedirs(os.path.dirname(destino), exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as r:
        datos = r.read()
    with open(destino + ".tmp", "wb") as f:
        f.write(datos)
    os.replace(destino + ".tmp", destino)


def descargar(robot, raiz=AQUI):
    base, carpeta, urdf = MODELOS[robot]
    carpeta = os.path.join(raiz, *carpeta.split("/"))
    bajar(base + urdf, os.path.join(carpeta, *urdf.split("/")))
    with open(os.path.join(carpeta, *urdf.split("/")), encoding="utf-8") as f:
        texto = re.sub(r"<!--.*?-->", "", f.read(), flags=re.S)      # sin las partes comentadas
    mallas = sorted({os.path.basename(m) for m in re.findall(r'filename\s*=\s*"([^"]+)"', texto)})
    with ThreadPoolExecutor(4) as grupo:
        list(grupo.map(lambda m: bajar(f"{base}meshes/{m}", os.path.join(carpeta, "meshes", m)),
                       mallas))
    print(f"{robot}: URDF y {len(mallas)} mallas en {os.path.relpath(carpeta, raiz)}")


if __name__ == "__main__":
    pedidos = sys.argv[1:] or list(MODELOS)
    for robot in pedidos:
        if robot not in MODELOS:
            sys.exit(f"No conozco '{robot}'. Opciones: {', '.join(MODELOS)}")
        descargar(robot)
