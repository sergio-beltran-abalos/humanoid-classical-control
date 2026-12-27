"""
Download the models (URDF and meshes) of Atom01, PI Plus and Hi from the repositories of their
manufacturers. The H1-2 is already in this repository.

They are not included here because they have another license or none is stated (see CREDITS.md). The
same commit of each repository is always used, the one tested with these scripts.

Usage:
    python descargar_modelos.py            # all three
    python descargar_modelos.py atom01     # only one: atom01, pi_plus or hi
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
# robot: (address, local folder, URDF file)
MODELOS = {
    "atom01": (ROBOPARTY, "atom01", "urdf/roboto_origin.urdf"),
    "pi_plus": (HIGHTORQUE + "pi_plus_24dof/", "pi_plus/robot_urdf/pi_plus_24dof",
                "urdf/pi_plus_24dof.urdf"),
    "hi": (HIGHTORQUE + "hi_25dof/", "hi/robot_urdf/hi_25dof", "urdf/hi_25dof.urdf"),
}


def bajar(url, destino):
    """Download a file if it does not exist yet."""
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
        texto = re.sub(r"<!--.*?-->", "", f.read(), flags=re.S)      # without the commented parts
    mallas = sorted({os.path.basename(m) for m in re.findall(r'filename\s*=\s*"([^"]+)"', texto)})
    with ThreadPoolExecutor(4) as grupo:
        list(grupo.map(lambda m: bajar(f"{base}meshes/{m}", os.path.join(carpeta, "meshes", m)),
                       mallas))
    print(f"{robot}: URDF and {len(mallas)} meshes in {os.path.relpath(carpeta, raiz)}")


if __name__ == "__main__":
    pedidos = sys.argv[1:] or list(MODELOS)
    for robot in pedidos:
        if robot not in MODELOS:
            sys.exit(f"Unknown robot '{robot}'. Options: {', '.join(MODELOS)}")
        descargar(robot)
