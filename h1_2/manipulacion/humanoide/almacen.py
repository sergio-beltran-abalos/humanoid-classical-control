"""
Escena industrial para el H1-2: dos mesas y una caja en PyBullet.

Estación de transferencia: la caja llega en una mesa frente al robot (mesa de
recogida) y debe dejarse en otra mesa a su derecha, más alta (mesa de entrega).
Las mesas son cuerpos estáticos (masa 0); la caja es un cuerpo dinámico que solo
se sostiene por la fricción entre las palmas y sus caras laterales.

Cada mesa es una tabla delgada apoyada en un pedestal en su parte de atrás, así
queda espacio libre debajo del borde delantero para las rodillas al agacharse.
"""

import numpy as np
import pybullet as p

# Caja: a (x, fondo), b (y, ancho entre palmas), c (z, alto) [m]
DIMS_CAJA = (0.24, 0.30, 0.20)
MASA_CAJA = 3.0
FRICCION_CAJA = 0.8  # cartón; Bullet multiplica los coeficientes de los dos cuerpos

ESPESOR_TABLA = 0.04
FONDO_MESA, ANCHO_MESA = 0.36, 0.60


def _rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _bloque(client, centro, dims, yaw, color, masa=0.0, friccion=0.8):
    medio = (np.asarray(dims) / 2).tolist()
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=medio, physicsClientId=client)
    vis = p.createVisualShape(
        p.GEOM_BOX, halfExtents=medio, rgbaColor=color, physicsClientId=client
    )
    quat = p.getQuaternionFromEuler([0, 0, yaw])
    bid = p.createMultiBody(masa, col, vis, list(centro), quat, physicsClientId=client)
    p.changeDynamics(bid, -1, lateralFriction=friccion, physicsClientId=client)
    return bid


def crear_mesa(
    client, borde_delantero, altura, yaw, color=(0.55, 0.38, 0.22, 1), origen=(0.0, 0.0)
):
    """
    Mesa cuyo borde delantero (el más cercano al robot) está a `borde_delantero` m del
    punto `origen` (xy) en la dirección `yaw`. Devuelve los ids de los cuerpos (tabla,
    pedestal).
    """
    R = _rz(yaw)
    o = np.r_[np.asarray(origen, float)[:2], 0.0]
    c_tabla = o + R @ [borde_delantero + FONDO_MESA / 2, 0, 0]
    c_tabla[2] = altura - ESPESOR_TABLA / 2
    tabla = _bloque(client, c_tabla, (FONDO_MESA, ANCHO_MESA, ESPESOR_TABLA), yaw, color)
    # Pedestal bajo la mitad trasera de la tabla
    alto_ped = altura - ESPESOR_TABLA
    c_ped = o + R @ [borde_delantero + 0.75 * FONDO_MESA, 0, 0]
    c_ped[2] = alto_ped / 2
    pedestal = _bloque(
        client,
        c_ped,
        (FONDO_MESA / 2, ANCHO_MESA * 0.8, alto_ped),
        yaw,
        [0.8 * x for x in color[:3]] + [1],
    )
    return tabla, pedestal


def crear_caja(client, centro, yaw=0.0, dims=DIMS_CAJA, masa=MASA_CAJA):
    """Caja dinámica (cartón) con su centro en `centro`."""
    caja = _bloque(
        client, centro, dims, yaw, (0.85, 0.65, 0.35, 1), masa=masa, friccion=FRICCION_CAJA
    )
    p.changeDynamics(caja, -1, spinningFriction=0.01, rollingFriction=0.0, physicsClientId=client)
    return caja


def pose_caja(client, caja):
    """(posición, matriz de rotación) de la caja en el mundo."""
    pos, quat = p.getBasePositionAndOrientation(caja, physicsClientId=client)
    return np.asarray(pos), np.reshape(p.getMatrixFromQuaternion(quat), (3, 3))


ESPESOR_FAJA = 0.05  # banda (cuerpo estático) [m]
ALTO_BASTIDOR = 0.12  # bastidor bajo la banda; debajo queda libre (pies, rodillas)


def fuerzas_palmas(client, robot_id, caja, link_ids):
    """
    Fuerza normal total [N] y número de puntos de contacto entre cada mano y la caja.
    link_ids = {"L": [ids de los eslabones de la mano], "R": [...]}.
    Devuelve {"L": (fn, n), "R": (fn, n)}.
    """
    res = {}
    for lado, ids in link_ids.items():
        pts = [
            c
            for lid in ids
            for c in p.getContactPoints(
                bodyA=robot_id, bodyB=caja, linkIndexA=lid, physicsClientId=client
            )
        ]
        res[lado] = (float(sum(c[9] for c in pts)), len(pts))
    return res
