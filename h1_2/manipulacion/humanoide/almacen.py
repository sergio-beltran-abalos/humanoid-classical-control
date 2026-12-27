"""
Industrial scene for the H1-2: two tables and a box in PyBullet.

Transfer station: the box is on a table in front of the robot (pickup table) and must be
left on another table to its right (delivery table). The tables are static bodies (mass 0);
the box is a dynamic body held only by the friction between the palms and its side faces.

Each table is a thin board on a pedestal at its back, which leaves free space under the
front edge for the knees when squatting.
"""

import numpy as np
import pybullet as p

# Box: a (x, depth), b (y, width between palms), c (z, height) [m]
DIMS_CAJA = (0.24, 0.30, 0.20)
MASA_CAJA = 3.0
FRICCION_CAJA = 0.8  # cardboard; Bullet multiplies the coefficients of both bodies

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
    Table whose front edge (the closest to the robot) is `borde_delantero` m away from the point
    `origen` (xy) in the direction `yaw`. Returns the body ids (board, pedestal).
    """
    R = _rz(yaw)
    o = np.r_[np.asarray(origen, float)[:2], 0.0]
    c_tabla = o + R @ [borde_delantero + FONDO_MESA / 2, 0, 0]
    c_tabla[2] = altura - ESPESOR_TABLA / 2
    tabla = _bloque(client, c_tabla, (FONDO_MESA, ANCHO_MESA, ESPESOR_TABLA), yaw, color)
    # Pedestal under the rear half of the board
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
    """Dynamic box (cardboard) with its center at `centro`."""
    caja = _bloque(
        client, centro, dims, yaw, (0.85, 0.65, 0.35, 1), masa=masa, friccion=FRICCION_CAJA
    )
    p.changeDynamics(caja, -1, spinningFriction=0.01, rollingFriction=0.0, physicsClientId=client)
    return caja


def pose_caja(client, caja):
    """(position, rotation matrix) of the box in the world."""
    pos, quat = p.getBasePositionAndOrientation(caja, physicsClientId=client)
    return np.asarray(pos), np.reshape(p.getMatrixFromQuaternion(quat), (3, 3))


ESPESOR_FAJA = 0.05  # belt (static body) [m]
ALTO_BASTIDOR = 0.12  # frame under the belt; free space below it (feet, knees)


def fuerzas_palmas(client, robot_id, caja, link_ids):
    """
    Total normal force [N] and number of contact points between each hand and the box.
    link_ids = {"L": [ids of the hand links], "R": [...]}.
    Returns {"L": (fn, n), "R": (fn, n)}.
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
