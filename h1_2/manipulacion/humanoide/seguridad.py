"""Comprobaciones del agarre y del apoyo de la caja, y ejecución con guardado si algo falla."""

import sys
import traceback
from pathlib import Path
import pybullet as p
import numpy as np
from .config import CARPETA_PROYECTO
from .metricas import guardar_evaluacion, guardar_npz_atomico


def confirmar_agarre(client, robot_id, caja, ids_mano, masa, mu):
    from .almacen import fuerzas_palmas

    fuerzas = fuerzas_palmas(client, robot_id, caja, ids_mano)
    normales = [fuerzas[f][0] for f in 'LR']
    if min(normales) <= 0 or mu * sum(normales) < 1.05 * masa * 9.81:
        raise RuntimeError(
            'Agarre no confirmado: faltan contactos bilaterales o '
            'capacidad de fricción estática (margen 5%)'
        )
    return fuerzas


def confirmar_apoyo_caja(client, caja, superficie):
    pts = p.getContactPoints(bodyA=caja, bodyB=superficie, physicsClientId=client)
    masa = p.getDynamicsInfo(caja, -1, physicsClientId=client)[0]
    if sum(max(ct[9], 0.0) for ct in pts) < 0.5 * masa * 9.81:
        raise RuntimeError('No se suelta la caja: no se observa contacto con el destino')


def ejecutar(main):
    """Ejecuta la prueba. Si falla, guarda los datos registrados y devuelve 1."""
    from .robot import Robot

    try:
        resultado = main()
        return 0 if resultado is None else int(resultado)
    except Exception as exc:
        carpeta = Path(CARPETA_PROYECTO) / 'resultados'
        carpeta.mkdir(exist_ok=True)
        sufijo = sys.argv[sys.argv.index('--sufijo') + 1] if '--sufijo' in sys.argv else ''
        sufijo = ''.join(c for c in sufijo if c.isalnum() or c in '_-')
        nombre = Path(sys.argv[0]).stem + sufijo + '_aborto'
        (carpeta / (nombre + '.txt')).write_text(traceback.format_exc(), encoding='utf-8')
        robot = getattr(Robot, 'ultimo', None)
        if robot is not None and robot.registro.filas:
            log = getattr(robot, 'log_control', None)
            if log is not None and len(log.get('t', [])):
                guardar_npz_atomico(
                    carpeta / (nombre + '_control.npz'),
                    **{k: np.asarray(v) for k, v in log.items()}
                )
            else:
                log = None
            guardar_evaluacion(
                robot,
                carpeta,
                nombre,
                log=log,
                tarea_completada=False,
                fallos_mpc=getattr(getattr(robot, 'controlador_mpc', None), 'fallos', 0),
                fallos_hqp=getattr(getattr(robot, 'controlador_hqp', None), 'fallos', 0),
                contactos_no_deseados=sum(getattr(robot, 'contactos_malos', {}).values()),
                agarre=getattr(robot, 'agarre_modelado', 'sin_objeto'),
                parametros={'error': str(exc), 'argumentos': sys.argv[1:]},
            )
        print('PRUEBA ABORTADA:', exc)
        return 1
    finally:
        robot = getattr(Robot, 'ultimo', None)
        if robot is not None:
            robot.close()
