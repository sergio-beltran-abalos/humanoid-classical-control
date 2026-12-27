"""Registro de la simulación y evaluación de cada prueba.

Guarda las mediciones en un .npz y los criterios de aceptación en un .json.
"""

import json
import platform
from pathlib import Path
import tempfile
import numpy as np
import pybullet as p
from .diagnostico import error_alineado, estadisticas_articulares, generar_diagnostico


def guardar_npz_atomico(destino, **datos):
    """Guarda el .npz en un archivo temporal y luego reemplaza el anterior."""
    destino = Path(destino)
    temporal = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destino.parent, prefix=destino.stem + '_', suffix='.tmp.npz', delete=False
        ) as f:
            temporal = Path(f.name)
            np.savez_compressed(f, **datos)
        temporal.replace(destino)
    finally:
        if temporal is not None and temporal.exists():
            temporal.unlink()


def estadisticas_error(error):
    a = np.asarray(error, float)
    if a.ndim > 1:
        a = np.linalg.norm(a, axis=-1)
    validos = np.isfinite(a)
    x = a[validos]
    return dict(
        maximo=float(np.max(np.abs(x))) if x.size else None,
        rms=float(np.sqrt(np.mean(x * x))) if x.size else None,
        fraccion_valida=float(validos.mean()) if a.size else 0.0,
    )


def duracion_maxima(mascara, dt):
    cambios = np.diff(np.r_[False, np.asarray(mascara, bool), False].astype(int))
    longitudes = np.flatnonzero(cambios == -1) - np.flatnonzero(cambios == 1)
    return float(longitudes.max(initial=0) * dt)


def metricas_agarre(a, inicio, fin, dt, umbral_contacto_N=1.0):
    """Movimiento de la caja en las manos y pérdidas de contacto, sin contar la entrega."""
    ids = np.flatnonzero(
        (a['t'] >= inicio) & (a['t'] < fin) & np.all(np.isfinite(a['caja_rel_xyz']), axis=1)
    )
    if not len(ids):
        return None
    pos_rel = a['caja_rel_xyz'][ids]
    Rs = a['caja_rel_R'][ids].reshape(-1, 3, 3)
    cosang = (np.trace(np.transpose(Rs, (0, 2, 1)) @ Rs[0], axis1=1, axis2=2) - 1) / 2
    perdida = np.any(a['grip_fn'][ids] < umbral_contacto_N, axis=1)
    return dict(
        deslizamiento_m=estadisticas_error(pos_rel - pos_rel[0]),
        giro_relativo_rad=estadisticas_error(np.arccos(np.clip(cosang, -1, 1))),
        fuerza_normal_min_N=np.min(a['grip_fn'][ids], axis=0).tolist(),
        fuerza_tangencial_max_N=np.max(np.linalg.norm(a['grip_ft'][ids], axis=2), axis=0).tolist(),
        perdida_bilateral_max_s=duracion_maxima(perdida, dt),
        fraccion_sin_contacto_bilateral=float(perdida.mean()),
        umbral_contacto_N=umbral_contacto_N,
    )


class RegistroFisico:
    def __init__(self, dt):
        self.dt = float(dt)
        self.filas = []

    def agregar(self, robot, estado_inicio=None, tiempo_inicio=None):
        st = robot.get_state()
        cop, fn_piso = robot.cop()
        fila = dict(
            t=robot.t_fisico,
            qa=st['qa'],
            dqa=st['dqa'],
            tau_aplicado=st['tau'],
            tau_solicitado=st['tau_solicitado'],
            modo_torque=robot._modo_torque.copy(),
            qa_ref=robot._qa_ref.copy(),
            dqa_ref=robot._dqa_ref.copy(),
            xb=st['xb'],
            quat_b=st['quat_b'],
            fz=np.array([robot.fz_pies[f] for f in 'LR']),
            apoyo_observado=np.array([f in robot.contactos for f in 'LR']),
        )
        fila['t_referencia'] = float(tiempo_inicio) if tiempo_inicio is not None else np.nan
        fila['qa_inicio'] = (
            np.asarray(estado_inicio[0]).copy()
            if estado_inicio is not None
            else np.full_like(st['qa'], np.nan)
        )
        fila['dqa_inicio'] = (
            np.asarray(estado_inicio[1]).copy()
            if estado_inicio is not None
            else np.full_like(st['dqa'], np.nan)
        )
        fila['cop_piso_xy'] = np.asarray(cop) if cop is not None else np.full(2, np.nan)
        fila['fuerza_normal_piso_N'] = fn_piso
        # CoP y polígono de soporte del mismo paso de simulación.
        from .modelo import rectangulo_pie, envolvente_convexa, margen_en_poligono

        poses = [robot.sole_pose(f) for f in 'LR']
        Rs = [np.reshape(p.getMatrixFromQuaternion(q), (3, 3)) for _, q in poses]
        rects = [rectangulo_pie(pos, R) for (pos, _), R in zip(poses, Rs)]
        cargados = fila['fz'] > 0
        fila['apoyo_carga_instantanea'] = cargados
        fila['pie_xyz'] = np.asarray([pos for pos, _ in poses])
        fila['pie_R'] = np.asarray(Rs)
        puntos = p.getContactPoints(
            bodyA=robot.body_id, bodyB=robot.plane_id, physicsClientId=robot.client
        )
        ajenos = sum(ct[9] > 0 and ct[3] not in robot.foot_link_ids.values() for ct in puntos)
        fila['contactos_piso_no_pies'] = ajenos
        for clave, activos in (
            ('margen_cop_carga_instantanea_m', cargados),
            ('margen_cop_confirmado_m', fila['apoyo_observado']),
        ):
            poligono = (
                envolvente_convexa(np.vstack([r for r, ok in zip(rects, activos) if ok]))
                if np.any(activos)
                else []
            )
            # Si el robot toca el piso con otra parte, el polígono de los pies no es válido.
            fila[clave] = margen_en_poligono(cop, poligono) if not ajenos else np.nan
        fila.update(robot.medicion_objeto())
        piernas = getattr(robot, 'control_piernas', None)
        fila['residuo_base'] = piernas.residuo_base.copy() if piernas else np.full(6, np.nan)
        fila['wrench_pie_estimado'] = (
            np.array([piernas.f.get(f, np.zeros(6)) for f in 'LR'])
            if piernas
            else np.full((2, 6), np.nan)
        )
        dinamico = getattr(robot, 'control_dinamico', None)
        # El residual del QP solo comprueba sus ecuaciones, no el movimiento del robot.
        sol = dinamico.ultimo if dinamico is not None else None
        fila['wbc_residual_qp_base'] = (
            sol['residual_dinamica'][:6].copy() if sol else np.full(6, np.nan)
        )
        fila['wbc_wrench_pie_planificado'] = (
            sol['wrenches_pies'].copy() if sol else np.full((2, 6), np.nan)
        )
        fila['vb'] = st['vb'].copy()
        fila['wb'] = st['wb'].copy()
        self.filas.append(fila)

    def arrays(self):
        return (
            {k: np.asarray([fila[k] for fila in self.filas]) for k in self.filas[0]}
            if self.filas
            else {}
        )


def evaluar_entrega(robot, caja, superficie, destino, yaw_destino, tolerancia=0.05):
    pos, quat = p.getBasePositionAndOrientation(caja, physicsClientId=robot.client)
    v, w = p.getBaseVelocity(caja, physicsClientId=robot.client)
    R = np.reshape(p.getMatrixFromQuaternion(quat), (3, 3))
    yaw = np.arctan2(R[1, 0], R[0, 0])
    dy = abs(np.arctan2(np.sin(yaw - yaw_destino), np.cos(yaw - yaw_destino)))
    pts = p.getContactPoints(bodyA=caja, bodyB=superficie, physicsClientId=robot.client)
    fn = sum(max(ct[9], 0.0) for ct in pts)
    masa = p.getDynamicsInfo(caja, -1, physicsClientId=robot.client)[0]
    err = float(np.linalg.norm(np.asarray(pos) - destino))
    incl = float(np.arccos(np.clip(R[2, 2], -1, 1)))
    # El contacto debe sostener al menos la mitad del peso y la caja estar casi
    # en reposo. El error 3D limita también su ubicación sobre la superficie.
    contacto = fn >= 0.5 * masa * 9.81
    reposo = np.linalg.norm(v) <= 0.05 and np.linalg.norm(w) <= 0.2
    ok = (
        contacto
        and reposo
        and err <= tolerancia
        and dy <= np.deg2rad(10)
        and incl <= np.deg2rad(10)
    )
    return dict(
        ok=bool(ok),
        contacto=bool(contacto),
        reposo=bool(reposo),
        fuerza_soporte_N=float(fn),
        error_posicion_m=err,
        error_yaw_rad=float(dy),
        inclinacion_rad=incl,
        velocidad_m_s=float(np.linalg.norm(v)),
        velocidad_rad_s=float(np.linalg.norm(w)),
        umbrales=dict(
            posicion_m=tolerancia,
            orientacion_rad=float(np.deg2rad(10)),
            velocidad_m_s=0.05,
            velocidad_rad_s=0.2,
            fraccion_peso=0.5,
        ),
    )


def guardar_evaluacion(
    robot,
    carpeta,
    nombre,
    log=None,
    tarea_completada=True,
    fallos_mpc=0,
    fallos_hqp=0,
    contactos_no_deseados=0,
    agarre='sin_objeto',
    entrega=None,
    parametros=None,
):
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    a = robot.registro.arrays()
    if not a:
        raise ValueError('No hay registro físico')
    guardar_npz_atomico(
        carpeta / (nombre + '_fisica.npz'),
        **a,
        motor_names=robot.motor_names,
        q_min=robot.q_min,
        q_max=robot.q_max,
        dq_max=robot.dq_max,
        tau_max=robot.tau_max,
        sim_dt=robot.sim_dt
    )
    if not np.any(a['t'] > robot.t_inicio_tarea + 1e-10):
        # Si la prueba falló antes de empezar no hay métricas que calcular.
        resumen = dict(
            esquema=3,
            tarea_completada=False,
            cumple_criterios_registrados=False,
            validada_en_modelo=False,
            transferencia_fisica_validada=False,
            validacion_dinamica_completa=False,
            muestras_tarea=0,
            duracion_fisica_s=0.0,
            inicio_tarea_s=float(robot.t_inicio_tarea),
            paso_fisico_s=robot.sim_dt,
            articulaciones={},
            parametros=parametros or {},
            motivos_no_validacion=['tarea_no_completada', 'sin_muestras_de_tarea'],
            fallos_mpc=int(fallos_mpc),
            fallos_hqp=int(fallos_hqp),
            contactos_no_deseados=int(contactos_no_deseados),
            agarre=agarre,
            entrega=entrega,
            procedencia=dict(registro='solo_inicializacion; no_evaluar_como_tarea'),
        )
        ruta = carpeta / (nombre + '_evaluacion.json')
        ruta.write_text(
            json.dumps(resumen, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8'
        )
        print('Evaluación:', ruta, '| sin muestras de la tarea')
        return resumen
    errores_articulares, metodo_error = error_alineado(a, robot.sim_dt)
    # El asentamiento inicial se guarda, pero no entra en la evaluación.
    inicio = robot.t_inicio_tarea
    mascara_tarea = a['t'] > inicio + 1e-10
    if mascara_tarea.any():
        a = {k: v[mascara_tarea] for k, v in a.items()}
        errores_articulares = errores_articulares[mascara_tarea]
    articulaciones = estadisticas_articulares(
        a, robot.motor_names, robot.tau_max, robot.sim_dt, errores_articulares
    )
    qviol = float(np.max(np.maximum(robot.q_min - a['qa'], a['qa'] - robot.q_max), initial=0))
    vviol = float(np.max(np.abs(a['dqa']) - robot.dq_max, initial=0))
    motivos = []
    if not tarea_completada:
        motivos.append('tarea_no_completada')
    if fallos_mpc:
        motivos.append('fallos_mpc')
    if fallos_hqp:
        motivos.append('fallos_hqp')
    if contactos_no_deseados:
        motivos.append('contactos_no_deseados')
    if agarre == 'restriccion':
        motivos.append('agarre_ideal_no_valida_friccion')
    if qviol > 0.005:
        motivos.append('limites_posicion_medidos')
    if vviol > 0.05:
        motivos.append('limites_velocidad_medidos')
    # Margen de torque exigido.
    if any(
        v['episodio_mayor_95_s'] >= 0.10 or v['fraccion_tiempo_mayor_95'] > 0.05
        for v in articulaciones.values()
    ):
        motivos.append('reserva_actuadores_insuficiente')
    resumen = dict(
        esquema=3,
        tarea_completada=bool(tarea_completada),
        validada_en_modelo=False,
        transferencia_fisica_validada=False,
        motivos_no_validacion=motivos,
        agarre=agarre,
        entrega=entrega,
        duracion_fisica_s=float(a['t'][-1] - inicio),
        inicio_tarea_s=float(inicio),
        inicializacion_incluida_en_npz=True,
        paso_fisico_s=robot.sim_dt,
        fallos_mpc=int(fallos_mpc),
        fallos_hqp=int(fallos_hqp),
        contactos_no_deseados=int(contactos_no_deseados),
        violacion_posicion_max_rad=qviol,
        violacion_velocidad_max_rad_s=vviol,
        criterios=dict(
            torque_relativo=0.95,
            episodio_max_s=0.10,
            fraccion_saturacion_max=0.05,
            tolerancia_limite_q_rad=0.005,
            tolerancia_limite_dq_rad_s=0.05,
        ),
        articulaciones=articulaciones,
        parametros=parametros or {},
        procedencia=dict(
            estado='verdad_de_terreno_PyBullet',
            error_articular=metodo_error,
            esfuerzo='integral_tau_cuadrado_no_es_energia_electrica_ni_validacion_termica',
            fuerzas='contactos_del_simulador_sin_sensor_fisico_confirmado',
            limites='URDF',
            torque_posicion_solicitado='no_disponible_en_servo_interno_PyBullet',
        ),
        entorno=dict(python=platform.python_version(), pybullet_api=p.getAPIVersion()),
    )
    resumen['cumple_criterios_registrados'] = not motivos
    resumen['validacion_dinamica_completa'] = False
    resumen['respaldos_numericos_hqp'] = int(
        getattr(getattr(robot, 'controlador_hqp', None), 'respaldos_numericos', 0)
    )
    if log and 'error_CoM_ref_cinematica_m' in log:
        resumen['procedencia'][
            'error_cartesiano_cinematico'
        ] = 'planta_y_configuracion_objetivo_al_mismo_fin_de_ciclo; base_objetivo_no_actuada_directamente'
        resumen['procedencia'][
            'error_CoM_xy_historico'
        ] = 'CoM_nominal_inicio_LIP_vs_medicion_fin_ciclo; diferencia_temporal_CONTROL_DT'
    reloj = getattr(robot, 'reloj_marcha', None)
    if reloj is not None:
        resumen['contactos'] = dict(
            eventos=reloj.eventos, espera_transferencia_s=reloj.espera_total
        )
        retraso = max((v['retraso_s'] for v in reloj.eventos), default=0.0)
        resumen['contactos']['retraso_aterrizaje_max_s'] = retraso
        resumen['contactos']['aterrizaje_pendiente'] = reloj.pendiente
        resumen['contactos']['perdida_apoyo_max_s'] = reloj.perdida_apoyo_max_s
        resumen['criterios']['retraso_aterrizaje_max_s'] = 0.04
        if retraso > 0.04 or reloj.pendiente is not None:
            motivos.append('apoyos_fuera_del_tiempo_previsto')
        resumen['criterios']['perdida_apoyo_max_s'] = 0.04
        if reloj.perdida_apoyo_max_s > 0.04:
            motivos.append('perdida_apoyo_simple')
    if np.isfinite(a['residuo_base']).any():
        # Fuerzas [N] y momentos [N m] por separado.
        resumen['residuo_fuerza_base_N'] = estadisticas_error(a['residuo_base'][:, :3])
        resumen['residuo_momento_base_Nm'] = estadisticas_error(a['residuo_base'][:, 3:])
        resumen['criterios'].update(residuo_fuerza_max_N=5.0, residuo_momento_max_Nm=1.0)
        if (
            resumen['residuo_fuerza_base_N']['maximo'] > 5
            or resumen['residuo_momento_base_Nm']['maximo'] > 1
        ):
            motivos.append('reparto_contacto_con_holgura_excesiva')
    if robot.t_agarre is not None:
        resumen['intervalo_agarre_s'] = [
            float(robot.t_agarre),
            float(robot.t_suelta) if robot.t_suelta is not None else None,
        ]
        grip = metricas_agarre(a, robot.t_agarre, robot.t_suelta or np.inf, robot.sim_dt)
        resumen['agarre_medido'] = grip
        resumen['criterios'].update(
            deslizamiento_max_m=0.02,
            giro_relativo_max_rad=float(np.deg2rad(10)),
            perdida_bilateral_max_s=0.05,
        )
        if grip and agarre != 'restriccion':
            if grip['deslizamiento_m']['maximo'] > 0.02 or grip['giro_relativo_rad'][
                'maximo'
            ] > np.deg2rad(10):
                motivos.append('deslizamiento_agarre')
            if grip['perdida_bilateral_max_s'] > 0.05:
                motivos.append('perdida_contacto_agarre')
        resumen['cumple_criterios_registrados'] = not motivos
    if log:
        resumen['errores'] = {
            k: estadisticas_error(v) for k, v in log.items() if k.startswith(('error_', 'err_'))
        }
    resumen['cumple_criterios_registrados'] = not motivos
    ruta = carpeta / (nombre + '_evaluacion.json')
    ruta.write_text(
        json.dumps(resumen, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8'
    )
    # También se dibuja cuando la prueba se corta.
    rutas = generar_diagnostico(
        robot.registro.arrays(),
        resumen,
        carpeta / nombre,
        robot.motor_names,
        robot.tau_max,
        robot.sim_dt,
        log=log,
    )
    print('Evaluación:', ruta)
    print(
        'Tarea completada:',
        resumen['tarea_completada'],
        '| cumple criterios registrados:',
        resumen['cumple_criterios_registrados'],
        '| transferencia física: pendiente',
    )
    if motivos:
        print('Pendientes de validación:', ', '.join(motivos))
    print('Diagnóstico sin suavizado:', ', '.join(str(v) for v in rutas.values()))
    return resumen
