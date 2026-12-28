"""Effort, tracking and balance metrics and figures from the logged data."""

import csv
import json
from pathlib import Path

import numpy as np


def error_alineado(a, dt):
    """Error between the reference and the position measured at the same instant.

    Missing samples stay as NaN.
    """
    t = np.asarray(a['t'])
    if 'qa_inicio' in a and 't_referencia' in a:
        q = np.asarray(a['qa_inicio'], float).copy()
        valido = np.isclose(t - np.asarray(a['t_referencia']), dt, atol=1e-8, rtol=0)
        q[~valido] = np.nan
        metodo = 'q_ref(t_inicio)-q_medido(t_inicio); medicion_explicita'
    else:
        q = np.full_like(a['qa'], np.nan, dtype=float)
        continuo = np.isclose(np.diff(t), dt, atol=1e-8, rtol=0)
        q[1:] = np.where(continuo[:, None], np.asarray(a['qa'])[:-1], np.nan)
        metodo = (
            'reconstruido_del_final_anterior; supone_sin_resets; '
            'primera_muestra_y_huecos_excluidos'
        )
    return np.asarray(a['qa_ref']) - q, metodo


def _stats(x):
    x = np.asarray(x, float)
    validos = np.isfinite(x)
    v = x[validos]
    return dict(
        rms=float(np.sqrt(np.mean(v * v))) if v.size else None,
        maximo=float(np.max(np.abs(v))) if v.size else None,
        fraccion_valida=float(validos.mean()) if x.size else 0.0,
    )


def _episodio(mask, dt):
    d = np.diff(np.r_[False, mask, False].astype(int))
    return float((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).max(initial=0) * dt)


def estadisticas_articulares(a, nombres, limites, dt, error):
    salida = {}
    for j, nombre in enumerate(nombres):
        tau = np.asarray(a['tau_aplicado'])[:, j]
        req = np.asarray(a['tau_solicitado'])[:, j]
        disponible = np.asarray(a['modo_torque'])[:, j].astype(bool) & np.isfinite(req)
        sat = np.abs(tau) / limites[j] > 0.95
        recorte = disponible & (np.abs(req - tau) > 1e-6)
        salida[str(nombre)] = dict(
            limite_URDF_Nm=float(limites[j]),
            torque_aplicado_max_Nm=float(np.max(np.abs(tau))),
            torque_aplicado_rms_Nm=float(np.sqrt(np.mean(tau * tau))),
            esfuerzo_cuadratico_Nm2_s=float(np.sum(tau * tau) * dt),
            variacion_torque_max_Nm_s=float(np.max(np.abs(np.diff(tau)), initial=0) / dt),
            torque_solicitado_max_Nm=(
                float(np.max(np.abs(req[disponible]))) if disponible.any() else None
            ),
            solicitado_disponible=bool(disponible.any()),
            fraccion_tiempo_solicitado_disponible=float(disponible.mean()),
            fraccion_recorte_en_modo_torque=(
                float(recorte.sum() / disponible.sum()) if disponible.any() else None
            ),
            exceso_solicitado_max_Nm=(
                float(np.maximum(np.abs(req[disponible]) - limites[j], 0).max())
                if disponible.any()
                else None
            ),
            fraccion_tiempo_mayor_95=float(sat.mean()),
            episodio_mayor_95_s=_episodio(sat, dt),
            error_seguimiento_rad=_stats(error[:, j]),
            velocidad_max_rad_s=float(np.max(np.abs(a['dqa'][:, j]))),
        )
    return salida


# Units of each logged signal.
UNIDADES_ERROR = {
    **{
        k: 'm'
        for k in (
            'error_CoM_xy',
            'error_CoM_z',
            'error_CoM',
            'err_com_rel',
            'error_soporte',
            'error_pie_libre',
            'err_palmas_ref',
            'err_palmas_real',
            'error_palmas',
            'error_CoM_ref_cinematica_m',
            'error_soporte_ref_cinematica_m',
            'error_libre_ref_cinematica_m',
            'error_com_conjunto_xy_m',
        )
    },
    'error_ori_pie': 'rad',
    'error_postura': 'rad',
}


def _figura(nfilas=2, ancho=16, alto=11):
    # Independent figure, so that other windows are not closed.
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    f = Figure(figsize=(ancho, alto), layout='constrained')
    FigureCanvasAgg(f)
    return f, f.subplots(nfilas, 2, squeeze=False)


def _nombre(n):
    return str(n).removesuffix('_joint').replace('left_', 'L ').replace('right_', 'R ')


def generar_diagnostico(a, evaluacion, prefijo, nombres, limites, dt, log=None):
    """Save a CSV, a JSON and four figures with the diagnostics of the trial."""
    prefijo = Path(prefijo)
    prefijo.parent.mkdir(parents=True, exist_ok=True)
    nombres = np.asarray(nombres).astype(str)
    limites = np.asarray(limites, float)
    error, metodo = error_alineado(a, dt)
    inicio = evaluacion['inicio_tarea_s']
    mask = np.asarray(a['t']) > inicio + 1e-10
    if not mask.any():
        raise ValueError('There are no samples in the task interval')
    # Only signals with a time axis, not scalar metadata of the NPZ file.
    z = {
        k: np.asarray(a[k])[mask]
        for k in (
            't',
            'qa',
            'dqa',
            'qa_ref',
            'tau_aplicado',
            'tau_solicitado',
            'modo_torque',
            'fz',
            'apoyo_observado',
            'grip_fn',
        )
        if k in a
    }
    error = error[mask]
    st = estadisticas_articulares(z, nombres, limites, dt, error)
    filas = []
    for n in nombres:
        s = st[n]
        filas.append(
            dict(
                articulacion=n,
                limite_URDF_Nm=s['limite_URDF_Nm'],
                torque_pico_Nm=s['torque_aplicado_max_Nm'],
                torque_RMS_Nm=s['torque_aplicado_rms_Nm'],
                pico_pct_limite=100 * s['torque_aplicado_max_Nm'] / s['limite_URDF_Nm'],
                RMS_pct_limite=100 * s['torque_aplicado_rms_Nm'] / s['limite_URDF_Nm'],
                tiempo_mayor_95_pct=100 * s['fraccion_tiempo_mayor_95'],
                episodio_mayor_95_s=s['episodio_mayor_95_s'],
                error_RMS_deg=(
                    np.rad2deg(s['error_seguimiento_rad']['rms'])
                    if s['error_seguimiento_rad']['rms'] is not None
                    else None
                ),
                error_max_deg=(
                    np.rad2deg(s['error_seguimiento_rad']['maximo'])
                    if s['error_seguimiento_rad']['maximo'] is not None
                    else None
                ),
                error_fraccion_valida=s['error_seguimiento_rad']['fraccion_valida'],
                demanda_disponible_pct=100 * s['fraccion_tiempo_solicitado_disponible'],
                recorte_pct_muestras_torque=(
                    100 * s['fraccion_recorte_en_modo_torque']
                    if s['fraccion_recorte_en_modo_torque'] is not None
                    else None
                ),
                exceso_solicitado_max_Nm=s['exceso_solicitado_max_Nm'],
                esfuerzo_cuadratico_Nm2_s=s['esfuerzo_cuadratico_Nm2_s'],
            )
        )
    rutas = {
        k: Path(str(prefijo) + suf)
        for k, suf in dict(
            actuadores='_actuadores.csv',
            resumen='_diagnostico.json',
            torques='_diagnostico_torques.png',
            seguimiento='_diagnostico_seguimiento.png',
            contactos='_diagnostico_contactos.png',
            balance='_diagnostico_balance.png',
        ).items()
    }
    with rutas['actuadores'].open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    errores_tarea = {}
    stats_tarea = dict(evaluacion.get('errores', {}))
    if log is not None:
        for k in log:
            if k.startswith(('err_', 'error_')) and k not in stats_tarea:
                v = np.asarray(log[k], float)
                if v.ndim > 1:
                    v = np.linalg.norm(v, axis=-1)
                stats_tarea[k] = _stats(v)
    for k, v in stats_tarea.items():
        errores_tarea[k] = dict(
            **v,
            unidad=UNIDADES_ERROR.get(k, 'no_declarada'),
            fuente='log_del_controlador_del_escenario',
            temporizacion='comparacion_segun_log; no_reconstruye_trayectoria_cartesiana_continua',
        )
    resumen = dict(
        error_articular_metodo=metodo,
        muestras=int(mask.sum()),
        paso_fisico_s=float(dt),
        intervalo_tarea_s=[float(inicio), float(z['t'][-1])],
        metricas_sin_suavizado=True,
        articulaciones=st,
        errores_tarea=errores_tarea,
        tarea_completada=evaluacion.get('tarea_completada'),
        cumple_criterios_registrados=evaluacion.get('cumple_criterios_registrados'),
        motivos_no_validacion=evaluacion.get('motivos_no_validacion', []),
        limites='URDF torque limits',
        esfuerzo='integral tau^2 dt [Nm^2 s]; it is neither energy nor temperature',
        seguimiento='servo error with respect to q_ref; not the same as the Cartesian task error',
        transferencia_fisica_validada=False,
    )
    if log is not None:
        resumen['balance_indicadores'] = {}
        for clave in ('margen_CoP', 'margen_CoM'):
            if clave in log:
                v = np.asarray(log[clave], float)
                validos = np.isfinite(v)
                resumen['balance_indicadores'][clave] = dict(
                    minimo_m=float(v[validos].min()) if validos.any() else None,
                    fraccion_muestras_validas=float(validos.mean()) if v.size else 0.0,
                    fraccion_negativa_entre_validas=(
                        float((v[validos] < 0).mean()) if validos.any() else None
                    ),
                    interpretacion='CoM outside does not by itself mean a dynamic gait failure; CoP does not prove full stability',
                )
    if 'margen_cop_carga_instantanea_m' in a:
        resumen.setdefault('balance_indicadores', {})
        for clave in ('margen_cop_carga_instantanea_m', 'margen_cop_confirmado_m'):
            v = np.asarray(a[clave])[mask]
            validos = np.isfinite(v)
            resumen['balance_indicadores'][clave] = dict(
                minimo_m=float(v[validos].min()) if validos.any() else None,
                fraccion_muestras_validas=float(validos.mean()),
                fraccion_negativa_entre_validas=(
                    float((v[validos] < 0).mean()) if validos.any() else None
                ),
            )
        resumen['balance_indicadores']['fraccion_discrepancia_carga_detector'] = float(
            np.any(
                np.asarray(a['apoyo_carga_instantanea'])[mask]
                != np.asarray(a['apoyo_observado'])[mask],
                axis=1,
            ).mean()
        )
        resumen['balance_indicadores'][
            'modelo_poligono'
        ] = 'rectangulos_nominales_pies; carga_Fz_positiva; ajenos_a_pies_invalida_margen'
    rutas['resumen'].write_text(
        json.dumps(resumen, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8'
    )

    t = z['t'] - inicio
    t_ref = t - dt
    aplicado, solicitado = z['tau_aplicado'], z['tau_solicitado']
    ratio = abs(aplicado) / limites
    pico = np.max(ratio, axis=0) * 100
    rms = np.sqrt(np.mean(ratio**2, axis=0)) * 100
    sat = (ratio > 0.95).mean(axis=0) * 100
    etiquetas = [_nombre(n) for n in nombres]
    y = np.arange(len(nombres))
    titulo = prefijo.name.replace('fase', 'Phase ') + ' · raw physical samples · no smoothing'
    f, axs = _figura(alto=12)
    ax = axs[0, 0]
    ax.barh(y, pico, color='#c9d5df', label='Absolute peak')
    ax.barh(y, rms, height=0.45, color='#236aa0', label='RMS')
    ax.axvline(95, color='darkorange', ls=':', label='Provisional threshold 95 %')
    ax.axvline(100, color='crimson', ls='--', label='URDF limit')
    ax.set(
        yticks=y,
        yticklabels=etiquetas,
        xlabel='Torque / URDF limit [%]',
        title='Peak and RMS effort per joint',
    )
    ax.invert_yaxis()
    ax.legend(fontsize=8)
    ax = axs[0, 1]
    ax.barh(y, sat, color='#d46b35')
    for j, s in enumerate(st.values()):
        ax.text(
            sat[j] + 0.15,
            j,
            f"{sat[j]:.2f} % · {s['episodio_mayor_95_s']:.3f} s",
            va='center',
            fontsize=7,
        )
    ax.axvline(5, color='crimson', ls='--', label='Provisional criterion 5 %')
    ax.set(
        yticks=y,
        yticklabels=etiquetas,
        xlim=(0, max(8, sat.max() * 1.35 + 4)),
        xlabel='Time with |torque| >95 % [% of the task]',
        title='Near the limit · label: percentage and longest episode',
    )
    ax.invert_yaxis()
    ax.legend(fontsize=8)
    axs[1, 0].plot(t, ratio.max(axis=1) * 100, lw=0.6, color='#236aa0')
    axs[1, 0].axhline(95, color='darkorange', ls=':')
    axs[1, 0].axhline(100, color='crimson', ls='--')
    axs[1, 0].set(
        xlabel='Task time [s]',
        ylabel='Maximum among motors [%]',
        title='Most loaded motor at each step · all peaks included',
    )
    # Interval to zoom: the given one or the one with the largest torque.
    demanda = np.where(z['modo_torque'] & np.isfinite(solicitado), abs(solicitado) / limites, ratio)
    k, j = np.unravel_index(np.argmax(demanda), demanda.shape)
    ventana = abs(t - t[k]) <= 0.25
    ax = axs[1, 1]
    ax.plot(t[ventana], aplicado[ventana, j], '.-', ms=2, lw=0.8, label='Applied during the step')
    if np.isfinite(solicitado[:, j]).any():
        ax.plot(t[ventana], solicitado[ventana, j], lw=0.8, label='Requested before clipping')
    else:
        ax.text(
            0.02,
            0.03,
            'Demand of the internal position servo: not available',
            transform=ax.transAxes,
            fontsize=8,
        )
    for signo in (-1, 1):
        ax.axhline(signo * limites[j], color='crimson', ls='--', lw=0.8)
    ax.set(
        xlabel='Task time [s]',
        ylabel='Torque [Nm]',
        title='Detail of the highest demand: ' + etiquetas[j],
    )
    ax.legend(fontsize=8)
    for ax in axs.flat:
        ax.grid(alpha=0.2)
        ax.tick_params(axis='y', labelsize=8)
    f.suptitle(
        titulo,
        fontsize=12,
    )
    f.savefig(rutas['torques'], dpi=125)

    f, axs = _figura(alto=12)
    erms = np.array(
        [
            (
                s['error_seguimiento_rad']['rms']
                if s['error_seguimiento_rad']['rms'] is not None
                else np.nan
            )
            for s in st.values()
        ]
    )
    emax = np.array(
        [
            (
                s['error_seguimiento_rad']['maximo']
                if s['error_seguimiento_rad']['maximo'] is not None
                else np.nan
            )
            for s in st.values()
        ]
    )
    for ax, vals, tit in (
        (axs[0, 0], erms, 'RMS of the joint error'),
        (axs[0, 1], emax, 'Absolute maximum of the joint error'),
    ):
        ax.barh(y, np.rad2deg(vals), color='#236aa0')
        ax.set(yticks=y, yticklabels=etiquetas, xlabel='Error [degrees]', title=tit)
        ax.invert_yaxis()
    j = int(np.nanargmax(erms)) if np.isfinite(erms).any() else 0
    medido_inicio = z['qa_ref'] - error
    axs[1, 0].plot(t_ref, np.rad2deg(z['qa_ref'][:, j]), '--', lw=1, label='Reference')
    axs[1, 0].plot(
        t_ref, np.rad2deg(medido_inicio[:, j]), lw=0.7, label='Measured at the same instant'
    )
    axs[1, 0].set(
        title='Largest RMS: ' + etiquetas[j],
        xlabel='Reference time [s]',
        ylabel='Angle [degrees]',
    )
    axs[1, 0].legend(fontsize=8)
    axs[1, 1].plot(t_ref, np.rad2deg(error[:, j]), lw=0.65, color='#d46b35')
    axs[1, 1].set(
        title='Error reference − measurement · unfiltered',
        xlabel='Reference time [s]',
        ylabel='Error [degrees]',
    )
    for ax in axs.flat:
        ax.grid(alpha=0.2)
        ax.tick_params(axis='y', labelsize=8)
    f.suptitle(
        prefijo.name.replace('fase', 'Phase ') + ' · joint tracking with aligned times\n'
        'A low RMS does not replace checking CoM, feet, hands, contacts and the full task.',
        fontsize=12,
    )
    f.savefig(rutas['seguimiento'], dpi=125)

    f, axs = _figura(alto=8)
    for j, lado in enumerate('LR'):
        axs[0, 0].plot(t, z['fz'][:, j], lw=0.6, label='Foot ' + lado)
    axs[0, 0].set(
        title='Foot–ground normal force, raw',
        xlabel='Task time [s]',
        ylabel='Force [N]',
    )
    axs[0, 0].legend(fontsize=8)
    if 'grip_fn' in z and np.isfinite(z['grip_fn']).any():
        for j, lado in enumerate('LR'):
            axs[0, 1].plot(t, z['grip_fn'][:, j], lw=0.6, label='Hand ' + lado)
        axs[0, 1].set(
            title='Hand–object normal force · includes approach and opening', ylabel='Force [N]'
        )
    else:
        for j, lado in enumerate('LR'):
            axs[0, 1].step(
                t,
                z['apoyo_observado'][:, j].astype(int) + 1.2 * j,
                where='post',
                label='Foot ' + lado,
                lw=0.8,
            )
        axs[0, 1].set(
            title='Detected support · each trace is 0/1', ylabel='Contact (R shifted +1.2)'
        )
    axs[0, 1].set_xlabel('Task time [s]')
    axs[0, 1].legend(fontsize=8)
    for ax, unidad, factor, etiqueta in (
        (axs[1, 0], 'm', 1000, 'Error [mm]'),
        (axs[1, 1], 'rad', 180 / np.pi, 'Error [degrees]'),
    ):
        hay = False
        if log is not None and 't' in log:
            lt = np.asarray(log['t'])
            for k, u in UNIDADES_ERROR.items():
                if u != unidad or k not in log:
                    continue
                v = np.asarray(log[k], float)
                if v.ndim > 1:
                    v = np.linalg.norm(v, axis=-1)
                if len(v) != len(lt):
                    continue
                ax.plot(lt, factor * v, lw=0.7, label=k)
                hay = True
        ax.set(
            title='Task errors · scenario log',
            xlabel='Task time from the log [s]',
            ylabel=etiqueta,
        )
        if hay:
            ax.legend(fontsize=7)
        else:
            ax.text(
                0.5,
                0.5,
                'No signal with this unit in the available log',
                ha='center',
                transform=ax.transAxes,
                fontsize=9,
            )
    for ax in axs.flat:
        ax.grid(alpha=0.2)
    f.suptitle(
        prefijo.name.replace('fase', 'Phase ') + ' · contact and task tracking\n'
        'Simulated contacts; zeros outside the grasp do not mean a failure.',
        fontsize=12,
    )
    f.savefig(rutas['contactos'], dpi=125)

    # The filter is only used for drawing.
    from .graficas import filtrar, zmp_lip

    f, axs = _figura(alto=9)
    ventana = max(1, int(round(0.15 / dt)))
    cop = np.asarray(a['cop_piso_xy'])[mask] if 'cop_piso_xy' in a else np.full((len(t), 2), np.nan)
    cop_visual = filtrar(cop, ventana)
    for j, eje in enumerate('xy'):
        ax = axs[0, j]
        ax.plot(t, cop[:, j], color='#787878', lw=0.55, alpha=0.7, label='CoP from contacts, raw')
        ax.plot(
            t, cop_visual[:, j], color='#cc8900', lw=1, label='Centered mean 150 ms · display only'
        )
        ax.set(
            title='CoP ' + eje + ' global · the robot advance changes this coordinate',
            xlabel='Task time [s]',
            ylabel=eje + ' [m]',
        )
        ax.legend(fontsize=8)
    ax = axs[1, 0]
    if 'margen_cop_carga_instantanea_m' in a:
        ax.plot(
            t,
            np.asarray(a['margen_cop_confirmado_m'])[mask] * 1000,
            color='#b37b76',
            lw=0.6,
            label='Confirmed support (detector with persistence)',
        )
        ax.plot(
            t,
            np.asarray(a['margen_cop_carga_instantanea_m'])[mask] * 1000,
            color='#236aa0',
            lw=0.8,
            label='Loaded feet at the same physics step',
        )
        ax.axhline(0, color='crimson', ls='--', label='Edge of the nominal foot rectangles')
        ax.legend(fontsize=7)
    elif log is not None and 'margen_CoP' in log and 't' in log:
        lt = np.asarray(log['t'])
        margen = np.asarray(log['margen_CoP'])
        w = max(1, int(round(0.15 / np.median(np.diff(lt))))) if len(lt) > 1 else 1
        ax.plot(
            lt,
            margen * 1000,
            color='#787878',
            lw=0.7,
            label='Log: averaged CoP / final confirmed support',
        )
        ax.plot(
            lt,
            filtrar(margen, w) * 1000,
            color='#cc8900',
            lw=1,
            label='Centered mean · display only',
        )
        ax.axhline(0, color='crimson', ls='--', label='Edge of the polygon used in the log')
        ax.legend(fontsize=8)
    else:
        ax.text(
            0.5,
            0.5,
            'No polygon/margin logged in this trial',
            ha='center',
            transform=ax.transAxes,
        )
    ax.set(
        title='CoP margin · load and confirmed support are different',
        xlabel='Task time [s]',
        ylabel='Margin [mm]',
    )
    ax = axs[1, 1]
    if log is not None and all(k in log for k in ('t', 'com', 'cop')) and len(log['t']) > 2:
        lt = np.asarray(log['t'])
        estimado = zmp_lip(lt, log['com'])
        diferencia = estimado - np.asarray(log['cop'])
        for j, eje in enumerate('xy'):
            ax.plot(lt, diferencia[:, j] * 1000, lw=0.7, label='Component ' + eje)
        ax.legend(fontsize=8)
    else:
        ax.text(
            0.5, 0.5, 'No data to estimate the ZMP from the CoM', ha='center', transform=ax.transAxes
        )
    ax.set(
        title='ZMP estimated from CoM − CoP from contacts\nModel/differentiation difference; not a joint error',
        xlabel='Time from the log [s]',
        ylabel='Difference [mm]',
    )
    for ax in axs.flat:
        ax.grid(alpha=0.2)
    f.suptitle(
        prefijo.name.replace('fase', 'Phase ') + ' · what the smoothing of the figures changes\n'
        'The centered mean mixes instants; it does not validate supports or change the controller.',
        fontsize=12,
    )
    f.savefig(rutas['balance'], dpi=125)
    return rutas
