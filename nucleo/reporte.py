#reporte.py

#Genera el reporte HTML interactivo (con Plotly) de una sesión ya analizada. El archivo se abre en
# cualquier navegador y no necesita internet (a menos que se pida la versión liviana con --cdn).

import os, html
import numpy as np, pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio
from .analisis import fase_eventos

# Colores de cada tipo de curva y colores suaves para sombrear los segmentos de la sesión
C = dict(fc='#e5484d', tempo='#3e63dd', ecg='#e5484d', audio='#6e56cf', sync='#12a594',
         umbral='#8b8d98', seg=['rgba(62,99,221,.06)', 'rgba(18,165,148,.08)', 'rgba(245,158,11,.08)', 'rgba(229,72,77,.06)'])
# Estilo común para todas las figuras
LAY = dict(template='plotly_white', font=dict(family='Inter, system-ui, sans-serif', size=13),
           margin=dict(l=60, r=30, t=50, b=50), hovermode='x unified',
           legend=dict(orientation='h', y=1.08, x=0))


def _bandas(fig, R, filas=None):
    #Sombrea cada segmento de la sesión (entre un evento marcado y el siguiente) y le pone su nombre arriba
    ev = R['eventos'].sort_values('t') if len(R['eventos']) else None
    if ev is None: return
    b = list(ev['t']) + [R['tg'][-1]]
    for i, (et, a, z) in enumerate(zip(ev['etiqueta'], b[:-1], b[1:])):
        kw = dict(x0=a, x1=z, fillcolor=C['seg'][i % 4], line_width=0, layer='below')
        if filas:
            for f in filas: fig.add_vrect(row=f, col=1, **kw)
        else:
            fig.add_vrect(**kw)
        fig.add_annotation(x=(a + z) / 2, y=0.99, xref='x', yref='y domain', text=et.replace('_', ' '), showarrow=False,
                           font=dict(size=11, color='#60646c'), yanchor='top')


def fig_panorama(R):
    #Figura principal: FC contra tempo, índice de sincronización con su umbral y respiración, todo en la misma línea de tiempo
    sy = R['sync']
    f = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[.45, .3, .25],
                      subplot_titles=('Frecuencia cardiaca vs tempo musical', 'Índice de sincronización de fase γ (ventana 30 s)',
                                      'Respiración derivada del ECG (EDR)'))
    # Fila 1: tempo, FC latido a latido (tenue) y FC suavizada con una media móvil de 7 s
    f.add_scatter(x=R['tg'], y=R['bpm_g'], name='Tempo (BPM)', line=dict(color=C['tempo'], width=2.5), row=1, col=1)
    f.add_scatter(x=R['tg'], y=R['hr'], name='FC latido a latido', line=dict(color=C['fc'], width=1), opacity=.3, row=1, col=1)
    f.add_scatter(x=R['tg'], y=pd.Series(R['hr']).rolling(7, center=True, min_periods=1).mean(), name='FC (lpm, 7 s)',
                  line=dict(color=C['fc'], width=2.5), row=1, col=1)
    # Fila 2: gamma, su umbral, y una línea gruesa encima de los tramos donde gamma supera el umbral
    f.add_scatter(x=sy['t'], y=sy['umbral95'], name='Umbral 95 % (surrogados)', line=dict(color=C['umbral'], dash='dot'), row=2, col=1)
    sig = sy['gamma'].where(sy['gamma'] > sy['umbral95'])
    f.add_scatter(x=sy['t'], y=sy['gamma'], name='γ', line=dict(color=C['sync'], width=2), row=2, col=1)
    f.add_scatter(x=sy['t'], y=sig, name='γ significativo', line=dict(color=C['sync'], width=6), opacity=.35, row=2, col=1)
    # Fila 3: frecuencia respiratoria
    f.add_scatter(x=R['tg'], y=R['fr_resp'], name='Resp. (rpm)', line=dict(color='#f59e0b', width=2), row=3, col=1)
    _bandas(f, R, filas=[1, 2, 3])
    f.update_yaxes(title_text='por minuto', row=1, col=1); f.update_yaxes(range=[0, 1.02], row=2, col=1)
    f.update_yaxes(title_text='rpm', row=3, col=1); f.update_xaxes(title_text='Tiempo (s)', row=3, col=1)
    f.update_layout(height=760, **LAY)
    return f


def fig_zoom(R, centros=None, ancho=12):
    #Audio y ECG en la MISMA línea de tiempo, con líneas verticales en los pulsos musicales. Tiene botones para saltar a cada segmento
    t_env, env = R['t_env'], R['env']
    # Por defecto se ofrece un botón por segmento, centrado en la mitad de cada uno
    if centros is None:
        ev = R['eventos'].sort_values('t') if len(R['eventos']) else pd.DataFrame({'t': [R['tg'][0]], 'etiqueta': ['sesión']})
        b = list(ev['t']) + [R['tg'][-1]]
        centros = [((a + z) / 2, e) for e, a, z in zip(ev['etiqueta'], b[:-1], b[1:])]
    f = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                      subplot_titles=('Música: envolvente de onsets + pulsos detectados', 'ECG filtrado + picos R'))
    f.add_scatter(x=t_env, y=env, name='Onsets', line=dict(color=C['audio'], width=1.2), row=1, col=1)
    te, ye = R['t_ecg'], R['ecg']
    # Se baja el ECG a unos 250 Hz para que el navegador no se ponga lento
    paso = max(1, int(R['fs_ecg'] / 250))                 
    f.add_scatter(x=te[::paso], y=ye[::paso], name='ECG (µV)', line=dict(color=C['ecg'], width=1.2), row=2, col=1)
    f.add_scatter(x=R['t_r'], y=np.interp(R['t_r'], te, ye), mode='markers', name='Picos R',
                  marker=dict(color='#1c2024', size=7, symbol='triangle-down'), row=2, col=1)
    # Líneas punteadas en cada pulso. Se dibujan todas como una sola curva separada por NaN (es mucho más rápido)
    tb = R['t_b']
    ymax = np.percentile(env, 99.5)
    xs = np.repeat(tb, 3); ys = np.tile([0, ymax, np.nan], len(tb))
    f.add_scatter(x=xs, y=ys, mode='lines', name='Pulsos', line=dict(color=C['tempo'], width=1, dash='dot'), row=1, col=1)
    lo, hi = np.percentile(ye, [0.5, 99.9])
    f.add_scatter(x=xs, y=np.tile([lo, hi, np.nan], len(tb)), mode='lines', showlegend=False,
                  line=dict(color=C['tempo'], width=1, dash='dot'), opacity=.5, row=2, col=1)
    # Botones para mover la vista de las dos gráficas al centro de cada segmento
    botones = [dict(label=e.replace('_', ' '), method='relayout',
                    args=[{'xaxis.range': [c - ancho / 2, c + ancho / 2], 'xaxis2.range': [c - ancho / 2, c + ancho / 2]}])
               for c, e in centros]
    # Vista inicial: el segundo segmento (normalmente el primero con música).
    c0 = centros[min(1, len(centros) - 1)][0]           
    f.update_xaxes(range=[c0 - ancho / 2, c0 + ancho / 2]); f.update_xaxes(title_text='Tiempo (s)', row=2, col=1)
    f.update_layout(height=560, updatemenus=[dict(type='buttons', direction='right', buttons=botones, x=0, y=1.2,
                                                  xanchor='left', showactive=True)], **LAY)
    return f


def fig_polar(R):
    #Histograma circular de la fase en la que cae cada latido dentro del pulso musical, uno por segmento
    ev = R['eventos'].sort_values('t') if len(R['eventos']) else pd.DataFrame({'t': [R['tg'][0]], 'etiqueta': ['sesión']})
    b = list(ev['t']) + [R['tg'][-1] + 1]
    f = go.Figure()
    # 24 sectores de 15 grados.
    bins = np.linspace(0, 360, 25)                           
    for i, (e, a, z) in enumerate(zip(ev['etiqueta'], b[:-1], b[1:])):
        ph = np.degrees(R['fase_r'][(R['t_fase_r'] >= a) & (R['t_fase_r'] < z)]) % 360
        if len(ph) < 5: continue
        h, _ = np.histogram(ph, bins)
        f.add_barpolar(r=h / h.sum(), theta=(bins[:-1] + bins[1:]) / 2, width=15, name=e.replace('_', ' '), marker_color=['#3e63dd', '#12a594', '#f59e0b', '#e5484d'][i % 4], opacity=.75)
    f.update_layout(polar=dict(barmode='overlay', angularaxis=dict(direction='clockwise', rotation=90), radialaxis=dict(showticklabels=False)), height=520,
                    annotations=[dict(text='0° = instante del pulso musical. Sentido horario = después del pulso', x=0.5, y=-0.08, xref='paper', yref='paper', showarrow=False, font=dict(color='#60646c'))],
                    **{k: v for k, v in LAY.items() if k not in ('hovermode', 'legend')},
                    legend=dict(orientation='v', x=0.78, y=0.95))
    return f


def fig_sincrograma(R):
    #Sicrogramas 1:1 y 2:1: para cada latido se grafica en qué parte del ciclo musical cayó. Si se forman bandas horizontales, los latidos caen siempre en la misma fase (hay sincronización).

    f = make_subplots(rows=1, cols=2, subplot_titles=('Sincrograma 1:1', 'Sincrograma 2:1 (2 latidos por pulso)'))
    for col, m in ((1, 1), (2, 2)):
        pm = fase_eventos(R['t_b'], R['t_r'], 2.0)
        # Fase musical en cada latido, en ciclos, módulo m pulsos.
        psi = (pm % (2 * np.pi * m)) / (2 * np.pi)       
        f.add_scatter(x=R['t_r'], y=psi, mode='markers', marker=dict(size=4, color=C['sync']), showlegend=False, row=1, col=col)
        f.update_yaxes(range=[0, m], title_text='fase (ciclos de pulso)', row=1, col=col)
    f.update_xaxes(title_text='Tiempo (s)')
    f.update_layout(height=420, title='Bandas horizontales = latidos que caen siempre en la misma fase del pulso (sincronización)', **LAY)
    return f


def fig_xcorr(R):
    #Correlación cruzada entre FC y tempo en función del retardo, con el máximo marcado
    f = go.Figure(go.Scatter(x=R['xc_lags'], y=R['xc_r'], line=dict(color=C['fc'], width=2.5)))
    f.add_vline(x=R['xc_lag'], line_dash='dot', annotation_text=f"r={R['xc_rmax']:.2f} @ {R['xc_lag']:.0f} s")
    f.update_layout(title='Correlación cruzada FC ↔ tempo (retardo > 0: el corazón responde después de la música)',
                    xaxis_title='Retardo (s)', yaxis_title='r', height=380, **LAY)
    return f


def fig_reloj(R):
    #Calidad de la sincronización: histograma del retraso de los paquetes del ECG y, si hubo pitidos, el desfase en cada uno.
    e = R['reloj_ecg']
    f = make_subplots(rows=1, cols=2, subplot_titles=('Latencia extra de paquetes ECG (jitter eliminado)',
                                                      'Desfase audio−ECG en los pitidos de sync'))
    f.add_histogram(x=1e3 * e['residuos'], nbinsx=60, marker_color=C['tempo'], showlegend=False, row=1, col=1)
    v = R['validacion']
    if v:
        f.add_scatter(x=v['t_eventos'], y=1e3 * v['desfases_s'], mode='markers', marker=dict(size=10, color=C['sync']),
                      name='pitidos', showlegend=False, row=1, col=2)
        tt = np.array([v['t_eventos'].min(), v['t_eventos'].max()])
        f.add_scatter(x=tt, y=1e3 * (v['c0'] + v['c1'] * tt), mode='lines', line=dict(color=C['umbral'], dash='dot'),
                      name='corrección aplicada', showlegend=False, row=1, col=2)
    f.update_xaxes(title_text='ms', row=1, col=1); f.update_xaxes(title_text='Tiempo (s)', row=1, col=2)
    f.update_yaxes(title_text='ms', row=1, col=2)
    f.update_layout(height=380, **LAY)
    return f


def _tarjeta(t, v, s=''):
    #HTML de una tarjeta de resumen (título, valor grande y subtítulo)
    return f'<div class="card"><div class="k">{t}</div><div class="v">{v}</div><div class="s">{s}</div></div>'


def generar(R, ruta_html, plotly_js='inline', titulo='Sesión de musicoterapia'):
    
    #Arma el HTML completo del reporte y lo guarda en ruta_html.
    #plotly_js: 'inline' mete Plotly dentro del archivo (funciona sin internet), 'cdn' lo carga de internet (archivo más liviano), o se puede dar otra URL.
    
    rs = R['resumen']; e = R['reloj_ecg']
    # Lista de secciones del reporte: (título, figura)
    figs = [('Panorama de la sesión', fig_panorama(R)),
            ('Audio y ECG alineados (use los botones para ir a cada segmento)', fig_zoom(R)),
            ('Fase del latido dentro del pulso', fig_polar(R)), ('Sincrograma', fig_sincrograma(R)),
            ('Arrastre de frecuencia', fig_xcorr(R)), ('Calidad de la sincronización', fig_reloj(R))]
    # Cómo se incluye la librería Plotly en la página
    if plotly_js == 'inline':
        from plotly.offline import get_plotlyjs
        js = f'<script>{get_plotlyjs()}</script>'
    elif plotly_js == 'cdn':
        js = '<script src="https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.35.2/plotly.min.js"></script>'
    else:
        js = f'<script src="{plotly_js}"></script>'
    # Tarjetas de resumen de la parte de arriba
    sync_txt = f"± {rs['sync_sd_ms']:.2f} ms" if np.isfinite(rs.get('sync_sd_ms', np.nan)) else 'sin pitidos'
    tarjetas = ''.join([
        _tarjeta('Duración', f"{rs['duracion_s'] / 60:.1f} min", f"{rs['n_latidos']} latidos, {rs['n_pulsos']} pulsos"),
        _tarjeta('FC media', f"{rs['fc_media']:.0f} lpm"),
        _tarjeta('Tempo medio', f"{rs['bpm_medio']:.0f} BPM"),
        _tarjeta('FC sigue al tempo', f"r = {rs['xc_rmax']:.2f}", f"retardo {rs['xc_lag_s']:.0f} s"),
        _tarjeta('Sincronía de fase', f"{rs['pct_sync_sig']:.0f} %", 'del tiempo con música (p<0.05)'),
        _tarjeta('Precisión de sync', sync_txt, f"ECG {e['fs']:.2f} Hz reales (" +
                 (f"{e['deriva_ppm'] / 1e4:+.2f} %" if abs(e['deriva_ppm']) > 1000 else f"{e['deriva_ppm']:+.0f} ppm") + ")")])
    # Tabla por segmento con nombres de columna legibles
    seg = R['segmentos'].rename(columns=dict(segmento='Segmento', inicio_s='Inicio (s)', dur_s='Dur. (s)', fc_lpm='FC (lpm)',
        tempo_bpm='Tempo (BPM)', resp_rpm='Resp. (rpm)', sdnn_ms='SDNN (ms)', rmssd_ms='RMSSD (ms)', gamma_media='γ media',
        pct_sync_sig='% sync sig.', plv_1a1='PLV 1:1', p_rayleigh='p Rayleigh', fase_pref_grados='Fase pref. (°)'))
    seg['Segmento'] = seg['Segmento'].str.replace('_', ' ')
    tabla = seg.to_html(index=False, float_format=lambda x: f'{x:.2f}', na_rep='—', classes='tabla', border=0)
    # Cada figura se convierte en un fragmento de HTML dentro de su propia sección
    cuerpo = ''.join(f'<section><h2>{html.escape(t)}</h2>{pio.to_html(f, full_html=False, include_plotlyjs=False, config=dict(displaylogo=False))}</section>'
                     for t, f in figs)
    # Página completa: estilos, encabezado, tarjetas, tabla, figuras y pie con las referencias de los métodos
    doc = f"""<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(titulo)}</title>{js}
<style>
:root{{--bg:#f7f8fa;--card:#fff;--tx:#1c2024;--mu:#60646c;--ln:#e4e6eb;--ac:#12a594}}
body{{margin:0;background:var(--bg);color:var(--tx);font-family:Inter,system-ui,-apple-system,sans-serif}}
header{{padding:28px 32px 8px}} h1{{margin:0 0 6px;font-size:26px}} .sub{{color:var(--mu);font-size:14px;display:flex;flex-wrap:wrap;gap:6px 28px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;padding:16px 32px}}
.card{{background:var(--card);border:1px solid var(--ln);border-radius:12px;padding:14px 16px}}
.k{{font-size:12px;color:var(--mu);text-transform:uppercase;letter-spacing:.04em}} .v{{font-size:26px;font-weight:650;margin-top:4px}}
.s{{font-size:12px;color:var(--mu);margin-top:2px}}
section{{background:var(--card);border:1px solid var(--ln);border-radius:12px;margin:14px 32px;padding:12px 16px}}
h2{{font-size:16px;margin:6px 4px 0}} .tabla{{border-collapse:collapse;width:100%;font-size:13px}}
.tabla th,.tabla td{{padding:6px 8px;border-bottom:1px solid var(--ln);text-align:right}} .tabla th:first-child,.tabla td:first-child{{text-align:left}}
footer{{color:var(--mu);font-size:12px;padding:8px 32px 32px}}
</style></head><body>
<header><h1>{html.escape(titulo)}</h1><div class="sub"><span>{html.escape(os.path.basename(os.path.normpath(R['ruta'])))}</span><span>Música: {'estímulo por audífonos' if R['fuente_musica'] == 'estimulo' else 'micrófono'}</span><span>ECG: {e['n_paquetes']} paquetes, pérdidas {e['perdidas_pct']:.2f} %</span><span>Jitter p95 corregido: {e['jitter_p95_ms']:.1f} ms</span></div></header>
<div class="cards">{tarjetas}</div>
<section><h2>Resumen por segmento</h2>{tabla}</section>
{cuerpo}
<footer>Métodos: el computador actúa como reloj maestro. Tiempo del ECG por envolvente inferior (Moon et al., 1999). Pulsos musicales por programación dinámica (Ellis, 2007). Índice de sincronización n:m (Tass et al., 1998) con surrogados por desplazamiento temporal.</footer>
</body></html>"""
    open(ruta_html, 'w', encoding='utf-8').write(doc)
    return ruta_html
