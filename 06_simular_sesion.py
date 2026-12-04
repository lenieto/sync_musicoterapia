"""
06_simular_sesion.py

Valida todo el sistema con una sesión sintética en la que se conoce la respuesta correcta (la "verdad").
No necesita ningún hardware, así que es lo primero que conviene correr en un computador nuevo.

Cómo se usa:
  python 06_simular_sesion.py                       5 minutos, ADS1115 con su oscilador interno desviado un 3.1 %
  python 06_simular_sesion.py --escenario timer     muestreo con el temporizador del ESP32 (desviación de 42 ppm)
  python 06_simular_sesion.py --dur 600             sesión de 10 minutos

Compara cuatro formas de ubicar el ECG en la línea de tiempo del audio contra la verdad:
  A. usar la fs nominal desde el primer paquete (la forma ingenua)
  B. usar la hora de llegada de cada paquete (lo típico en scripts de BLE)
  C. usar la envolvente inferior (lo que hace este sistema)
  D. lo mismo que C, más la calibración con pitidos al inicio y al final
También mide qué tan bien se detectan los latidos, los pulsos musicales y la sincronía. Genera reporte.html y validacion.html en datos/sesion_simulada_<escenario>/.
"""
import argparse, json, os, webbrowser
import numpy as np, pandas as pd
import plotly.graph_objects as go
import config
from nucleo.simulador import simular
from nucleo import analisis as A, reporte

# Argumentos: duración, tipo de reloj simulado, semilla aleatoria (para que el resultado sea repetible) y si se abre el navegador
ap = argparse.ArgumentParser()
ap.add_argument('--dur', type=float, default=300)
ap.add_argument('--escenario', default='ads1115', choices=['ads1115', 'timer'])
ap.add_argument('--semilla', type=int, default=7)
ap.add_argument('--no-abrir', action='store_true')
a = ap.parse_args()

# Generamos la sesión simulada con el mismo formato de archivos que una sesión real, y la analizamos igual que una real
ruta = os.path.join(config.RUTA_DATOS, f'sesion_simulada_{a.escenario}')
simular(ruta, a.dur, a.escenario, a.semilla)
print()
R = A.analizar(ruta, config.ANALISIS, config.ECG)
A.guardar(R, ruta)
reporte.generar(R, os.path.join(ruta, 'reporte.html'), titulo='Sesión simulada (verdad conocida)')

# Parte 1. Comparación de los cuatro métodos para poner el ECG en el tiempo

# Valores reales con los que se generó la simulación
v = json.load(open(os.path.join(ruta, 'verdad.json')))      
s = A.cargar_sesion(ruta); t0 = s['meta']['t0']
p = s['ecg_paq']; n_ult = (p['n0'] + p['k'] - 1).values; tl = p['t_llegada'].values - t0
fs_nom = v['fs_ecg_nominal']

# Hora verdadera de la muestra n, según los parámetros de la simulación
verdad = lambda n: v['T0_ecg'] + (n - v['n_ini']) / v['fs_ecg_real']
# Primera muestra de cada paquete
n = p['n0'].values
aj = R['reloj_ecg']; val = R['validacion']
#Hora estimada de cada paquete con cada método
met = {'A: fs nominal': tl[0] + (n - n_ult[0]) / fs_nom,
       'B: llegada del paquete': tl - (n_ult - n) / fs_nom,
       'C: envolvente inferior': aj['a'] + aj['b'] * n}
tc = met['C: envolvente inferior']; met['D: C + pitidos'] = tc + val['c0'] + val['c1'] * tc
#Error de cada método frente a la verdad, en milisegundos, y una tabla resumen
filas, err = [], {}
for k, tm in met.items():
    e = 1e3 * (tm - verdad(n)); err[k] = e
    filas.append(dict(metodo=k, media_ms=e.mean(), sd_ms=e.std(), p95_abs_ms=np.percentile(np.abs(e), 95),
                      max_abs_ms=np.abs(e).max(), error_final_ms=e[-50:].mean()))
tab = pd.DataFrame(filas); tab.to_csv(os.path.join(ruta, 'comparacion_relojes.csv'), index=False, float_format='%.3f')
pd.set_option('display.width', 200)
print('\nError de tiempo del ECG respecto a la verdad (ms):\n' + tab.round(2).to_string(index=False))


# Parte 2. Qué tan bien se detectan los latidos y los pulsos comparados con la verdad
def match(det, ver, tol):
    """Empareja cada evento detectado con el verdadero más cercano. Cuenta aciertos (error menor que tol) y devuelve sus errores en ms."""
    d = det[:, None] - ver[None, :]; j = np.argmin(np.abs(d), 1); e = d[np.arange(len(j)), j]; ok = np.abs(e) < tol
    return ok.sum(), len(det), len(ver), 1e3 * e[ok]
#Picos R verdaderos, quitando el primer y el último medio segundo (donde el filtro tiene efecto de borde)
tr = pd.read_csv(os.path.join(ruta, 'verdad_r.csv')).t_r.values
tr = tr[(tr > R['t_ecg'][0] + 0.5) & (tr < R['t_ecg'][-1] - 0.5)]
tb = pd.read_csv(os.path.join(ruta, 'verdad_pulsos.csv')).t_pulso.values
# Tolerancias: 80 ms para los picos R y 70 ms para los pulsos musicales
hr, nr, vr, er = match(R['t_r'], tr, 0.08); hb, nb, vb, eb = match(R['t_b'], tb, 0.07)
vs = pd.read_csv(os.path.join(ruta, 'verdad_series.csv'))
bpm_v = np.interp(R['tg'], vs.t, vs.bpm); e_bpm = R['bpm_g'] - bpm_v
#Sensibilidad (cuántos verdaderos se encontraron) y valor predictivo positivo (cuántos detectados eran reales)
det = dict(R_sensibilidad=hr / vr, R_ppv=hr / nr, R_error_sd_ms=er.std(),
           pulsos_sensibilidad=hb / vb, pulsos_ppv=hb / nb, pulsos_error_sd_ms=eb.std(),
           tempo_error_mediano_bpm=float(np.nanmedian(np.abs(e_bpm))))
#En la simulación solo hay acople real en el tramo "musica_72bpm". En los otros tramos con música, cualquier sincronía detectada sería un falso positivo
seg = R['segmentos'].set_index('segmento')
det.update(sync_en_tramo_acoplado_pct=seg.loc['musica_72bpm', 'pct_sync_sig'],
           falsos_positivos_sin_acople_pct=float(np.nanmean(seg.loc[['aceleracion', 'musica_100bpm'], 'pct_sync_sig'])))
json.dump({k: float(x) for k, x in det.items()}, open(os.path.join(ruta, 'validacion_deteccion.json'), 'w'), indent=2)
print('\nDetección vs verdad:')
for k, x in det.items(): print(f'  {k:34s} {x:8.3f}')

# Parte 3. Figura del error de cada método a lo largo de la sesión, en escala logarítmica
fig = go.Figure()
cols = ['#e5484d', '#f59e0b', '#3e63dd', '#12a594']
tt = verdad(n)
# Se grafica 1 de cada 10 puntos para que el HTML no pese tanto.
for (k, e), c in zip(err.items(), cols):
    sl = slice(None, None, 10)
    fig.add_scatter(x=tt[sl], y=np.abs(e[sl]) + 1e-3, name=k, line=dict(color=c, width=2))
fig.update_layout(title='Error de sincronización del ECG vs. tiempo (escala log)', yaxis_type='log', template='plotly_white',
                  xaxis_title='Tiempo de sesión (s)', yaxis_title='|error| (ms)', height=520)
fig.write_html(os.path.join(ruta, 'validacion.html'))
print(f"\nReportes: {ruta}/reporte.html: {ruta}/validacion.html")
if not a.no_abrir:
    webbrowser.open('file://' + os.path.abspath(os.path.join(ruta, 'reporte.html')))
