"""
05_validar_sincronizacion.py

Mide el error real de sincronización entre el audio y el ECG usando eventos físicos que quedan
registrados en las dos señales al mismo tiempo.

Hay dos métodos. Para cualquiera de los dos, primero se graba una sesión corta (2 a 5 min) con 03_grabar_sesion.py.
pitido (aún no ha sido probado):   el ESP32 hace sonar un buzzer y marca la muestra exacta en que sonó (bit 0 de las banderas).
El micrófono escucha el pitido, así que el desfase es la hora en el audio menos la hora en el ECG. Es el método más preciso (menos de 1 ms), pero necesita el firmware de referencia con buzzer.
claqueta o aplauso: sirve cuando no hay buzzer (como con ViewEXG). En silencio, se dan golpecitos secos con un lápiz
sobre el electrodo o el cable, cerca del micrófono, más o menos cada 5 s (8 a 10 golpes).
El golpe aparece como un artefacto en el ECG y como un clic en el audio. La precisión es de unos pocos milisegundos.

Cómo se usa:
  python 05_validar_sincronizacion.py: última sesión, método pitido
  python 05_validar_sincronizacion.py datos/sesion_X --modo claqueta: una sesión específica con el método de claqueta
  python 05_validar_sincronizacion.py --guardar: además guarda el resultado en datos/calibracion.json

El archivo calibracion.json se aplica automáticamente en el análisis de las sesiones que no tienen pitidos.
"""
import argparse, json, os
from datetime import datetime
import numpy as np
import plotly.graph_objects as go
import config
from nucleo import analisis as A

# Argumentos: qué sesión, qué método, frecuencia del buzzer y si se guarda la calibración
ap = argparse.ArgumentParser()
ap.add_argument('ruta', nargs='?')
ap.add_argument('--modo', default='pitido', choices=['pitido', 'claqueta'])
ap.add_argument('--f-buzzer', type=float, default=2700)
ap.add_argument('--guardar', action='store_true')
a = ap.parse_args()

#Cargamos la sesión y reconstruimos los relojes del ECG y del audio
ruta = a.ruta or A.ultima_sesion(config.RUTA_DATOS)
s = A.cargar_sesion(ruta)
ae, aa = A.reloj_ecg(s), A.reloj_audio(s)
print(f"Sesión {ruta}\nECG: fs real {ae['fs']:.3f} Hz ({ae['deriva_ppm']:+.0f} ppm), jitter p95 {ae['jitter_p95_ms']:.1f} ms, "
      f"pérdidas {ae['perdidas_pct']:.2f} %\nAudio: deriva {aa['deriva_ppm']:+.1f} ppm vs reloj del Mac\n")

if a.modo == 'pitido':
    # Método del pitido: buscamos cada pitido en el audio cerca de donde el ECG dice que sonó
    v = A.validar_sync(s, ae, aa, a.f_buzzer)
    if v is None: raise SystemExit('No hay muestras con bandera de pitido (bit0). ¿El firmware tiene el buzzer activo?')
    # Nos quedamos solo con los pitidos que sí se detectaron bien en el audio
    t_ev, off = v['t_eventos'][v['validos']], v['desfases_s'][v['validos']]
    print(f"Pitidos: {v['detectados']}/{v['n_eventos']} detectados en el audio")
else:
    # Método de la claqueta: detectamos los golpes por separado en el ECG y en el audio, y luego los emparejamos
    
    # Microvoltios por cuenta del ADS1115
    lsb = config.ECG['lsb_v'] / config.ECG['ganancia_ina'] * 1e6 
    t_e, x, _, _ = A.preparar_ecg(s, ae, lsb)
    # En el ECG el golpe se ve mejor entre 5 y 150 Hz. En el audio, el clic del lápiz está entre 1 y 8 kHz
    g_ecg = A.detectar_golpes(x, ae['fs'], t_e, banda=[5, min(150, 0.45 * ae['fs'])])
    t_aud = aa['a'] + aa['b'] * np.arange(len(s['audio']))
    g_aud = A.detectar_golpes(s['audio'], s['fs_audio'], t_aud, banda=[1000, 8000])
    par = A.emparejar(g_ecg, g_aud)
    print(f'Golpes: {len(g_ecg)} en ECG, {len(g_aud)} en audio, {len(par)} emparejados')
    if len(par) < 3: raise SystemExit('Muy pocos golpes emparejados: den golpes más secos y separados (≥ 3 s), en silencio')
    t_ev, off = par[:, 0], par[:, 1]
    # Descartamos los pares cuyo desfase se aleja más de 20 ms de la mediana (seguramente fueron mal emparejados)
    ok = np.abs(off - np.median(off)) < 0.02; t_ev, off = t_ev[ok], off[ok]
    if ok.mean() < 0.6 or len(off) < 3:
        raise SystemExit('Los golpes emparejados no son consistentes entre sí: repitan la claqueta en silencio')

# Ajustamos una recta desfase = c0 + c1 * tiempo. Si la grabación es corta (menos de 30 s entre eventos) no tiene sentido estimar una pendiente, y solo se usa el promedio.
c1, c0 = np.polyfit(t_ev, off, 1) if len(off) > 2 and np.ptp(t_ev) > 30 else (0.0, np.mean(off))
res = off - (c0 + c1 * t_ev)    # Lo que queda después de quitar la tendencia.
print(f"\nDesfase medio audio − ECG : {1e3 * np.mean(off):+.2f} ms")
print(f"Dispersión (sd): {1e3 * np.std(off):.2f} ms   (tras corregir tendencia: {1e3 * np.std(res):.2f} ms)")
print(f"Error máximo: {1e3 * np.max(np.abs(off - np.mean(off))):.2f} ms")
print(f"Deriva residual: {1e3 * c1 * 60:+.3f} ms/min")
print('\nInterpretación: el desfase medio es la latencia fija (BLE mínima + recorrido acústico) que se resta;\n'
      'la dispersión es la precisión real de la sincronización. Para musicoterapia (pulsos de ~500–1000 ms)\n'
      'una precisión < 10 ms equivale a < 4° de fase')

# Gráfica de los desfases de cada evento y la tendencia ajustada. Se guarda en la carpeta de la sesión
fig = go.Figure(go.Scatter(x=t_ev, y=1e3 * off, mode='markers', marker=dict(size=10, color='#12a594'), name='eventos'))
fig.add_scatter(x=t_ev, y=1e3 * (c0 + c1 * t_ev), mode='lines', line=dict(dash='dot', color='#8b8d98'), name='tendencia')
fig.update_layout(title=f'Validación de sincronización ({a.modo}), sd = {1e3 * np.std(off):.2f} ms', template='plotly_white',
                  xaxis_title='Tiempo de sesión (s)', yaxis_title='Desfase audio − ECG (ms)')
fig.write_html(os.path.join(ruta, 'validacion_sync.html'))
print(f"\nGráfica: {os.path.join(ruta, 'validacion_sync.html')}")

# Si se pidió, guardamos el desfase medio como calibración para las sesiones que no tengan pitidos
if a.guardar:
    cal = dict(desfase_ms=1e3 * float(np.mean(off)), sd_ms=1e3 * float(np.std(off)), n_eventos=int(len(off)),
               metodo=a.modo, sesion=os.path.basename(os.path.normpath(ruta)), fecha=datetime.now().isoformat(timespec='seconds'))
    json.dump(cal, open(os.path.join(config.RUTA_DATOS, 'calibracion.json'), 'w'), indent=2)
    print(f"Calibración guardada en {config.RUTA_DATOS}/calibracion.json")
