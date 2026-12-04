"""
04_analizar_sesion.py

Analiza una sesión ya grabada y genera el reporte HTML interactivo.

Cómo se usa:
  python 04_analizar_sesion.py: analiza la sesión más reciente de la carpeta datos/
  python 04_analizar_sesion.py datos/P01_S01_20261127_142359: analiza una sesión específica
  python 04_analizar_sesion.py --no-abrir: no abre el navegador al terminar

Archivos que quedan en la carpeta de la sesión: reporte.html, resumen.json, resumen_segmentos.csv,
series_1hz.csv (FC, tempo y respiración segundo a segundo), indice_sync.csv, picos_r.csv y pulsos.csv
"""
import argparse, os, webbrowser
import config
from nucleo import analisis as A, reporte

# Argumentos: ruta de la sesión (opcional), si se abre o no el navegador y si el reporte carga Plotly desde internet
ap = argparse.ArgumentParser()
ap.add_argument('ruta', nargs='?')
ap.add_argument('--no-abrir', action='store_true')
ap.add_argument('--cdn', action='store_true', help='reporte liviano (Plotly desde internet)')
a = ap.parse_args()

# Si no se dio una ruta, se toma la última sesión guardada en  la carpetadatos
ruta = a.ruta or A.ultima_sesion(config.RUTA_DATOS)
print(f'Analizando {ruta}\n')

# Análisis completo: reloj, ECG, música e índices de arrastre. Si existe datos/calibracion.json, se usa para corregir el desfase
R = A.analizar(ruta, config.ANALISIS, config.ECG, A.cargar_calibracion(config.RUTA_DATOS), f_buzzer=config.SYNC['f_buzzer'])
# Guardamos los resultados en CSV y JSON dentro de la carpeta de la sesión
A.guardar(R, ruta)
# Generamos el reporte. Por defecto Plotly va incluido dentro del HTML para que funcione sin internet (pesa unos 5 MB)
html = reporte.generar(R, os.path.join(ruta, 'reporte.html'), plotly_js='cdn' if a.cdn else 'inline',
                       titulo=f"Sesión {os.path.basename(os.path.normpath(ruta))}")
# Tabla resumen por segmento (línea base, música, etc.) en la terminal
print('\n' + R['segmentos'].round(2).to_string(index=False))
print(f'\nReporte: {html}')
if not a.no_abrir: webbrowser.open('file://' + os.path.abspath(html))
