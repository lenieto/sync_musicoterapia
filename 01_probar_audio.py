"""
01_probar_audio.py

Prueba la entrada de audio del computador antes de una sesión. Sirve para saber si el micrófono
está captando la música y si la tarjeta de sonido se comporta bien.

Cómo se usa:
  python 01_probar_audio.py: lista los dispositivos y prueba la entrada por defecto

Mientras graba muestra un vúmetro en la terminal. Al final dice la latencia que reporta CoreAudio, 
cuánto se desvía el reloj de la tarjeta de sonido respecto al reloj del computador, y guarda
prueba_audio.wav para escucharlo.
"""
import argparse, time
import numpy as np
import config
from nucleo.audio import CapturaAudio, listar_dispositivos
from nucleo.reloj import ajuste_ls, deriva_ppm

# Argumentos de la línea de comandos: qué dispositivo probar y cuántos segundos grabar
ap = argparse.ArgumentParser()
ap.add_argument('--dispositivo', default=config.AUDIO['dispositivo'])
ap.add_argument('--seg', type=float, default=10)
a = ap.parse_args()
# Si el dispositivo se escribió como número ("2"), lo pasamos a entero. Si es un nombre, se deja como texto
disp = int(a.dispositivo) if isinstance(a.dispositivo, str) and a.dispositivo.isdigit() else a.dispositivo

# Mostramos todos los dispositivos de audio del computador para que se pueda escoger el correcto
print('\nDispositivos de audio (> = entrada por defecto, < = salida por defecto):\n')
print(listar_dispositivos())

# Abrimos la captura de audio con la configuración de config.py y la empezamos a guardar en prueba_audio.wav
cfg = config.AUDIO
cap = CapturaAudio(cfg['fs'], disp, cfg['canales'], cfg['bloque'], ruta_wav='prueba_audio.wav').iniciar()
print(f"\nGrabando {a.seg:.0f} s de: {cap.nombre_disp}, {cfg['fs']} Hz, latencia reportada {1e3 * cap.lat:.1f} ms")
print('Toquen la guitarra/ hablen/ den golpecitos al micrófono para ver si entra señal y si hay saturación')

# Vúmetro en la terminal: cada 80 ms leemos el nivel en dBFS y dibujamos una barra de 40 caracteres
# También guardamos el nivel más alto (pico) para revisar al final si hubo señal o saturación
pico, t_fin = -120, time.time() + a.seg
while time.time() < t_fin:
    db = cap.nivel_db; pico = max(pico, db)
    n = int(np.clip((db + 80) / 80, 0, 1) * 40)   # Pasa de -80 a 0 dBFS a una barra de 0 a 40 caracteres
    print('\r  |' + '█' * n + ' ' * (40 - n) + f'| {db:6.1f} dBFS  (pico {pico:5.1f})', end='', flush=True)
    time.sleep(0.08)
cap.detener()

# Con las marcas de tiempo de cada bloque (número de muestra, hora del computador) ajustamos una recta
# La pendiente da la frecuencia de muestreo real de la tarjeta, y de ahí sale la deriva en ppm
m = np.array(cap.marcas)
aj = ajuste_ls(m[:, 0], m[:, 1])
print(f"\n\nReloj de la tarjeta: {aj['fs']:.3f} Hz efectivos ({deriva_ppm(aj['fs'], cfg['fs']):+.1f} ppm vs reloj del Mac)")
print(f"Jitter de las marcas de tiempo: p95 {aj['jitter_p95_ms']:.3f} ms, xruns (bloques perdidos): {cap.xruns}")
print('Guardado: prueba_audio.wav')

# Avisos útiles según el nivel máximo que se alcanzó
if pico < -70:
    # Casi no entró señal: lo más común es que la Terminal no tenga permiso de usar el micrófono
    print('La señal es casi nula. En Mac: Ajustes del Sistema, Privacidad y seguridad, Micrófono activen la Terminal (o VS Code). Revisen también el dispositivo de entrada elegido.')
elif pico > -1:
    # La señal llegó a 0 dBFS, o sea que se saturó y hay que bajar la ganancia de entrada
    print('Hubo saturación. Bajen la ganancia de entrada en Configuración de Audio MIDI.')
