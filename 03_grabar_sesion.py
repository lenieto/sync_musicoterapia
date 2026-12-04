"""
03_grabar_sesion.py

Es el script principal: graba una sesión de musicoterapia con el ECG y la música sincronizados,
y abre el tablero en vivo para el musicoterapeuta.
Al ejecutarlo primero aparece una ventana para registrar al participante (código, sesión y grupo).
La carpeta de la sesión queda como datos/P01_S01_AAAAMMDD_HHMMSS y esos datos se guardan en meta.json.

Cómo usarlo:
  python 03_grabar_sesion.py: ECG por Bluetooth y micrófono del computador, con tablero
  python 03_grabar_sesion.py --ecg serial: ESP32 conectado por cable USB
  python 03_grabar_sesion.py --estimulo cancion.wav: reproduce una canción por audífonos de cable
  python 03_grabar_sesion.py --metronomo 0:70,60:70,150:100,240:100: metrónomo con tempo variable (sirve para probar el sistema)
  python 03_grabar_sesion.py --ecg sim --audio sim: demostración completa sin ningún hardware
  python 03_grabar_sesion.py --sin-vivo --duracion 600 --nombre P01: solo graba, sin tablero
Si se agrega --analizar, al terminar se genera el reporte de la sesión.

Teclas del tablero: Espacio marca un evento, 
1 línea base, 
2 música, 
3 pausa, 
4 fin, 
P pitido, 
Q guarda y sale.
Si el firmware tiene buzzer, se piden pitidos de sincronización al inicio y al final (ver SYNC en config.py).
Con ViewEXG no hay buzzer, así que la tecla P no hace nada.
"""
import argparse, json, os, sys, threading, time, webbrowser
from datetime import datetime
import config
from nucleo.sesion import Grabador
from nucleo.audio import ReproductorEstimulo, FuenteAudioSimulada, generar_metronomo
from nucleo import analisis as A, reporte

# Opciones de la línea de comandos. Las que no se escriban toman el valor de config.py
ap = argparse.ArgumentParser()
ap.add_argument('--nombre', help='código del participante (si no, se pide en la ventana inicial)')
ap.add_argument('--ecg', default=config.ECG['fuente'], choices=['ble', 'serial', 'sim'])
ap.add_argument('--audio', default='mic', choices=['mic', 'sim'])
ap.add_argument('--dispositivo', default=config.AUDIO['dispositivo'], help='entrada de audio (índice o nombre)')
ap.add_argument('--salida', default=config.AUDIO['salida'], help='salida para el estímulo (audífonos)')
ap.add_argument('--estimulo', help='.wav a reproducir por audífonos durante la sesión')
ap.add_argument('--metronomo', help='perfil t:bpm separado por comas, p.ej. 0:70,60:70,150:100')
ap.add_argument('--sin-vivo', action='store_true')
ap.add_argument('--duracion', type=float, help='segundos (si no, hasta Q o Ctrl+C)')
ap.add_argument('--analizar', action='store_true')
a = ap.parse_args()
# Pequeña ayuda: si un dispositivo se escribió como número ("2") lo convierte a entero; si no, lo deja igual
num = lambda v: int(v) if isinstance(v, str) and v.isdigit() else v

# Texto que se muestra en la ventana de registro según de dónde venga el ECG
NOMBRE_ECG = {'ble': f"Bluetooth ({config.ECG['nombre_ble']})", 'serial': 'Cable USB', 'sim': 'Simulación'}


def nombre_entrada(disp):
    #Devuelve el nombre legible del dispositivo de audio de entrada (para mostrarlo en la ventana de registro)
    try:
        import sounddevice as sd
        return sd.query_devices(disp, 'input')['name']
    except Exception:
        return 'Entrada por defecto'


def anotar_participante(ruta, datos):
    #Agrega los datos del participante (código, sesión, grupo, observaciones) al meta.json de la sesión
    p = os.path.join(ruta, 'meta.json')
    try:
        m = json.load(open(p, encoding='utf-8')); m['participante'] = datos
        json.dump(m, open(p, 'w', encoding='utf-8'), indent=2, ensure_ascii=False, default=str)
    except Exception as e:
        print('No se pudo anotar el participante en meta.json:', e)

# Paso 0. Si se va a reproducir una canción, revisamos que el archivo exista antes de abrir cualquier ventana
# También limpiamos comillas y espacios, que aparecen cuando se arrastra el archivo a la Terminal
if a.estimulo:
    ruta_est = os.path.abspath(os.path.expanduser(a.estimulo.strip().strip("'\"")))
    if not os.path.isfile(ruta_est):
        sys.exit(f'No encuentro el archivo de música: {ruta_est}\n'
                 'Escriban la ruta completa o arrastren el archivo a la Terminal después de --estimulo.')


# Paso 1. Datos del participante
if a.sin_vivo and a.nombre:
    # Sin tablero y con el código escrito en la terminal: no se abre la ventana de registro
    part = dict(codigo=a.nombre, sesion=None, grupo=None, observaciones='',
                registrado=datetime.now().isoformat(timespec='seconds'))
    carpeta = a.nombre
else:
    # Con tablero: se abre la ventana de registro. Si la cancelan, no se graba nada
    from nucleo import vivo
    part = vivo.pedir_participante(NOMBRE_ECG[a.ecg], 'Simulación' if a.audio == 'sim' else nombre_entrada(num(a.dispositivo)),
                                   codigo=a.nombre or '', ruta_datos=config.RUTA_DATOS)
    if part is None:
        print('Sesión cancelada.'); sys.exit(0)
    # Nombre de la carpeta: código, número de sesión, fecha y hora. Por ejemplo P03_S01_20261127_142359
    carpeta = f"{part['codigo']}_S{part['sesion']:02d}_{datetime.now():%Y%m%d_%H%M%S}"

# Paso 2. Preparamos las fuentes de ECG y de audio
cfg_e = dict(config.ECG, fuente=a.ecg); cfg_a = dict(config.AUDIO, dispositivo=num(a.dispositivo))
sim_ecg, audio, sim = None, None, None
# Si alguna de las dos fuentes es simulada, generamos una sesión sintética completa de donde sacar los datos
if 'sim' in (a.ecg, a.audio):
    from nucleo.simulador import simular
    print('Preparando datos simulados...')
    sim = simular(os.path.join(config.RUTA_DATOS, '_fuente_simulada'), dur=a.duracion or 300, log=lambda *x: None)
if a.ecg == 'sim':
    cfg_e['fs_nominal'] = sim['fs_nom']
    # Paquetes simulados del ECG. Si el audio también es simulado, se alinean los dos al mismo origen de tiempo
    sim_ecg = dict(paquetes=sim['paquetes'], t_llegadas=sim['t_llegadas'],
                   t_origen=sim['T0_audio'] if a.audio == 'sim' else None)
if a.audio == 'sim':
    # Audio simulado: reproduce en tiempo real la guitarra sintética como si entrara por el micrófono
    audio = FuenteAudioSimulada(sim['audio'], fs=sim['fs_audio'], bloque=cfg_a['bloque'])

# Estímulo opcional por audífonos: una canción grabada o un metrónomo generado aquí mismo
est = None
if a.estimulo or a.metronomo:
    if a.estimulo:
        import soundfile as sf
        try:
            x, fs = sf.read(ruta_est, dtype='float32')
        except Exception as e:
            sys.exit(f'No pude leer {os.path.basename(ruta_est)} ({e}).\n'
                     'Usen .wav, .mp3, .flac o .aif. Para un .m4a: afconvert -f WAVE -d LEI16 cancion.m4a cancion.wav')
    else:
        # El perfil del metrónomo viene como "t:bpm,t:bpm,...". Por ejemplo 0:70,60:70,150:100 sube de 70 a 100 BPM
        perfil = [tuple(map(float, p.split(':'))) for p in a.metronomo.split(',')]
        x, _ = generar_metronomo(perfil, cfg_a['fs']); fs = cfg_a['fs']
    est = ReproductorEstimulo(x, fs, num(a.salida), cfg_a['bloque'])
    print(f'Estímulo: {len(x) / fs:.0f} s por {"salida por defecto" if a.salida is None else a.salida} (usen audífonos)')

# Paso 3. Grabación. El Grabador arranca el audio, el ECG y el estímulo, y va guardando todo en la carpeta de la sesión
g = Grabador(cfg_a, cfg_e, config.RUTA_DATOS, carpeta, audio=audio, estimulo=est, sim_ecg=sim_ecg).iniciar()
print(f"Participante {part['codigo']}, grabando en {g.ruta}")
kp = config.SYNC['pitidos_inicio_fin']
if kp:
    # Pitidos de sincronización al inicio. Se esperan hasta que ya esté llegando ECG (máximo 20 s) y se hacen en otro hilo para no frenar el tablero
    def _inicio():
        t = time.time()
        while g.n_ecg == 0 and time.time() - t < 20: time.sleep(0.2)
        time.sleep(2); g.pitidos(kp)
    threading.Thread(target=_inicio, daemon=True).start()
if not a.sin_vivo:
    # Con tablero: el programa se queda aquí hasta que se cierre la ventana (o se oprima Q). Al cerrar se guarda todo
    vivo.lanzar(g, config.ANALISIS, cfg_e, participante=part, pitidos_fin=kp)
else:
    # Sin tablero: mostramos una línea de estado en la terminal hasta cumplir la duración o hasta Ctrl+C
    try:
        while a.duracion is None or g.duracion() < a.duracion:
            fs_ecg = g.reloj_ecg.info.get('fs', float('nan'))
            print(f"\r  {g.duracion():6.1f} s   audio {g.audio.nivel_db:6.1f} dBFS   ECG {g.fuente.estado}   "
                  f"{g.n_ecg} muestras   fs {fs_ecg:.2f} Hz   ", end='', flush=True)
            # Si se está reproduciendo una canción y no se dio duración, la sesión termina cuando la canción acaba.
            if est is not None and est.terminado.is_set() and a.duracion is None: break
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    # Pitidos de cierre (si están activados) y guardado final
    if kp: g.pitidos(kp, esperar=True); time.sleep(0.8)
    print('\nGuardado en', g.detener())
# Agregamos al meta.json los datos del participante que se llenaron en la ventana de registro
anotar_participante(g.ruta, part)

# Paso 4 (opcional). Análisis completo de la sesión y reporte HTML, que se abre solo en el navegador
if a.analizar:
    R = A.analizar(g.ruta, config.ANALISIS, cfg_e, A.cargar_calibracion(config.RUTA_DATOS), f_buzzer=config.SYNC['f_buzzer'])
    A.guardar(R, g.ruta)
    html = reporte.generar(R, os.path.join(g.ruta, 'reporte.html'), titulo=f"Participante {part['codigo']}")
    webbrowser.open('file://' + os.path.abspath(html))
