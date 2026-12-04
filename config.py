# Configuración general del sistema de sincronización entre ECG y música.
#
# Este es el único archivo que normalmente hay que tocar para adaptar el sistema a otro montaje
# (otro computador, otra tarjeta de sonido, otro firmware del ESP32, etc.). Todos los scripts
# numerados (01 a 07) leen sus parámetros de aquí.


# Parámetros del audio, es decir, de la tarjeta de sonido del computador por donde entra la música.
AUDIO = dict(
    fs=48000,          # Frecuencia de muestreo en Hz. Usamos 48 kHz porque es la nativa de CoreAudio en Mac y así no hay remuestreo.
    canales=1,         # Un solo canal (mono), que es lo que entrega el micrófono del Mac o un micrófono de contacto.
    dispositivo=None,  # None usa la entrada por defecto. Para otra entrada pongan el índice o el nombre que muestra 01_probar_audio.py.
    salida=None,       # Salida por donde suena el estímulo grabado (audífonos de cable). None usa la salida por defecto.
    bloque=512,        # Muestras que entrega la tarjeta en cada llamada (unos 10.7 ms a 48 kHz). Si aparecen cortes, súbanlo a 1024.
    subtipo='PCM_24',  # Formato con el que se guarda el audio.wav (24 bits).
)


# Parámetros del ECG, que llega del circuito propio (INA333 + ADS1115 + ESP32).
ECG = dict(
    fuente='ble',            # De dónde llega el ECG: 'ble' (Bluetooth), 'serial' (cable USB) o 'sim' (datos simulados, sin hardware).
    fs_nominal=400,          # Frecuencia de muestreo que dice el firmware ViewEXG (dataFsHz en ViewEXG.py). La real se estima en cada sesión.

    # Datos de la conexión Bluetooth (BLE).
    nombre_ble='ViewEXG-D02',  # Nombre con el que se anuncia el ESP32. Se puede ver con: python 02_probar_ecg.py --escanear
    uuid_notif='980d0c33-ada0-4a16-a6f5-499477dcfefd',  # Característica BLE de tipo "notify" por la que llegan los paquetes de ViewEXG.
    uuid_rx=None,            # Característica para mandarle órdenes al ESP32 (pedir un pitido). ViewEXG no la tiene, por eso queda en None.

    # Formato de cada paquete que manda el ESP32. La función que lo interpreta es parsear_paquete() en nucleo/ecg.py.
    #   'viewexg': el primer valor int16 es un contador de paquetes y el resto son las muestras int16 (firmware de Mario Valderrama).
    #   '<IB10h': firmware de referencia de la carpeta firmware/ (contador uint32 + banderas uint8 + 10 muestras int16).
    formato='viewexg',
    con_contador=True,       # True: se usa el contador del paquete para numerar las muestras y detectar paquetes perdidos.
                             # False: se numeran en orden de llegada, suponiendo que nunca se pierde un paquete.

    # Datos de la conexión por cable USB (solo se usan si fuente='serial').
    puerto='auto',           # 'auto' busca solo el puerto del ESP32 (/dev/cu.usbserial*, /dev/cu.SLAB*, /dev/cu.wchusbserial*...).
    baudios=921600,          # Velocidad del puerto serial. Tiene que coincidir con la del firmware.

    # Conversión de las cuentas del ADS1115 a microvoltios en el electrodo.
    lsb_v=1.024 / 32768,     # Voltios por cuenta del ADS1115 con GAIN_FOUR (rango de más o menos 1.024 V).
    ganancia_ina=100.0,      # Ganancia total de la etapa analógica (INA333 + filtros). Si cambian el circuito, hay que ajustar este valor.
)


# Parámetros de la validación de la sincronización con pitidos (buzzer).
SYNC = dict(
    pitidos_inicio_fin=0,    # Cuántos pitidos pedir al iniciar y al terminar la sesión. 0 los desactiva (ViewEXG no tiene buzzer).
    f_buzzer=2700,           # Frecuencia en Hz del buzzer activo. Se saca de la hoja de datos del buzzer que usen.
)


# Parámetros del análisis de las señales (en vivo y después de la sesión).
ANALISIS = dict(
    red_electrica=60,        # Frecuencia de la red eléctrica en Colombia (Hz). Se usa para el filtro notch del ECG.
    bpm_min=40, bpm_max=180, # Rango de tempos musicales que se buscan, en pulsos por minuto.
    tempo_ref=90,            # Tempo "esperado" en BPM. Ayuda a no confundir un tempo con su doble o su mitad.
    ventana_tempo_s=8,       # Duración en segundos de cada ventana para estimar el tempo.
    ventana_sync_s=30,       # Duración en segundos de cada ventana para calcular el índice de sincronización.
    paso_s=1.0,              # Cada cuántos segundos se mueve la ventana.
    n_surrogados=200,        # Número de surrogados para calcular el umbral de significancia del índice.
    umbral_musica_dbfs=-50,  # En vivo: nivel mínimo del audio (dBFS) para decir que hay música. Si muestra "SIN MÚSICA" con música, bájenlo (p. ej. -60).
    umbral_ritmo=0.15,       # En vivo: qué tan rítmico debe ser el sonido (autocorrelación mínima) para tomarlo como música.
)

# Carpeta donde se guardan todas las sesiones grabadas.
RUTA_DATOS = 'datos'
