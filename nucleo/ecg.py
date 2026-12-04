# ecg.py

#Fuentes de ECG: Bluetooth (con la librería bleak), cable USB (con pyserial) y simulada.

#Las tres entregan los paquetes de la misma forma, llamando a una función:
    #al_recibir(n0, muestras, banderas, t_llegada)
      #n0         número (contador) de la PRIMERA muestra del paquete
      #muestras   arreglo np.int16 con las cuentas del ADS1115
      #banderas   el bit 0 indica que en la muestra n0 sonó el pitido de sincronización (buzzer)
      #t_llegada  hora del reloj maestro (reloj.ahora()) en que llegó el paquete
#Así el resto del programa no necesita saber de dónde viene el ECG.

import struct, threading, asyncio, glob, time
import numpy as np
from .reloj import ahora

# Por el cable USB, cada paquete del firmware de referencia empieza con estos dos bytes para poder encontrarlo
CABECERA_SERIAL = b'\xA5\x5A'


def parsear_paquete(datos, formato='<IB10h', con_contador=True):
    #Convierte los bytes que manda el ESP32 en una lista [(n0, muestras, banderas), ...].
    #Formatos que entiende (en la notación de struct de Python):
    #  'viewexg'  int16 contador de paquetes + N muestras int16 (firmware ViewEXG de Mario)
    #  '<IB10h'   uint32 contador + uint8 banderas + 10 muestras int16 (firmware de referencia)
    #  '<I10h'    uint32 contador + 10 muestras int16
    #  '<10h'     solo muestras (con_contador=False, el contador se infiere en orden de llegada)
    #Si se usa otro firmware con otro formato, solo hay que editar esta función.
    #Un mismo envío BLE puede traer varios paquetes pegados, por eso se recorren todos.
    
    if formato == 'viewexg':
        # ViewEXG: el primer valor es un contador de paquetes y el resto son las muestras
        v = np.frombuffer(datos[:len(datos) // 2 * 2], '<i2')
        # El contador se lee como uint16 (de 0 a 65535) y da la vuelta cada 13.6 min aprox
        m, c = v[1:].copy(), int(v[0]) & 0xFFFF       
        # Guardamos entre llamadas el último contador y cuántas vueltas ha dado, para que la numeración nunca se reinicie
        e = parsear_paquete.__dict__.setdefault('vx', {'ult': None, 'vueltas': 0})
        # Si cae de golpe, es porque dio la vuelta
        if e['ult'] is not None and c < e['ult'] - 32768: e['vueltas'] += 1   
        e['ult'] = c
        # Número de la primera muestra = número de paquete (con vueltas) por muestras por paquete
        return [((c + 65536 * e['vueltas']) * len(m) if con_contador else None, m, 0)]
    # Formatos tipo struct (firmware de referencia)
    # Bytes que ocupa un paquete
    tam = struct.calcsize(formato)  
    # Formato sin el símbolo del orden de bytes             
    cuerpo = formato.lstrip('<>!=@')   
    # Si después del contador viene un byte de banderas            
    tiene_flags = cuerpo.startswith('IB')          
    salida = []
    for i in range(0, len(datos) - tam + 1, tam):
        v = struct.unpack_from(formato, datos, i)
        if con_contador and cuerpo.startswith('I'):
            n0, flags, m = (v[0], v[1], v[2:]) if tiene_flags else (v[0], 0, v[1:])
        else:
            n0, flags, m = None, 0, v
        salida.append((n0, np.array(m, np.int16), flags))
    return salida


class _BaseFuente(threading.Thread):
    #Parte común de todas las fuentes de ECG. Cada fuente corre en su propio hilo para no bloquear el resto del programa

    def __init__(self, al_recibir, fs_nominal):
        super().__init__(daemon=True)
        self.al_recibir, self.fs_nom = al_recibir, fs_nominal
        # Se activa para pedirle al hilo que termine
        self._parar = threading.Event()
        # Contador propio, para firmwares que no mandan contador.              
        self.n_inferido = 0                          
        self.estado, self.error, self.paquetes = 'iniciando', None, 0

    def _entregar(self, n0, m, flags, t):
        #Pasa un paquete ya interpretado a la función al_recibir. Si el paquete no trae contador, se numera en orden de llegada
        
        # Sin contador se asume que no se pierden paquetes
        if n0 is None:                               
            n0 = self.n_inferido
        self.n_inferido = n0 + len(m)
        self.paquetes += 1
        self.al_recibir(n0, m, flags, t)

    def detener(self):
        self._parar.set()

    def pedir_pitido(self):
        #Le pide al ESP32 un pitido de sincronización. Por defecto no hace nada (las fuentes que lo soportan lo reemplazan)
        return False


class FuenteBLE(_BaseFuente):
    #ESP32 por Bluetooth de baja energía (BLE). En Mac, la Terminal o VS Code necesitan permiso de Bluetooth

    def __init__(self, al_recibir, fs_nominal, nombre, uuid, formato, con_contador=True, uuid_rx=None):
        super().__init__(al_recibir, fs_nominal)
        self.nombre, self.uuid, self.formato, self.con_contador = nombre, uuid, formato, con_contador
        self.uuid_rx, self._cli, self._loop = uuid_rx, None, None

    def run(self):
        # bleak funciona con asyncio, así que el hilo corre su propio ciclo de eventos
        asyncio.run(self._principal())

    def pedir_pitido(self):
        # Solo funciona si el firmware tiene una característica de escritura (uuid_rx) y ya estamos conectados
        if not (self.uuid_rx and self._cli and self._loop): return False
        asyncio.run_coroutine_threadsafe(self._cli.write_gatt_char(self.uuid_rx, b'P', response=False), self._loop)
        return True

    def _notif(self, _caracteristica, datos):
        # Se ejecuta cada vez que llega una notificación BLE
        # La hora se toma de primero, para que sea lo más exacta posible
        t = ahora()                                  
        for n0, m, flags in parsear_paquete(bytes(datos), self.formato, self.con_contador):
            self._entregar(n0, m, flags, t)

    async def _principal(self):
        #Busca el ESP32, se conecta y recibe datos. Si se desconecta o hay un error, vuelve a intentar solo
        from bleak import BleakScanner, BleakClient
        self._loop = asyncio.get_running_loop()
        while not self._parar.is_set():
            try:
                self.estado = f'buscando "{self.nombre}"…'
                dev = await BleakScanner.find_device_by_name(self.nombre, timeout=10)
                if dev is None:
                    self.estado = 'no encontrado, reintentando'; continue
                async with BleakClient(dev) as cli:
                    self._cli = cli
                    # A partir de aquí llegan los paquetes a _notif
                    await cli.start_notify(self.uuid, self._notif)    
                    self.estado = f'conectado a {dev.name}'
                    # Nos quedamos esperando mientras siga conectado y nadie haya pedido parar
                    while cli.is_connected and not self._parar.is_set():
                        await asyncio.sleep(0.2)
                    if cli.is_connected:
                        await cli.stop_notify(self.uuid)
                self._cli, self.estado = None, 'desconectado'
            except Exception as e:
                # Cualquier error de Bluetooth: se guarda el mensaje, se espera un segundo y se vuelve a intentar
                self.error, self.estado = str(e), 'error BLE, reintentando'
                await asyncio.sleep(1)


class FuenteSerial(_BaseFuente):
    #ESP32 por cable USB. Es más estable que el Bluetooth, así que es ideal para validar

    def __init__(self, al_recibir, fs_nominal, puerto, baudios, formato, con_contador=True):
        super().__init__(al_recibir, fs_nominal)
        self.puerto, self.baudios, self.formato, self.con_contador = puerto, baudios, formato, con_contador
        self._s = None

    def pedir_pitido(self):
        # Por el cable basta con mandar la letra P
        if self._s is None: return False
        self._s.write(b'P'); return True

    @staticmethod
    def buscar_puerto():
        #Busca el puerto USB del ESP32 entre los nombres típicos de Mac y Linux
        pats = ['/dev/cu.usbserial*', '/dev/cu.SLAB*', '/dev/cu.wchusbserial*', '/dev/cu.usbmodem*',
                '/dev/ttyUSB*', '/dev/ttyACM*']
        for p in pats:
            r = sorted(glob.glob(p))
            if r: return r[0]
        raise RuntimeError('No se encontró el ESP32 por USB. Conéctenlo o definan ECG["puerto"].')

    def run(self):
        import serial
        puerto = self.buscar_puerto() if self.puerto == 'auto' else self.puerto
        tam = struct.calcsize(self.formato)
        # Bytes recibidos que todavía no se han procesado.
        buf = bytearray()                                
        try:
            with serial.Serial(puerto, self.baudios, timeout=0.05) as s:
                self._s, self.estado = s, f'conectado a {puerto}'
                while not self._parar.is_set():
                    b = s.read(4096)
                    t = ahora()
                    if not b: continue
                    buf += b
                    # Cada trama es la cabecera A5 5A seguida de un paquete. Buscamos tramas completas en el búfer
                    while True:
                        i = buf.find(CABECERA_SERIAL)
                        if i < 0 or len(buf) - i - 2 < tam:
                            # No hay una trama completa todavía. Se borra la basura que haya antes de la cabecera y se sigue leyendo
                            if i > 0: del buf[:i]
                            break
                        trama = bytes(buf[i + 2:i + 2 + tam]); del buf[:i + 2 + tam]
                        for n0, m, flags in parsear_paquete(trama, self.formato, self.con_contador):
                            self._entregar(n0, m, flags, t)
        except Exception as e:
            self.error, self.estado = str(e), 'error serial'


class FuenteSimulada(_BaseFuente):
    # Reproduce en TIEMPO REAL paquetes que ya fueron simulados (ver simulador.simular), con jitter de Bluetooth, deriva y pérdidas. Sirve para probar el tablero sin hardware.
    

    def __init__(self, al_recibir, fs_nominal, paquetes, t_llegadas, t_origen=None):
        super().__init__(al_recibir, fs_nominal)
        self.paq, self.t_lleg = paquetes, np.asarray(t_llegadas)
        # Hora simulada que corresponde al momento de arrancar
        self.t_origen = self.t_lleg[0] if t_origen is None else t_origen   

    def run(self):
        self.estado = 'simulación'
        t0_sim, t0 = self.t_origen, ahora()
        for (n0, m, flags), tl in zip(self.paq, self.t_lleg):
            if self._parar.is_set(): break
            # Esperamos hasta que, en tiempo real, sea el momento en que llegaría este paquete
            espera = (tl - t0_sim) - (ahora() - t0)
            if espera > 0: time.sleep(espera)
            self._entregar(n0, m, flags, ahora())


def crear_fuente(cfg_ecg, al_recibir, **kw):
    # Crea la fuente de ECG que diga cfg_ecg['fuente'] ('ble', 'serial' o 'sim') con sus parámetros de config.py
    f = cfg_ecg['fuente']
    if f == 'ble':
        return FuenteBLE(al_recibir, cfg_ecg['fs_nominal'], cfg_ecg['nombre_ble'], cfg_ecg['uuid_notif'],
                         cfg_ecg['formato'], cfg_ecg['con_contador'], cfg_ecg.get('uuid_rx'))
    if f == 'serial':
        return FuenteSerial(al_recibir, cfg_ecg['fs_nominal'], cfg_ecg['puerto'], cfg_ecg['baudios'],
                            cfg_ecg['formato'], cfg_ecg['con_contador'])
    if f == 'sim':
        return FuenteSimulada(al_recibir, cfg_ecg['fs_nominal'], kw['paquetes'], kw['t_llegadas'], kw.get('t_origen'))
    raise ValueError(f'Fuente ECG desconocida: {f}')


def cuentas_a_uV(x, cfg_ecg):
    # Convierte las cuentas del ADS1115 a microvoltios en el electrodo (dividiendo por la ganancia de la etapa analógica)
    return np.asarray(x, float) * cfg_ecg['lsb_v'] / cfg_ecg['ganancia_ina'] * 1e6
