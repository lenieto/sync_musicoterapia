# sesion.py

# Grabador de sesión: guarda el audio (y el estímulo, si lo hay) y el ECG, junto con las marcas del reloj maestro que permiten sincronizarlos después.

# Archivos de cada sesión (datos/<código>_S<sesión>_AAAAMMDD_HHMMSS/):
  #audio.wav lo que captó el micrófono
  #audio_marcas.csv n, t: número de muestra y hora maestra, una fila por bloque de audio
  #estimulo.wav (opcional) la música que se reprodujo por audífonos
  #estimulo_marcas.csv (opcional) n, t: hora en que salió cada bloque del estímulo
  #ecg.csv n, valor, banderas: número de muestra, cuentas del ADS1115 y bandera de pitido
  #ecg_paquetes.csv n0, k, t_llegada: primera muestra, cantidad de muestras y hora de llegada de cada paquete
  #eventos.csv t, etiqueta: marcas que hizo el investigador con el teclado (segundos desde el inicio)
  #meta.json configuración, dispositivos usados, t0 del reloj maestro y datos del participante

import os, json, threading, platform
from datetime import datetime
import numpy as np, pandas as pd
from .reloj import ahora, AjusteEnLinea
from .audio import CapturaAudio, Anillo
from .ecg import crear_fuente


class Grabador:
    #Coordina la captura de audio y de ECG durante una sesión y guarda todo en disco al terminar

    def __init__(self, cfg_audio, cfg_ecg, ruta_base='datos', nombre=None, audio=None, estimulo=None,
                 sim_ecg=None, anillo_s=60):
        # Carpeta de la sesión. Si no se da un nombre, se usa la fecha y la hora
        self.ruta = os.path.join(ruta_base, nombre or datetime.now().strftime('sesion_%Y%m%d_%H%M%S'))
        os.makedirs(self.ruta, exist_ok=True)
        self.cfg_a, self.cfg_e = cfg_audio, cfg_ecg
        wav = os.path.join(self.ruta, 'audio.wav')
        # Si no nos pasan una fuente de audio (por ejemplo la simulada), se crea la captura normal del micrófono
        if audio is None:
            audio = CapturaAudio(fs=cfg_audio['fs'], dispositivo=cfg_audio['dispositivo'], canales=cfg_audio['canales'],
                                 bloque=cfg_audio['bloque'], subtipo=cfg_audio['subtipo'], anillo_s=anillo_s)
        audio.ruta_wav = wav
        self.audio, self.estimulo = audio, estimulo
        fs_e = cfg_ecg['fs_nominal']
        # Búferes circulares con los últimos 60 s del ECG (valores y números de muestra) para el tablero en vivo
        # Se dejan un 15 % más grandes por si la fs real es mayor que la nominal
        self.anillo_ecg = Anillo(int(anillo_s * fs_e * 1.15), np.float32)
        self.anillo_n = Anillo(int(anillo_s * fs_e * 1.15), np.float64)
        # Ajuste del reloj del ECG en vivo, con los últimos 60 s de paquetes
        self.reloj_ecg = AjusteEnLinea(fs_e, ventana_s=60)
        self._l = threading.Lock()
        # Los CSV del ECG se van escribiendo a medida que llegan los datos (si algo falla, lo grabado no se pierde)
        self._fe = open(os.path.join(self.ruta, 'ecg.csv'), 'w'); self._fe.write('n,valor,banderas\n')
        self._fp = open(os.path.join(self.ruta, 'ecg_paquetes.csv'), 'w'); self._fp.write('n0,k,t_llegada\n')
        self.fuente = crear_fuente(cfg_ecg, self._al_ecg, **(sim_ecg or {}))
        # Eventos marcados con el teclado y pitidos recibidos
        self.eventos, self.sync_vivo = [], []     
        # Última muestra, muestras perdidas y muestras recibidas  
        self.n_ult, self.perdidas, self.n_ecg = None, 0, 0 
        # Hora maestra en que empezó la grabación  
        self.t0 = None                                 

    def _al_ecg(self, n0, m, flags, t):
        #Se llama con cada paquete de ECG (desde el hilo de la fuente). Lo escribe en disco y actualiza el estado en vivo
        k = len(m)
        with self._l:
            # Una fila por muestra en ecg.csv. La bandera solo se anota en la primera muestra del paquete
            self._fe.write(''.join(f'{n0 + i},{v},{flags if i == 0 else 0}\n' for i, v in enumerate(m.tolist())))
            # Una fila por paquete en ecg_paquetes.csv, con la hora de llegada (para reconstruir el reloj después)
            self._fp.write(f'{n0},{k},{t:.7f}\n')
        # Si el contador saltó, contamos las muestras que se perdieron en el camino
        if self.n_ult is not None and n0 > self.n_ult + 1:
            self.perdidas += n0 - self.n_ult - 1
        self.n_ult = n0 + k - 1; self.n_ecg += k
        self.anillo_ecg.escribir(m.astype(np.float32))
        self.anillo_n.escribir(np.arange(n0, n0 + k, dtype=np.float64))
        # Marca para el ajuste de reloj en vivo.
        self.reloj_ecg.agregar(n0 + k - 1, t)          
        if flags & 1:
            self.sync_vivo.append(n0)

    def pitidos(self, k=3, separacion=1.0, esperar=False):
        #Pide k pitidos de sincronización al ESP32, separados `separacion` segundos. Se hace en otro hilo para no bloquear
        def f():
            import time
            for _ in range(k):
                self.fuente.pedir_pitido(); time.sleep(separacion)
        h = threading.Thread(target=f, daemon=True); h.start()
        if esperar: h.join()

    def marcar(self, etiqueta):
        #Guarda un evento (por ejemplo 'musica') con su tiempo en segundos desde el inicio. Devuelve ese tiempo
        t = ahora() - self.t0
        self.eventos.append((round(t, 3), etiqueta))
        return t

    def iniciar(self):
        # Arranca la grabación: audio, ECG y estímulo (si lo hay)
        self.t0 = ahora(); self.inicio_iso = datetime.now().isoformat(timespec='seconds')
        self.audio.iniciar()
        self.fuente.start()
        if self.estimulo is not None: self.estimulo.iniciar()
        return self

    def duracion(self):
        # Segundos que lleva la grabación
        return ahora() - self.t0 if self.t0 else 0

    def detener(self):
        # Detiene todo y guarda los archivos que faltan (marcas del audio, estímulo, eventos y meta.json). Devuelve la carpeta
        if self.estimulo is not None: self.estimulo.detener()
        self.fuente.detener(); self.fuente.join(timeout=3)
        self.audio.detener()
        with self._l:
            self._fe.close(); self._fp.close()
        # Marcas de tiempo del audio (número de muestra y hora de cada bloque)
        pd.DataFrame(self.audio.marcas, columns=['n', 't']).to_csv(
            os.path.join(self.ruta, 'audio_marcas.csv'), index=False, float_format='%.7f')
        # Si hubo estímulo, se guarda lo que alcanzó a sonar y sus marcas de tiempo
        if self.estimulo is not None:
            import soundfile as sf
            sf.write(os.path.join(self.ruta, 'estimulo.wav'), self.estimulo.x[:self.estimulo.n], self.estimulo.fs)
            pd.DataFrame(self.estimulo.marcas, columns=['n', 't']).to_csv(
                os.path.join(self.ruta, 'estimulo_marcas.csv'), index=False, float_format='%.7f')
        pd.DataFrame(self.eventos, columns=['t', 'etiqueta']).to_csv(os.path.join(self.ruta, 'eventos.csv'), index=False)
        # meta.json: todo lo necesario para entender y reanalizar la sesión más adelante
        meta = dict(t0=self.t0, inicio=self.inicio_iso, duracion_s=round(self.duracion(), 2),
                    sistema=f'{platform.system()} {platform.machine()} · Python {platform.python_version()}',
                    audio=dict(self.cfg_a, dispositivo=getattr(self.audio, 'nombre_disp', None), xruns=self.audio.xruns),
                    ecg=dict(self.cfg_e, paquetes=self.fuente.paquetes, muestras=self.n_ecg, perdidas=self.perdidas,
                             estado_final=self.fuente.estado, error=self.fuente.error),
                    estimulo=self.estimulo is not None)
        json.dump(meta, open(os.path.join(self.ruta, 'meta.json'), 'w'), indent=2, default=str)
        return self.ruta
