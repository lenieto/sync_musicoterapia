# audio.py

#Captura del audio por la tarjeta de sonido del computador, con marcas de tiempo del reloj maestro.

# Cada vez que la tarjeta entrega un bloque de audio, PortAudio/CoreAudio informa `inputBufferAdcTime`,
# que es el instante en que la PRIMERA muestra del bloque pasó por el conversor análogo a digital.
# Pasamos ese instante al reloj maestro y guardamos la pareja (número de muestra, hora). Así el audio
# queda en la misma línea de tiempo que el ECG, sin importar la latencia del sistema operativo.

import threading, queue, time
import numpy as np
from .reloj import ahora


class Anillo:
    #Búfer circular que se puede usar desde varios hilos a la vez. Guarda las últimas N muestras y cuántas han llegado en total

    def __init__(self, n, dtype=np.float32):
        self.x = np.zeros(n, dtype); self.n_total = 0; self._l = threading.Lock()

    def escribir(self, v):
        #Agrega muestras al final. Cuando el búfer se llena, se van sobrescribiendo las más viejas
        v = np.asarray(v, self.x.dtype); k = len(v); N = len(self.x)
        with self._l:
            if k >= N:
                # Si llegan más muestras de las que caben, solo se guardan las últimas N
                self.x[:] = v[-N:]
            else:
                # Se escribe desde la posición actual y, si se llega al final del arreglo, se sigue desde el principio
                i = self.n_total % N; j = min(k, N - i)
                self.x[i:i + j] = v[:j]; self.x[:k - j] = v[j:]
            self.n_total += k

    def ultimos(self, k):
        #Devuelve (las últimas k muestras en orden, número global de la primera de ellas)
        with self._l:
            N = len(self.x); k = min(k, N, self.n_total); i = self.n_total % N
            out = np.roll(self.x, -i)[-k:] if k else self.x[:0]
            return out.copy(), self.n_total - k


def listar_dispositivos():
    #Lista de dispositivos de audio del computador (entradas y salidas)
    import sounddevice as sd
    return sd.query_devices()


class CapturaAudio:
    #Graba el audio de la entrada (micrófono) en un .wav y guarda la hora de cada bloque

    def __init__(self, fs=48000, dispositivo=None, canales=1, bloque=512, ruta_wav=None,
                 subtipo='PCM_24', anillo_s=30):
        self.fs, self.disp, self.can, self.bloque = fs, dispositivo, canales, bloque
        self.ruta_wav, self.subtipo = ruta_wav, subtipo
        # Últimos 30 s de audio, para el tablero en vivo.
        self.anillo = Anillo(int(anillo_s * fs))
        # Parejas (número de la primera muestra del bloque, hora maestra).   
        self.marcas = []
        # Muestras recibidas, bloques perdidos y latencia reportada.                     
        self.n, self.xruns, self.lat = 0, 0, 0.0   
        self.ult_marca = None
        # Cola para pasarle los bloques al hilo que escribe el .wav.
        self._cola = queue.Queue()           
        self._escritor = None
        # Nivel del último bloque en dBFS (para el vúmetro).
        self.nivel_db = -120.0               

    def _cb(self, indata, frames, tinfo, status):
        #Función que llama la tarjeta de sonido con cada bloque. Corre en el hilo de audio, por eso solo hace trabajo liviano
        t_cb = ahora()
        # status indica que se perdió o se cortó algún bloque.
        if status: self.xruns += 1           
        t_adc = tinfo.inputBufferAdcTime
        if t_adc and t_adc > 0:
            # Pasamos la hora del conversor (que está en la base de tiempo del stream) al reloj maestro.
            t0 = t_adc + (t_cb - tinfo.currentTime)
        else:
            # Respaldo por si el driver no reporta esa hora: la estimamos con la duración del bloque y la latencia.
            t0 = t_cb - frames / self.fs - self.lat
        self.marcas.append((self.n, t0)); self.ult_marca = (self.n, t0)
        x = indata[:, 0]
        self.anillo.escribir(x)
        # Nivel RMS del bloque en dBFS.
        self.nivel_db = 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)
        # El .wav lo escribe otro hilo, para no frenar este.   
        if self.ruta_wav: self._cola.put(indata.copy())   
        self.n += frames

    def _escribir(self):
        #Hilo que va escribiendo en el .wav los bloques de la cola, hasta recibir None
        import soundfile as sf
        with sf.SoundFile(self.ruta_wav, 'w', self.fs, self.can, self.subtipo) as f:
            while True:
                b = self._cola.get()
                if b is None: break
                f.write(b)

    def iniciar(self):
        #Abre la entrada de audio y empieza a grabar
        import sounddevice as sd
        if self.ruta_wav:
            self._escritor = threading.Thread(target=self._escribir, daemon=True); self._escritor.start()
        self.stream = sd.InputStream(samplerate=self.fs, device=self.disp, channels=self.can,
                                     blocksize=self.bloque, dtype='float32', latency='low', callback=self._cb)
        # La latencia puede venir como un número o como una pareja (entrada, salida). Nos quedamos con la de entrada
        self.lat = self.stream.latency if np.isscalar(self.stream.latency) else self.stream.latency[0]
        self.stream.start()
        self.nombre_disp = sd.query_devices(self.stream.device, 'input')['name']
        return self

    def detener(self):
        #Cierra la entrada de audio y espera a que se termine de escribir el .wav
        try: self.stream.stop(); self.stream.close()
        except Exception: pass
        if self._escritor: self._cola.put(None); self._escritor.join()

    def tiempo(self, n):
        # Hora maestra aproximada de la muestra n, a partir de la última marca. Solo se usa para dibujar en vivo
        if not self.ult_marca: return None
        n0, t0 = self.ult_marca
        return t0 + (np.asarray(n, float) - n0) / self.fs


class FuenteAudioSimulada(CapturaAudio):
    #Se usa igual que CapturaAudio, pero en vez de un micrófono entrega una señal ya generada, en tiempo real (demostración sin micrófono)

    def __init__(self, senal, **kw):
        super().__init__(**kw); self.senal = np.asarray(senal, np.float32)

    def iniciar(self):
        self.nombre_disp, self._parar = 'simulación', threading.Event()
        if self.ruta_wav:
            self._escritor = threading.Thread(target=self._escribir, daemon=True); self._escritor.start()

        def bucle():
            # Entrega la señal bloque por bloque, esperando lo necesario para ir al ritmo del tiempo real
            t0, i = ahora(), 0
            while not self._parar.is_set() and i < len(self.senal):
                b = self.senal[i:i + self.bloque]
                esp = t0 + (i + len(b)) / self.fs - ahora()
                if esp > 0: time.sleep(esp)

                # Objeto que imita la información de tiempo que daría una tarjeta de sonido real
                class T: pass
                ti = T(); ti.currentTime = ahora(); ti.inputBufferAdcTime = ti.currentTime - len(b) / self.fs
                self._cb(b[:, None], len(b), ti, None); i += len(b)
        self._hilo = threading.Thread(target=bucle, daemon=True); self._hilo.start()
        return self

    def detener(self):
        self._parar.set()
        if self._escritor: self._cola.put(None); self._escritor.join()


class ReproductorEstimulo:
    # Reproduce un .wav por los audífonos de cable y registra CUÁNDO salió cada muestra (outputBufferDacTime).
    # Con esto la música de referencia queda perfectamente alineada. Se usó para las pruebas con música grabada mientras llegaba el musicoterapeuta.

    def __init__(self, senal, fs, dispositivo=None, bloque=512):
        x = np.asarray(senal, np.float32)
        # Siempre como matriz (muestras x canales)
        self.x = x[:, None] if x.ndim == 1 else x   
        self.fs, self.disp, self.bloque = fs, dispositivo, bloque
        self.n, self.marcas, self.terminado = 0, [], threading.Event()
        # Copia mono de lo que va sonando, para el tablero en vivo
        self.anillo = Anillo(int(30 * fs))          
        self.ult_marca, self.nivel_db, self.xruns, self.nombre_disp = None, -120.0, 0, 'estímulo'

    def _cb(self, outdata, frames, tinfo, status):
        #La tarjeta de sonido llama esta función cuando necesita el siguiente bloque para reproducir
        t_cb = ahora()
        t_dac = tinfo.outputBufferDacTime
        # Hora en que el bloque va a salir por el conversor digital a análogo, pasada al reloj maestro
        t0 = t_dac + (t_cb - tinfo.currentTime) if t_dac and t_dac > 0 else t_cb
        self.marcas.append((self.n, t0)); self.ult_marca = (self.n, t0)
        b = self.x[self.n:self.n + frames]
        # Si el archivo es mono, se manda el mismo canal a los dos oídos.
        outdata[:len(b)] = b[:, :1] if b.shape[1] == 1 else b[:, :outdata.shape[1]]
        # Si se acabó el archivo, el resto del bloque va en silencio.
        outdata[len(b):] = 0                        
        if len(b):
            m = b.mean(1); self.anillo.escribir(m)
            self.nivel_db = 20 * np.log10(np.sqrt(np.mean(m ** 2)) + 1e-12)
        self.n += frames
        if len(b) < frames:
            # Ya no queda audio: se detiene la reproducción.
            import sounddevice as sd
            raise sd.CallbackStop

    def tiempo(self, n):
        #Hora maestra en que sonó la muestra n (para el tablero en vivo)
        if not self.ult_marca: return None
        n0, t0 = self.ult_marca
        return t0 + (np.asarray(n, float) - n0) / self.fs

    def iniciar(self):
        import sounddevice as sd
        self.stream = sd.OutputStream(samplerate=self.fs, device=self.disp, channels=max(2, self.x.shape[1]),
                                      blocksize=self.bloque, dtype='float32', latency='low',
                                      callback=self._cb, finished_callback=self.terminado.set)
        self.stream.start(); return self

    def detener(self):
        try: self.stream.stop(); self.stream.close()
        except Exception: pass


def generar_metronomo(perfil, fs=48000, acento=4):
    
    #Genera un metrónomo con tempo variable. Como sabemos exactamente dónde cae cada pulso, sirve para validar el detector de tempo y de pulsos.
    # perfil: lista [(t_s, bpm), ...]; entre puntos el tempo cambia de forma lineal
    # Devuelve (señal, instantes de los pulsos en segundos)
    
    perfil = np.array(perfil, float); dur = perfil[-1, 0]
    # Eje de tiempo cada 1 ms
    tt = np.arange(0, dur, 1e-3)         
    # Tempo en cada instante            
    bpm = np.interp(tt, perfil[:, 0], perfil[:, 1])    
    # Número de pulsos acumulados hasta cada instante
    fase = np.cumsum(bpm / 60) * 1e-3                      
    k = np.arange(np.ceil(fase[-1]))
    # Instante en que la cuenta llega a cada número entero: ahí va un pulso
    t_p = np.interp(k, fase, tt)                           
    x = np.zeros(int(dur * fs) + fs, np.float32)
    # Cada clic dura 30 ms
    tc = np.arange(int(0.03 * fs)) / fs                    
    for i, tp in enumerate(t_p):
        # El primer pulso de cada compás suena más agudo (1500 Hz) y más fuerte que los demás (1000 Hz)
        f = 1500 if i % acento == 0 else 1000
        c = np.sin(2 * np.pi * f * tc) * np.exp(-tc / 0.006) * (0.9 if i % acento == 0 else 0.6)
        j = int(tp * fs); x[j:j + len(c)] += c
    return x, t_p
