#reloj.py

# Reloj maestro único y reconstrucción de los tiempos de muestreo.

#La idea central del proyecto está aquí: el computador es el ÚNICO reloj de referencia.
#Cada flujo de datos (audio y ECG) tiene su propio oscilador (el cristal de la tarjeta de sonido,
#el oscilador interno del ADS1115 o el cristal del ESP32) y llega con retrasos que varían
#(Bluetooth, USB, CoreAudio). Para cada flujo guardamos parejas (número de muestra n, hora del
#computador t) y ajustamos una recta t = a + b*n, donde:
  #b = 1/fs real, que corrige la deriva (la fs real nunca es igual a la nominal),
  #a = desfase, que alinea el inicio.
#Como el retraso del transporte nunca puede ser negativo, el instante real en que se tomó cada
#muestra siempre está POR DEBAJO de los puntos medidos. Por eso usamos la envolvente inferior,
#calculada con programación lineal (Moon et al., 1999), que elimina el jitter en vez de promediarlo.

import time, threading
from collections import deque
import numpy as np
from scipy.optimize import linprog


def ahora():
    #Hora del reloj maestro en segundos. Es monótona y tiene resolución de nanosegundos (en Mac usa mach_absolute_time)."""
    return time.perf_counter()


def _minimos_por_bin(x, y, a, b, bin_y):
    #Divide el tiempo en tramos (bins) y en cada uno se queda con el punto de menor residuo. Así el problema de optimización es más pequeño y más robusto."""
    # Residuo de cada punto respecto a la recta inicial
    r = y - (a + b * x)           
    # A qué tramo de tiempo pertenece cada punto               
    k = np.floor((y - y[0]) / bin_y).astype(int)
    # Ordena primero por tramo y dentro de cada tramo por residuo                                      
    orden = np.lexsort((r, k))
    # El primero de cada tramo es el de menor residuo                  
    _, prim = np.unique(k[orden], return_index=True)   
    return orden[prim]


def ajuste_envolvente(n, t, bin_s=1.0):
    # Ajusta t = a + b*n como la envolvente inferior de los puntos (n, t)
    #n: número de muestra (por ejemplo, la última muestra de cada paquete)
    #t: hora de llegada en segundos
    # Devuelve un diccionario con a, b, fs y los residuos (el retraso extra de cada punto, en segundos)
    
    n = np.asarray(n, float); t = np.asarray(t, float)
    if len(n) < 3:
        raise ValueError('Se necesitan al menos 3 marcas para ajustar el reloj')
    # Restamos el primer punto para que los números sean pequeños y el cálculo sea estable
    n0, t0 = n[0], t[0]
    x, y = n - n0, t - t0
    # Paso 1: recta por mínimos cuadrados, que sirve como punto de partida
    b0, a0 = np.polyfit(x, y, 1)
    # Paso 2: nos quedamos con el punto más bajo de cada tramo de tiempo
    sel = _minimos_por_bin(x, y, a0, b0, bin_s)
    xs, ys = x[sel], y[sel]
    # Paso 3: programación lineal. Buscamos la recta más alta posible que quede por debajo de todos los puntos,
    # es decir, maximizar la suma de (a + b*x_i) con la condición a + b*x_i <= y_i para todos los puntos
    res = linprog(c=[-len(xs), -xs.sum()], A_ub=np.column_stack([np.ones_like(xs), xs]),
                  b_ub=ys, bounds=[(None, None), (None, None)], method='highs')
    # Si la optimización falla, bajamos la recta de mínimos cuadrados hasta que toque el punto más bajo
    a, b = res.x if res.success else (a0 + (y - a0 - b0 * x).min(), b0)
    r = y - (a + b * x)
    # Devolvemos la recta en las unidades originales y estadísticas del jitter (cuánto se retrasó cada paquete)
    return dict(a=t0 + a - b * n0, b=b, fs=1 / b, residuos=r,
                jitter_med_ms=1e3 * np.median(r), jitter_p95_ms=1e3 * np.percentile(r, 95),
                jitter_max_ms=1e3 * r.max(), n_marcas=len(n))


def ajuste_ls(n, t):
    #Ajuste por mínimos cuadrados normal. Se usa para flujos con muy poco jitter, como el audio
    n = np.asarray(n, float); t = np.asarray(t, float)
    b, a = np.polyfit(n - n[0], t - t[0], 1)
    r = (t - t[0]) - (a + b * (n - n[0]))
    return dict(a=t[0] + a - b * n[0], b=b, fs=1 / b, residuos=r,
                jitter_med_ms=1e3 * np.median(np.abs(r)), jitter_p95_ms=1e3 * np.percentile(np.abs(r), 95),
                jitter_max_ms=1e3 * np.abs(r).max(), n_marcas=len(n))


def deriva_ppm(fs_est, fs_nom):
    # Diferencia entre la fs estimada y la nominal, en partes por millón
    return (fs_est / fs_nom - 1) * 1e6


class AjusteEnLinea:
    #Versión en vivo del ajuste de reloj: guarda las marcas de los últimos `ventana_s` segundos y recalcula la recta cada `cada_s` segundos

    def __init__(self, fs_nominal, ventana_s=60, cada_s=1.0):
        self.fs_nom, self.ventana_s, self.cada_s = fs_nominal, ventana_s, cada_s
        # Parejas (número de muestra, hora) recientes
        self.marcas = deque()
        # Recta actual. None mientras no haya llegado nada               
        self.a = self.b = None
        # Hora del último reajuste              
        self._t_ult = 0
        # Candado, porque las marcas llegan desde otro hilo                    
        self._lock = threading.Lock()
        # Últimos valores estimados (fs, deriva, jitter) para mostrar en el tablero.      
        self.info = {}                      

    def agregar(self, n, t):
        #Agrega una marca nueva (número de muestra, hora de llegada) y reajusta si ya pasó el tiempo necesario
        with self._lock:
            self.marcas.append((n, t))
            # Borramos las marcas más viejas que la ventana
            while self.marcas and t - self.marcas[0][1] > self.ventana_s:
                self.marcas.popleft()
            if self.a is None:
                # Al arrancar todavía no hay datos para ajustar, así que usamos la fs nominal anclada a la primera marca
                self.b, self.a = 1 / self.fs_nom, t - n / self.fs_nom
        if t - self._t_ult > self.cada_s and len(self.marcas) > 20:
            self._t_ult = t
            self.reajustar()

    def reajustar(self):
        #Recalcula la recta con la envolvente inferior de las marcas recientes
        with self._lock:
            m = np.array(self.marcas)
        # Con menos de 5 s de marcas todavía no vale la pena.
        if m[-1, 1] - m[0, 1] < 5: return                     
        try:
            aj = ajuste_envolvente(m[:, 0], m[:, 1], bin_s=0.5)
        except Exception:
            return
        # Si el resultado es absurdo (más de 20 % de error) se conserva el anterior
        if not np.isfinite(aj['fs']) or abs(aj['fs'] / self.fs_nom - 1) > 0.2:
            # Si el resultado es absurdo (más de 20 % de error) se conserva el anterior
            return                                            
        with self._lock:
            self.a, self.b = aj['a'], aj['b']
            self.info = dict(fs=aj['fs'], deriva_ppm=deriva_ppm(aj['fs'], self.fs_nom),
                             jitter_p95_ms=aj['jitter_p95_ms'])

    def tiempo(self, n):
        #Hora del reloj maestro que corresponde a la muestra (o muestras) n
        with self._lock:
            return None if self.a is None else self.a + self.b * np.asarray(n, float)
