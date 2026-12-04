"""
07_indice_sincronizacion.py

Calcula el índice de sincronización de fase usando las mismas herramientas de la clase de señales:
convolución con una exponencial compleja (con ventana), fase con np.angle e índice con cosenos y senos.
Es una forma alternativa (y más didáctica) de llegar al mismo índice que calcula nucleo/analisis.py.

Cómo se usa:
  python 07_indice_sincronizacion.py: ejemplo didáctico + sesión simulada
  python 07_indice_sincronizacion.py datos/P01_S01_... : ejemplo didáctico + una sesión grabada

Parte 1: dos osciladores que se "enganchan" a la mitad de la señal (se conoce la respuesta correcta).
Parte 2: una sesión del proyecto. Compara este método (wavelets) con el método por eventos de analisis.py.
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import config
from nucleo import analisis as A

#Funciones

def ConvMorlet(x, FsHz, FreqTestHz, nCiclos=7):
    # Es igual al mapa tiempo-frecuencia de la clase (convolución con e^{+j2pi f t}), pero la exponencial
    # se multiplica por una gaussiana. Sin esa ventana la exponencial dura todo el registro y la fase no cambia
    #en el tiempo como debería. Con la gaussiana (wavelet de Morlet) la fase es local.
    # nCiclos controla el compromiso entre resolución en tiempo y en frecuencia (7 ciclos es lo usual)


    # Matriz de resultados: una fila por frecuencia de prueba y una columna por muestra de la señal
    ConvMat = np.zeros([np.size(FreqTestHz), np.size(x)], dtype=complex)
    for FreqIter in range(np.size(FreqTestHz)):
        FreqHz = FreqTestHz[FreqIter]
        # Ancho de la gaussiana en segundos.
        SigmaS = nCiclos / (2.0 * np.pi * FreqHz)
        # Eje de tiempo de la wavelet (más o menos 3 sigmas)
        WaveTime = np.arange(-3 * SigmaS, 3 * SigmaS, 1.0 / FsHz) 
        # Wavelet de Morlet: exponencial compleja multiplicada por la gaussiana.
        xtest = np.exp(1j * 2.0 * np.pi * FreqHz * WaveTime) * np.exp(-WaveTime ** 2 / (2 * SigmaS ** 2))
        # Se convoluciona por separado con la parte real y la imaginaria porque np.convolve no acepta números complejos.
        ConvMat[FreqIter, :] = (np.convolve(x, np.real(xtest), "same") + 1j * np.convolve(x, np.imag(xtest), "same"))
    return ConvMat


def IndiceGamma(Fase1, Fase2, n=1, m=1):
    #gamma = sqrt(<cos psi>^2 + <sin psi>^2), con psi = n*Fase1 - m*Fase2. Vale 1 si la diferencia de fase es constante y 0 si es aleatoria
    Psi = n * Fase1 - m * Fase2
    return np.sqrt(np.mean(np.cos(Psi)) ** 2 + np.mean(np.sin(Psi)) ** 2)


def SyncWavelet(x1, x2, FsHz, FreqTestHz, Banda1Hz, Banda2Hz, VentanaS=30, PasoS=1.0,
                nSurr=200, Mascara=None, TiempoInicial=0.0, Semilla=0):
    
    #Calcula gamma en ventanas deslizantes. En cada ventana:
    #1 la frecuencia dominante de cada señal es el máximo de |convolución| promediado en la ventana,
    #2 la fase es np.angle(convolución) en esa frecuencia,
    #3 se busca la razón n:m más cercana al cociente de frecuencias y se calcula gamma con cos y sin,
    #4 el umbral del 95 % sale de repetir la cuenta con la señal 1 desplazada en el tiempo (surrogados).

    # Mapas tiempo-frecuencia de las dos señales y sus magnitudes
    C1, C2 = ConvMorlet(x1, FsHz, FreqTestHz), ConvMorlet(x2, FsHz, FreqTestHz)
    P1, P2 = np.abs(C1), np.abs(C2)
    # Frecuencias de prueba que caen dentro de la banda de interés de cada señal
    b1 = (FreqTestHz >= Banda1Hz[0]) & (FreqTestHz <= Banda1Hz[1])
    b2 = (FreqTestHz >= Banda2Hz[0]) & (FreqTestHz <= Banda2Hz[1])
    # N: muestras totales, W: muestras por ventana, P: muestras por paso
    N, W, P = np.size(x1), int(VentanaS * FsHz), int(PasoS * FsHz)
    # Muestras de los extremos afectadas por el borde de la convolución
    Borde = int(3 * 7 / (2 * np.pi * FreqTestHz.min()) * FsHz)          
    # Desplazamientos aleatorios (de al menos 10 s) para construir los surrogados
    rng = np.random.default_rng(Semilla)
    Desp = rng.integers(int(10 * FsHz), N - int(10 * FsHz), nSurr)
    Filas = []
    for i0 in range(Borde, N - W - Borde, P):
        sl = slice(i0, i0 + W)
        # Si en la ventana hay música menos del 60 % del tiempo, no se calcula nada
        if Mascara is not None and Mascara[sl].mean() < 0.6:
            Filas.append((TiempoInicial + (i0 + W / 2) / FsHz, np.nan, np.nan, np.nan, np.nan, 0, 0)); continue
        # Frecuencia dominante de cada señal en esta ventana
        k1 = np.flatnonzero(b1)[np.argmax(P1[b1, sl].mean(1))]
        k2 = np.flatnonzero(b2)[np.argmax(P2[b2, sl].mean(1))]
        f1, f2 = FreqTestHz[k1], FreqTestHz[k2]
        # Razón n:m más parecida al cociente de frecuencias (1:1, 2:1, 3:2...)
        n, m = A.razon_cercana(f1 / f2)
        # Fase instantánea de cada señal y el índice gamma
        Fase1, Fase2 = np.angle(C1[k1, sl]), np.angle(C2[k2, sl])
        g = IndiceGamma(Fase1, Fase2, n, m)
        # Surrogados: la misma cuenta con la señal 1 tomada de otro momento. El percentil 95 es el umbral
        idx = (np.arange(i0, i0 + W)[None, :] + Desp[:, None]) % N
        Gs = [IndiceGamma(np.angle(C1[k1, j]), Fase2, n, m) for j in idx]
        Filas.append((TiempoInicial + (i0 + W / 2) / FsHz, g, np.percentile(Gs, 95), f1, f2, n, m))
    return pd.DataFrame(Filas, columns=['t', 'gamma', 'umbral95', 'f1_hz', 'f2_hz', 'n', 'm']), C1, C2


# Parte 1. Ejemplo didáctico con dos osciladores que se enganchan
# Un "corazón" a 1.20 Hz (72 lpm) y una "música" a 1.32 Hz (79 BPM)
# Antes de t = 60 s son independientes. Desde t = 60 s la música se acopla al corazón con el modelo de Kuramoto:
#dphi2/dt = 2*pi*F2 + K*sin(phi1 - phi2)
# Se les agrega ruido de fase porque ningún ritmo biológico es perfectamente periódico (variabilidad tipo VFC)
FsHz = 20.0
TimeArray = np.arange(0, 120, 1.0 / FsHz)
F1Hz, F2Hz, K = 1.20, 1.32, 2.0
rng = np.random.default_rng(1)
phi1, phi2 = np.zeros(TimeArray.size), np.zeros(TimeArray.size)
# Integramos las fases paso a paso (método de Euler)
for i in range(1, TimeArray.size):
    dt = 1.0 / FsHz
    Acople = K * np.sin(phi1[i - 1] - phi2[i - 1]) if TimeArray[i] >= 60 else 0.0   # El acople solo existe después de 60 s.
    phi1[i] = phi1[i - 1] + 2 * np.pi * F1Hz * dt + 0.6 * np.sqrt(dt) * rng.normal()
    phi2[i] = phi2[i - 1] + (2 * np.pi * F2Hz + Acople) * dt + 0.6 * np.sqrt(dt) * rng.normal()
# Señales observadas: coseno de la fase más ruido de medición
x1 = np.cos(phi1) + 0.3 * rng.normal(size=TimeArray.size)
x2 = np.cos(phi2) + 0.3 * rng.normal(size=TimeArray.size)

# Calculamos el índice con ventanas de 20 s y frecuencias de prueba entre 0.5 y 3 Hz
FreqTestHz = np.arange(0.5, 3.0, 0.02)
Res1, C1, C2 = SyncWavelet(x1, x2, FsHz, FreqTestHz, (0.8, 2.0), (0.8, 2.0), VentanaS=20)
# Diferencia de fase a 1.20 Hz, envuelta al intervalo (-pi, pi], solo para graficarla
Fase1, Fase2 = np.angle(C1[np.argmin(abs(FreqTestHz - F1Hz))]), np.angle(C2[np.argmin(abs(FreqTestHz - F1Hz))])
DeltaFase = np.angle(np.exp(1j * (Fase1 - Fase2)))
# Promedio de gamma antes del acople (hasta 50 s) y después de que se estabiliza (desde 75 s)
Antes, Despues = Res1['gamma'][Res1['t'] < 50].mean(), Res1['gamma'][Res1['t'] > 75].mean()
print(f"Parte 1  gamma sin acople = {Antes:.2f}   gamma con acople = {Despues:.2f}")

# Figura de la parte 1: las señales, la diferencia de fase y el índice gamma con su umbral
fig, axhdl = plt.subplots(3, 1, constrained_layout=True, figsize=(14, 9))
axhdl[0].plot(TimeArray, x1, linewidth=1.5, label="x1 (corazón, 1.20 Hz)")
axhdl[0].plot(TimeArray, x2, linewidth=1.5, label="x2 (música, 1.32 Hz)", alpha=0.8)
axhdl[0].axvline(60, color="k", linestyle="--"); axhdl[0].legend(fontsize=12, loc="upper right")
axhdl[0].set_ylabel("Amplitud", fontsize=15); axhdl[0].grid(True); axhdl[0].set_xlim(50, 70)
axhdl[0].set_title("Zoom 50 a 70 s. Antes de 60 s: independientes. Después: acoplados", fontsize=14)
axhdl[1].plot(TimeArray, np.degrees(DeltaFase), ".", markersize=2)
axhdl[1].axvline(60, color="k", linestyle="--")
axhdl[1].set_ylabel("Δfase (°)", fontsize=15); axhdl[1].set_ylim(-185, 185); axhdl[1].grid(True)
axhdl[1].set_xlim(0, 120); axhdl[2].set_xlim(0, 120)
axhdl[1].set_title("Diferencia de fase: gira libremente y luego se queda fija", fontsize=14)
axhdl[2].plot(Res1['t'], Res1['gamma'], linewidth=2.5, label="γ")
axhdl[2].plot(Res1['t'], Res1['umbral95'], "--", linewidth=1.5, label="umbral 95 % (surrogados)")
axhdl[2].axvline(60, color="k", linestyle="--"); axhdl[2].set_ylim(0, 1.05)
axhdl[2].set_xlabel("Time (sec)", fontsize=15); axhdl[2].set_ylabel("γ", fontsize=15)
axhdl[2].legend(fontsize=12, loc="upper left"); axhdl[2].grid(True)
axhdl[2].set_title("γ = sqrt(<cos ψ>² + <sin ψ>²) en ventanas de 20 s", fontsize=14)
fig.savefig("indice_parte1_osciladores.png", dpi=150)
plt.show()


# Parte 2. Una sesión del proyecto.
# Si se pasó una ruta por la terminal se usa esa sesión. Si no, se usa la sesión simulada (y se crea si no existe)
if len(sys.argv) > 1:
    Ruta = sys.argv[1]
else:
    Ruta = os.path.join(config.RUTA_DATOS, 'sesion_simulada_ads1115')
    if not os.path.isdir(Ruta):
        from nucleo.simulador import simular
        simular(Ruta, dur=300)
print(f"\nParte 2  sesión: {Ruta}")
# Análisis normal de la sesión para obtener los picos R, la envolvente musical y el índice por eventos
R = A.analizar(Ruta, config.ANALISIS, config.ECG, A.cargar_calibracion(config.RUTA_DATOS),
               f_buzzer=config.SYNC['f_buzzer'])

# Ponemos las dos señales en una rejilla común a 20 Hz, que alcanza de sobra para ritmos entre 0.5 y 3 Hz
FsHz = 20.0
T0 = max(R['t_r'][0], R['t_env'][0]); T1 = min(R['t_r'][-1], R['t_env'][-1])
TimeArray = np.arange(np.ceil(T0), np.floor(T1), 1.0 / FsHz)

# Señal cardiaca: un pulso gaussiano (sigma de 0.1 s) centrado en cada pico R. Es un tren de latidos suavizado
xCorazon = np.zeros(TimeArray.size)
for tr in R['t_r']:
    j0, j1 = np.searchsorted(TimeArray, [tr - 0.4, tr + 0.4])
    xCorazon[j0:j1] += np.exp(-(TimeArray[j0:j1] - tr) ** 2 / (2 * 0.1 ** 2))

# Señal musical: la envolvente de ataques del audio, suavizada, sin usar el detector de pulsos

# Gaussiana de 50 ms a 100 Hz
Suave = np.exp(-np.arange(-15, 16) ** 2 / (2 * 5.0 ** 2)); Suave /= Suave.sum()
xMusica = np.interp(TimeArray, R['t_env'], np.convolve(R['env'], Suave, "same"))
# True donde hay música
Mascara = np.interp(TimeArray, R['t_env'], R['mask'].astype(float)) > 0.5

# Índice de sincronización por convolución. Bandas: 36 a 150 lpm para el corazón y 36 a 132 BPM para la música
FreqTestHz = np.arange(0.5, 3.0, 0.02)
BandaCorazonHz, BandaMusicaHz = (0.6, 2.5), (0.6, 2.2)
Res2, CCor, CMus = SyncWavelet(xCorazon, xMusica, FsHz, FreqTestHz, BandaCorazonHz, BandaMusicaHz, VentanaS=config.ANALISIS['ventana_sync_s'], Mascara=Mascara, TiempoInicial=TimeArray[0])

# Comparación con el método por eventos (analisis.indice_sync): alineamos las dos series por segundo
Ev = R['sync'].set_index(R['sync']['t'].round(0))
Wv = Res2.set_index(Res2['t'].round(0))
Comun = Ev.index.intersection(Wv.index)
Par = np.column_stack([Ev.loc[Comun, 'gamma'].values, Wv.loc[Comun, 'gamma'].values])
Par = Par[~np.isnan(Par).any(1)]
# Correlación entre los dos métodos y porcentaje de ventanas en que coinciden sobre si hay sincronía significativa o no
r = np.corrcoef(Par[:, 0], Par[:, 1])[0, 1] if len(Par) > 3 else np.nan
SigEv = (Ev.loc[Comun, 'gamma'] > Ev.loc[Comun, 'umbral95'])
SigWv = (Wv.loc[Comun, 'gamma'] > Wv.loc[Comun, 'umbral95'])
Valido = Ev.loc[Comun, 'gamma'].notna() & Wv.loc[Comun, 'gamma'].notna()
Acuerdo = (SigEv == SigWv)[Valido].mean() * 100
print(f"Parte 2  correlación entre métodos r = {r:.3f}   |diferencia| media = {np.mean(np.abs(Par[:, 0] - Par[:, 1])):.3f}"
      f"   acuerdo en significancia = {Acuerdo:.0f} % de las ventanas")

#Figura de la parte 2: mapas tiempo-frecuencia de las dos señales y los dos índices superpuestos
fig, axhdl = plt.subplots(3, 1, sharex=True, constrained_layout=True, figsize=(14, 10))
for ax, C, titulo in ((axhdl[0], CCor, "Mapa T-F del tren de latidos"), (axhdl[1], CMus, "Mapa T-F de la envolvente musical")):
    im = ax.imshow(np.abs(C), cmap="viridis", interpolation="none", origin="lower", aspect="auto",
                   extent=[TimeArray[0], TimeArray[-1], FreqTestHz[0], FreqTestHz[-1]])
    ax.set_ylabel("Freq (Hz)", fontsize=15); ax.set_title(titulo, fontsize=14)
    fig.colorbar(im, ax=ax, label="|Convolución|")
#Puntos blancos: la frecuencia dominante que se escogió en cada ventana
axhdl[0].plot(Res2['t'], Res2['f1_hz'], "w.", markersize=3)
axhdl[1].plot(Res2['t'], Res2['f2_hz'], "w.", markersize=3)
axhdl[2].plot(R['sync']['t'], R['sync']['gamma'], linewidth=2.5, label="γ por eventos (analisis.py)")
axhdl[2].plot(Res2['t'], Res2['gamma'], linewidth=2.5, label="γ por convolución (este script)")
axhdl[2].plot(Res2['t'], Res2['umbral95'], "--", color="gray", linewidth=1.5, label="umbral 95 % (convolución)")
# Líneas verticales y etiquetas en los eventos que se marcaron durante la sesión (línea base, música, etc)
for et, te in zip(R['eventos']['etiqueta'], R['eventos']['t']):
    for ax in axhdl: ax.axvline(te, color="w" if ax is not axhdl[2] else "k", linestyle=":", linewidth=1)
    axhdl[2].text(te + 2, 1.0, str(et).replace('_', ' '), fontsize=11, va="top")
axhdl[2].set_ylim(0, 1.05); axhdl[2].set_xlabel("Time (sec)", fontsize=15); axhdl[2].set_ylabel("γ", fontsize=15)
axhdl[2].legend(fontsize=11, loc="lower left"); axhdl[2].grid(True)
axhdl[2].set_title(f"Dos métodos, mismo índice (r = {r:.3f})", fontsize=14)
axhdl[2].set_xlim(TimeArray[0], TimeArray[-1])
#Se guardan la figura y la tabla de resultados en la carpeta de la sesión
fig.savefig(os.path.join(Ruta, "indice_parte2_comparacion.png"), dpi=150)
Res2.to_csv(os.path.join(Ruta, "indice_sync_wavelet.csv"), index=False, float_format="%.4f")
plt.show()
