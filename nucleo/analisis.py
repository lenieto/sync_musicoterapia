#analisis.py

#Convierte los datos crudos sincronizados en las métricas de arrastre musical (entrainment)

#Pasos del análisis:
  #1. Reloj: reconstruye la hora maestra de cada muestra del ECG y del audio
  #2. ECG: filtra (0.5 a 40 Hz y notch de 60 Hz), encuentra los picos R con precisión menor a una muestra y calcula la frecuencia cardiaca, la variabilidad y la respiración derivada del ECG (EDR)
  #3. Música: calcula la envolvente de ataques (flujo espectral), el tempo en BPM y la posición de cada pulso musical (con programación dinámica)
  # 4. Arrastre, en dos niveles:
       #nivel 1: si la frecuencia cardiaca sigue al tempo (correlación con retardo),
       #nivel 2: si los latidos se sincronizan en fase con los pulsos en una relación n:m (índice gamma con un umbral calculado con surrogados)

import json, os
import numpy as np, pandas as pd
from scipy import signal, stats
from .reloj import ajuste_envolvente, ajuste_ls, deriva_ppm

DOS_PI = 2 * np.pi
# Razones n:m que se prueban. Hay sincronización n:m cuando n*fase_corazón - m*fase_música se mantiene casi constante, lo que equivale a que f_corazón / f_música sea igual a m/n
RAZONES = [(1, 1), (2, 1), (1, 2), (3, 2), (2, 3), (4, 3), (3, 4), (3, 1), (1, 3)]


# Parte 0. Carga de una sesión

def cargar_sesion(ruta):
    """Lee todos los archivos de una carpeta de sesión y los devuelve en un diccionario."""
    import soundfile as sf
    s = dict(ruta=ruta, meta=json.load(open(os.path.join(ruta, 'meta.json'))))
    s['ecg'] = pd.read_csv(os.path.join(ruta, 'ecg.csv'))
    s['ecg_paq'] = pd.read_csv(os.path.join(ruta, 'ecg_paquetes.csv'))
    # El audio del micrófono y, si existe, el estímulo reproducido por audífonos, cada uno con sus marcas de tiempo
    for nom in ('audio', 'estimulo'):
        w = os.path.join(ruta, f'{nom}.wav')
        if os.path.exists(w):
            x, fs = sf.read(w, dtype='float32', always_2d=True)
            s[nom], s[f'fs_{nom}'] = x[:, 0], fs
            s[f'{nom}_marcas'] = pd.read_csv(os.path.join(ruta, f'{nom}_marcas.csv'))
    # Los eventos marcados con el teclado. Si no hay, una tabla vacía
    ev = os.path.join(ruta, 'eventos.csv')
    s['eventos'] = pd.read_csv(ev) if os.path.exists(ev) else pd.DataFrame(columns=['t', 'etiqueta'])
    return s


# Parte 1. Reloj

def reloj_ecg(s):
    #Ajusta el reloj del ECG con la envolvente inferior de (última muestra de cada paquete, hora de llegada)
    p = s['ecg_paq']
    n_ult = p['n0'].values + p['k'].values - 1
    aj = ajuste_envolvente(n_ult, p['t_llegada'].values - s['meta']['t0'])
    fs_nom = s['meta']['ecg']['fs_nominal']
    # Porcentaje de muestras perdidas: compara las que llegaron con las que debieron llegar según el contador
    n = s['ecg']['n'].values
    esperadas = n.max() - n.min() + 1
    aj.update(deriva_ppm=deriva_ppm(aj['fs'], fs_nom), fs_nominal=fs_nom,
              perdidas_pct=100 * (1 - len(n) / esperadas), n_paquetes=len(p))
    return aj


def reloj_audio(s, nom='audio'):
    #Ajusta el reloj del audio (o del estímulo) con mínimos cuadrados, porque sus marcas casi no tienen jitter
    m = s[f'{nom}_marcas']
    aj = ajuste_ls(m['n'].values, m['t'].values - s['meta']['t0'])
    aj['deriva_ppm'] = deriva_ppm(aj['fs'], s[f'fs_{nom}'])
    return aj


# Parte 2. ECG

def preparar_ecg(s, aj, lsb_uV):
    #Arma una serie continua del ECG en microvoltios (rellenando los huecos de paquetes perdidos) y la hora maestra de cada muestra
    d = s['ecg']; n = d['n'].values
    # Todos los números de muestra, sin huecos
    idx = np.arange(n.min(), n.max() + 1)                   
    x = np.full(len(idx), np.nan); x[n - n.min()] = d['valor'].values * lsb_uV
    # Muestras que no llegaron
    malo = np.isnan(x)                                       
    if malo.any():
        # Los huecos se rellenan interpolando linealmente entre las muestras vecinas.
        x[malo] = np.interp(np.flatnonzero(malo), np.flatnonzero(~malo), x[~malo])
    # Hora de cada muestra según la recta del reloj.
    t = aj['a'] + aj['b'] * idx                              
    return t, x, malo, idx


def filtrar_ecg(x, fs, red=60):
    #Filtra el ECG: pasa banda de 0.5 a 40 Hz y notch en 60 y 120 Hz. Corrige la polaridad si los electrodos quedaron invertidos
    
    # Butterworth de orden 2 aplicado ida y vuelta (sosfiltfilt), así no se desplaza la onda en el tiempo
    sos = signal.butter(2, [0.5, min(40, 0.45 * fs)], 'bandpass', fs=fs, output='sos')
    y = signal.sosfiltfilt(sos, x - np.median(x))
    # Notch en la red eléctrica y su primer armónico, solo si quedan por debajo de Nyquist
    for f in (red, 2 * red):
        if f < fs / 2 - 5:
            b, a = signal.iirnotch(f, 30, fs); y = signal.filtfilt(b, a, y)
    # Si los picos más grandes son negativos, la señal está al revés (por cómo se pusieron los electrodos) y se invierte
    if abs(np.percentile(y, 0.5)) > 1.3 * abs(np.percentile(y, 99.5)):
        y = -y
    return y


def detectar_r(y, fs):
    #Encuentra los picos R. Usa NeuroKit2 si está instalado; si no, una versión simplificada de Pan-Tompkins.
    #Después afina cada pico con una parábola para tener precisión menor a una muestra.
    # Devuelve (posición de cada pico en muestras, corrección fraccionaria entre -0.5 y 0.5).

    try:
        import neurokit2 as nk
        _, info = nk.ecg_peaks(y, sampling_rate=fs, method='neurokit')
        p = np.asarray(info['ECG_R_Peaks'], int)
    except Exception:
        # Pan-Tompkins simplificado: derivada al cuadrado, promedio móvil de 120 ms y umbral adaptativo
        d = np.gradient(y) ** 2
        e = np.convolve(d, np.ones(int(0.12 * fs)) / int(0.12 * fs), 'same')
        thr = 0.3 * pd.Series(e).rolling(int(2 * fs), center=True, min_periods=1).max().values
        cand, _ = signal.find_peaks(e, distance=int(0.3 * fs))   # Al menos 300 ms entre latidos
        cand = cand[e[cand] > thr[cand]]
        # El pico R es el máximo del ECG en una ventana de 75 ms alrededor de cada candidato
        w = int(0.075 * fs)
        p = np.array([c - w + np.argmax(y[max(c - w, 0):c + w]) for c in cand if c > w])
    p = p[(p > 0) & (p < len(y) - 1)]
    # Interpolación parabólica con el pico y sus dos vecinos: el vértice de la parábola da la posición fina
    a, b, c = y[p - 1], y[p], y[p + 1]
    den = a - 2 * b + c
    delta = np.where(np.abs(den) > 1e-12, 0.5 * (a - c) / den, 0)
    return p, np.clip(delta, -0.5, 0.5)


def limpiar_rr(t_r):
    #Calcula los intervalos RR y marca como malos los imposibles (fuera de 0.3 a 2 s) o los que se alejan más de 30 % de la mediana local
    rr = np.diff(t_r)
    med = pd.Series(rr).rolling(9, center=True, min_periods=1).median().values
    ok = (rr > 0.3) & (rr < 2.0) & (np.abs(rr - med) < 0.3 * med)
    return rr, ok


def serie_fc(t_r, t_grid):
    #Frecuencia cardiaca en lpm (latidos por minuto) interpolada en los tiempos t_grid, usando solo RR válidos
    rr, ok = limpiar_rr(t_r)
    tm = t_r[1:][ok]
    return np.interp(t_grid, tm, 60 / rr[ok], left=np.nan, right=np.nan)


def edr(t_r, amp_r, t_grid):
    #Respiración derivada del ECG (EDR): la respiración cambia la amplitud del pico R, así que no hace falta otro sensor
    fs_g = 1 / np.median(np.diff(t_grid))
    # Amplitud de los R como una señal continua
    a = np.interp(t_grid, t_r, amp_r)
    # Pasa banda de 0.1 a 0.6 Hz (6 a 36 respiraciones por minuto)
    sos = signal.butter(2, [0.1, 0.6], 'bandpass', fs=fs_g, output='sos')
    r = signal.sosfiltfilt(sos, (a - a.mean()) / (a.std() + 1e-12))
    # Cada pico de la señal filtrada es una respiración. De ahí sale la frecuencia respiratoria
    pk, _ = signal.find_peaks(r, distance=int(1.5 * fs_g), prominence=0.3)
    fr = np.interp(t_grid, t_grid[pk][1:], 60 / np.diff(t_grid[pk])) if len(pk) > 3 else np.full_like(t_grid, np.nan)
    return r, fr


# Parte 3. Música

def envolvente_onsets(x, fs, fs_env=100, bloque_s=60):
    #Envolvente de ataques (onsets) del audio por flujo espectral en 40 bandas logarítmicas. Funciona bien
    #tanto con guitarra rasgueada como punteada. Se procesa por bloques de 60 s para no llenar la memoria en sesiones largas
    # Devuelve (envolvente, nivel en dB, centro de cada frame en muestras del audio original

    from math import gcd
    # Bajamos el audio a 16 kHz, que alcanza para la guitarra y hace todo más rápido
    g = gcd(int(fs), 16000); x16 = signal.resample_poly(x, 16000 // g, int(fs) // g).astype(np.float32)
    # hop: muestras entre frames (para tener 100 frames por segundo). nfft: tamaño de cada FFT
    fs16, hop, nfft = 16000, 16000 // fs_env, 512
    win = np.hanning(nfft).astype(np.float32)
    f = np.fft.rfftfreq(nfft, 1 / fs16)
    # 40 bandas espaciadas logarítmicamente entre 80 Hz y 7 kHz. M es la matriz que suma la potencia de cada banda
    bordes = np.geomspace(80, 7000, 41)
    banda = np.digitize(f, bordes) - 1; usa = (banda >= 0) & (banda < 40)
    M = np.zeros((40, len(f)), np.float32); M[banda[usa], np.flatnonzero(usa)] = 1
    pad = np.concatenate([np.zeros(nfft // 2, np.float32), x16, np.zeros(nfft, np.float32)])
    nfr = len(x16) // hop
    env, nivel, prev = np.zeros(nfr, np.float32), np.zeros(nfr, np.float32), None
    paso = bloque_s * fs_env
    for i0 in range(0, nfr, paso):
        i1 = min(nfr, i0 + paso)
        # Todos los frames del bloque a la vez (ventanas solapadas) y su espectro de potencia
        fr = np.lib.stride_tricks.sliding_window_view(pad[i0 * hop: (i1 - 1) * hop + nfft], nfft)[::hop]
        P = np.abs(np.fft.rfft(fr * win, axis=1)) ** 2
        # Energía por banda en escala logarítmica
        B = np.log1p(1e4 * (P @ M.T))                      
        nivel[i0:i1] = 10 * np.log10(P.sum(1) / nfft + 1e-12)
        # Flujo espectral: cuánto SUBE la energía de cada banda respecto al frame anterior (solo los aumentos).
        ant = np.vstack([prev if prev is not None else B[:1], B[:-1]])
        env[i0:i1] = np.maximum(B - ant, 0).sum(1)
        # Último frame del bloque, para empalmar con el siguiente.
        prev = B[-1:]                                      
    # Quitamos la tendencia lenta (promedio móvil de 1.5 s) y normalizamos
    env = env - pd.Series(env).rolling(int(1.5 * fs_env), center=True, min_periods=1).mean().values
    env = np.maximum(env, 0); env /= env.std() + 1e-9
    # Centro de cada frame en muestras del audio original.
    centro = (np.arange(nfr) * hop) * fs / fs16      
    return env, nivel, centro


def mascara_musica(nivel_db, fs_env, suav_s=2.0):
    #Decide en qué momentos hay música: donde el nivel suavizado supera un umbral que se adapta a cada sesión
    lv = pd.Series(nivel_db).rolling(int(suav_s * fs_env), center=True, min_periods=1).mean().values
    p5, p95 = np.percentile(lv, [5, 95])
    if p95 - p5 < 15:
        # Si casi no hay diferencia de nivel, toda la sesión tiene música
        return np.ones_like(lv, bool)                
    # El umbral queda al 40 % del camino entre el nivel bajo (percentil 5) y el alto (percentil 95)
    return lv > p5 + 0.4 * (p95 - p5)


def tempo_ventanas(env, fs_env, mask, bpm_min=40, bpm_max=180, ref=90, ventana_s=8, paso_s=1.0):
    # Tempo local en ventanas deslizantes, con la autocorrelación de la envolvente.
    #Se usa una preferencia (prior log-normal centrado en `ref`) para no confundir el tempo con su doble o su mitad, y se prefiere la opción más cercana al tempo de la ventana anterior (continuidad de octava).
    # Devuelve (centro de cada ventana, tempo en BPM, confianza)


    W, P = int(ventana_s * fs_env), int(paso_s * fs_env)
    # Retardos (en frames) que corresponden a tempos entre bpm_max y bpm_min, y el tempo de cada retardo
    lags = np.arange(int(60 * fs_env / bpm_max), int(60 * fs_env / bpm_min) + 1)
    bpms = 60 * fs_env / lags
    prior = np.exp(-0.5 * (np.log2(bpms / ref) / 1.0) ** 2)
    centros, bpm, conf, prev = [], [], [], None
    for i in range(0, len(env) - W, P):
        c = i + W // 2; centros.append(c)
        # Si en la ventana hay música menos del 70 % del tiempo, no se estima tempo
        if mask[i:i + W].mean() < 0.7:
            bpm.append(np.nan); conf.append(0); continue
        # Autocorrelación normalizada de la envolvente, calculada con la FFT
        e = env[i:i + W] - env[i:i + W].mean()
        ac = np.fft.irfft(np.abs(np.fft.rfft(e, 2 * W)) ** 2)[:W]; ac /= ac[0] + 1e-12
        sc = ac[lags] * prior
        k = np.argmax(sc)
        if prev is not None:
            # Candidatos: el mejor, su doble y su mitad (si tienen al menos 60 % del puntaje)
            # Se escoge el más cercano al tempo anterior
            cand = [k] + [j for j in (np.argmin(np.abs(bpms - 2 * bpms[k])), np.argmin(np.abs(bpms - bpms[k] / 2)))
                          if sc[j] > 0.6 * sc[k] and bpm_min <= bpms[j] <= bpm_max]
            k = min(cand, key=lambda j: abs(np.log2(bpms[j] / prev)))
        if 0 < k < len(lags) - 1:
            # Afinamos el retardo con una parábola para no quedar limitados a valores enteros
            y0, y1, y2 = ac[lags[k] - 1:lags[k] + 2]
            d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if (y0 - 2 * y1 + y2) != 0 else 0
            b = 60 * fs_env / (lags[k] + np.clip(d, -0.5, 0.5))
        else:
            b = bpms[k]
        bpm.append(b); conf.append(ac[lags[k]]); prev = b
    return np.array(centros), np.array(bpm), np.array(conf)


def seguir_pulsos(env, fs_env, bpm_frames, tightness=100.0):
    # Encuentra la posición de cada pulso musical con programación dinámica, permitiendo que el tempo cambie.
    # Cada frame recibe un puntaje que premia caer en un ataque fuerte y estar a un período del pulso anterior
    # `tightness` controla cuánto se castiga que el intervalo entre pulsos se aleje del período esperado

    # Período esperado (en frames) en cada frame
    N = len(env); per = 60 * fs_env / bpm_frames            
    sc = env.astype(float).copy(); prev = -np.ones(N, int)
    for i in range(N):
        # El pulso anterior se busca entre medio período y dos períodos hacia atrás
        p = per[i]; lo, hi = int(i - 2 * p), int(i - p / 2)
        if hi <= 0: continue
        lo = max(lo, 0); j = np.arange(lo, hi)
        cand = sc[j] - tightness * np.log((i - j) / p) ** 2
        k = np.argmax(cand); sc[i] = env[i] + cand[k]; prev[i] = j[k]
    # El último pulso es el de mejor puntaje en el último período. Desde ahí se recorre hacia atrás la cadena
    fin = N - int(per[-1])
    i = fin + np.argmax(sc[fin:]) if fin > 0 else int(np.argmax(sc))
    pulsos = []
    while i >= 0:
        pulsos.append(i); i = prev[i]
    return np.array(pulsos[::-1])


def segmentos(mask, min_len):
    #Devuelve los tramos (inicio, fin) donde mask es verdadero de forma continua y que duran al menos min_len
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return [(a, b) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if b - a >= min_len]


# Parte 4. Arrastre (entrainment)

def fase_eventos(te, t, max_int):
    #Fase a partir de eventos (latidos o pulsos): sube 2*pi en cada evento y entre eventos crece de forma lineal.
    #Donde no hay eventos, o el intervalo es mayor que max_int segundos, la fase queda como NaN

    te = np.asarray(te)
    if len(te) < 2: return np.full_like(t, np.nan)
    # Índice del último evento antes de cada instante
    k = np.searchsorted(te, t, 'right') - 1              
    ok = (k >= 0) & (k < len(te) - 1)
    kk = np.clip(k, 0, len(te) - 2)
    dt = te[kk + 1] - te[kk]
    ph = DOS_PI * (kk + (t - te[kk]) / dt)
    ph[~ok | (dt > max_int)] = np.nan
    return ph


def fase_r_en_pulso(t_r, t_b, max_int=1.6):
    #Fase (de 0 a 2*pi) en la que cae cada latido dentro del ciclo del pulso musical (relación 1:1). Devuelve (fases, tiempos de esos latidos)
    k = np.searchsorted(t_b, t_r, 'right') - 1
    ok = (k >= 0) & (k < len(t_b) - 1)
    k = k[ok]; dt = t_b[k + 1] - t_b[k]; ok2 = dt < max_int
    return (DOS_PI * (t_r[ok] - t_b[k]) / dt)[ok2], t_r[ok][ok2]


def rayleigh(ph):
    # Prueba de Rayleigh para saber si unas fases se concentran en una dirección
    # Devuelve (longitud del vector medio, valor p, ángulo medio). La aproximación del p es la de Zar (2010)
    n = len(ph)
    if n < 5: return np.nan, np.nan, np.nan
    z = np.mean(np.exp(1j * ph)); R = np.abs(z)
    p = np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - (n * R) ** 2)) - (1 + 2 * n))
    return R, min(p, 1.0), np.angle(z)


def razon_cercana(ratio):
    # Escoge de RAZONES la relación n:m más parecida al cociente de frecuencias (comparando en escala logarítmica)
    return min(RAZONES, key=lambda nm: abs(np.log(ratio) - np.log(nm[1] / nm[0])))


def indice_sync(t_r, t_b, t_ini, t_fin, ventana=30, paso=1.0, fs_f=10, n_surr=200, seed=0):
    # Índice de sincronización de fase n:m (Tass et al., 1998) en ventanas deslizantes: gamma = | promedio de exp(i*(n*fase_corazón - m*fase_música)) |, que va de 0 a 1.
    # La razón n:m se escoge según la relación de frecuencias en cada ventana. El umbral de significancia es el percentil 95 de gamma calculado con surrogados (el corazón desplazado en el tiempo).
    
    # Fases del corazón y de la música en una rejilla de 10 Hz
    t = np.arange(t_ini, t_fin, 1 / fs_f)
    ph, pm = fase_eventos(t_r, t, 2.0), fase_eventos(t_b, t, 2.0)
    L, W = len(t), int(ventana * fs_f)
    # Desplazamientos aleatorios para los surrogados (al menos 10 s, para romper cualquier relación real)
    rng = np.random.default_rng(seed)
    desp = rng.integers(int(10 * fs_f), max(int(10 * fs_f) + 1, L - int(10 * fs_f)), n_surr)
    out = []
    for c in np.arange(t_ini + ventana / 2, t_fin - ventana / 2 + 1e-9, paso):
        i0 = int((c - ventana / 2 - t_ini) * fs_f); sl = slice(i0, i0 + W)
        a, b = ph[sl], pm[sl]; v = ~np.isnan(a) & ~np.isnan(b)
        # Se necesitan fases válidas en al menos el 60 % de la ventana
        if v.sum() < 0.6 * W:
            out.append((c, np.nan, np.nan, np.nan, 0, 0)); continue
        tv = t[sl][v]
        # La pendiente de cada fase es su frecuencia. Con el cociente se escoge la razón n:m
        fh, fm = np.polyfit(tv, a[v], 1)[0] / DOS_PI, np.polyfit(tv, b[v], 1)[0] / DOS_PI
        n, m = razon_cercana(fh / fm)
        g = np.abs(np.mean(np.exp(1j * (n * a[v] - m * b[v]))))
        # Surrogados, todos a la vez con matrices: la fase del corazón tomada de otro momento de la sesión
        idx = (np.arange(i0, i0 + W)[None, :] + desp[:, None]) % L
        a_s = ph[idx]; vs = ~np.isnan(a_s) & v[None, :]
        z = np.where(vs, np.exp(1j * (n * np.nan_to_num(a_s) - m * np.nan_to_num(b)[None, :])), 0)
        gs = np.abs(z.sum(1)) / np.maximum(vs.sum(1), 1)
        gs = gs[vs.sum(1) > 0.6 * W]
        out.append((c, g, np.percentile(gs, 95) if len(gs) else np.nan, fh / fm, n, m))
    return pd.DataFrame(out, columns=['t', 'gamma', 'umbral95', 'razon_f', 'n', 'm'])


def gamma_ventana(t_r, t_b, t_fin, ventana=30, fs_f=10, n_surr=0, historia=None, seed=None):
    
    #Versión en vivo del índice: calcula gamma n:m solo en la ventana que termina en t_fin.
    #Si se piden surrogados y ya hay suficiente historia, también calcula el umbral del 95 %.
    
    tw = np.arange(t_fin - ventana, t_fin, 1 / fs_f)
    a, b = fase_eventos(t_r, tw, 2.0), fase_eventos(t_b, tw, 2.0)
    v = ~np.isnan(a) & ~np.isnan(b)
    if v.sum() < 0.6 * len(tw): return None
    fh, fm = np.polyfit(tw[v], a[v], 1)[0] / DOS_PI, np.polyfit(tw[v], b[v], 1)[0] / DOS_PI
    n, m = razon_cercana(fh / fm)
    g = float(np.abs(np.mean(np.exp(1j * (n * a[v] - m * b[v])))))
    umbral = None
    # Los surrogados solo se calculan si hay al menos 30 s más de historia que la ventana
    if n_surr and historia and historia > ventana + 30:
        rng = np.random.default_rng(seed); gs = []
        for d in rng.uniform(10, historia - ventana - 5, n_surr):
            a_s = fase_eventos(t_r, tw - d, 2.0); vs = ~np.isnan(a_s) & ~np.isnan(b)
            if vs.sum() > 0.6 * len(tw): gs.append(np.abs(np.mean(np.exp(1j * (n * a_s[vs] - m * b[vs])))))
        umbral = float(np.percentile(gs, 95)) if len(gs) > 20 else None
    return dict(gamma=g, n=n, m=m, razon=fh / fm, umbral=umbral)


def xcorr_retardo(t, a, b, max_lag_s=30):
    #Correlación de a(t + tau) con b(t) para retardos tau entre -max_lag_s y max_lag_s.
    # Si el máximo está en tau > 0, a va DETRÁS de b (por ejemplo, la FC responde después del cambio de tempo).
    
    dt = np.median(np.diff(t)); L = max(1, min(int(max_lag_s / dt), len(t) // 3))
    # Normalizamos las dos series (puntaje z) ignorando los NaN.
    za = (a - np.nanmean(a)) / np.nanstd(a); zb = (b - np.nanmean(b)) / np.nanstd(b)
    lags, r = np.arange(-L, L + 1), []
    for k in lags:
        x, y = (za[k:], zb[:len(zb) - k]) if k >= 0 else (za[:k], zb[-k:])
        if len(x) != len(y) or len(x) == 0: r.append(np.nan); continue
        v = ~np.isnan(x) & ~np.isnan(y)
        r.append(np.corrcoef(x[v], y[v])[0, 1] if v.sum() > 20 else np.nan)
    return lags * dt, np.array(r)


# Parte 5. Validación de la sincronización (pitido del buzzer o claqueta)

def detectar_clics(x, fs, t_audio, t_esperados, ventana=0.3, f_buzzer=2700, min_dur=0.03):
    # Busca el inicio del pitido del buzzer cerca de cada tiempo esperado (horas maestras).
    #Exige un TONO sostenido (al menos 30 ms) en una banda estrecha alrededor de f_buzzer, para no confundirlo con el ataque de un rasgueo de guitarra, que es un golpe corto de banda ancha.
    
    # Filtro pasa banda de más o menos 6 % alrededor de la frecuencia del buzzer
    sos = signal.butter(4, [0.94 * f_buzzer, 1.06 * f_buzzer], 'bandpass', fs=fs, output='sos')
    k = max(1, int(2e-3 * fs)); md = int(min_dur * fs)
    out = []
    for te in t_esperados:
        # Tramo de audio de 0.3 s antes y después del momento esperado
        i0 = np.searchsorted(t_audio, te - ventana); i1 = np.searchsorted(t_audio, te + ventana)
        if i1 - i0 < md * 3: out.append(np.nan); continue
        # Envolvente del tono (transformada de Hilbert), suavizada 2 ms
        e = np.abs(signal.hilbert(signal.sosfiltfilt(sos, x[i0:i1])))
        e = np.convolve(e, np.ones(k) / k, 'same')
        ruido, pico = np.median(e), e.max()
        # No se oye un pitido claro
        if pico < 10 * ruido: out.append(np.nan); continue      
        # Tramos donde la envolvente supera la mitad del camino entre ruido y pico, y duran al menos min_dur
        alto = e > ruido + 0.5 * (pico - ruido)
        reg = [(a, b) for a, b in segmentos(alto, md)]
        if not reg: out.append(np.nan); continue
        a = reg[0][0]
        # Retrocedemos desde ese punto hasta donde la envolvente baja al 30 %: ese es el inicio del tono
        umb = ruido + 0.3 * (pico - ruido)
        while a > 0 and e[a - 1] > umb: a -= 1
        out.append(t_audio[i0 + a])
    return np.array(out)


def validar_sync(s, aj_ecg, aj_aud, f_buzzer=2700):
    
    #Calcula el desfase audio menos ECG en cada pitido de sincronización (bit 0 de las banderas).
    # mCon pitidos al inicio y al final se ajusta desfase(t) = c0 + c1*t (calibración de 2 puntos), que además corrige la deriva que le quede al reloj.
    
    d = s['ecg']
    # Muestras del ECG en las que sonó un pitido
    n_ev = d['n'].values[(d['banderas'].values & 1) > 0]
    if len(n_ev) == 0: return None
    # Hora del pitido según el ECG.
    t_ecg = aj_ecg['a'] + aj_ecg['b'] * n_ev                   
    t_aud = aj_aud['a'] + aj_aud['b'] * np.arange(len(s['audio']))
    # Hora del pitido según el audio.
    t_clic = detectar_clics(s['audio'], s['fs_audio'], t_aud, t_ecg, f_buzzer=f_buzzer)   
    off = t_clic - t_ecg
    v = ~np.isnan(off)
    if v.sum():
        # Se descartan las detecciones que se alejan más de 10 ms de la mediana.
        v &= np.abs(off - np.nanmedian(off)) < 0.010          
    # Recta del desfase si hay al menos 2 pitidos separados más de 60 s. Si no, solo el promedio
    c1, c0 = (np.polyfit(t_ecg[v], off[v], 1) if v.sum() >= 2 and np.ptp(t_ecg[v]) > 60
              else (0.0, np.nanmean(off[v]) if v.any() else 0.0))
    res = off[v] - (c0 + c1 * t_ecg[v])
    return dict(n_eventos=int(len(n_ev)), detectados=int(v.sum()), t_eventos=t_ecg, desfases_s=off, validos=v,
                c0=float(c0), c1=float(c1), media_ms=1e3 * np.mean(off[v]) if v.any() else np.nan,
                sd_ms=1e3 * np.std(res) if v.sum() > 1 else np.nan,
                max_abs_ms=1e3 * np.max(np.abs(res)) if v.any() else np.nan)


def detectar_golpes(x, fs, t, relativo=2.5, refractario=1.0, banda=None):
    
    #Encuentra transitorios MUY por encima de lo normal (los golpes de la claqueta) y devuelve sus horas.
    #Un golpe tiene que superar `relativo` veces el percentil 90 de los picos vecinos (10 s antes y después).
    #Así los picos R en el ECG, o los rasgueos en el audio, no cuentan como golpes. La claqueta se hace en silencio.

    y = x - np.median(x)
    if banda: y = signal.sosfiltfilt(signal.butter(2, banda, 'bandpass', fs=fs, output='sos'), y)
    # Cambio entre muestras: los golpes son cambios bruscos
    d = np.abs(np.diff(y, prepend=y[0]))                      
    pk, pr = signal.find_peaks(d, distance=int(0.25 * fs))
    if len(pk) < 5: return np.array([])
    h = d[pk]
    # Referencia local en una ventana de 10 s a cada lado. Su percentil 90 equivale más o menos a un R o a un rasgueo
    W = int(10 * fs)
    lo, hi = np.searchsorted(pk, pk - W), np.searchsorted(pk, pk + W)
    ref = np.array([np.percentile(h[a:b], 90) for a, b in zip(lo, hi)])
    sel = pk[h > relativo * ref]
    # Periodo refractario: como máximo un golpe por segundo, para que el rebote del mismo golpe no cuente dos veces
    out = []
    for i in sel:
        if not out or (i - out[-1]) > refractario * fs: out.append(i)
    return t[np.array(out, int)] if out else np.array([])


def emparejar(t_a, t_b, max_dif=0.3):
    #Empareja cada evento de t_a con el más cercano de t_b (si están a menos de max_dif segundos). Devuelve filas (t_a, t_b - t_a)
    t_b = np.asarray(t_b); out = []
    for x in t_a:
        if not len(t_b): break
        j = np.argmin(np.abs(t_b - x))
        if abs(t_b[j] - x) < max_dif: out.append((x, t_b[j] - x))
    return np.array(out).reshape(-1, 2)


def ultima_sesion(ruta_datos):
    #Ruta de la sesión más reciente dentro de la carpeta de datos (la última en orden alfabético que tenga meta.json)
    ses = sorted(d for d in os.listdir(ruta_datos) if os.path.isfile(os.path.join(ruta_datos, d, 'meta.json')))
    if not ses: raise FileNotFoundError(f'No hay sesiones en {ruta_datos}/')
    return os.path.join(ruta_datos, ses[-1])


def cargar_calibracion(ruta_datos):
    #Lee datos/calibracion.json si existe (lo crea 05_validar_sincronizacion.py --guardar). Si no existe, devuelve None
    p = os.path.join(ruta_datos, 'calibracion.json')
    return json.load(open(p)) if os.path.exists(p) else None


# Parte 6. Todo junto

def analizar(ruta, cfg_analisis, cfg_ecg, calibracion=None, log=print, f_buzzer=2700):
    #Análisis completo de una sesión. Devuelve un diccionario R con todas las señales, series y métricas, que después usan reporte.py (para el HTML) y guardar() (para los CSV).
    
    s = cargar_sesion(ruta)
    R = dict(ruta=ruta, meta=s['meta'], eventos=s['eventos'])

    # Relojes del ECG y del audio. La música sale del estímulo si lo hubo; si no, del micrófono
    aj_e = reloj_ecg(s); R['reloj_ecg'] = aj_e
    fuente_mus = 'estimulo' if 'estimulo' in s else 'audio'
    aj_a = reloj_audio(s, 'audio') if 'audio' in s else None
    aj_m = reloj_audio(s, fuente_mus)
    R['reloj_audio'], R['fuente_musica'] = aj_a, fuente_mus
    log(f"ECG  fs real {aj_e['fs']:.3f} Hz ({aj_e['deriva_ppm']:+.0f} ppm vs {aj_e['fs_nominal']} Hz), "
        f"jitter BLE p95 {aj_e['jitter_p95_ms']:.1f} ms, pérdidas {aj_e['perdidas_pct']:.2f} %")

    # Corrección del desfase: con los pitidos de la sesión si los hay; si no, con calibracion.json si existe
    val = validar_sync(s, aj_e, aj_a, f_buzzer) if aj_a else None
    R['validacion'] = val
    c0 = c1 = 0.0
    if val and val['detectados'] >= 1:
        c0, c1 = val['c0'], val['c1']
        log(f"Sync  {val['detectados']}/{val['n_eventos']} pitidos, desfase {val['media_ms']:.2f} ms, "
            f"residuo {val['sd_ms']:.2f} ms (sd) → corregido")
    elif calibracion:
        c0 = calibracion.get('desfase_ms', 0) / 1e3
        log(f"Sync  sin pitidos en esta sesión: uso calibracion.json ({1e3 * c0:.2f} ms)")
    # Corrección en segundos según la hora.
    offset = lambda tt: c0 + c1 * tt                    
    R['offset_s'] = c0

    # ECG: serie continua, filtrado y picos R con su hora maestra (incluyendo la corrección fraccionaria)
    lsb_uV = cfg_ecg['lsb_v'] / cfg_ecg['ganancia_ina'] * 1e6
    t_e, x, malo, idx = preparar_ecg(s, aj_e, lsb_uV)
    t_e = t_e + offset(t_e)
    fs_e = aj_e['fs']
    y = filtrar_ecg(x, fs_e, cfg_analisis['red_electrica'])
    p, dl = detectar_r(y, fs_e)
    t_r = aj_e['a'] + aj_e['b'] * (idx[p] + dl); t_r = t_r + offset(t_r)
    R.update(t_ecg=t_e, ecg=y, t_r=t_r, amp_r=y[p], fs_ecg=fs_e)

    # Música: envolvente de ataques, máscara de dónde hay música, tempo y pulsos
    xm, fsm = s[fuente_mus], s[f'fs_{fuente_mus}']
    env, nivel, centro = envolvente_onsets(xm, fsm)
    fs_env = 100
    # Hora maestra de cada frame de la envolvente.
    t_env = aj_m['a'] + aj_m['b'] * centro                  
    mask = mascara_musica(nivel, fs_env)
    c, bpm, conf = tempo_ventanas(env, fs_env, mask, cfg_analisis['bpm_min'], cfg_analisis['bpm_max'], cfg_analisis['tempo_ref'], cfg_analisis['ventana_tempo_s'], cfg_analisis['paso_s'])
    # Tempo suavizado (mediana de 5 ventanas)
    bpm_s = pd.Series(bpm).rolling(5, center=True, min_periods=1).median().values   
    t_tempo = t_env[c]
    # Los pulsos se buscan por separado en cada tramo continuo con música de al menos 5 s
    pulsos = []
    for a, b in segmentos(mask, int(5 * fs_env)):
        bf = np.interp(np.arange(a, b), c, np.nan_to_num(bpm_s, nan=np.nanmedian(bpm_s)))
        pulsos.append(a + seguir_pulsos(env[a:b], fs_env, bf))
    i_b = np.concatenate(pulsos) if pulsos else np.array([], int)
    t_b = t_env[i_b]
    R.update(t_env=t_env, env=env, nivel=nivel, mask=mask, t_tempo=t_tempo, bpm=bpm_s, conf=conf, t_b=t_b)

    # Series a 1 Hz (una muestra por segundo) en el tramo donde hay ECG y audio a la vez
    t0, t1 = max(t_e[0], t_env[0]), min(t_e[-1], t_env[-1])
    tg = np.arange(np.ceil(t0), np.floor(t1))
    hr = serie_fc(t_r, tg)
    bpm_g = np.interp(tg, t_tempo, bpm_s, left=np.nan, right=np.nan)
    musica_g = np.interp(tg, t_env, mask.astype(float)) > 0.5
    # Sin música no hay tempo
    bpm_g[~musica_g] = np.nan                            
    # La respiración se calcula en una rejilla de 4 Hz
    t4 = np.arange(t0, t1, 0.25)
    resp, fr = edr(t_r, R['amp_r'], t4)
    R.update(tg=tg, hr=hr, bpm_g=bpm_g, musica_g=musica_g, t4=t4, resp=resp, fr_resp=np.interp(tg, t4, fr))

    # Arrastre nivel 1: ¿la frecuencia cardiaca sigue al tempo? Buscamos el retardo con la correlación más alta
    lags, r = xcorr_retardo(tg, hr, bpm_g, 30)
    k = np.nanargmax(r) if np.isfinite(r).any() else 0
    R.update(xc_lags=lags, xc_r=r, xc_rmax=float(r[k]) if np.isfinite(r).any() else np.nan, xc_lag=float(lags[k]))

    # Arrastre nivel 2: sincronización de fase entre latidos y pulsos
    sync = indice_sync(t_r, t_b, t0, t1, cfg_analisis['ventana_sync_s'], cfg_analisis['paso_s'],
                       n_surr=cfg_analisis['n_surrogados'])
    R['sync'] = sync
    ph1, t_ph1 = fase_r_en_pulso(t_r, t_b)
    R.update(fase_r=ph1, t_fase_r=t_ph1)

    # Resúmenes por segmento (según los eventos marcados) y de toda la sesión
    R['segmentos'] = resumen_segmentos(R)
    R['resumen'] = resumen(R)
    log(f"FC media {R['resumen']['fc_media']:.1f} lpm, tempo medio {R['resumen']['bpm_medio']:.1f} BPM, "
        f"FC↔tempo r={R['xc_rmax']:.2f} con retardo {R['xc_lag']:.0f} s, "
        f"sincronía significativa {R['resumen']['pct_sync_sig']:.0f} % del tiempo con música")
    return R


def resumen_segmentos(R):
    # Tabla con una fila por segmento de la sesión (cada segmento va de un evento marcado al siguiente)
    #Para cada uno calcula FC, tempo, respiración, SDNN, RMSSD, gamma media, porcentaje de ventanas con sincronía significativa y la prueba de Rayleigh de la fase del latido dentro del pulso
    
    # Si no se marcaron eventos, toda la sesión es un solo segmento.
    ev = R['eventos'].sort_values('t') if len(R['eventos']) else pd.DataFrame({'t': [R['tg'][0]], 'etiqueta': ['sesión']})
    bordes = list(ev['t'].values) + [R['tg'][-1] + 1]
    filas = []
    for (ti, tf), et in zip(zip(bordes[:-1], bordes[1:]), ev['etiqueta'].values):
        g = (R['tg'] >= ti) & (R['tg'] < tf)
        sy = R['sync'][(R['sync']['t'] >= ti) & (R['sync']['t'] < tf)]
        # Intervalos RR del segmento, sin los imposibles.
        rr = np.diff(R['t_r'][(R['t_r'] >= ti) & (R['t_r'] < tf)])
        rr = rr[(rr > 0.3) & (rr < 2)]
        ph = R['fase_r'][(R['t_fase_r'] >= ti) & (R['t_fase_r'] < tf)]
        Rl, p, ang = rayleigh(ph)
        filas.append(dict(segmento=et, inicio_s=round(ti, 1), dur_s=round(tf - ti, 1),
                          fc_lpm=np.nanmean(R['hr'][g]), tempo_bpm=np.nanmean(R['bpm_g'][g]) if np.isfinite(R['bpm_g'][g]).any() else np.nan,
                          resp_rpm=np.nanmean(R['fr_resp'][g]),
                          sdnn_ms=1e3 * np.std(rr) if len(rr) > 5 else np.nan,
                          rmssd_ms=1e3 * np.sqrt(np.mean(np.diff(rr) ** 2)) if len(rr) > 5 else np.nan,
                          gamma_media=sy['gamma'].mean(), pct_sync_sig=100 * (sy['gamma'] > sy['umbral95']).mean() if sy['gamma'].notna().any() else np.nan,
                          plv_1a1=Rl, p_rayleigh=p, fase_pref_grados=np.nan if np.isnan(ang) else np.degrees(ang) % 360))
    df = pd.DataFrame(filas)
    return df


def resumen(R):
    #Números generales de toda la sesión (los que aparecen en las tarjetas de arriba del reporte y en resumen.json)
    sy = R['sync'].dropna(subset=['gamma'])
    e, a = R['reloj_ecg'], R['reloj_audio']
    return dict(duracion_s=float(R['tg'][-1] - R['tg'][0]), n_latidos=int(len(R['t_r'])), n_pulsos=int(len(R['t_b'])),
                fc_media=float(np.nanmean(R['hr'])), bpm_medio=float(np.nanmean(R['bpm_g'])),
                xc_rmax=R['xc_rmax'], xc_lag_s=R['xc_lag'],
                gamma_media=float(sy['gamma'].mean()) if len(sy) else np.nan,
                pct_sync_sig=float(100 * (sy['gamma'] > sy['umbral95']).mean()) if len(sy) else 0.0,
                ecg_fs_real=float(e['fs']), ecg_deriva_ppm=float(e['deriva_ppm']),
                ecg_jitter_p95_ms=float(e['jitter_p95_ms']), ecg_perdidas_pct=float(e['perdidas_pct']),
                audio_deriva_ppm=float(a['deriva_ppm']) if a else np.nan,
                offset_ms=1e3 * R['offset_s'],
                sync_sd_ms=R['validacion']['sd_ms'] if R['validacion'] else np.nan)


def guardar(R, ruta):
    #Guarda los resultados del análisis en la carpeta de la sesión (CSV y JSON)
    R['segmentos'].to_csv(os.path.join(ruta, 'resumen_segmentos.csv'), index=False, float_format='%.3f')
    pd.DataFrame(dict(t=R['tg'], fc_lpm=R['hr'], tempo_bpm=R['bpm_g'], resp_rpm=R['fr_resp'])).to_csv(
        os.path.join(ruta, 'series_1hz.csv'), index=False, float_format='%.3f')
    R['sync'].to_csv(os.path.join(ruta, 'indice_sync.csv'), index=False, float_format='%.4f')
    pd.DataFrame(dict(t_r=R['t_r'])).to_csv(os.path.join(ruta, 'picos_r.csv'), index=False, float_format='%.5f')
    pd.DataFrame(dict(t_pulso=R['t_b'])).to_csv(os.path.join(ruta, 'pulsos.csv'), index=False, float_format='%.5f')
    # En JSON los NaN no son válidos, así que se guardan como null.
    json.dump({k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in R['resumen'].items()},
              open(os.path.join(ruta, 'resumen.json'), 'w'), indent=2)
