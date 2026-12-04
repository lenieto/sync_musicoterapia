#simulador.py

#Genera una sesión sintética en la que se conoce la respuesta correcta (la "verdad"), para validar todo el análisis sin hardware.

# Lo que se simula, todo en el reloj del computador:
  #* Una guitarra (síntesis Karplus-Strong) tocando Am, C, G, F con tempo variable (paradigma de activación).
  #* Un corazón modelado como oscilador de fase, cuya FC sigue al tempo con retardo, y que se acopla en fase 1:1 con la música SOLO en un tramo (para comprobar que el índice lo detecta y que no da falsos positivos).
  #* Un ECG (ondas P, QRS y T) con arritmia sinusal respiratoria, deriva de línea base, ruido de 60 Hz y EMG.
  #* Una adquisición realista: el oscilador del ADS1115 desviado de su valor nominal, paquetes BLE que llegan en "eventos de conexión" con jitter, ráfagas y pérdidas, y una tarjeta de sonido con su propia deriva.
  #* Pitidos del buzzer de sincronización al inicio y al final.

import json, os
import numpy as np, pandas as pd
from scipy import signal

# Dos escenarios de reloj para el ECG
ESCENARIOS = {
    # Oscilador interno del ADS1115 (tolerancia de 10 %): es el caso más difícil
    'ads1115': dict(fs_nom=860, desv=-0.031),
    # Muestreo con el temporizador del ESP32 (cristal de 50 ppm)
    'timer': dict(fs_nom=250, desv=42e-6),
}


# Frecuencias (Hz) de las cuerdas que suenan en cada acorde
ACORDES = {'Am': [110.0, 164.81, 220.0, 261.63, 329.63], 'C': [130.81, 164.81, 196.0, 261.63, 329.63],
           'G': [98.0, 123.47, 146.83, 196.0, 246.94, 392.0], 'F': [87.31, 130.81, 174.61, 220.0, 261.63, 349.23]}


def _cuerda(f0, fs, dur, rng, decay=0.995):
    #Sonido de una cuerda pulsada con el algoritmo de Karplus-Strong: ruido que pasa por un retardo con realimentación y un filtro promedio
    # Largo del retardo = un período de la nota.
    N = int(round(fs / f0))
    # Excitación inicial: ruido suavizado.                                      
    exc = signal.lfilter([0.5, 0.5], [1], rng.uniform(-1, 1, N))  
    a = np.zeros(N + 2); a[0], a[N], a[N + 1] = 1, -0.5 * decay, -0.5 * decay
    x = np.zeros(int(fs * dur)); x[:N] = exc
    y = signal.lfilter([1], a, x)
    # Se apaga con una constante de 0.9 s.
    return (y * np.exp(-np.arange(len(y)) / fs / 0.9)).astype(np.float32)   


def guion(dur):
    #Segmentos de la sesión simulada: (inicio en s, etiqueta, bpm inicial, bpm final, si hay acople). Se escalan a la duración pedida
    f = dur / 300
    return [(0, 'linea_base', None, None, 0), (60 * f, 'musica_72bpm', 72, 72, 1),
            (150 * f, 'aceleracion', 72, 100, 0), (240 * f, 'musica_100bpm', 100, 100, 0)]


def simular(ruta, dur=300, escenario='ads1115', seed=7, t0_abs=1000.0, log=print):
    #Crea la sesión simulada en `ruta` con los mismos archivos que una sesión real, más los archivos de la verdad
    rng = np.random.default_rng(seed)
    os.makedirs(ruta, exist_ok=True)
    esc = ESCENARIOS[escenario]
    # fs que dice el chip y fs que tiene de verdad
    fs_nom, fs_real = esc['fs_nom'], esc['fs_nom'] * (1 + esc['desv']) 
    # La tarjeta de sonido también deriva un poco. 
    fsa_nom = 48000; fsa_real = fsa_nom * (1 + 23e-6) 
    # Tiempo "real" de la simulación, cada 1 ms                   
    dt = 1e-3; t = np.arange(0, dur, dt)                                 
    g = guion(dur)

    # Tempo, fase musical y fuerza del acople en cada instante
    bpm = np.full_like(t, np.nan); kap = np.zeros_like(t)
    for (ti, _, b0, b1, ac), tf in zip(g, [x[0] for x in g[1:]] + [dur]):
        m = (t >= ti) & (t < tf)
        if b0: bpm[m] = np.linspace(b0, b1, m.sum())
        # Acople en rad/s que entra poco a poco en 25 s
        if ac: kap[m] = np.clip((t[m] - ti) / 25, 0, 1) * 1.1        
    # Dónde hay música
    hay = ~np.isnan(bpm)                                                 
    # Un músico en vivo no es un metrónomo: le agregamos una variación lenta del tempo (2.5 %, constante de tiempo de unos 3 s)
    vag = signal.lfilter([dt / 3.0], [1, -(1 - dt / 3.0)], rng.normal(0, 1, len(t)))
    bpm = bpm * (1 + 0.025 * vag / (vag.std() + 1e-12))
    ph_m = np.where(hay, np.cumsum(np.nan_to_num(bpm) / 60) * dt * 2 * np.pi, np.nan)
    # Pulsos verdaderos: los instantes en que la fase musical cruza un múltiplo de 2*pi (solo donde hay música)
    ph_c = np.where(hay, np.nan_to_num(ph_m) / (2 * np.pi), np.nan)
    pulsos = []
    for a, b in zip(np.flatnonzero(np.diff(np.r_[0, hay.astype(int)]) == 1), np.flatnonzero(np.diff(np.r_[hay.astype(int), 0]) == -1)):
        k0, k1 = np.ceil(ph_c[a]), np.floor(ph_c[b])
        pulsos += list(np.interp(np.arange(k0, k1 + 1), ph_c[a:b + 1], t[a:b + 1]))
    pulsos = np.array(pulsos)

    # Corazón: una FC objetivo que sube con el tempo, más un oscilador de fase que se puede acoplar a la música
    obj = 70 + 0.45 * np.clip(np.nan_to_num(bpm, nan=70) - 70, 0, None)
    a_lp = dt / 10.0; fc = np.empty_like(obj); fc[0] = 70
    # La FC alcanza al objetivo con un retardo de 10 s
    for i in range(1, len(t)): fc[i] = fc[i - 1] + a_lp * (obj[i] - fc[i - 1])
    # La respiración se acelera un poco con el tempo  
    f_resp = 0.25 + 0.05 * np.clip((np.nan_to_num(bpm, nan=70) - 72) / 28, 0, 1)   
    ph_r = np.cumsum(f_resp) * dt * 2 * np.pi
    # Arritmia sinusal respiratoria
    fc_inst = fc + 3.0 * np.sin(ph_r) 
    # Cuando hay acople, el R cae 0.18 ciclos después del pulso                                       
    alfa = 2 * np.pi * 0.18                                                      
    ph_h = np.zeros_like(t); ruido = rng.normal(0, 0.25 * np.sqrt(dt), len(t))
    w = 2 * np.pi * fc_inst / 60
    pm = np.nan_to_num(ph_m)
    for i in range(1, len(t)):
        acople = kap[i] * np.sin(pm[i] - ph_h[i - 1] - alfa) if kap[i] > 0 else 0.0
        ph_h[i] = ph_h[i - 1] + (w[i] + acople) * dt + ruido[i]
    # El ciclo cardiaco nunca va hacia atrás
    ph_h = np.maximum.accumulate(ph_h)                                           
    # Cada vez que la fase del corazón cruza un múltiplo de 2*pi hay un latido (interpolamos el instante exacto)
    kh = np.floor(ph_h / (2 * np.pi)); cr = np.flatnonzero(np.diff(kh) > 0)
    t_r = t[cr] + dt * ((kh[cr + 1] * 2 * np.pi - ph_h[cr]) / np.maximum(ph_h[cr + 1] - ph_h[cr], 1e-9))
    t_r = t_r[t_r > 0.5]

    # Reloj del ADS1115/ESP32: el ECG empieza en T0e y el contador arranca en un número cualquiera (n_ini)
    T0e = 0.8; n_ini = 500_000
    # Múltiplo de 10 para armar paquetes completos
    n_tot = int((dur - 0.3 - T0e) * fs_real) // 10 * 10
    # Hora REAL de cada muestra                  
    tn = T0e + np.arange(n_tot) / fs_real                                        

    # ECG: suma de gaussianas (P, Q, R, S, T) alrededor de cada latido
    resp_tn = np.sin(np.interp(tn, t, ph_r))
    ecg = np.zeros(n_tot)
    # Cada onda es (posición respecto al R en s, amplitud en mV, ancho en s)
    ondas = [(-0.20, 0.12, 0.025), (-0.035, -0.10, 0.010), (0, 1.15, 0.009), (0.035, -0.28, 0.011), (0.30, 0.28, 0.045)]
    rr_prev = 0.85
    for i, tr in enumerate(t_r):
        # Las ondas P y T se acercan o alejan según el RR. La respiración también cambia un poco la amplitud del R
        rr = (t_r[i] - t_r[i - 1]) if i else rr_prev; s = np.sqrt(rr / 0.85)
        i0, i1 = np.searchsorted(tn, tr - 0.35 * s), np.searchsorted(tn, tr + 0.55 * s)
        tt = tn[i0:i1] - tr; amp = 1 + 0.10 * np.interp(tr, tn, resp_tn)
        for mu, a_, sg in ondas:
            mu_ = mu * s if mu > 0.1 or mu < -0.1 else mu
            ecg[i0:i1] += a_ * (amp if mu == 0 else 1) * np.exp(-0.5 * ((tt - mu_) / sg) ** 2)
    # Ruidos: respiración en la línea base, interferencia de 60 Hz y ruido blanco (EMG)
    ecg += 0.12 * resp_tn + 0.025 * np.sin(2 * np.pi * 60 * tn + 0.3) + rng.normal(0, 0.012, n_tot)
    # Deriva lenta de los electrodos
    ecg += 0.08 * np.cumsum(rng.normal(0, 1, n_tot)) / np.sqrt(fs_real * 60)   
    # Pasamos de mV a cuentas del ADS1115, con la misma ganancia que en config.py
    lsb_uV = 1.024 / 32768 / 100 * 1e6
    cuentas = np.clip(np.round(ecg * 1e3 / lsb_uV) + 2000, -32768, 32767).astype(np.int16)

    # Paquetes BLE de 10 muestras. Solo salen en "eventos de conexión" cada 15 ms, a veces en ráfagas, y algunos se pierden
    k = 10; npq = n_tot // k
    # Contador de la primera muestra de cada paquete.
    n0 = n_ini + np.arange(npq) * k             
    # El paquete se envía apenas está completo.                                 
    envio = tn[np.arange(npq) * k + k - 1] + 0.25e-3                             
    CI, fase_ci = 15e-3, rng.uniform(0, 15e-3)
    evento = fase_ci + CI * np.ceil((envio + 1e-3 - fase_ci) / CI) + CI * rng.geometric(0.85, npq) - CI
    # Más un retraso aleatorio del sistema.
    llegada = np.maximum.accumulate(evento + 1.5e-3 + rng.gamma(2, 0.6e-3, npq))   
    banderas = np.zeros(npq, np.uint8)
    # Pitidos de sincronización: 3 al inicio y 3 al final, como en el protocolo con buzzer
    t_beeps = [3, 4, 5, dur - 6, dur - 5, dur - 4]
    i_beep = [int(np.searchsorted(tn, tb) // k) for tb in t_beeps]
    banderas[i_beep] = 1
     # Se pierde aprox. el 0.3 % de los paquetes
    vivo = rng.random(npq) > 0.003  
    # Los paquetes con pitido nunca se pierden                                            
    vivo[i_beep] = True                                                          

    # Audio: guitarra, pitidos y ruido de fondo, en el reloj de la tarjeta de sonido
    T0a = 0.35
    na = int((dur - T0a) * fsa_real)
    x = (rng.normal(0, 1, na) * 10 ** (-58 / 20)).astype(np.float32)
    # Ruido ambiente rosado (más grave que el blanco)
    x = signal.lfilter([1], [1, -0.95], x).astype(np.float32) * 0.3
    # Hora real a índice de muestra del audio              
    a_idx = lambda tau: int(round((tau - T0a) * fsa_real))                       
    plantillas = {f: _cuerda(f, fsa_nom, 1.6, rng) for c in ACORDES.values() for f in c}
    progresion = ['Am', 'C', 'G', 'F']
    rasgueos = []
    for j, tp in enumerate(pulsos):
        # Un acorde por compás de 4 pulsos. El primer tiempo del compás suena más fuerte
        tiempo_compas = j % 4; acorde = ACORDES[progresion[(j // 4) % 4]]
        # Pequeña imprecisión humana (8 ms)
        hum = tp + rng.normal(0, 0.008)                                         
        rasgueos.append((hum, 1.0 if tiempo_compas == 0 else 0.75, acorde, 0.006))
        if tiempo_compas in (1, 3) and j + 1 < len(pulsos):
            # Rasgueo hacia arriba en el contratiempo (a mitad de camino entre dos pulsos), más suave
            rasgueos.append(((tp + pulsos[j + 1]) / 2 + rng.normal(0, 0.008), 0.4, acorde[::-1], 0.004))
    # Cada rasgueo suena las cuerdas una tras otra con unos pocos milisegundos de separación
    for tau, amp, notas, esc_ in rasgueos:
        for q, f in enumerate(notas):
            i = a_idx(tau + q * esc_); p = plantillas[f]
            if 0 <= i < na - len(p): x[i:i + len(p)] += amp * 0.18 * p
    # Pitido del buzzer: onda cuadrada de 2700 Hz durante 80 ms
    tb = np.arange(int(0.08 * fsa_nom)) / fsa_nom
    beep = (0.25 * np.sign(np.sin(2 * np.pi * 2700 * tb)) * (1 - np.exp(-tb / 0.0015))).astype(np.float32)
    t_beep_real = []
    for ib in i_beep:
        # El sonido tarda 1.2 ms en recorrer unos 40 cm de aire
        tau = tn[ib * k] + 1.2e-3                                                
        t_beep_real.append(tau); i = a_idx(tau); x[i:i + len(beep)] += beep
    # Normalizamos para que no sature.    
    x = np.clip(x / max(1e-6, np.abs(x).max()) * 0.5, -1, 1)                    

    # Escribimos la sesión con EXACTAMENTE el mismo formato que usa el grabador real
    import soundfile as sf
    sf.write(os.path.join(ruta, 'audio.wav'), x, fsa_nom, subtype='PCM_24')
    # Una marca cada bloque de 512 muestras
    kb = np.arange(0, na, 512)                                                   
    pd.DataFrame(dict(n=kb, t=t0_abs + T0a + kb / fsa_real + rng.normal(0, 5e-5, len(kb)))).to_csv(
        os.path.join(ruta, 'audio_marcas.csv'), index=False, float_format='%.7f')
    # Solo los paquetes que "llegaron"
    sel = np.flatnonzero(vivo)                                                   
    nn = (n0[sel][:, None] + np.arange(k)).ravel()
    vv = cuentas.reshape(npq, k)[sel].ravel()
    bb = np.zeros((len(sel), k), np.uint8); bb[:, 0] = banderas[sel]
    pd.DataFrame(dict(n=nn, valor=vv, banderas=bb.ravel())).to_csv(os.path.join(ruta, 'ecg.csv'), index=False)
    pd.DataFrame(dict(n0=n0[sel], k=k, t_llegada=t0_abs + llegada[sel])).to_csv(
        os.path.join(ruta, 'ecg_paquetes.csv'), index=False, float_format='%.7f')
    pd.DataFrame([(round(x_[0], 3), x_[1]) for x_ in g], columns=['t', 'etiqueta']).to_csv(
        os.path.join(ruta, 'eventos.csv'), index=False)
    meta = dict(t0=t0_abs, simulada=True, escenario=escenario, duracion_s=dur,
                audio=dict(fs=fsa_nom, dispositivo='simulación'),
                ecg=dict(fuente='sim', fs_nominal=fs_nom, formato='<IB10h'))
    json.dump(meta, open(os.path.join(ruta, 'meta.json'), 'w'), indent=2)

    # Archivos con la verdad, para comparar con lo que estima el análisis (los usa 06_simular_sesion.py)
    verdad = dict(fs_ecg_real=fs_real, fs_ecg_nominal=fs_nom, T0_ecg=T0e, n_ini=n_ini,
                  fs_audio_real=fsa_real, T0_audio=T0a, acople_retardo_ciclo=0.18,
                  t_beeps=t_beep_real, latencia_aire_ms=1.2)
    json.dump(verdad, open(os.path.join(ruta, 'verdad.json'), 'w'), indent=2)
    pd.DataFrame(dict(t_r=t_r)).to_csv(os.path.join(ruta, 'verdad_r.csv'), index=False, float_format='%.6f')
    pd.DataFrame(dict(t_pulso=pulsos)).to_csv(os.path.join(ruta, 'verdad_pulsos.csv'), index=False, float_format='%.6f')
    fc_1hz = np.interp(np.arange(int(dur)), t, fc)
    pd.DataFrame(dict(t=np.arange(int(dur)), fc=fc_1hz, bpm=np.interp(np.arange(int(dur)), t, bpm))).to_csv(
        os.path.join(ruta, 'verdad_series.csv'), index=False, float_format='%.3f')
    log(f'Sesión simulada en {ruta}: {dur} s, ECG {fs_nom} Hz nominal → {fs_real:.2f} Hz real, '
        f'{len(t_r)} latidos, {len(pulsos)} pulsos, {npq - len(sel)} paquetes perdidos')
    # Se devuelven también los paquetes y el audio en memoria, para las fuentes simuladas en vivo (03 y 02 con sim)
    return dict(paquetes=[(int(n0[i]), cuentas.reshape(npq, k)[i], int(banderas[i])) for i in sel],
                t_llegadas=llegada[sel], audio=x, fs_audio=fsa_nom, fs_nom=fs_nom, T0_audio=T0a)
