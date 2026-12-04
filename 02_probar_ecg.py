"""
02_probar_ecg.py
Prueba que el ECG esté llegando bien desde el ESP32 y estima la frecuencia de muestreo real del circuito (que nunca es exactamente la nominal).

Cómo se usa:
  python 02_probar_ecg.py --escanear: lista los dispositivos Bluetooth cercanos
  python 02_probar_ecg.py --explorar: muestra los servicios y características del ESP32 (para encontrar el UUID)
  python 02_probar_ecg.py --fuente ble --seg 30: recibe datos 30 s y mide paquetes/s, fs real, deriva, jitter y pérdidas
  python 02_probar_ecg.py --fuente serial: lo mismo pero con el ESP32 conectado por cable USB
  python 02_probar_ecg.py --fuente sim: lo mismo con datos simulados (no necesita hardware)

Al final guarda prueba_ecg.html con los últimos 10 segundos del ECG filtrado y los picos R marcados.
"""
import argparse, asyncio, time
import numpy as np
import config
from nucleo.ecg import crear_fuente, cuentas_a_uV
from nucleo.reloj import ahora, ajuste_envolvente, deriva_ppm

# Argumentos: de dónde viene el ECG, cuánto tiempo medir y si solo se quiere escanear o explorar el BLE
ap = argparse.ArgumentParser()
ap.add_argument('--fuente', default=config.ECG['fuente'], choices=['ble', 'serial', 'sim'])
ap.add_argument('--seg', type=float, default=30)
ap.add_argument('--escanear', action='store_true')
ap.add_argument('--explorar', action='store_true')
a = ap.parse_args()
# Copiamos la configuración del ECG de config.py, pero con la fuente que se pidió por la terminal
cfg = dict(config.ECG, fuente=a.fuente)

async def escanear():
    # Busca durante 8 segundos todos los dispositivos BLE cercanos y los imprime con su nombre y señal (RSSI)
    from bleak import BleakScanner
    print('Buscando dispositivos BLE (8 s)…')
    for d, adv in (await BleakScanner.discover(timeout=8, return_adv=True)).values():
        print(f'  {d.address}  RSSI {adv.rssi:4d}  {d.name or "(sin nombre)"}  {adv.service_uuids}')

async def explorar():
    #Se conecta al ESP32 por su nombre y lista sus servicios y características. Así se encuentra el UUID de tipo notify
    from bleak import BleakScanner, BleakClient
    dev = await BleakScanner.find_device_by_name(cfg['nombre_ble'], timeout=10)
    if not dev: print(f'No se encontró "{cfg["nombre_ble"]}"'); return
    async with BleakClient(dev) as c:
        for s in c.services:
            print(f'Servicio {s.uuid}')
            for ch in s.characteristics:
                print(f'   {ch.uuid}  {",".join(ch.properties)}')
    print('\n→ Copien en config.py el UUID con propiedad "notify" como ECG["uuid_notif"].')

# Si se pidió escanear o explorar, se hace eso y el script termina ahí.
if a.escanear: asyncio.run(escanear()); raise SystemExit
if a.explorar: asyncio.run(explorar()); raise SystemExit

# Listas donde vamos guardando lo que llega:
# paq: (número de la primera muestra, cuántas muestras trae, hora de llegada) de cada paquete
# vals: las muestras de cada paquete
# flags_n: paquetes que traen la bandera de pitido (solo con el firmware de referencia)
paq, vals, flags_n = [], [], []


def al_recibir(n0, m, flags, t):
    #Se llama cada vez que llega un paquete del ESP32. Solo guarda los datos para analizarlos después
    paq.append((n0, len(m), t)); vals.append(m)
    if flags & 1: flags_n.append(n0)


# Si la fuente es simulada, primero generamos una sesión falsa y le pasamos sus paquetes a la fuente
kw = {}
if a.fuente == 'sim':
    from nucleo.simulador import simular
    sim = simular('datos/_tmp_prueba_ecg', dur=max(40, a.seg + 5), log=lambda *x: None)
    kw = dict(paquetes=sim['paquetes'], t_llegadas=sim['t_llegadas']); cfg['fs_nominal'] = sim['fs_nom']

# Creamos la fuente de ECG (BLE, serial o simulada) y la arrancamos. Corre en su propio hilo
f = crear_fuente(cfg, al_recibir, **kw); f.start()
t0, t_ult = ahora(), 0
print(f"Fuente: {a.fuente}, fs nominal {cfg['fs_nominal']} Hz, formato {cfg['formato']}\n")

# Cada 2 segundos imprimimos un resumen de cómo va la recepción
try:
    while ahora() - t0 < a.seg:
        time.sleep(0.5)
        if ahora() - t_ult < 2: continue
        t_ult = ahora()
        # Con menos de 30 paquetes todavía no se puede estimar nada, solo mostramos el estado de la conexión
        if len(paq) < 30:
            print(f'  [{ahora() - t0:5.1f} s] {f.estado}, paquetes: {len(paq)}' + (f', error: {f.error}' if f.error else '')); continue
        p = np.array(paq)
        # Número de la última muestra de cada paquete
        n_ult = p[:, 0] + p[:, 1] - 1
        # Recta entre número de muestra y hora de llegada: da la fs real
        aj = ajuste_envolvente(n_ult, p[:, 2])
        # Muestras que deberían haber llegado si no se perdiera nada
        esperadas = n_ult[-1] - p[0, 0] + 1 
        # Porcentaje de muestras perdidas
        perd = 100 * (1 - p[:, 1].sum() / esperadas)
        print(f"[{ahora() - t0:5.1f} s] {len(p) / (p[-1, 2] - p[0, 2]):5.1f} paq/s, fs real {aj['fs']:8.3f} Hz "
              f"({deriva_ppm(aj['fs'], cfg['fs_nominal']):+8.0f} ppm), jitter p95 {aj['jitter_p95_ms']:5.1f} ms, "
              f"pérdidas {perd:4.2f} %, pitidos {len(flags_n)}")
except KeyboardInterrupt:
    # Con Ctrl+C se puede cortar antes de tiempo sin que salga un error
    pass
f.detener()

# Si casi no llegó nada, damos una lista de cosas para revisar y terminamos
if len(paq) < 30:
    print('\nNo llegaron datos suficientes. Revisen: ESP32 encendido, nombre BLE, UUID (usen --explorar), permiso de Bluetooth')
    raise SystemExit

# Gráfica de control con los últimos 10 segundos del ECG
import plotly.graph_objects as go
from nucleo import analisis as A
# Ajustamos el reloj del ECG con todos los paquetes recibidos
p = np.array(paq); aj = ajuste_envolvente(p[:, 0] + p[:, 1] - 1, p[:, 2])
# Armamos el número de cada muestra y pasamos las cuentas del ADS1115 a microvoltios
n = np.concatenate([np.arange(n0, n0 + k) for n0, k, _ in paq]); x = cuentas_a_uV(np.concatenate(vals), cfg)
# Ordenamos por número de muestra por si algún paquete llegó desordenado
orden = np.argsort(n); n, x = n[orden], x[orden]
# Hora de cada muestra en segundos desde que empezó la prueba
t = aj['a'] + aj['b'] * n - t0
# Filtro pasa banda y notch de 60 Hz                      
y = A.filtrar_ecg(x, aj['fs'], config.ANALISIS['red_electrica'])
# Posición de los picos R   
pk, d = A.detectar_r(y, aj['fs']) 
# Solo los últimos 10 segundos
s = t > t[-1] - 10                                       
fig = go.Figure([go.Scatter(x=t[s], y=y[s], name='ECG filtrado', line=dict(color='#e5484d')), go.Scatter(x=t[pk][s[pk]], y=y[pk][s[pk]], mode='markers', name='R', marker=dict(color='black', size=8))])
# Frecuencia cardiaca aproximada a partir de la mediana de los intervalos RR
fc = 60 / np.median(np.diff(t[pk])) if len(pk) > 2 else float('nan')
fig.update_layout(title=f"ECG, fs real {aj['fs']:.2f} Hz, FC ≈ {fc:.0f} lpm", xaxis_title='s', yaxis_title='µV', template='plotly_white')
fig.write_html('prueba_ecg.html')
print(f"\nResumen: fs real {aj['fs']:.3f} Hz ({deriva_ppm(aj['fs'], cfg['fs_nominal']):+.0f} ppm) FC ≈ {fc:.0f} lpm "
      f"guardado prueba_ecg.html")
# Recordatorio si el firmware no manda contador de muestras
if not cfg['con_contador']:
    print('Sin contador de muestras: la sincronización depende de que no se pierdan paquetes. Recomendado agregarlo al firmware')
