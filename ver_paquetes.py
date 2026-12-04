# ver_paquetes.py
#
# Script de diagnóstico para ver cómo llegan crudos los paquetes de ViewEXG por Bluetooth.
# Lo usamos para descubrir el formato de los paquetes (cuántas muestras traen y qué es el primer valor).
# Se conecta al ESP32, recibe datos durante 20 s y muestra estadísticas.
# Uso: python ver_paquetes.py
import asyncio, time
import numpy as np
from bleak import BleakScanner, BleakClient

# Nombre del dispositivo BLE, UUID de la característica que manda los datos y segundos de prueba.
NOMBRE, UUID, SEG = 'ViewEXG-D02', '980d0c33-ada0-4a16-a6f5-499477dcfefd', 20
# Aquí se guarda cada paquete como (hora de llegada, valores int16 del paquete).
paq = []
# Se llama cada vez que llega un paquete: guarda la hora y convierte los bytes a enteros int16 (little endian).
def cb(_, d): paq.append((time.perf_counter(), np.frombuffer(bytes(d)[:len(d) // 2 * 2], '<i2')))
async def main():
    # Busca el ESP32 por su nombre (máximo 10 s).
    dev = await BleakScanner.find_device_by_name(NOMBRE, timeout=10)
    if not dev: print('No encontrado'); return
    try:
        # Se conecta, se suscribe a las notificaciones y espera SEG segundos (o hasta que se desconecte).
        async with BleakClient(dev, disconnected_callback=lambda _: print(f'⚠️  Desconectado tras {len(paq)} paquetes')) as c:
            await c.start_notify(UUID, cb); t0 = time.perf_counter()
            while c.is_connected and time.perf_counter() - t0 < SEG: await asyncio.sleep(0.1)
            if c.is_connected: await c.stop_notify(UUID)
    except Exception as e: print('Error BLE:', e)
asyncio.run(main())
if len(paq) < 2: raise SystemExit(f'Llegaron {len(paq)} paquetes')

# Estadísticas de lo que llegó.
tl = np.array([p[0] for p in paq]); dur = tl[-1] - tl[0]        # Horas de llegada y duración total.
# k: muestras por paquete (todo menos el primer valor). t: primer valor de cada paquete. d: cuánto salta ese primer valor entre paquetes.
k = np.array([len(v) - 1 for _, v in paq]); t = np.array([v[0] for _, v in paq]); d = np.diff(t)
print(f'\n{len(paq)} paquetes en {dur:.1f} s → {len(paq)/dur:.1f} paq/s · muestras/paquete: {sorted(set(k.tolist()))} · fs que llega ≈ {k[:-1].sum()/dur:.1f} Hz')
print(f'Hueco máx. entre paquetes: {1000*np.diff(tl).max():.0f} ms')
# Paquetes por segundo en tramos de 2 s, para ver si la tasa es estable o hay cortes.
print('paq/s cada 2 s:', (np.histogram(tl - tl[0], bins=np.arange(0, dur + 2, 2))[0] / 2).tolist())
# Si el primer valor sube de 1 en 1, es un contador de paquetes (así se descubrió en ViewEXG).
print('Primer valor (15 primeros):', t[:15].tolist())
print('Saltos (15 primeros):      ', d[:15].tolist())
u, c = np.unique(d, return_counts=True); o = np.argsort(-c)[:5]
print('Saltos más comunes (valor×veces):', [f'{u[i]}×{c[i]}' for i in o])
# Algunas muestras de los primeros paquetes, para ver el orden de magnitud de las cuentas.
for _, v in paq[:3]: print('Muestras:', v[1:9].tolist(), '…')
