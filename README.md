# Herramienta de visualización de señales fisiológicas para musicoterapia

Proyecto de EMBS Uniandes (Universidad de los Andes, 2026-2). El sistema registra el ECG de un participante y la
música en vivo de una sesión de musicoterapia, los pone en la misma línea de tiempo y calcula en tiempo real si el
corazón se está sincronizando con la música (arrastre o *entrainment*). El musicoterapeuta ve el resultado en un
tablero en pantalla.

La guía completa de uso (instalación, construcción del circuito, procedimiento de sesión, métodos y problemas comunes)
está en `docs/guia_de_uso.tex`.

## Cómo funciona, en pocas palabras

- El ECG se adquiere con un circuito propio (INA333 + ADS1115 + ESP32) que corre el firmware ViewEXG y lo manda por Bluetooth (BLE) a unos 400 Hz.
- La música (guitarra en vivo) entra por el micrófono del computador a 48 kHz. La guitarra no se conecta al circuito porque el ADS1115 no alcanza la frecuencia de muestreo que necesita el audio.
- El computador es el único reloj de referencia. Cada paquete de ECG trae un contador, y con las parejas (número de muestra, hora de llegada) se ajusta una recta por la envolvente inferior (Moon et al., 1999). Así se elimina el jitter del Bluetooth y se corrige la deriva del oscilador del ADS1115.
- Del ECG se sacan los picos R, la frecuencia cardiaca, la variabilidad (RMSSD y SDNN) y la respiración derivada del ECG.
- De la música se sacan el tempo y la posición de cada pulso (Ellis, 2007).
- La sincronización se mide con el índice de fase n:m gamma (Tass et al., 1998) en ventanas de 30 s, con un umbral del 95 % calculado con surrogados.

En simulación (5 min, ADS1115 desviado un 3.1 % de su valor nominal), el error al ubicar el ECG en el tiempo fue:

| Método | Error medio | Error máximo |
|---|---|---|
| A. fs nominal desde el primer paquete | -4.6 s | 9.3 s |
| B. hora de llegada de cada paquete | 15 ms | 88 ms |
| C. envolvente inferior (este sistema) | 3.9 ms | 5.1 ms |
| D. C más pitidos de inicio y fin | 1.8 ms | 1.8 ms |

## Instalación rápida (Mac)

```bash
git clone <URL del repositorio>
cd sync_musicoterapia
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python 06_simular_sesion.py        # prueba todo sin hardware y abre un reporte de ejemplo
```

La primera vez, macOS pide permiso de **Micrófono** y **Bluetooth** para la Terminal (o VS Code). Si no lo pide,
se activa en Ajustes del Sistema, Privacidad y seguridad.

## Scripts, en el orden en que se usan

| Script | Para qué sirve |
|---|---|
| `06_simular_sesion.py` | Sesión sintética con respuesta conocida. Valida todo sin hardware. |
| `01_probar_audio.py` | Revisa el micrófono: nivel, latencia y deriva de la tarjeta de sonido. |
| `02_probar_ecg.py` | Busca el ESP32 por Bluetooth y mide la frecuencia real, el jitter y las pérdidas. |
| `05_validar_sincronizacion.py` | Mide el error real entre audio y ECG (con pitidos o con claqueta). |
| `03_grabar_sesion.py` | Graba la sesión y abre el tablero en vivo. Es el script principal. |
| `04_analizar_sesion.py` | Analiza una sesión grabada y genera el reporte HTML. |
| `07_indice_sincronizacion.py` | Calcula el mismo índice con wavelets (versión didáctica) y compara los dos métodos. |
| `analisis_datos_piloto.ipynb` | Análisis por fases del protocolo, tabla y figuras del póster. |
| `ver_paquetes.py` | Diagnóstico de los paquetes crudos de ViewEXG. |

Toda la configuración está en `config.py`. La lógica está en la carpeta `nucleo/`:
`reloj.py` (sincronización), `ecg.py` (fuentes de ECG), `audio.py` (captura de audio), `sesion.py` (grabación),
`analisis.py` (procesamiento y métricas), `vivo.py` (tablero), `reporte.py` (reporte HTML) y `simulador.py`.
La carpeta `firmware/` tiene un firmware de referencia con contador de muestras y buzzer de sincronización
(no es el que se usó en las sesiones, que fue ViewEXG).

## Datos

La carpeta `datos/` no está en el repositorio porque contiene información de los participantes. Cada sesión queda en
`datos/<código>_S<sesión>_<fecha>_<hora>/` con el audio, el ECG, las marcas de tiempo, los eventos y `meta.json`.

## Equipo

- Luis Esteban Nieto Márquez y María José Bermúdez (Ingeniería Biomédica, Uniandes)
- Asesor: Prof. Luis Felipe Giraldo Trujillo
- Coasesor: Prof. Mario Andrés Valderrama Manrique (firmware y software ViewEXG)
- Musicoterapeuta: Mark Ettenberger, PhD (SONO, Centro de Musicoterapia)

## Referencias

- Moon, Skelly y Towsley (1999). Estimation and removal of clock skew from network delay measurements. IEEE INFOCOM.
- Ellis (2007). Beat tracking by dynamic programming. Journal of New Music Research.
- Tass et al. (1998). Detection of n:m phase locking from noisy data. Physical Review Letters.
- Schäfer et al. (1998). Heartbeat synchronized with ventilation. Nature.
- Bernardi, Porta y Sleight (2006). Cardiovascular, cerebrovascular, and respiratory changes induced by different types of music. Heart.
