/*
 * esp32_ecg_sync.ino
 *
 * Firmware de REFERENCIA para el circuito INA333 + ADS1115 + ESP32.
 * Ojo: en las sesiones del proyecto se usó el firmware ViewEXG de Mario Valderrama, no este.
 * Este archivo queda como ejemplo de lo que le conviene tener a cualquier firmware para sincronizar mejor.
 *
 * Qué agrega frente a un firmware básico:
 *   1. Un CONTADOR de muestras (uint32) en cada paquete. Con él, el computador reconstruye el reloj real
 *      del ADS1115 (su oscilador interno tiene una tolerancia de 10 %) y detecta paquetes perdidos.
 *   2. Muestreo con la línea ALERT/RDY del ADS1115. Así cada muestra es una conversión real, sin repetir
 *      ni saltar muestras (leer con delay() mete jitter y duplicados).
 *   3. Un PITIDO de sincronización con bandera. Un buzzer suena EXACTAMENTE en la primera muestra de un
 *      paquete y se marca con el bit 0 de las banderas. El micrófono lo escucha y el computador mide el
 *      desfase real entre audio y ECG. Se pide desde Python (mandando 'P' por BLE o por serial) o con el botón BOOT.
 *
 * Formato del paquete (25 bytes, little endian), que en Python es el struct '<IB10h':
 *   uint32 n0 (contador de la primera muestra), uint8 banderas, int16 m[10]
 *
 * Conexiones: ADS1115 SDA al GPIO21, SCL al GPIO22, ALERT/RDY al GPIO4, ADDR a GND (dirección 0x48), VDD a 3.3 V.
 *             Buzzer ACTIVO de 3.3 a 5 V en el GPIO25 (con un transistor NPN y resistencia de base si consume más de 12 mA).
 * Librerías:  Adafruit ADS1X15 (versión 2.4 o mayor) y el core de ESP32 para Arduino (2.x o 3.x).
 */
#include <Wire.h>
#include <Adafruit_ADS1X15.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLE2902.h>

// Parámetros generales.
#define NOMBRE_BLE      "ESP32_ECG"   // Nombre con el que aparece en Bluetooth.
#define PIN_RDY         4             // Pin conectado a ALERT/RDY del ADS1115 (avisa cuando hay una conversión lista).
#define PIN_BUZZER      25            // Pin del buzzer.
#define PIN_BOTON       0             // Botón BOOT de la placa (sirve para pedir un pitido a mano).
#define K               10            // Muestras por paquete.
#define DURACION_PITIDO 80            // Duración del pitido en ms.
#define MODO_VALIDACION 0             // 1 = pitido automático cada 5 s (para usar con 05_validar_sincronizacion.py).
#define SALIDA_SERIAL   0             // 1 = además manda cada paquete por USB como trama A5 5A + paquete (921600 baudios).

// UUIDs del servicio Nordic UART, que es un estándar muy usado para mandar datos por BLE.
#define UUID_SERVICIO "6e400001-b5a3-f393-e0a9-e50e24dcca9e"
#define UUID_RX       "6e400002-b5a3-f393-e0a9-e50e24dcca9e"   // El computador escribe aquí. 'P' pide un pitido.
#define UUID_TX       "6e400003-b5a3-f393-e0a9-e50e24dcca9e"   // Por aquí salen las notificaciones con los paquetes de ECG.

// Estructura del paquete. pack(1) evita que el compilador meta bytes de relleno entre los campos.
#pragma pack(push, 1)
struct Paquete { uint32_t n0; uint8_t banderas; int16_t m[K]; };
#pragma pack(pop)

Adafruit_ADS1115 ads;
BLECharacteristic *tx;
volatile bool listo = false;          // La interrupción lo pone en true cuando hay una muestra nueva.
volatile bool pedirPitido = false;    // Se pone en true cuando alguien pide un pitido.
bool conectado = false;               // Si hay un computador conectado por BLE.
uint32_t n = 0, finPitido = 0, ultBoton = 0, ultAuto = 0;   // Contador de muestras y tiempos de control (ms).
uint8_t idx = 0;                      // Posición de la siguiente muestra dentro del paquete.
Paquete paq;

// Interrupción del pin RDY: solo avisa que hay dato. La lectura se hace en loop() porque el I2C no se debe usar dentro de una interrupción.
void IRAM_ATTR isrRdy() { listo = true; }

// Qué hacer cuando un computador se conecta o se desconecta. Al desconectarse se vuelve a anunciar para poder reconectar.
class ServidorCB : public BLEServerCallbacks {
  void onConnect(BLEServer *s) { conectado = true; }
  void onDisconnect(BLEServer *s) { conectado = false; s->getAdvertising()->start(); }
};
// Qué hacer cuando el computador escribe en la característica RX: si llega una 'P', se pide un pitido.
class RxCB : public BLECharacteristicCallbacks {
  void onWrite(BLECharacteristic *c) {
    String v = String(c->getValue().c_str());          // Se hace así para que funcione con el core 2.x y con el 3.x.
    if (v.indexOf('P') >= 0) pedirPitido = true;
  }
};

void setup() {
  Serial.begin(921600);
  pinMode(PIN_BUZZER, OUTPUT); digitalWrite(PIN_BUZZER, LOW);
  pinMode(PIN_BOTON, INPUT_PULLUP);
  // I2C a 400 kHz para que la lectura del ADS1115 sea rápida.
  Wire.begin(); Wire.setClock(400000);
  if (!ads.begin(0x48)) { Serial.println("ADS1115 no encontrado"); while (true) delay(100); }
  ads.setGain(GAIN_FOUR);                      // Rango de más o menos 1.024 V, es decir 31.25 uV por cuenta. Hay que ajustarlo a la etapa analógica.
  ads.setDataRate(RATE_ADS1115_860SPS);        // 860 muestras/s nominales. La frecuencia real se estima en el computador.
  // El pin RDY baja cada vez que termina una conversión. Usamos esa bajada para disparar la interrupción.
  pinMode(PIN_RDY, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(PIN_RDY), isrRdy, FALLING);
  ads.startADCReading(ADS1X15_REG_CONFIG_MUX_DIFF_0_1, /*continuo=*/true);   // Modo continuo diferencial (canal 0 menos canal 1). También configura ALERT como RDY.

  // Configuración del Bluetooth: servidor, servicio, característica TX (notify) y RX (write).
  BLEDevice::init(NOMBRE_BLE);
  BLEDevice::setMTU(185);                      // Paquetes BLE más grandes que el valor por defecto.
  BLEServer *srv = BLEDevice::createServer(); srv->setCallbacks(new ServidorCB());
  BLEService *svc = srv->createService(UUID_SERVICIO);
  tx = svc->createCharacteristic(UUID_TX, BLECharacteristic::PROPERTY_NOTIFY);
  tx->addDescriptor(new BLE2902());            // Descriptor necesario para que el computador pueda activar las notificaciones.
  BLECharacteristic *rx = svc->createCharacteristic(UUID_RX, BLECharacteristic::PROPERTY_WRITE |
                                                             BLECharacteristic::PROPERTY_WRITE_NR);
  rx->setCallbacks(new RxCB());
  svc->start();
  // Empieza a anunciarse para que el computador lo encuentre.
  BLEAdvertising *adv = BLEDevice::getAdvertising();
  adv->addServiceUUID(UUID_SERVICIO); adv->setScanResponse(true);
  BLEDevice::startAdvertising();
}

// Manda el paquete completo por BLE (si hay alguien conectado) y, si está activado, también por el cable USB.
void enviar() {
  if (conectado) { tx->setValue((uint8_t *)&paq, sizeof(paq)); tx->notify(); }
#if SALIDA_SERIAL
  Serial.write(0xA5); Serial.write(0x5A); Serial.write((uint8_t *)&paq, sizeof(paq));
#endif
}

void loop() {
  // Si hay una conversión lista, se lee y se guarda en el paquete.
  if (listo) {
    listo = false;
    int16_t v = ads.getLastConversionResults();
    if (idx == 0) {
      // Primera muestra del paquete: se anota su número y, si hay un pitido pendiente, suena aquí (y solo aquí).
      paq.n0 = n; paq.banderas = 0;
      if (pedirPitido) {
        digitalWrite(PIN_BUZZER, HIGH); finPitido = millis() + DURACION_PITIDO;
        paq.banderas |= 1; pedirPitido = false;
      }
    }
    paq.m[idx++] = v; n++;
    if (idx == K) { idx = 0; enviar(); }       // Cuando el paquete se llena, se envía y se empieza otro.
  }
  uint32_t ahora = millis();
  // Apaga el buzzer cuando se cumple la duración del pitido.
  if (finPitido && ahora >= finPitido) { digitalWrite(PIN_BUZZER, LOW); finPitido = 0; }
  // Botón BOOT: pide un pitido (con 600 ms de espera para que un solo toque no cuente varias veces).
  if (digitalRead(PIN_BOTON) == LOW && ahora - ultBoton > 600) { pedirPitido = true; ultBoton = ahora; }
  // Modo validación: un pitido cada 5 s mientras haya conexión.
  if (MODO_VALIDACION && conectado && ahora - ultAuto > 5000) { pedirPitido = true; ultAuto = ahora; }
  // También se puede pedir un pitido mandando 'P' por el cable USB.
  while (Serial.available()) { if (Serial.read() == 'P') pedirPitido = true; }
}
