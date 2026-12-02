#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>

// Requires ArduinoJson 7.x or newer: this firmware uses JsonDocument and
// .to<JsonObject>(). Older 6.x releases only provide DynamicJsonDocument and
// .as<JsonObject>(), which will not compile against this sketch.

#if __has_include(<MAX30105.h>)
#include <MAX30105.h>
#include <heartRate.h>
#include <spo2_algorithm.h>
#define HAVE_MAX30102 1
#endif

#if __has_include(<DHT.h>)
#include <DHT.h>
#define HAVE_DHT 1
#endif

#if __has_include(<Adafruit_MPU6050.h>)
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#define HAVE_MPU6050 1
#endif

#include "config.h"

struct Vitals {
  int heartRate = 0;
  int spo2 = 0;
};

struct Posture {
  const char* position;
  const char* risk;
};

static uint32_t lastPostMs = 0;
static uint32_t lastWifiAttemptMs = 0;
static uint32_t lastEnvironmentReadMs = 0;
static bool wifiConnected = false;
static bool imuReady = false;
static int ecgSamples[250] = {0};
static Posture posture{"Supine (Back)", "Moderate (Sleep Apnea Risk)"};
static float temperature = 24.5f;
static float humidity = 55.0f;

#ifdef HAVE_MAX30102
static MAX30105 particleSensor;
#endif

#ifdef HAVE_DHT
static DHT dht(PIN_DHT, DHT22);
#endif

#ifdef HAVE_MPU6050
static Adafruit_MPU6050 imu;
#endif

static int scaleAnalog(int pin, int outMin, int outMax) {
  float raw = static_cast<float>(analogRead(pin));
  float scaled = (raw * (outMax - outMin) / ADC_MAX) + outMin;
  return constrain(static_cast<int>(lroundf(scaled)), outMin, outMax);
}

static void configureAnalogPins() {
  const int analogPins[] = {PIN_CHEST_EXPANSION, PIN_PIEZO, PIN_AIR_QUALITY, PIN_ECG};
  for (int pin : analogPins) {
    // 11 dB of attenuation is required to read a 3.3 V signal across the full
    // 12-bit range. Without this the default range tops out well below ADC_MAX
    // and every scaled value reads low.
    analogSetPinAttenuation(pin, ADC_11db);
  }
  Serial.printf("adc: 12-bit, 11dB attenuation on pins %d/%d/%d (full scale %d)\n",
                PIN_CHEST_EXPANSION, PIN_PIEZO, PIN_AIR_QUALITY, (int)ADC_MAX);
}

static void applyWorkloadPosture(int chestExpansion) {
#ifndef HAVE_MPU6050
  // Only used when no IMU is fitted. With an MPU6050 present its reading is
  // authoritative, because sendTelemetry() runs after readPostureSensor() and
  // would otherwise overwrite it on every post.
  if (chestExpansion > 520) {
    posture = {"Upright (Sitting)", "Elevated - High Effort Breathing"};
  } else if (chestExpansion < 360) {
    posture = {"Lateral (Side)", "Reduced Ventilation"};
  }
#else
  (void)chestExpansion;
#endif
}

static void readPostureSensor() {
#ifdef HAVE_MPU6050
  if (!imuReady) {
    return;
  }
  sensors_event_t acceleration;
  imu.getEvent(&acceleration);

  if (acceleration.acceleration.y > 4.0f) {
    posture = {"Upright (Sitting)", "Low"};
  } else if (acceleration.acceleration.y < -4.0f) {
    posture = {"Prone (Front)", "Moderate"};
  } else {
    posture = {"Supine (Back)", "Moderate (Sleep Apnea Risk)"};
  }
#endif
}

static void readVitals() {
#ifdef HAVE_MAX30102
  static uint32_t irBuffer[100];
  static uint32_t redBuffer[100];
  static int bufferIndex = 0;
  static bool bufferFull = false;

  uint32_t irValue = particleSensor.getIR();
  uint32_t redValue = particleSensor.getRed();

  irBuffer[bufferIndex] = irValue;
  redBuffer[bufferIndex] = redValue;
  bufferIndex++;

  if (bufferIndex >= 100) {
    bufferIndex = 0;
    bufferFull = true;
  }

  if (bufferFull) {
    int32_t spo2 = 0;
    int8_t validSPO2 = 0;
    int32_t heartRate = 0;
    int8_t validHeartRate = 0;

    maxim_heart_rate_and_oxygen_saturation(irBuffer, 100, redBuffer, &spo2, &validSPO2, &heartRate, &validHeartRate);

    if (validHeartRate) {
      vitals.heartRate = heartRate;
    }
    if (validSPO2) {
      vitals.spo2 = spo2;
    }
  }
#endif
}

static void readEnvironment() {
  uint32_t now = millis();
  if (now - lastEnvironmentReadMs < 2000) {
    return;
  }
  lastEnvironmentReadMs = now;

#ifdef HAVE_DHT
  float measuredTemperature = dht.readTemperature();
  float measuredHumidity = dht.readHumidity();

  if (!isnan(measuredTemperature)) {
    temperature = measuredTemperature;
  }
  if (!isnan(measuredHumidity)) {
    humidity = measuredHumidity;
  }
#endif
}

static int readECG() {
  return analogRead(PIN_ECG);
}

static bool connectWifi() {
  if (wifiConnected && WiFi.status() == WL_CONNECTED) {
    return true;
  }

  uint32_t now = millis();
  if (now - lastWifiAttemptMs < WIFI_RETRY_MS) {
    return false;
  }
  lastWifiAttemptMs = now;

  if (WiFi.status() != WL_CONNECTED) {
    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    Serial.printf("wifi: connecting to \"%s\"...\n", WIFI_SSID);

    uint32_t deadline = millis() + 15000;
    while (WiFi.status() != WL_CONNECTED && millis() < deadline) {
      delay(250);
      Serial.print(".");
    }
    Serial.println();
  }

  wifiConnected = WiFi.status() == WL_CONNECTED;
  if (wifiConnected) {
    Serial.printf("wifi: connected, ip=%s, rssi=%d dBm\n",
                  WiFi.localIP().toString().c_str(), (int)WiFi.RSSI());
  } else {
    Serial.printf("wifi: connection FAILED, status=%d\n", (int)WiFi.status());
    Serial.println("wifi: check the SSID/password in config.h and that the router uses 2.4 GHz");
  }
  return wifiConnected;
}

// Startup probe so a wrong SERVER_URL is obvious before any data is expected.
static void verifyServer() {
  if (!connectWifi()) {
    Serial.println("server: skipped, no wifi");
    return;
  }

  HTTPClient http;
  http.setTimeout(3000);
  http.begin(SERVER_URL_STATUS);
  int status = http.GET();
  if (status > 0) {
    Serial.printf("server: reachable at %s (HTTP %d)\n", SERVER_URL, status);
  } else {
    Serial.printf("server: NOT reachable at %s, error=%d (%s)\n",
                  SERVER_URL, status, http.errorToString(status).c_str());
    Serial.println("server: confirm run_server.py is running and SERVER_URL in config.h matches this PC's IP");
  }
  http.end();
}

static void sendTelemetry() {
  if (!connectWifi()) {
    return;
  }

  int chestExpansion = scaleAnalog(PIN_CHEST_EXPANSION, CHEST_EXPANSION_MIN_MM, CHEST_EXPANSION_MAX_MM);
  int piezoVibration = scaleAnalog(PIN_PIEZO, PIEZO_MIN, PIEZO_MAX);
  int airQuality = scaleAnalog(PIN_AIR_QUALITY, AIR_QUALITY_MIN_PPM, AIR_QUALITY_MAX_PPM);
  applyWorkloadPosture(chestExpansion);

  // Raw counts make a bad divider or a floating sensor obvious at a glance.
  Serial.printf("adc: chest_raw=%d chest=%dmm  piezo_raw=%d piezo=%d  air_raw=%d air=%dppm\n",
                analogRead(PIN_CHEST_EXPANSION), chestExpansion,
                analogRead(PIN_PIEZO), piezoVibration,
                analogRead(PIN_AIR_QUALITY), airQuality);

  JsonDocument payload;
  payload["device_id"] = DEVICE_ID;

  JsonObject vitalsObject = payload["vitals"].to<JsonObject>();
  vitalsObject["heart_rate"] = vitals.heartRate;
  vitalsObject["spo2"] = vitals.spo2;
  // ECG: send last 10 samples from the 250 Hz buffer
  JsonArray ecgArray = vitalsObject["ecg"].to<JsonArray>();
  for (int i = 0; i < 10; i++) {
    int idx = (ecgSampleIndex - 10 + i + 250) % 250;
    ecgArray.add(ecgSamples[idx]);
  }

  JsonObject mechanicsObject = payload["mechanics"].to<JsonObject>();
  mechanicsObject["chest_expansion"] = chestExpansion;
  mechanicsObject["piezo_vibration"] = piezoVibration;

  JsonObject environmentObject = payload["environment"].to<JsonObject>();
  environmentObject["air_quality_ppm"] = airQuality;
  environmentObject["temperature"] = temperature;
  environmentObject["humidity"] = humidity;

  JsonObject postureObject = payload["posture"].to<JsonObject>();
  postureObject["position"] = posture.position;
  postureObject["risk"] = posture.risk;

  String body;
  serializeJson(payload, body);

  HTTPClient http;
  http.setTimeout(3000);
  http.begin(SERVER_URL);
  http.addHeader("Content-Type", "application/json");

  int status = http.POST(body);
  if (status == HTTP_CODE_OK) {
    digitalWrite(PIN_STATUS_LED, HIGH);
    Serial.printf("post: OK 200  sent=%u bytes\n", (unsigned)body.length());
  } else {
    digitalWrite(PIN_STATUS_LED, LOW);
    Serial.printf("post: FAILED http=%d  response=%s\n", status, http.getString().c_str());
    if (status < 0) {
      Serial.printf("post: transport error=%d (%s), server unreachable or wrong SERVER_URL\n",
                    status, http.errorToString(status).c_str());
    } else if (status == HTTP_CODE_NOT_FOUND) {
      Serial.println("post: endpoint not found, the path must be /api/telemetry");
    }
  }
  http.end();
}

void setup() {
  Serial.begin(115200);
  delay(200);

  Serial.println();
  Serial.println("=== Respi-Sense ESP32 ===");

  pinMode(PIN_STATUS_LED, OUTPUT);
  digitalWrite(PIN_STATUS_LED, LOW);
  analogReadResolution(12);
  configureAnalogPins();

  Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
  Wire.setClock(400000);

  // Report which optional sensors are actually fitted, so Serial matches the wiring.
#ifdef HAVE_MAX30102
  if (!particleSensor.begin(Wire, I2C_ADDRESS_MAX30102)) {
    Serial.printf("i2c: MAX30102 not found at 0x%02X (check SDA=%d/SCL=%d)\n",
                  I2C_ADDRESS_MAX30102, I2C_SDA_PIN, I2C_SCL_PIN);
  } else {
    particleSensor.setup();
    particleSensor.setPulseAmplitudeRed(0x0A);
    particleSensor.setPulseAmplitudeGreen(0);
    Serial.println("i2c: MAX30102 ready");
  }
#else
  Serial.println("i2c: MAX30102 library absent, heart rate and SpO2 stay at 0");
#endif

#ifdef HAVE_DHT
  dht.begin();
  Serial.printf("i2c: DHT22 ready on pin %d\n", PIN_DHT);
#else
  Serial.println("i2c: DHT library absent, temperature/humidity stay at defaults");
#endif

#ifdef HAVE_MPU6050
  imuReady = imu.begin(I2C_ADDRESS_MPU6050, &Wire);
  if (!imuReady) {
    Serial.printf("i2c: MPU-6050 not found at 0x%02X (check SDA=%d/SCL=%d)\n",
                  I2C_ADDRESS_MPU6050, I2C_SDA_PIN, I2C_SCL_PIN);
  } else {
    Serial.println("i2c: MPU-6050 ready");
  }
#else
  Serial.println("i2c: MPU6050 library absent, posture falls back to the chest-expansion heuristic");
#endif

  readPostureSensor();
  Serial.printf("device %s ready, target %s, posting every %lu ms\n",
                DEVICE_ID, SERVER_URL, (unsigned long)POST_INTERVAL_MS);

  verifyServer();
}

void loop() {
  uint32_t now = millis();

  // Non-blocking ECG sampling at ~250 Hz
  static uint32_t lastEcgSampleMs = 0;
  static int ecgSampleIndex = 0;
  uint32_t now = millis();
  if (now - lastEcgSampleMs >= 4) {  // 250 Hz = 4ms interval
    lastEcgSampleMs = now;
    ecgSamples[ecgSampleIndex] = analogRead(PIN_ECG);
    ecgSampleIndex = (ecgSampleIndex + 1) % 250;
  }

  static uint32_t lastSerialMs = 0;
  if (now - lastSerialMs >= 5000) {
    lastSerialMs = now;
    Serial.printf("status: wifi=%s hr=%d spo2=%d posture=%s | temp=%.1fC hum=%.1f%%\n",
                  wifiConnected ? "up" : "down", vitals.heartRate, vitals.spo2,
                  posture.position, temperature, humidity);
  }

  if (now - lastPostMs >= POST_INTERVAL_MS) {
    lastPostMs = now;
    sendTelemetry();
  }

  delay(20);
}