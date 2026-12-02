#pragma once

constexpr char WIFI_SSID[] = "YOUR_WIFI_SSID";
constexpr char WIFI_PASSWORD[] = "YOUR_WIFI_PASSWORD";

constexpr char DEVICE_ID[] = "esp32-01";

// Must be this PC's address on the same network as the ESP32, not 127.0.0.1.
// Check with: ipconfig   (Wi-Fi adapter, "IPv4 Address")
// Replace YOUR_PC_LAN_IP below with that address (for example 192.168.1.8).
constexpr char SERVER_URL[] = "http://YOUR_PC_LAN_IP:5000/api/telemetry";
constexpr char SERVER_URL_STATUS[] = "http://YOUR_PC_LAN_IP:5000/api/status";

constexpr uint32_t POST_INTERVAL_MS = 1000;
constexpr uint32_t WIFI_RETRY_MS = 5000;

// 34/35/36 are input-only on the ESP32 and sit on ADC1. ADC1 keeps working while
// WiFi is active, which ADC2 does not, so these are the correct choice for analog
// sensors. They have no internal pull-up or pull-down, so each divider needs its
// own external resistor to GND.
constexpr int PIN_CHEST_EXPANSION = 34;  // ADC1_CH6, resistor-divider test input
constexpr int PIN_PIEZO = 35;            // ADC1_CH7, piezo vibration sensor
constexpr int PIN_AIR_QUALITY = 36;      // ADC1_CH0, MQ-135 air quality (GPIO36 per CODEBASE.md pin map)
constexpr int PIN_ECG = 32;             // ADC1_CH4, AD8232 analog output (ECG waveform)
constexpr int PIN_DHT = 4;               // DHT22 data pin
constexpr int PIN_STATUS_LED = 2;        // on-board blue LED on most dev boards

constexpr float ADC_MAX = 4095.0f;
constexpr int CHEST_EXPANSION_MIN_MM = 300;
constexpr int CHEST_EXPANSION_MAX_MM = 650;
constexpr int PIEZO_MIN = 0;
constexpr int PIEZO_MAX = 120;
constexpr int AIR_QUALITY_MIN_PPM = 0;
constexpr int AIR_QUALITY_MAX_PPM = 1000;

constexpr uint8_t I2C_ADDRESS_MAX30102 = 0x57;
constexpr uint8_t I2C_ADDRESS_MPU6050 = 0x68;
constexpr int I2C_SDA_PIN = 21;
constexpr int I2C_SCL_PIN = 22;
