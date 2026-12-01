# NeuroScreen Smart Wristband Firmware

Arduino/ESP32 firmware for the **NeuroScreen** wrist-worn prototype (`ESP32-S3 / ESP32-C3` + `MPU6050` + `MAX30102` + `SSD1306 OLED`).

> **Research Prototype Only:** Not a clinically validated or regulatory-approved medical device.

## Pinout Wiring (ESP32-S3 / C3 Mini Default)

| Signal | ESP32 Pin | Connected Modules |
| :--- | :---: | :--- |
| `3V3` | `3V3` | MPU6050 `VCC`, MAX30102 `VIN`, OLED `VCC` |
| `GND` | `GND` | Common Ground (MPU6050, MAX30102, OLED, Battery `-`, Button) |
| `I2C SDA` | `GPIO 8` | MPU6050 (`0x68`), MAX30102 (`0x57`), OLED (`0x3C`) |
| `I2C SCL` | `GPIO 9` | MPU6050, MAX30102, OLED |
| `GPS RX` | `GPIO 17` | GPS Module `TX` (NEO-6M / ATGM336H, 9600 baud) |
| `GPS TX` | `GPIO 18` | GPS Module `RX` |
| `Button` | `GPIO 4` | Tactile side button to `GND` (short=Guided, 3s hold=SOS) |
| `Haptic` *(opt.)* | `GPIO 5` | 1 kΩ → NPN base → Coin vibration motor |

*(For classic ESP32 DevKit, change `I2C_SDA_PIN = 21`, `I2C_SCL_PIN = 22`.)*

## Required Arduino Libraries
Install from **Arduino Library Manager**:
1. `Adafruit MPU6050` (+ `Adafruit Unified Sensor`, `Adafruit BusIO`)
2. `SparkFun MAX3010x Pulse and Proximity Sensor Library`
3. `Adafruit SSD1306` (+ `Adafruit GFX Library`)
4. `TinyGPSPlus` (by Mikal Hart)

## Configuration
Before flashing [neuroscreen_wristband.ino](neuroscreen_wristband.ino), update:
- `WIFI_SSID` / `WIFI_PASSWORD`
- `API_BATCH_URL` (e.g., `https://your-domain.com/api/sensor-data/batch`)
- `DEVICE_API_KEY` (must match `SENSOR_DEVICE_API_KEY` in backend `.env`)
- `PATIENT_ID` (e.g., `"P002"`)
