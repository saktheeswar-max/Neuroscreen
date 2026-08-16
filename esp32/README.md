# ESP32 Firmware

Arduino sketches for sensor bring-up and HTTP posting to the FastAPI backend.

## Folders

| Folder | Purpose |
|--------|---------|
| `mpu6050_test/` | MPU6050 IMU read + serial output |
| `max30102_test/` | MAX30102 HR/SpO2 read + serial output |
| `combined_sensor/` | Combined read + Wi-Fi POST to backend |

**Status:** Planned (Phase 18).

## Required libraries (document before use)

- WiFi (ESP32 core)
- HTTPClient (ESP32 core)
- Adafruit MPU6050 or equivalent (TBD)
- MAX30105 / SparkFun MAX3010x (TBD)

Sensor readings are for prototype testing — not clinically validated.
