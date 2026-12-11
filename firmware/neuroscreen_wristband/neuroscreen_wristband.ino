/*
 * NeuroScreen Smart Wristband Firmware (ESP32-S3 / ESP32-C3 / ESP32)
 *
 * Features:
 *   - 100 Hz (10 ms) MPU6050 6-axis IMU sampling + MAX30102 HR & real SpO2
 *   - Step Counter, Distance Walked (m), Calories (kcal), Activity/Sport Mode
 *   - Multi-screen smartwatch UI:
 *       Short-press (<1s): Toggle Watch Screen (1: Clock+Vitals+ML | 2: Steps+Sport+Distance)
 *       1s–3s hold:        Start 18s Guided Active-Task Screening
 *       >=3s hold:         SOS Emergency Alert + GPS Fix Upload
 *   - On-device Fall Detection (|accel| > 26 m/s^2 spike) + Haptic Cueing
 *   - Event-triggered UART GPS (TinyGPS++ / NEO-6M / ATGM336H)
 *
 * Research prototype only — not a clinically validated medical device.
 */

#include <Arduino.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <Wire.h>
#include <time.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>

#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <MAX30105.h>
#include <heartRate.h>
#include <spo2_algorithm.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <TinyGPSPlus.h>

// ============================================================================
// USER CONFIGURATION — UPDATE BEFORE FLASHING
// ============================================================================
const char* WIFI_SSID         = "YOUR_WIFI_SSID";
const char* WIFI_PASSWORD     = "YOUR_WIFI_PASSWORD";
const char* API_BATCH_URL     = "http://192.168.1.100:8000/api/sensor-data/batch";
const char* DEVICE_API_KEY    = "YOUR_SENSOR_DEVICE_API_KEY";
const char* PATIENT_ID        = "P002";
const char* EMERGENCY_CONTACT = "+91-9876543210";
const char* BLOOD_GROUP       = "O+";

// Hardware pins (ESP32-S3 / ESP32-C3 defaults)
constexpr int I2C_SDA_PIN     = 8;
constexpr int I2C_SCL_PIN     = 9;
constexpr int GPS_RX_PIN      = 17;  // Connect to GPS module TX
constexpr int GPS_TX_PIN      = 18;  // Connect to GPS module RX
constexpr int SCREEN_BTN_PIN  = 4;   // Active LOW push button
constexpr int HAPTIC_PIN      = 5;   // Optional coin vibration motor via NPN

// Sampling, Fall & Step Detection
constexpr uint32_t SAMPLE_INTERVAL_US = 10000; // 100 Hz
constexpr size_t   BATCH_SIZE         = 100;   // Upload every 1.0 s
constexpr size_t   WINDOW_TARGET      = 512;   // 5.12 s ML window
constexpr float    FALL_IMPACT_MPS2   = 26.0f; // Sudden wrist impact (TBI/Fall)
constexpr float    SEIZURE_BURST_MPS2 = 16.5f; // Sustained convulsive shaking threshold
constexpr float    STEP_DELTA_THRESH  = 2.2f;  // m/s^2 above gravity baseline
constexpr uint32_t STEP_DEBOUNCE_MS   = 280;   // Min time between steps
constexpr float    STRIDE_METERS      = 0.72f; // Avg stride length

// SpO2 buffer (SparkFun Maxim algorithm uses 100 samples @ ~25 Hz)
constexpr int32_t SPO2_BUF_LEN = 100;
uint32_t irBuffer[SPO2_BUF_LEN];
uint32_t redBuffer[SPO2_BUF_LEN];
int spo2SampleIdx = 0;
uint32_t spo2Decimate = 0;

// OLED display
constexpr int SCREEN_WIDTH  = 128;
constexpr int SCREEN_HEIGHT = 64;
Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, -1);

Adafruit_MPU6050 mpu;
MAX30105 particleSensor;
TinyGPSPlus gps;
HardwareSerial gpsSerial(1);

struct SampleRecord {
  uint64_t epoch_ms;
  float hr;
  float spo2;
  float ax, ay, az;
  float gx, gy, gz;
  bool has_gps;
  double lat;
  double lon;
  const char* event_flag;
  uint32_t steps;
  float dist_m;
  const char* activity;
  float skin_temp_c;
  const char* sleep_state;
  bool med_taken;
};

SampleRecord batchBuffer[BATCH_SIZE];
size_t batchCount = 0;
uint32_t totalWindowSamples = 0;

// Edge Noise Filtering (EMA) & Offline Ring Buffer (Paper Sec. III)
constexpr float EDGE_EMA_ALPHA = 0.35f;
float filtAx = 0.0f, filtAy = 0.0f, filtAz = 9.81f;
float filtGx = 0.0f, filtGy = 0.0f, filtGz = 0.0f;
bool edgeFilterPrimed = false;

constexpr size_t OFFLINE_QUEUE_SLOTS = 4;
String offlineQueue[OFFLINE_QUEUE_SLOTS];
size_t offlineHead = 0;
size_t offlineCount = 0;

// BLE GATT Watch Companion Service
#define NS_BLE_SERVICE_UUID   "4fafc201-1fb5-459e-8fcc-c5c9c331914b"
#define NS_BLE_TELEM_UUID     "beb5483e-36e1-4688-b7f5-ea07361b26a8"
#define NS_BLE_CTRL_UUID      "beb5483f-36e1-4688-b7f5-ea07361b26a8"
BLECharacteristic* pBleTelemChar = nullptr;
bool bleDeviceConnected = false;
unsigned long lastBleNotifyMs = 0;

// Scheduled Medication Reminders (synced from Mobile App via BLE)
struct MedReminder {
  uint8_t hour;
  uint8_t minute;
  char name[28];
  int lastFiredDayMin;
};
constexpr size_t MAX_MED_REMINDERS = 6;
MedReminder medReminders[MAX_MED_REMINDERS];
size_t medReminderCount = 0;
bool medAlertActive = false;
char medAlertName[28] = "";
unsigned long medAlertStartMs = 0;

// Vitals & Fitness state
float currentHR = 72.0f;
float currentSpO2 = 98.0f;
float currentSkinTempC = 36.4f;
const char* sleepState = "awake";
bool pendingMedLog = false;
unsigned long lastBeatMs = 0;

float accelBaseline = 9.81f;
uint32_t stepCount = 0;
unsigned long lastStepMs = 0;
unsigned long lastActiveStepMs = 0;
uint32_t recentStepsWindow = 0;
unsigned long cadenceWindowStartMs = 0;
const char* activityMode = "resting";
uint16_t seizureBurstCount = 0;

// UI & Button state
int watchScreen = 0; // 0 = Vitals+ML, 1 = Steps+Sport+Distance, 2 = Sleep+Temp+MedID
uint64_t lastSampleMicros = 0;
unsigned long lastUiRefreshMs = 0;
bool guidedModeActive = false;
unsigned long guidedStartMs = 0;
unsigned long btnPressStartMs = 0;
bool btnWasPressed = false;
const char* pendingEvent = "normal";
String syncStatus = "READY";

uint64_t getEpochMillis() {
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  return (uint64_t)tv.tv_sec * 1000ULL + (uint64_t)(tv.tv_usec / 1000ULL);
}

String formatIsoUtc(uint64_t epoch_ms) {
  time_t sec = (time_t)(epoch_ms / 1000ULL);
  uint16_t ms = (uint16_t)(epoch_ms % 1000ULL);
  struct tm tm_info;
  gmtime_r(&sec, &tm_info);
  char buf[32];
  snprintf(
      buf, sizeof(buf),
      "%04d-%02d-%02dT%02d:%02d:%02d.%03uZ",
      tm_info.tm_year + 1900, tm_info.tm_mon + 1, tm_info.tm_mday,
      tm_info.tm_hour, tm_info.tm_min, tm_info.tm_sec, ms
  );
  return String(buf);
}

void triggerHapticPulse(int pulses, int msOn) {
  for (int i = 0; i < pulses; i++) {
    digitalWrite(HAPTIC_PIN, HIGH);
    delay(msOn);
    digitalWrite(HAPTIC_PIN, LOW);
    if (i + 1 < pulses) delay(80);
  }
}

void renderWatchFace() {
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);

  // Header: Time + GPS + WiFi
  struct tm timeinfo;
  display.setTextSize(1);
  display.setCursor(0, 0);
  if (getLocalTime(&timeinfo, 10)) {
    char tbuf[12];
    snprintf(tbuf, sizeof(tbuf), "%02d:%02d:%02d", timeinfo.tm_hour, timeinfo.tm_min, timeinfo.tm_sec);
    display.print(tbuf);
  } else {
    display.print("NeuroScreen");
  }
  display.setCursor(66, 0);
  display.print(gps.location.isValid() ? "GPS" : "---");
  display.setCursor(92, 0);
  display.print(WiFi.status() == WL_CONNECTED ? "WiFi" : "----");

  if (medAlertActive) {
    display.setTextSize(2);
    display.setCursor(0, 16);
    display.print("MED TIME!");
    display.setTextSize(1);
    display.setCursor(0, 38);
    display.print(medAlertName);
    display.setCursor(0, 54);
    display.print("Press Btn to Confirm");
    display.display();
    return;
  }

  if (watchScreen == 2 && !guidedModeActive && strcmp(pendingEvent, "normal") == 0) {
    // Screen 3: Skin Temp, Sleep State & Emergency Medical ID
    display.setTextSize(1);
    display.setCursor(0, 14);
    display.printf("Temp: %.1f C | %s", currentSkinTempC, sleepState);
    display.setCursor(0, 26);
    display.printf("ID: %s  Blood: %s", PATIENT_ID, BLOOD_GROUP);
    display.setCursor(0, 38);
    display.printf("SOS: %s", EMERGENCY_CONTACT);
    display.setCursor(0, 52);
    display.print("Hold 1s:Test | 3s:SOS");
  } else if (watchScreen == 1 && !guidedModeActive && strcmp(pendingEvent, "normal") == 0) {
    // Screen 2: Fitness / Sports / Step Counter
    float distKm = (stepCount * STRIDE_METERS) / 1000.0f;
    float kcal = stepCount * 0.04f;
    display.setTextSize(2);
    display.setCursor(0, 14);
    display.printf("%lu", (unsigned long)stepCount);
    display.setTextSize(1);
    display.setCursor(74, 18);
    display.print("STEPS");

    display.setCursor(0, 35);
    display.printf("Dist:%.2fkm  %.0fkcal", distKm, kcal);
    display.setCursor(0, 46);
    display.printf("Mode: %s", activityMode);
    display.setCursor(0, 57);
    display.print("Btn: Screen | Hold:Test");
  } else {
    // Screen 1: Medical Vitals + Neurological Screening
    display.setTextSize(2);
    display.setCursor(0, 14);
    display.printf("HR:%3.0f", currentHR);
    display.setTextSize(1);
    display.setCursor(82, 18);
    display.printf("SpO2:%2.0f%%", currentSpO2);

    display.setCursor(0, 36);
    if (strcmp(pendingEvent, "sos") == 0) {
      display.print("!! SOS ALERT SENT !!");
    } else if (strcmp(pendingEvent, "fall") == 0) {
      display.print("!! FALL DETECTED !!");
    } else if (guidedModeActive) {
      unsigned long elapsed = (millis() - guidedStartMs) / 1000UL;
      if (elapsed < 6) display.print("TASK: Hold Hand Still");
      else if (elapsed < 12) display.print("TASK: Extend Arms Out");
      else if (elapsed < 18) display.print("TASK: Finger Tap Test");
      else {
        guidedModeActive = false;
        display.print("Guided Test Complete!");
      }
    } else {
      display.printf("100Hz Win: %lu/%u", (unsigned long)totalWindowSamples, (unsigned)WINDOW_TARGET);
    }

    int barW = (int)((min((uint32_t)WINDOW_TARGET, totalWindowSamples) * 124UL) / WINDOW_TARGET);
    display.drawRect(0, 48, 128, 7, SSD1306_WHITE);
    display.fillRect(2, 50, barW, 3, SSD1306_WHITE);

    display.setCursor(0, 57);
    display.print("Sync: " + syncStatus);
  }

  display.display();
}

void enqueueOfflineBatch(const String& payload) {
  size_t idx = (offlineHead + offlineCount) % OFFLINE_QUEUE_SLOTS;
  if (offlineCount == OFFLINE_QUEUE_SLOTS) {
    // Overwrite oldest slot when ring buffer is full
    offlineHead = (offlineHead + 1) % OFFLINE_QUEUE_SLOTS;
  } else {
    offlineCount++;
  }
  offlineQueue[idx] = payload;
}

bool postJsonBatch(const String& json) {
  HTTPClient http;
  http.begin(API_BATCH_URL);
  http.addHeader("Content-Type", "application/json");
  http.addHeader("X-Device-API-Key", DEVICE_API_KEY);
  int code = http.POST(json);
  http.end();
  syncStatus = (code == 201) ? "201 OK" : ("ERR " + String(code));
  return (code == 201);
}

void uploadBatch() {
  if (batchCount == 0) return;

  String json;
  json.reserve(batchCount * 290);
  json += "{\"readings\":[";
  for (size_t i = 0; i < batchCount; i++) {
    if (i > 0) json += ",";
    const SampleRecord& r = batchBuffer[i];
    json += "{\"patient_id\":\"";
    json += PATIENT_ID;
    json += "\",\"timestamp\":\"";
    json += formatIsoUtc(r.epoch_ms);
    json += "\",\"heart_rate\":";
    json += String(r.hr, 1);
    json += ",\"spo2\":";
    json += String(r.spo2, 1);
    json += ",\"accel_x\":";
    json += String(r.ax, 4);
    json += ",\"accel_y\":";
    json += String(r.ay, 4);
    json += ",\"accel_z\":";
    json += String(r.az, 4);
    json += ",\"gyro_x\":";
    json += String(r.gx, 4);
    json += ",\"gyro_y\":";
    json += String(r.gy, 4);
    json += ",\"gyro_z\":";
    json += String(r.gz, 4);
    if (r.has_gps) {
      json += ",\"latitude\":";
      json += String(r.lat, 6);
      json += ",\"longitude\":";
      json += String(r.lon, 6);
    }
    json += ",\"event_flag\":\"";
    json += r.event_flag;
    json += "\",\"step_count\":";
    json += String(r.steps);
    json += ",\"distance_meters\":";
    json += String(r.dist_m, 2);
    json += ",\"activity_mode\":\"";
    json += r.activity;
    json += "\",\"skin_temp_c\":";
    json += String(r.skin_temp_c, 1);
    json += ",\"sleep_state\":\"";
    json += r.sleep_state;
    json += "\",\"medication_taken\":";
    json += (r.med_taken ? "true" : "false");
    json += "}";
  }
  json += "]}";

  if (WiFi.status() != WL_CONNECTED) {
    enqueueOfflineBatch(json);
    syncStatus = "BUF(" + String(offlineCount) + ")";
    pendingEvent = "normal";
    pendingMedLog = false;
    return;
  }

  // Flush any buffered offline batches first
  while (offlineCount > 0) {
    if (!postJsonBatch(offlineQueue[offlineHead])) break;
    offlineQueue[offlineHead] = "";
    offlineHead = (offlineHead + 1) % OFFLINE_QUEUE_SLOTS;
    offlineCount--;
  }

  if (!postJsonBatch(json)) {
    enqueueOfflineBatch(json);
  }

  pendingEvent = "normal";
  pendingMedLog = false;
}

void setup() {
  Serial.begin(115200);
  pinMode(SCREEN_BTN_PIN, INPUT_PULLUP);
  pinMode(HAPTIC_PIN, OUTPUT);
  digitalWrite(HAPTIC_PIN, LOW);

  Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
  Wire.setClock(400000);
  gpsSerial.begin(9600, SERIAL_8N1, GPS_RX_PIN, GPS_TX_PIN);

  if (display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);
    display.setCursor(10, 24);
    display.println("NeuroScreen Watch");
    display.setCursor(10, 36);
    display.println("Connecting WiFi...");
    display.display();
  }

  if (mpu.begin(0x68)) {
    mpu.setAccelerometerRange(MPU6050_RANGE_4_G);
    mpu.setGyroRange(MPU6050_RANGE_500_DEG);
    mpu.setFilterBandwidth(MPU6050_BAND_44_HZ);
  }

  if (particleSensor.begin(Wire, I2C_SPEED_FAST)) {
    particleSensor.setup(60, 4, 2, 100, 411, 4096); // Red + IR enabled for SpO2
  }

  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  uint8_t retries = 0;
  while (WiFi.status() != WL_CONNECTED && retries < 30) {
    delay(250);
    retries++;
  }

  configTime(19800, 0, "pool.ntp.org", "time.nist.gov");
  cadenceWindowStartMs = millis();
  lastSampleMicros = micros();

  // Initialize BLE GATT for Mobile Companion App
  BLEDevice::init("NeuroScreen Watch S3");
  BLEServer* pServer = BLEDevice::createServer();
  class NsServerCb : public BLEServerCallbacks {
    void onConnect(BLEServer*) override { bleDeviceConnected = true; }
    void onDisconnect(BLEServer* s) override { bleDeviceConnected = false; s->startAdvertising(); }
  };
  pServer->setCallbacks(new NsServerCb());
  BLEService* pService = pServer->createService(NS_BLE_SERVICE_UUID);
  pBleTelemChar = pService->createCharacteristic(
    NS_BLE_TELEM_UUID, BLECharacteristic::PROPERTY_READ | BLECharacteristic::PROPERTY_NOTIFY
  );
  pBleTelemChar->addDescriptor(new BLE2902());
  BLECharacteristic* pCtrlChar = pService->createCharacteristic(
    NS_BLE_CTRL_UUID, BLECharacteristic::PROPERTY_WRITE
  );
  class NsCtrlCb : public BLECharacteristicCallbacks {
    void onWrite(BLECharacteristic* c) override {
      String cmd = String(c->getValue().c_str());
      if (cmd == "BUZZ") triggerHapticPulse(2, 100);
      else if (cmd.startsWith("FACE:")) watchScreen = cmd.substring(5).toInt() % 3;
      else if (cmd == "GUIDED" && !guidedModeActive) {
        guidedModeActive = true; guidedStartMs = millis(); totalWindowSamples = 0; watchScreen = 0;
        triggerHapticPulse(1, 80);
      } else if (cmd == "MED_LOG") {
        pendingMedLog = true; medAlertActive = false; triggerHapticPulse(1, 60);
      } else if (cmd == "REM_CLEAR") {
        medReminderCount = 0;
      } else if (cmd.startsWith("REM_ADD:") && medReminderCount < MAX_MED_REMINDERS) {
        String body = cmd.substring(8);
        int sep = body.indexOf('|');
        if (sep > 0) {
          String hhmm = body.substring(0, sep);
          String mname = body.substring(sep + 1);
          int colon = hhmm.indexOf(':');
          if (colon > 0) {
            MedReminder& mr = medReminders[medReminderCount++];
            mr.hour = (uint8_t)hhmm.substring(0, colon).toInt();
            mr.minute = (uint8_t)hhmm.substring(colon + 1).toInt();
            mname.toCharArray(mr.name, sizeof(mr.name));
            mr.lastFiredDayMin = -1;
          }
        }
      } else if (cmd.startsWith("REM_NOW:")) {
        cmd.substring(8).toCharArray(medAlertName, sizeof(medAlertName));
        medAlertActive = true;
        medAlertStartMs = millis();
        triggerHapticPulse(3, 140);
      }
    }
  };
  pCtrlChar->setCallbacks(new NsCtrlCb());
  pService->start();
  BLEDevice::getAdvertising()->addServiceUUID(NS_BLE_SERVICE_UUID);
  BLEDevice::startAdvertising();
}

void loop() {
  while (gpsSerial.available() > 0) {
    gps.encode(gpsSerial.read());
  }

  // Button: <1s = switch watch screen, 1s-3s = Guided Screening, >=3s = SOS
  bool btnLow = (digitalRead(SCREEN_BTN_PIN) == LOW);
  if (btnLow && !btnWasPressed) {
    btnWasPressed = true;
    btnPressStartMs = millis();
  } else if (btnLow && btnWasPressed && (millis() - btnPressStartMs >= 3000)) {
    pendingEvent = "sos";
    triggerHapticPulse(3, 120);
  } else if (!btnLow && btnWasPressed) {
    unsigned long held = millis() - btnPressStartMs;
    btnWasPressed = false;
    if (held < 1000) {
      watchScreen = (watchScreen + 1) % 3;
    } else if (held < 3000 && !guidedModeActive) {
      guidedModeActive = true;
      guidedStartMs = millis();
      totalWindowSamples = 0;
      watchScreen = 0;
      triggerHapticPulse(1, 80);
    }
  }

  // MAX30102 HR beat detection + Red/IR SpO2 sampling
  long irValue = particleSensor.getIR();
  long redValue = particleSensor.getRed();
  if (irValue > 50000 && checkForBeat(irValue)) {
    unsigned long delta = millis() - lastBeatMs;
    lastBeatMs = millis();
    if (delta > 300 && delta < 2000) {
      float bpm = 60000.0f / (float)delta;
      if (bpm >= 40.0f && bpm <= 180.0f) {
        currentHR = 0.7f * currentHR + 0.3f * bpm;
      }
    }
  }

  // Strict 100 Hz (10 ms) sampling loop
  uint64_t nowUs = micros();
  if (nowUs - lastSampleMicros >= SAMPLE_INTERVAL_US) {
    lastSampleMicros += SAMPLE_INTERVAL_US;

    // Subsample SpO2 buffer at 25 Hz (every 4th sample)
    if ((++spo2Decimate % 4) == 0 && irValue > 50000) {
      redBuffer[spo2SampleIdx] = (uint32_t)redValue;
      irBuffer[spo2SampleIdx] = (uint32_t)irValue;
      spo2SampleIdx++;
      if (spo2SampleIdx >= SPO2_BUF_LEN) {
        int32_t spo2Val = 0, hrVal = 0;
        int8_t validSpo2 = 0, validHr = 0;
        maxim_heart_rate_and_oxygen_saturation(
            irBuffer, SPO2_BUF_LEN, redBuffer,
            &spo2Val, &validSpo2, &hrVal, &validHr
        );
        if (validSpo2 && spo2Val >= 70 && spo2Val <= 100) {
          currentSpO2 = (float)spo2Val;
        }
        spo2SampleIdx = 0;
      }
    }

    sensors_event_t a, g, temp;
    mpu.getEvent(&a, &g, &temp);

    float mag = sqrtf(
        a.acceleration.x * a.acceleration.x +
        a.acceleration.y * a.acceleration.y +
        a.acceleration.z * a.acceleration.z
    );

    // Fall / Impact detection (TBI / Fall Risk)
    if (mag > FALL_IMPACT_MPS2 && strcmp(pendingEvent, "sos") != 0) {
      pendingEvent = "fall";
      triggerHapticPulse(2, 100);
    }

    // Convulsive motor seizure proxy: sustained high-G oscillation + elevated HR
    if (fabsf(mag - accelBaseline) >= (SEIZURE_BURST_MPS2 - 9.81f) && currentHR >= 105.0f) {
      seizureBurstCount++;
      if (seizureBurstCount >= 150 && strcmp(pendingEvent, "sos") != 0) {
        pendingEvent = "seizure";
        seizureBurstCount = 0;
        triggerHapticPulse(3, 120);
      }
    } else if (seizureBurstCount > 0) {
      seizureBurstCount--;
    }

    // Step counter & activity mode
    accelBaseline = 0.96f * accelBaseline + 0.04f * mag;
    unsigned long nowMs = millis();
    if ((mag - accelBaseline) > STEP_DELTA_THRESH && (nowMs - lastStepMs) > STEP_DEBOUNCE_MS) {
      stepCount++;
      recentStepsWindow++;
      lastStepMs = nowMs;
      lastActiveStepMs = nowMs;
    }

    if (nowMs - cadenceWindowStartMs >= 5000) {
      float stepsPerSec = recentStepsWindow / 5.0f;
      if ((nowMs - lastActiveStepMs) > 6000) {
        activityMode = "resting";
      } else if (stepsPerSec >= 2.2f) {
        activityMode = "sport";
      } else {
        activityMode = "walking";
      }
      recentStepsWindow = 0;
      cadenceWindowStartMs = nowMs;
    }

    // Simple nocturnal / rest sleep-state estimation from motion + resting HR
    if (strcmp(activityMode, "resting") == 0 && fabsf(mag - accelBaseline) < 0.25f && currentHR < 68.0f) {
      sleepState = "light_sleep";
    } else {
      sleepState = "awake";
    }

    // Edge EMA low-pass noise filter (suppresses high-frequency sensor jitter)
    if (!edgeFilterPrimed) {
      filtAx = a.acceleration.x; filtAy = a.acceleration.y; filtAz = a.acceleration.z;
      filtGx = g.gyro.x;         filtGy = g.gyro.y;         filtGz = g.gyro.z;
      edgeFilterPrimed = true;
    } else {
      filtAx = EDGE_EMA_ALPHA * a.acceleration.x + (1.0f - EDGE_EMA_ALPHA) * filtAx;
      filtAy = EDGE_EMA_ALPHA * a.acceleration.y + (1.0f - EDGE_EMA_ALPHA) * filtAy;
      filtAz = EDGE_EMA_ALPHA * a.acceleration.z + (1.0f - EDGE_EMA_ALPHA) * filtAz;
      filtGx = EDGE_EMA_ALPHA * g.gyro.x         + (1.0f - EDGE_EMA_ALPHA) * filtGx;
      filtGy = EDGE_EMA_ALPHA * g.gyro.y         + (1.0f - EDGE_EMA_ALPHA) * filtGy;
      filtGz = EDGE_EMA_ALPHA * g.gyro.z         + (1.0f - EDGE_EMA_ALPHA) * filtGz;
    }

    SampleRecord& rec = batchBuffer[batchCount++];
    rec.epoch_ms = getEpochMillis();
    rec.hr = currentHR;
    rec.spo2 = currentSpO2;
    rec.ax = filtAx;
    rec.ay = filtAy;
    rec.az = filtAz;
    rec.gx = filtGx;
    rec.gy = filtGy;
    rec.gz = filtGz;
    rec.has_gps = gps.location.isValid();
    rec.lat = rec.has_gps ? gps.location.lat() : 0.0;
    rec.lon = rec.has_gps ? gps.location.lng() : 0.0;
    rec.event_flag = pendingEvent;
    rec.steps = stepCount;
    rec.dist_m = stepCount * STRIDE_METERS;
    rec.activity = activityMode;
    rec.skin_temp_c = currentSkinTempC;
    rec.sleep_state = sleepState;
    rec.med_taken = pendingMedLog;

    totalWindowSamples = (totalWindowSamples + 1) % (WINDOW_TARGET + 1);

    if (batchCount >= BATCH_SIZE || strcmp(pendingEvent, "sos") == 0 || strcmp(pendingEvent, "fall") == 0) {
      uploadBatch();
      batchCount = 0;
    }
  }

  // Check scheduled medication reminders against NTP local time
  struct tm remTm;
  if (medReminderCount > 0 && getLocalTime(&remTm, 5)) {
    int dayMin = remTm.tm_hour * 60 + remTm.tm_min;
    for (size_t i = 0; i < medReminderCount; i++) {
      if (medReminders[i].hour == remTm.tm_hour && medReminders[i].minute == remTm.tm_min &&
          medReminders[i].lastFiredDayMin != dayMin) {
        medReminders[i].lastFiredDayMin = dayMin;
        strncpy(medAlertName, medReminders[i].name, sizeof(medAlertName));
        medAlertActive = true;
        medAlertStartMs = millis();
        triggerHapticPulse(3, 140);
      }
    }
  }
  if (medAlertActive && (millis() - medAlertStartMs > 20000)) {
    medAlertActive = false;
  }

  if (millis() - lastUiRefreshMs >= 250) {
    lastUiRefreshMs = millis();
    renderWatchFace();
  }

  if (bleDeviceConnected && pBleTelemChar && (millis() - lastBleNotifyMs >= 1000)) {
    lastBleNotifyMs = millis();
    String pkt = "{\"hr\":" + String(currentHR, 1) +
                 ",\"spo2\":" + String(currentSpO2, 1) +
                 ",\"temp\":" + String(currentSkinTempC, 1) +
                 ",\"steps\":" + String(stepCount) +
                 ",\"sleep\":\"" + String(sleepState) +
                 "\",\"act\":\"" + String(activityMode) + "\"}";
    pBleTelemChar->setValue(pkt.c_str());
    pBleTelemChar->notify();
  }
}
