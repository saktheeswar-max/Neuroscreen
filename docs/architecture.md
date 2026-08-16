# NeuroScreen Architecture

## Overview

NeuroScreen is a layered IoT + ML research prototype for movement screening from wearable sensor data.

```
┌─────────────────────────────────────────────────────────────────┐
│                        SENSOR LAYER                              │
│  ESP32 + MPU6050 (IMU) + MAX30102 (HR/SpO2)                     │
└────────────────────────────┬────────────────────────────────────┘
                             │ Wi-Fi / HTTP JSON
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                   COMMUNICATION LAYER                            │
│  FastAPI REST API (sensor ingest, patients, predictions)        │
└────────────────────────────┬────────────────────────────────────┘
                             │
              ┌──────────────┴──────────────┐
              ▼                             ▼
┌──────────────────────────┐   ┌──────────────────────────┐
│   LOCAL STORAGE          │   │   CLOUD STORAGE (opt.)   │
│   SQLite (dev)           │   │   Firebase RTDB          │
└────────────┬─────────────┘   └────────────┬─────────────┘
             │                              │
             └──────────────┬───────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                     AI PROCESSING LAYER                          │
│  cleaning → filtering → normalization → windowing → features    │
│  → baseline RF / CNN / CNN-LSTM → screening result              │
└────────────────────────────┬────────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                     PRESENTATION LAYER                           │
│  Static dashboard (Chart.js) + alert states                      │
└─────────────────────────────────────────────────────────────────┘
```

## Components

| Component | Location | Local / Cloud |
|-----------|----------|---------------|
| ESP32 firmware | `esp32/` | Edge device |
| FastAPI backend | `backend/` | Local (dev) or server |
| SQLite DB | `backend/neuroscreen.db` | Local |
| Firebase | via `firebase_service.py` | Cloud (optional) |
| AI pipeline | `ai/` | Local / offline training |
| Dashboard | `dashboard/` | Local static files |
| Alerts | `backend/app/services/alert_service.py` | Backend |

## Data flow

1. ESP32 reads MPU6050 and MAX30102, sends JSON to `POST /api/sensor-data`.
2. Backend validates payload, persists to SQLite (and optionally Firebase).
3. Preprocessing pipeline segments IMU windows.
4. Prediction service loads a trained model (if `MODEL_PATH` is set).
5. Screening result and model-derived risk indicator stored and exposed via API.
6. Dashboard polls API and renders charts/alerts.

## Phase 1 status

- FastAPI application with `GET /health` — **implemented**
- Sensor API, database, AI pipeline, Firebase, dashboard, ESP32 — **planned**

## Security notes

- Secrets via environment variables (`.env`)
- CORS restricted to configured origins in development
- No hard-coded credentials
- Minimal patient identifiers (synthetic IDs for demo)

## Medical disclaimer

All AI outputs are **experimental screening indicators** for research. They are not clinically validated and must not be used for diagnosis.
