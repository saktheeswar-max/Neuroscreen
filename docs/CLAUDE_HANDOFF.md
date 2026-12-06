# NeuroScreen — Claude Project Handoff

## 1. Repository & Environment
- **Local Path:** `C:\Users\Sakth\NeuroScreen`
- **Python Venv:** `C:\Users\Sakth\NeuroScreen\venv\Scripts\python.exe` (Python 3.11.9, PyTorch 2.15.0+cpu, XGBoost 3.2.0, scikit-learn, FastAPI, ReportLab)
- **GitHub Remote:** `https://github.com/saktheeswar-max/Neuroscreen.git`
- **Latest Local Commit:** `daaaeb7` on `main` *(unpushed to `origin/main`; plus `docs/NeuroScreen_Updated_Hardware_BOM.pdf` and `scripts/generate_bom_pdf.py` created locally after `daaaeb7`)*.
- **Important:** Do **not** commit `.env`, `.env.before_device_key.bak`, `neuroscreen.db`, `venv/`, `dashboard_backup_*`, or `ai/datasets/multiclass/` / `data/external/`.

## 2. How to Run Locally
- **Backend API (`http://127.0.0.1:8000`):**
  `cd C:\Users\Sakth\NeuroScreen\backend` → `..\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000`
- **Web Portal & Mobile App (`http://127.0.0.1:5500`):**
  `cd C:\Users\Sakth\NeuroScreen\dashboard` → `..\venv\Scripts\python.exe -m http.server 5500 --bind 127.0.0.1`
  - Clinician/Patient Web Portal: `http://127.0.0.1:5500/`
  - NeuroWatch S3 Mobile PWA: `http://127.0.0.1:5500/mobile.html`
- **Backend Tests:**
  `cd C:\Users\Sakth\NeuroScreen\backend` → `..\venv\Scripts\python.exe -m pytest tests/test_sqi_xai_geofence.py -q` (currently `5 passed`)
- **Local Demo Accounts (`neuroscreen.db`, patient `P002`):**
  - Doctor: `demo-doctor@neuroscreen.local` / `DemoTest@2026!`
  - Patient: `demo-patient-p002@neuroscreen.local` / `DemoTest@2026!`

## 3. Current Architecture & Key Files
### A. AI / ML (`ai/`, `backend/app/services/`)
- **3-Class Movement Disorder Ensemble (`v4`, Active):** `ai/models/experiments/pads_3class_v4/` (`resmlp_fused_v4.pt`, `hgb_rich_v4.joblib`, `xgb_rich_v4.json`, `scaler_fused_v4.joblib`, `metadata.json`), served by `backend/app/services/xgboost_prediction_service.py` (`predict_3class`).
  - 5-fold patient-level PADS CV (`469` participants): **`69.08%` Accuracy**, **`0.6276` Macro-F1**, **`80.80%` Parkinson's Recall**, **`73.42%` Healthy Recall**.
- **6-Class Experimental XGBoost + XAI:** `ai/models/multiclass/final_pads_xgboost_v1/`.
- **Autonomic Stress & Sleep Screening (`backend/app/services/stress_sleep_service.py`):** Implements the conference paper's **Table I Hybrid CNN-LSTM** (`150 x 7` window) + 4-class autonomic stress (`Relaxation`, `Physical Stress`, `Cognitive Stress`, `Emotional Stress`) + `0-100` sleep restfulness score, exposed at `GET /prediction/xgboost/stress-sleep/{patient_id}` in `backend/app/api/multiclass_prediction.py`.
- **SQI, Personal Baseline & 6-Condition Screening:** `signal_quality_service.py`, `personal_baseline_service.py`, `inference_pipeline_service.py`.

### B. Frontend (`dashboard/`)
- **Web Portal (`index.html`, `app.js`, `style.css`):** Doctor + Patient views, 3-class `v4`, 6-class + XAI, Dyskinesia/Tremor FFT indicator, 6-condition smartwatch screening, Autonomic Stress & Sleep card, GPS geofencing.
- **NeuroWatch S3 Mobile PWA (`mobile.html`, `mobile.css`, `mobile.js`, `manifest.json`, `sw.js`):** 5-tab mobile app (`Home`, `Sleep`, `GPS`, `Watch`, `Profile`) with Web Bluetooth (`BLE`) pairing, live HR sparkline, 18s Guided Tremor countdown, editable Medication Reminders synced to watch, Live GPS & Safe-Zone Geofence, and remote watch controls.
- **API Prefix Quirk to Know:** `auth.py` (`/auth/...`), `multiclass_prediction.py` (`/prediction/xgboost/...`), and `inference.py` (`/inference/...`) have **no** `/api` prefix, whereas `patient.py` (`/api/patients/...`) and `sensor.py` (`/api/sensor-data/...`) **do** have `/api`.

### C. Firmware & Hardware (`firmware/`, `hardware/`, `docs/`)
- **Firmware:** `firmware/neuroscreen_wristband/neuroscreen_wristband.ino` — `100 Hz` `MPU6050` + `MAX30102` + `ATGM336H` GPS + `M1` haptic motor + Edge EMA filter (`EDGE_EMA_ALPHA = 0.35`) + 4-slot offline ring buffer + BLE GATT (`NeuroScreen Watch S3`: `BUZZ`, `FACE:0/1/2`, `GUIDED`, `MED_LOG`, `REM_CLEAR`, `REM_ADD`, `REM_NOW`) + NTP medication alarms (`MED TIME!`).
  - *Note:* Firmware currently renders to `Adafruit_SSD1306` (OLED); when physical `GC9A01` 8-pin Round SPI TFT arrives, swap the display driver to `Adafruit_GC9A01A` / `TFT_eSPI` on `GPIO 12/11/10/13/14/6`.
- **Hardware & PCB Docs (`docs/`):**
  - `docs/NeuroScreen_PCB_Electrical_Design_Reference.pdf`
  - `docs/neuroscreen_wiring_architecture.svg`
  - `docs/neuroscreen_pcb_floorplan_wiring.svg` (`38 x 40 mm` 2-layer PCB)
  - `docs/NeuroScreen_Updated_Hardware_BOM.pdf` (~Rs. 2,800 - 4,600 est.)
  - `docs/NeuroScreen_Conference_Preparation_Guide.pdf`

## 4. Immediate Next Steps
1. Commit `docs/NeuroScreen_Updated_Hardware_BOM.pdf`, `scripts/generate_bom_pdf.py`, and `docs/CLAUDE_HANDOFF.md`, then run `git push origin main` (and keep the GitHub repo Private if pursuing patents).
2. Finish KiCad PCB Rev-1 fixes (0 unrouted nets, `SW1` facing outward, `5.1k` USB-C `CC1/CC2` resistors, 8-pin `J3` SPI TFT header, `0.50 mm` power traces, flush `MAX30102` on `B.Cu`, clean silkscreen, DRC = 0 errors).
3. Fabricate/assemble PCB, update `neuroscreen_wristband.ino` for `GC9A01` SPI TFT + local PC IP, test real-time hardware <-> backend <-> `mobile.html` communication locally, then deploy publicly (`dashboard/` on Vercel/Cloudflare Pages + `backend/` on Hugging Face Spaces Docker or a 2 GB RAM VPS).
