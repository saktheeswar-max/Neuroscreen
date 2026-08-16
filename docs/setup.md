# Setup Guide

## 1. System requirements

- **Python:** 3.11 or newer
- **Git:** for version control
- **Optional:** Arduino IDE for ESP32 firmware (Phase 18)
- **Optional:** Firebase project credentials (Phase 16)

## 2. Repository setup

```bash
git clone <your-repo-url>
cd NeuroScreen
python -m venv venv
```

### Activate virtual environment

**Windows (PowerShell):**

```powershell
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Environment variables

Copy the example file and edit as needed:

```bash
copy .env.example .env
```

Never commit `.env` or Firebase credential JSON files.

## 3. Backend

```bash
cd backend
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Verify: `GET http://127.0.0.1:8000/health`

## 4. Database (Phase 2)

SQLite is used for local development. The database file is created automatically when models are initialized.

Default URL: `sqlite:///./neuroscreen.db` (relative to the `backend/` working directory).

## 5. Firebase (optional, Phase 16)

Set these in `.env` when ready:

- `FIREBASE_PROJECT_ID`
- `FIREBASE_CLIENT_EMAIL`
- `FIREBASE_PRIVATE_KEY`
- `FIREBASE_DATABASE_URL`

The backend continues to work with SQLite alone when Firebase is not configured.

## 6. ML model (after training)

Set `MODEL_PATH` in `.env` to the path of a trained Keras model. If no model exists, the prediction API returns a clear "model not available" response.

## 7. Dataset placement

Do **not** download datasets automatically. Place an openly licensed IMU dataset manually in:

```
ai/datasets/raw/
```

See [dataset_notes.md](dataset_notes.md).

## 8. Running tests

```bash
cd backend
pytest -v
```

## 9. Environment validation

```bash
python scripts/validate_environment.py
```

## 10. Deployment options

- **Development:** Windows/macOS/Linux with Uvicorn
- **Optional later:** Raspberry Pi as edge gateway (not required for Phase 1)
