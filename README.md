# NeuroScreen

**NeuroScreen** is an IoT-based neurological screening and remote healthcare monitoring **research prototype** for a final-year engineering project.

> **Disclaimer:** NeuroScreen is an academic research prototype intended for screening and remote monitoring research. It is **not** a medical diagnostic device, and its AI outputs must **not** be interpreted as a clinical diagnosis.

## Purpose

The system collects wearable sensor data (IMU, heart rate, SpO2) from ESP32 hardware, stores it via a FastAPI backend, preprocesses IMU time-series data, and applies ML models to assist in **screening abnormal movement/tremor patterns**. Outputs are described as screening results or model-derived risk indicators — never as clinical diagnoses.

## Architecture (high level)

```
ESP32 sensors → FastAPI backend → SQLite / Firebase → AI preprocessing → ML models → Dashboard → Alerts
```

See [docs/architecture.md](docs/architecture.md) for details.

## Technology stack

| Layer | Technologies |
|-------|--------------|
| Backend | Python 3.11+, FastAPI, Uvicorn, Pydantic, SQLAlchemy, SQLite |
| AI/ML | NumPy, Pandas, SciPy, scikit-learn, TensorFlow/Keras, Jupyter |
| Frontend | HTML, CSS, JavaScript, Chart.js |
| Hardware | ESP32, MPU6050, MAX30102 |
| Cloud (optional) | Firebase Realtime Database |

## Project structure

```
NeuroScreen/
├── backend/          # FastAPI application
├── ai/               # Preprocessing, training, models, notebooks
├── dashboard/        # Static web dashboard (Phase 17)
├── esp32/            # Arduino firmware examples (Phase 18)
├── data/             # Local data (synthetic sample + datasets)
├── docs/             # Project documentation
└── scripts/          # Utility scripts
```

## Setup

### 1. Prerequisites

- Python 3.11 or newer
- Git

### 2. Clone and configure

```bash
cd NeuroScreen
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
copy .env.example .env   # Windows
# cp .env.example .env   # macOS/Linux
```

### 3. Validate environment

```bash
python scripts/validate_environment.py
```

## Running the backend

From the `backend/` directory:

```bash
cd backend
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

- API docs: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

## Running tests

```bash
cd backend
pytest -v
```

## Running the dashboard

Planned in Phase 17. See [dashboard/README.md](dashboard/README.md).

## AI workflow

1. Place an openly licensed IMU dataset in `ai/datasets/raw/` (see [docs/dataset_notes.md](docs/dataset_notes.md))
2. Explore data in `ai/notebooks/01_dataset_exploration.ipynb`
3. Preprocess with modules in `ai/preprocessing/`
4. Train baseline / CNN / CNN-LSTM models
5. Evaluate with `ai/evaluation/` utilities
6. Point `MODEL_PATH` in `.env` to a trained model for backend inference

See [docs/ai_methodology.md](docs/ai_methodology.md).

## Limitations

- Limited dataset size and hardware differences (dataset sensors ≠ MPU6050)
- No clinical validation
- Sensor noise and individual variability
- Model generalization not guaranteed
- Synthetic demo data is for software testing only

## License

Academic / final-year project — add your institution's requirements here.
