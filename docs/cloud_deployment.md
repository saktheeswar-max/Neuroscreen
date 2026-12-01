# NeuroScreen Cloud Deployment Readiness Guide (Phase 5)

NeuroScreen uses a single **cloud-hosted FastAPI backend** serving REST endpoints and executing TensorFlow/Keras (1D CNN) and XGBoost inference, paired with a static HTML/CSS/JS dashboard.

> **Disclaimer:** NeuroScreen is a research and screening prototype, not a clinically validated diagnostic system.

---

## 1. Architecture & Hosting Options (Trade-offs)

### Recommended: Containerized FastAPI + Managed PostgreSQL
- **Hosting options:** Google Cloud Run, Render, Railway, or AWS ECS/Fargate.
  - **Google Cloud Run:** Scales to zero (or `min-instances=1` to avoid TensorFlow cold-start latency), automatic HTTPS, native Secret Manager and GCS volume mounts.
  - **Render / Railway:** Simple `Dockerfile` deployment with managed PostgreSQL and TLS out of the box.
- **Why not introduce Firebase as a second backend?**
  - Adding Firebase Auth/RTDB alongside FastAPI splits user identity, doctor-patient assignment authorization (`DoctorPatientAssignment`), and SQL relational history (`SensorData`, `PredictionResult`, `MulticlassPredictionResult`) across two backends.
  - Keeping FastAPI + PostgreSQL preserves one source of truth for JWT auth, patient isolation, and transactional ML persistence.

### Production Database
- **Local development:** SQLite (`sqlite:///./neuroscreen.db`).
- **Production:** Managed **PostgreSQL** (`postgresql+psycopg://...`) with TLS (`?sslmode=require`) and `pool_pre_ping=True` (already enabled in `backend/app/database/database.py`).
- **Why migrate off SQLite for cloud:** SQLite uses file locks (single-writer contention under concurrent ESP32 ingestion + dashboard reads) and is lost on ephemeral container restarts.

### Model Artifact Storage
- Container builds in `backend/Dockerfile` package `ai/models/baseline_cnn.keras` (~609 KB) and `ai/models/multiclass/final_pads_xgboost_v1/`.
- For decoupled model updates, mount a persistent volume or bucket and override via `MODEL_PATH` and `XGBOOST_MODEL_DIR`.

---

## 2. Production Configuration Checklist

When `APP_ENV=production`, `Settings.validate_production_settings()` enforces startup checks:
1. `DEBUG=false`
2. `JWT_SECRET_KEY` at least 32 random characters (stored in cloud secret manager, never committed).
3. `SENSOR_DEVICE_API_KEY` at least 16 random characters (for ESP32 `X-Device-API-Key`).
4. `CORS_ORIGINS` set to explicit `https://...` dashboard origins (never `*`).
5. `DATABASE_URL` pointing to managed PostgreSQL (not SQLite).

---

## 3. HTTPS, Rate Limiting, Monitoring & Backups

- **HTTPS:** Terminate TLS at the cloud load balancer / reverse proxy; `backend/Dockerfile` starts Uvicorn with `--proxy-headers --forwarded-allow-ips='*'` so forwarded scheme and client IP headers are respected.
- **Health & Readiness Probes:**
  - Liveness: `GET /health`
  - Readiness: `GET /health/ready` (verifies `SELECT 1` DB query and confirms both CNN and XGBoost models are loaded; returns `503` if degraded).
- **Logging & Tracing:** Every HTTP response includes `X-Request-ID` and logs `request_id`, `method`, `path`, `status`, and `duration_ms` without logging credentials or sensor payloads.
- **Rate Limiting:** `app/core/rate_limit.py` applies per-IP sliding-window limits to `POST /auth/login`, `POST /api/sensor-data`, and `POST /prediction/*` for single-instance deployments. For multi-instance autoscaling, back rate limiting with Redis.
- **Backups:**
  - Managed PostgreSQL: enable automated daily snapshots + point-in-time recovery.
  - Local SQLite snapshots: run `python scripts/backup_sqlite.py`.

---

## 4. Database Migrations (PostgreSQL Rollout)

Before switching to PostgreSQL in production:
1. Install dependencies from `backend/requirements.txt` (`alembic` and `psycopg[binary]` included).
2. Initialize Alembic in `backend/` (`alembic init alembic`) pointing `sqlalchemy.url` to `DATABASE_URL` and `target_metadata = Base.metadata`.
3. Generate and verify the initial migration (`alembic revision --autogenerate -m "initial schema"`) and apply via `alembic upgrade head` in CI/CD before starting containers.

---

## 5. Build & Run Container Locally

From repository root (`NeuroScreen/`):

```bash
docker build -f backend/Dockerfile -t neuroscreen-api .
docker run --rm -p 8000:8000 --env-file .env neuroscreen-api
```
