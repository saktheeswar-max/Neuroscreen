# API Reference

Base URL (local development): `http://127.0.0.1:8000`

Interactive docs: `/docs` (Swagger UI) and `/redoc`

## Implemented (Phase 1)

### GET /health

Returns service health for monitoring.

**Response 200:**

```json
{
  "status": "ok",
  "service": "NeuroScreen API",
  "timestamp": "2026-08-16T17:30:00.000000+00:00"
}
```

## Planned (Phase 2+)

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/sensor-data` | Ingest validated sensor payload |
| GET | `/api/sensor-data` | Query stored sensor readings |
| POST | `/api/patients` | Register a synthetic patient ID |
| GET | `/api/patients/{patient_id}` | Retrieve patient record |
| POST | `/api/prediction` | Run model screening on preprocessed data |
| GET | `/api/prediction/{patient_id}` | List screening results |
| GET | `/api/alerts/{patient_id}` | List alert states |

## Sensor payload schema (planned)

```json
{
  "patient_id": "P001",
  "timestamp": "2026-08-16T10:00:00",
  "heart_rate": 78,
  "spo2": 97,
  "accel_x": 0.12,
  "accel_y": 0.34,
  "accel_z": 9.81,
  "gyro_x": 0.05,
  "gyro_y": 0.02,
  "gyro_z": 0.01
}
```

Validation ranges are **configurable** via environment variables — they are not clinical thresholds.

## Error responses

| Code | Meaning |
|------|---------|
| 422 | Validation error (Pydantic) |
| 404 | Resource not found |
| 500 | Internal server error (generic message, details logged server-side) |

## Terminology

Use **screening result**, **predicted class**, **model probability**, and **model-derived risk indicator** — never "diagnosis" or "clinical risk score".
