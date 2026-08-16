# API Reference

Base URL (local development): `http://127.0.0.1:8000`

Interactive docs: `/docs` (Swagger UI) and `/redoc`

> The current backend uses **SYNTHETIC / DEMO DATA** for software development. Physical ESP32, MPU6050 and MAX30102 integration will be implemented in later phases.

## Health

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

## Patients

### POST /api/patients

Create a demo patient record.

**Request:**

```json
{
  "patient_id": "P001",
  "name": "Demo Patient",
  "age": 25
}
```

**Responses:**

| Code | Meaning |
|------|---------|
| 201 | Patient created |
| 409 | Duplicate `patient_id` |
| 422 | Invalid payload |

### GET /api/patients/{patient_id}

Retrieve a patient by synthetic ID.

**Responses:**

| Code | Meaning |
|------|---------|
| 200 | Patient found |
| 404 | Patient not found |

## Sensor data

### POST /api/sensor-data

Ingest a validated sensor reading for an existing patient.

**Request (SYNTHETIC example values — not real clinical data):**

```json
{
  "patient_id": "P001",
  "timestamp": "2026-08-16T12:00:00Z",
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

**Responses:**

| Code | Meaning |
|------|---------|
| 201 | Record stored |
| 404 | Patient not found |
| 422 | Invalid payload |

Technical validation uses configurable numeric bounds (`SENSOR_*` in `.env`) — these are **not** clinical thresholds.

### GET /api/sensor-data

Query stored sensor readings (chronological order).

**Query parameters:**

| Parameter | Description |
|-----------|-------------|
| `patient_id` | Filter by patient |
| `start_time` | ISO datetime lower bound (inclusive) |
| `end_time` | ISO datetime upper bound (inclusive) |
| `limit` | Max records (default 100, max 500) |

**Examples:**

```
GET /api/sensor-data
GET /api/sensor-data?patient_id=P001
GET /api/sensor-data?patient_id=P001&limit=100
GET /api/sensor-data?patient_id=P001&start_time=2026-08-16T10:00:00Z&end_time=2026-08-16T12:00:00Z
```

## Planned (later phases)

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/prediction` | Run model screening on preprocessed data |
| GET | `/api/prediction/{patient_id}` | List screening results |
| GET | `/api/alerts/{patient_id}` | List alert states |

## Error responses

| Code | Meaning |
|------|---------|
| 422 | Validation error (Pydantic) |
| 404 | Patient or resource not found |
| 409 | Duplicate patient ID |
| 500 | Internal server error (generic message, details logged server-side) |

## Terminology

Use **screening result**, **predicted class**, **model probability**, and **model-derived risk indicator** — never "diagnosis" or "clinical risk score".
