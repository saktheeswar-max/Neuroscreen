"""End-to-end integration test for patient and sensor data pipeline."""

from fastapi.testclient import TestClient


def test_patient_sensor_pipeline(client: TestClient) -> None:
    """Create patient, ingest sensor data, store in SQLite, and retrieve values."""
    patient_payload = {
        "patient_id": "INT001",
        "name": "Integration Demo Patient",
        "age": 28,
    }
    create_response = client.post("/api/patients", json=patient_payload)
    assert create_response.status_code == 201

    sensor_payload = {
        "patient_id": "INT001",
        "timestamp": "2026-08-16T14:30:00Z",
        "heart_rate": 82,
        "spo2": 98,
        "accel_x": 0.1,
        "accel_y": 0.2,
        "accel_z": 9.7,
        "gyro_x": 0.03,
        "gyro_y": 0.04,
        "gyro_z": 0.02,
    }
    ingest_response = client.post("/api/sensor-data", json=sensor_payload)
    assert ingest_response.status_code == 201
    stored = ingest_response.json()
    assert stored["patient_id"] == sensor_payload["patient_id"]
    assert stored["heart_rate"] == sensor_payload["heart_rate"]
    assert stored["accel_z"] == sensor_payload["accel_z"]

    list_response = client.get("/api/sensor-data?patient_id=INT001")
    assert list_response.status_code == 200
    records = list_response.json()
    assert len(records) == 1
    assert records[0]["spo2"] == sensor_payload["spo2"]
    assert records[0]["gyro_z"] == sensor_payload["gyro_z"]

    patient_response = client.get("/api/patients/INT001")
    assert patient_response.status_code == 200
    assert patient_response.json()["name"] == patient_payload["name"]
