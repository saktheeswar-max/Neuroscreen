"""Tests for sensor data API endpoints."""

from fastapi.testclient import TestClient


def _create_demo_patient(client: TestClient, patient_id: str = "P001") -> None:
    response = client.post(
        "/api/patients",
        json={"patient_id": patient_id, "name": "Demo Patient", "age": 25},
    )
    assert response.status_code == 201


def _sample_sensor_payload(
    patient_id: str = "P001",
    timestamp: str = "2026-08-16T12:00:00Z",
) -> dict:
    return {
        "patient_id": patient_id,
        "timestamp": timestamp,
        "heart_rate": 78,
        "spo2": 97,
        "accel_x": 0.12,
        "accel_y": 0.34,
        "accel_z": 9.81,
        "gyro_x": 0.05,
        "gyro_y": 0.02,
        "gyro_z": 0.01,
    }


def test_create_sensor_record_successfully(client: TestClient) -> None:
    """Test 6: Create sensor record successfully."""
    _create_demo_patient(client)

    response = client.post(
        "/api/sensor-data",
        json=_sample_sensor_payload(),
    )

    assert response.status_code == 201

    payload = response.json()

    assert payload["patient_id"] == "P001"
    assert payload["heart_rate"] == 78
    assert payload["spo2"] == 97
    assert payload["id"] >= 1


def test_retrieve_sensor_records(client: TestClient) -> None:
    """Test 7: Retrieve sensor records."""
    _create_demo_patient(client, "P010")

    client.post(
        "/api/sensor-data",
        json=_sample_sensor_payload(
            "P010",
            "2026-08-16T12:00:00Z",
        ),
    )

    client.post(
        "/api/sensor-data",
        json=_sample_sensor_payload(
            "P010",
            "2026-08-16T12:01:00Z",
        ),
    )

    response = client.get(
        "/api/sensor-data?patient_id=P010"
    )

    assert response.status_code == 200

    records = response.json()

    assert len(records) == 2
    assert records[0]["timestamp"] <= records[1]["timestamp"]


def test_invalid_sensor_payload_rejected(client: TestClient) -> None:
    """Test 8: Invalid JSON sensor payload is rejected."""
    _create_demo_patient(client, "P011")

    payload = _sample_sensor_payload("P011")

    # JSON cannot represent Infinity, so use a string to test
    # API/Pydantic validation correctly.
    payload["heart_rate"] = "not-a-number"

    response = client.post(
        "/api/sensor-data",
        json=payload,
    )

    assert response.status_code == 422


def test_unknown_patient_rejected(client: TestClient) -> None:
    """Test 9: Unknown patient rejected."""
    response = client.post(
        "/api/sensor-data",
        json=_sample_sensor_payload("MISSING"),
    )

    assert response.status_code == 404


def test_patient_filtering_works(client: TestClient) -> None:
    """Test 10: Patient filtering works."""
    _create_demo_patient(client, "P020")
    _create_demo_patient(client, "P021")

    client.post(
        "/api/sensor-data",
        json=_sample_sensor_payload("P020"),
    )

    client.post(
        "/api/sensor-data",
        json=_sample_sensor_payload("P021"),
    )

    response = client.get(
        "/api/sensor-data?patient_id=P020"
    )

    assert response.status_code == 200

    records = response.json()

    assert len(records) == 1
    assert records[0]["patient_id"] == "P020"


def test_limit_parameter_works(client: TestClient) -> None:
    """Test 11: Limit parameter works."""
    _create_demo_patient(client, "P030")

    for minute in range(5):
        timestamp = f"2026-08-16T12:0{minute}:00Z"

        client.post(
            "/api/sensor-data",
            json=_sample_sensor_payload(
                "P030",
                timestamp,
            ),
        )

    response = client.get(
        "/api/sensor-data?patient_id=P030&limit=2"
    )

    assert response.status_code == 200
    assert len(response.json()) == 2


def test_time_filtering_works(client: TestClient) -> None:
    """Test 12: Time filtering works."""
    _create_demo_patient(client, "P040")

    timestamps = [
        "2026-08-16T10:00:00Z",
        "2026-08-16T11:00:00Z",
        "2026-08-16T12:00:00Z",
    ]

    for timestamp in timestamps:
        client.post(
            "/api/sensor-data",
            json=_sample_sensor_payload(
                "P040",
                timestamp,
            ),
        )

    start = "2026-08-16T10:30:00Z"
    end = "2026-08-16T11:30:00Z"

    response = client.get(
        f"/api/sensor-data"
        f"?patient_id=P040"
        f"&start_time={start}"
        f"&end_time={end}"
    )

    assert response.status_code == 200

    records = response.json()

    assert len(records) == 1
    assert records[0]["timestamp"].startswith(
        "2026-08-16T11:00:00"
    )