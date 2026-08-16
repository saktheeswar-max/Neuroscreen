"""Tests for patient API endpoints."""

from fastapi.testclient import TestClient


def test_create_patient_successfully(client: TestClient) -> None:
    """Test 1: Create patient successfully."""
    response = client.post(
        "/api/patients",
        json={"patient_id": "P001", "name": "Demo Patient", "age": 25},
    )
    assert response.status_code == 201
    payload = response.json()
    assert payload["patient_id"] == "P001"
    assert payload["name"] == "Demo Patient"
    assert payload["age"] == 25
    assert "created_at" in payload


def test_get_existing_patient(client: TestClient) -> None:
    """Test 2: Retrieve existing patient."""
    client.post(
        "/api/patients",
        json={"patient_id": "P002", "name": "Demo Patient Two", "age": 30},
    )
    response = client.get("/api/patients/P002")
    assert response.status_code == 200
    payload = response.json()
    assert payload["patient_id"] == "P002"
    assert payload["name"] == "Demo Patient Two"


def test_get_unknown_patient_returns_404(client: TestClient) -> None:
    """Test 3: Unknown patient returns 404."""
    response = client.get("/api/patients/UNKNOWN")
    assert response.status_code == 404


def test_invalid_patient_data_rejected(client: TestClient) -> None:
    """Test 4: Invalid patient data is rejected."""
    response = client.post(
        "/api/patients",
        json={"patient_id": "", "name": "Invalid", "age": 25},
    )
    assert response.status_code == 422

    response = client.post(
        "/api/patients",
        json={"patient_id": "P003", "name": "Invalid Age", "age": -1},
    )
    assert response.status_code == 422


def test_duplicate_patient_id_returns_409(client: TestClient) -> None:
    """Test 5: Duplicate patient ID is handled correctly."""
    payload = {"patient_id": "P004", "name": "Duplicate Test", "age": 40}
    first = client.post("/api/patients", json=payload)
    assert first.status_code == 201

    second = client.post("/api/patients", json=payload)
    assert second.status_code == 409
