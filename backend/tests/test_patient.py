"""Patient API tests covering authentication and authorization."""

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.core.security import create_access_token
from app.database.auth_models import DoctorPatientAssignment
from app.services.auth_service import create_user


def create_doctor_headers(
    db_session: Session,
    email: str = "doctor@example.com",
) -> dict[str, str]:
    doctor = create_user(
        db=db_session,
        email=email,
        password="TestDoctorPassword123!",
        role="doctor",
    )
    token = create_access_token(subject=str(doctor.id))
    return {"Authorization": f"Bearer {token}"}


def create_patient_headers(
    db_session: Session,
    patient_id: str,
) -> dict[str, str]:
    patient = create_user(
        db=db_session,
        email=f"{patient_id.lower()}@example.com",
        password="TestPatientPassword123!",
        role="patient",
        patient_id=patient_id,
    )
    token = create_access_token(subject=str(patient.id))
    return {"Authorization": f"Bearer {token}"}


def create_patient_record(
    client: TestClient,
    headers: dict[str, str],
    patient_id: str,
) -> None:
    response = client.post(
        "/api/patients",
        json={
            "patient_id": patient_id,
            "name": f"Patient {patient_id}",
            "age": 30,
        },
        headers=headers,
    )
    assert response.status_code == 201, response.text


def test_create_patient_successfully(client, db_session):
    headers = create_doctor_headers(db_session)

    response = client.post(
        "/api/patients",
        json={"patient_id": "P001", "name": "Demo Patient", "age": 25},
        headers=headers,
    )

    assert response.status_code == 201
    assert response.json()["patient_id"] == "P001"

    assignment = (
        db_session.query(DoctorPatientAssignment)
        .filter_by(patient_id="P001")
        .first()
    )
    assert assignment is not None


def test_create_patient_requires_authentication(client):
    response = client.post(
        "/api/patients",
        json={"patient_id": "P002", "name": "Demo Patient", "age": 30},
    )
    assert response.status_code == 401


def test_patient_cannot_create_patient(client, db_session):
    doctor_headers = create_doctor_headers(db_session)
    create_patient_record(client, doctor_headers, "P003")

    patient_headers = create_patient_headers(db_session, "P003")

    response = client.post(
        "/api/patients",
        json={"patient_id": "P004", "name": "Another Patient", "age": 25},
        headers=patient_headers,
    )
    assert response.status_code == 403


def test_assigned_doctor_can_get_patient(client, db_session):
    headers = create_doctor_headers(db_session)
    create_patient_record(client, headers, "P005")

    response = client.get("/api/patients/P005", headers=headers)

    assert response.status_code == 200
    assert response.json()["patient_id"] == "P005"


def test_patient_can_get_own_record(client, db_session):
    doctor_headers = create_doctor_headers(db_session)
    create_patient_record(client, doctor_headers, "P006")

    patient_headers = create_patient_headers(db_session, "P006")

    response = client.get("/api/patients/P006", headers=patient_headers)

    assert response.status_code == 200
    assert response.json()["patient_id"] == "P006"


def test_patient_cannot_get_another_patient_record(client, db_session):
    doctor_headers = create_doctor_headers(db_session)
    create_patient_record(client, doctor_headers, "P007")
    create_patient_record(client, doctor_headers, "P008")

    patient_headers = create_patient_headers(db_session, "P007")

    response = client.get("/api/patients/P008", headers=patient_headers)

    assert response.status_code == 403


def test_unassigned_doctor_cannot_get_patient(client, db_session):
    first_doctor = create_doctor_headers(
        db_session,
        "first-doctor@example.com",
    )
    create_patient_record(client, first_doctor, "P009")

    second_doctor = create_doctor_headers(
        db_session,
        "second-doctor@example.com",
    )

    response = client.get("/api/patients/P009", headers=second_doctor)

    assert response.status_code == 403


def test_get_unknown_patient_returns_404(client, db_session):
    headers = create_doctor_headers(db_session)

    response = client.get("/api/patients/UNKNOWN", headers=headers)

    assert response.status_code == 404


def test_invalid_patient_data_rejected(client, db_session):
    headers = create_doctor_headers(db_session)

    response = client.post(
        "/api/patients",
        json={"patient_id": "", "name": "Invalid", "age": 25},
        headers=headers,
    )
    assert response.status_code == 422

    response = client.post(
        "/api/patients",
        json={"patient_id": "P010", "name": "Invalid Age", "age": -1},
        headers=headers,
    )
    assert response.status_code == 422


def test_duplicate_patient_id_returns_409(client, db_session):
    headers = create_doctor_headers(db_session)

    payload = {
        "patient_id": "P011",
        "name": "Duplicate Test",
        "age": 40,
    }

    first = client.post("/api/patients", json=payload, headers=headers)
    assert first.status_code == 201

    second = client.post("/api/patients", json=payload, headers=headers)
    assert second.status_code == 409
