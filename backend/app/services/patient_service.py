"""Patient persistence and lookup operations."""

from sqlalchemy.orm import Session

from app.database.models import Patient
from app.database.schemas import PatientCreate
from app.services.exceptions import PatientAlreadyExistsError


def patient_exists(db: Session, patient_id: str) -> bool:
    """Return True if a patient with the given ID exists."""
    return db.get(Patient, patient_id) is not None


def create_patient(db: Session, payload: PatientCreate) -> Patient:
    """Create a new patient or raise if the ID already exists."""
    if patient_exists(db, payload.patient_id):
        raise PatientAlreadyExistsError(f"Patient '{payload.patient_id}' already exists")

    patient = Patient(
        patient_id=payload.patient_id,
        name=payload.name,
        age=payload.age,
    )
    db.add(patient)
    db.commit()
    db.refresh(patient)
    return patient


def get_patient(db: Session, patient_id: str) -> Patient | None:
    """Return a patient by ID, or None if not found."""
    return db.get(Patient, patient_id)
