"""Patient persistence and lookup operations."""

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.database.auth_models import DoctorPatientAssignment, User
from app.database.models import Patient
from app.database.schemas import PatientCreate
from app.services.exceptions import PatientAlreadyExistsError


def patient_exists(db: Session, patient_id: str) -> bool:
    """Return True if a patient with the given ID exists."""
    return db.get(Patient, patient_id) is not None


def create_patient(db: Session, payload: PatientCreate) -> Patient:
    """Create a new patient or raise if the ID already exists."""
    if patient_exists(db, payload.patient_id):
        raise PatientAlreadyExistsError(
            f"Patient '{payload.patient_id}' already exists"
        )

    patient = Patient(
        patient_id=payload.patient_id,
        name=payload.name,
        age=payload.age,
    )

    try:
        db.add(patient)
        db.commit()
        db.refresh(patient)
        return patient
    except IntegrityError:
        db.rollback()
        raise PatientAlreadyExistsError(
            f"Patient '{payload.patient_id}' already exists"
        )


def create_patient_for_doctor(
    db: Session,
    payload: PatientCreate,
    doctor_user_id: int,
) -> Patient:
    """
    Create a patient and assign that patient to the creating doctor.

    Both records are committed in one transaction. If either operation
    fails, the transaction is rolled back.
    """
    if patient_exists(db, payload.patient_id):
        raise PatientAlreadyExistsError(
            f"Patient '{payload.patient_id}' already exists"
        )

    patient = Patient(
        patient_id=payload.patient_id,
        name=payload.name,
        age=payload.age,
    )

    assignment = DoctorPatientAssignment(
        doctor_user_id=doctor_user_id,
        patient_id=payload.patient_id,
    )

    try:
        db.add(patient)
        db.flush()

        db.add(assignment)
        db.commit()
        db.refresh(patient)

        return patient

    except IntegrityError as exc:
        db.rollback()

        if patient_exists(db, payload.patient_id):
            raise PatientAlreadyExistsError(
                f"Patient '{payload.patient_id}' already exists"
            ) from exc

        raise


def get_patient(db: Session, patient_id: str) -> Patient | None:
    """Return a patient by ID, or None if not found."""
    return db.get(Patient, patient_id)


def list_accessible_patients(db: Session, current_user: User) -> list[Patient]:
    """Return only the patient records the authenticated user may access."""
    if current_user.role == "doctor":
        query = (
            select(Patient)
            .join(
                DoctorPatientAssignment,
                DoctorPatientAssignment.patient_id == Patient.patient_id,
            )
            .where(DoctorPatientAssignment.doctor_user_id == current_user.id)
            .order_by(Patient.patient_id.asc())
        )
        return list(db.scalars(query).all())

    if current_user.role == "patient" and current_user.patient_id:
        patient = get_patient(db, current_user.patient_id)
        return [patient] if patient is not None else []

    return []
