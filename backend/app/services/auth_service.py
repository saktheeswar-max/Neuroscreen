"""Database-backed authentication and account provisioning service."""

from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.database.auth_models import DoctorPatientAssignment, User
from app.database.models import Patient
from app.core.security import get_password_hash, verify_password


VALID_ROLES = {"doctor", "patient"}


def normalize_email(email: str) -> str:
    """Normalize an email address for consistent account lookup."""

    if not isinstance(email, str):
        raise ValueError("A valid email address is required.")

    normalized = email.strip().lower()

    if (
        not normalized
        or len(normalized) > 255
        or "@" not in normalized
        or normalized.startswith("@")
        or normalized.endswith("@")
    ):
        raise ValueError("A valid email address is required.")

    return normalized


def get_user_by_email(db: Session, email: str) -> User | None:
    """Retrieve a user by normalized email address."""

    normalized_email = normalize_email(email)

    return (
        db.query(User)
        .filter(func.lower(User.email) == normalized_email)
        .first()
    )


def get_user_by_id(db: Session, user_id: int) -> User | None:
    """Retrieve a user by database ID."""

    return db.query(User).filter(User.id == user_id).first()


def authenticate_user(
    db: Session,
    email: str,
    password: str,
) -> User | None:
    """Authenticate an active user using email and password."""

    try:
        user = get_user_by_email(db, email)
    except ValueError:
        return None

    if user is None or not user.is_active:
        return None

    if not verify_password(password, user.password_hash):
        return None

    return user


def create_user(
    db: Session,
    email: str,
    password: str,
    role: str,
    patient_id: str | None = None,
) -> User:
    """Create an account through trusted internal provisioning."""

    normalized_email = normalize_email(email)
    normalized_role = role.strip().lower()

    if normalized_role not in VALID_ROLES:
        raise ValueError("Role must be either 'doctor' or 'patient'.")

    if get_user_by_email(db, normalized_email) is not None:
        raise ValueError("An account with this email already exists.")

    if normalized_role == "doctor" and patient_id is not None:
        raise ValueError("Doctor accounts cannot be linked to a patient record.")

    if normalized_role == "patient":
        if not patient_id or not patient_id.strip():
            raise ValueError("Patient accounts require an existing patient ID.")

        patient_id = patient_id.strip()

        patient = (
            db.query(Patient)
            .filter(Patient.patient_id == patient_id)
            .first()
        )

        if patient is None:
            raise ValueError("The specified patient record does not exist.")

        existing_patient_account = (
            db.query(User)
            .filter(User.patient_id == patient_id)
            .first()
        )

        if existing_patient_account is not None:
            raise ValueError("This patient already has a login account.")

    user = User(
        email=normalized_email,
        password_hash=get_password_hash(password),
        role=normalized_role,
        patient_id=patient_id,
        is_active=True,
    )

    try:
        db.add(user)
        db.commit()
        db.refresh(user)
        return user
    except IntegrityError:
        db.rollback()
        raise ValueError("Account creation failed because of a database conflict.")


def assign_patient_to_doctor(
    db: Session,
    doctor_user_id: int,
    patient_id: str,
) -> DoctorPatientAssignment:
    """Create an explicit doctor-to-patient authorization assignment."""

    doctor = get_user_by_id(db, doctor_user_id)

    if doctor is None or doctor.role != "doctor":
        raise ValueError("A valid doctor account is required.")

    if not doctor.is_active:
        raise ValueError("Inactive doctors cannot receive patient assignments.")

    normalized_patient_id = patient_id.strip()

    if not normalized_patient_id:
        raise ValueError("Patient ID cannot be empty.")

    patient = (
        db.query(Patient)
        .filter(Patient.patient_id == normalized_patient_id)
        .first()
    )

    if patient is None:
        raise ValueError("The specified patient record does not exist.")

    existing_assignment = (
        db.query(DoctorPatientAssignment)
        .filter(
            DoctorPatientAssignment.doctor_user_id == doctor_user_id,
            DoctorPatientAssignment.patient_id == normalized_patient_id,
        )
        .first()
    )

    if existing_assignment is not None:
        return existing_assignment

    assignment = DoctorPatientAssignment(
        doctor_user_id=doctor_user_id,
        patient_id=normalized_patient_id,
    )

    try:
        db.add(assignment)
        db.commit()
        db.refresh(assignment)
        return assignment
    except IntegrityError:
        db.rollback()
        raise ValueError("Patient assignment failed because of a database conflict.")
