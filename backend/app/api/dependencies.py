"""Authentication, device security and role-based authorization dependencies."""

import secrets

from fastapi import Depends, HTTPException, status
from fastapi.security import APIKeyHeader, OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import decode_access_token
from app.database.auth_models import DoctorPatientAssignment, User
from app.database.database import get_db
from app.services.auth_service import get_user_by_id


oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")

device_api_key_header = APIKeyHeader(
    name="X-Device-API-Key",
    auto_error=False,
)


def authentication_error() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate authentication credentials.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_sensor_device(
    api_key: str | None = Depends(device_api_key_header),
) -> None:
    """Authenticate an ESP32 using its dedicated device API key."""

    settings = get_settings()
    configured_key = settings.sensor_device_api_key

    if not configured_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Sensor device authentication is not configured.",
        )

    if (
        not api_key
        or not secrets.compare_digest(api_key, configured_key)
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid sensor device credentials.",
        )


def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: Session = Depends(get_db),
) -> User:
    """Decode the access token and retrieve the active database user."""

    try:
        payload = decode_access_token(token)
        subject = payload.get("sub")

        if not isinstance(subject, str) or not subject.isdigit():
            raise ValueError("Invalid token subject.")

        user_id = int(subject)

        if user_id <= 0:
            raise ValueError("Invalid user ID.")

    except (ValueError, TypeError, OverflowError):
        raise authentication_error()

    user = get_user_by_id(db, user_id)

    if user is None or not user.is_active:
        raise authentication_error()

    return user


def require_doctor(
    current_user: User = Depends(get_current_user),
) -> User:
    """Allow access only to active doctor accounts."""

    if current_user.role != "doctor":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Doctor access is required.",
        )

    return current_user


def require_patient(
    current_user: User = Depends(get_current_user),
) -> User:
    """Allow access only to active patient accounts."""

    if current_user.role != "patient":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Patient access is required.",
        )

    return current_user


def ensure_patient_access(
    patient_id: str,
    current_user: User,
    db: Session,
) -> None:
    """Verify that the current user is authorized for a patient record."""

    cleaned_patient_id = patient_id.strip()

    if not cleaned_patient_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Patient ID cannot be empty.",
        )

    if current_user.role == "patient":
        if current_user.patient_id != cleaned_patient_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You are not authorized to access this patient record.",
            )
        return

    if current_user.role == "doctor":
        assignment = (
            db.query(DoctorPatientAssignment)
            .filter(
                DoctorPatientAssignment.doctor_user_id == current_user.id,
                DoctorPatientAssignment.patient_id == cleaned_patient_id,
            )
            .first()
        )

        if assignment is None:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="This patient is not assigned to your account.",
            )
        return

    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Your account does not have permission to access patient records.",
    )
