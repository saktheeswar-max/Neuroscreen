"""Patient API routes with role-based access control."""

import logging

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database.database import get_db
from app.database.schemas import PatientCreate, PatientResponse
from app.database.auth_models import User
from app.services.exceptions import PatientAlreadyExistsError
from app.services.patient_service import (
    create_patient_for_doctor,
    get_patient,
)
from app.api.dependencies import (
    ensure_patient_access,
    get_current_user,
    require_doctor,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/patients", tags=["patients"])


@router.post(
    "",
    response_model=PatientResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_patient_endpoint(
    payload: PatientCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_doctor),
) -> PatientResponse:
    """Create a patient and assign the record to the authenticated doctor."""

    try:
        patient = create_patient_for_doctor(
            db=db,
            payload=payload,
            doctor_user_id=current_user.id,
        )

        logger.info(
            "Doctor %s created patient %s",
            current_user.id,
            patient.patient_id,
        )

        return PatientResponse.model_validate(patient)

    except PatientAlreadyExistsError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        db.rollback()
        logger.exception(
            "Failed to create patient %s",
            payload.patient_id,
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create patient.",
        ) from exc


@router.get("/{patient_id}", response_model=PatientResponse)
def get_patient_endpoint(
    patient_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PatientResponse:
    """Retrieve a patient only if the authenticated user is authorized."""

    patient = get_patient(db, patient_id)

    if patient is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient '{patient_id}' not found",
        )

    ensure_patient_access(
        patient_id=patient_id,
        current_user=current_user,
        db=db,
    )

    return PatientResponse.model_validate(patient)
