"""Patient API routes."""

import logging

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database.database import get_db
from app.database.schemas import PatientCreate, PatientResponse
from app.services.exceptions import PatientAlreadyExistsError
from app.services.patient_service import create_patient, get_patient

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/patients", tags=["patients"])


@router.post("", response_model=PatientResponse, status_code=status.HTTP_201_CREATED)
def create_patient_endpoint(
    payload: PatientCreate,
    db: Session = Depends(get_db),
) -> PatientResponse:
    """Create a demo patient record."""
    try:
        patient = create_patient(db, payload)
        logger.info("Created patient %s", patient.patient_id)
        return PatientResponse.model_validate(patient)
    except PatientAlreadyExistsError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Failed to create patient %s", payload.patient_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create patient.",
        ) from exc


@router.get("/{patient_id}", response_model=PatientResponse)
def get_patient_endpoint(
    patient_id: str,
    db: Session = Depends(get_db),
) -> PatientResponse:
    """Retrieve a patient by synthetic ID."""
    patient = get_patient(db, patient_id)
    if patient is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient '{patient_id}' not found",
        )
    return PatientResponse.model_validate(patient)
