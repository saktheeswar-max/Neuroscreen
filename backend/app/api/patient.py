"""Patient API routes with role-based access control."""

import logging

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database.database import get_db
from app.database.models import AlertLevel, ScreeningAlert
from app.database.schemas import (
    GeofenceConfigResponse,
    GeofenceConfigUpdate,
    PatientActionAlertResponse,
    PatientCreate,
    PatientResponse,
    PatientSosRequest,
)
from app.database.auth_models import User
from app.services.notification_service import notify_caregiver
from app.services.exceptions import PatientAlreadyExistsError
from app.services.patient_service import (
    create_patient_for_doctor,
    get_patient,
    list_accessible_patients,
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


@router.get("", response_model=list[PatientResponse])
def list_patients_endpoint(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[PatientResponse]:
    """Return only patients the authenticated doctor or patient may access."""
    patients = list_accessible_patients(db=db, current_user=current_user)
    return [PatientResponse.model_validate(patient) for patient in patients]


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


@router.get("/{patient_id}/geofence", response_model=GeofenceConfigResponse)
def get_geofence_endpoint(
    patient_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> GeofenceConfigResponse:
    """Return the configured home safe-zone geofence for a patient."""
    patient = get_patient(db, patient_id)
    if patient is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient '{patient_id}' not found",
        )
    ensure_patient_access(patient_id=patient_id, current_user=current_user, db=db)
    configured = (
        patient.geofence_lat is not None
        and patient.geofence_lon is not None
        and patient.geofence_radius_m is not None
    )
    return GeofenceConfigResponse(
        patient_id=patient.patient_id,
        configured=configured,
        latitude=patient.geofence_lat,
        longitude=patient.geofence_lon,
        radius_meters=patient.geofence_radius_m,
    )


@router.put("/{patient_id}/geofence", response_model=GeofenceConfigResponse)
def update_geofence_endpoint(
    patient_id: str,
    payload: GeofenceConfigUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_doctor),
) -> GeofenceConfigResponse:
    """Set or update a patient's home safe-zone geofence (doctor only)."""
    patient = get_patient(db, patient_id)
    if patient is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient '{patient_id}' not found",
        )
    ensure_patient_access(patient_id=patient_id, current_user=current_user, db=db)

    patient.geofence_lat = payload.latitude
    patient.geofence_lon = payload.longitude
    patient.geofence_radius_m = payload.radius_meters
    db.commit()
    db.refresh(patient)

    return GeofenceConfigResponse(
        patient_id=patient.patient_id,
        configured=True,
        latitude=patient.geofence_lat,
        longitude=patient.geofence_lon,
        radius_meters=patient.geofence_radius_m,
    )


@router.post("/{patient_id}/medication", response_model=PatientActionAlertResponse, status_code=status.HTTP_201_CREATED)
def log_medication_endpoint(
    patient_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PatientActionAlertResponse:
    """Log a medication intake event from the patient companion app."""
    patient = get_patient(db, patient_id)
    if patient is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient '{patient_id}' not found",
        )
    ensure_patient_access(patient_id=patient_id, current_user=current_user, db=db)

    alert = ScreeningAlert(
        patient_id=patient.patient_id,
        alert_level=AlertLevel.info,
        message=f"Medication intake logged by {patient.patient_id} via NeuroWatch Companion App (ON/OFF tracking).",
    )
    db.add(alert)
    db.commit()
    db.refresh(alert)
    return PatientActionAlertResponse(
        alert_id=alert.id,
        patient_id=alert.patient_id,
        alert_level=alert.alert_level.value,
        message=alert.message,
        created_at=alert.created_at,
    )


@router.post("/{patient_id}/sos", response_model=PatientActionAlertResponse, status_code=status.HTTP_201_CREATED)
def trigger_patient_sos_endpoint(
    patient_id: str,
    payload: PatientSosRequest | None = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PatientActionAlertResponse:
    """Trigger a critical SOS emergency alert from the patient companion app."""
    patient = get_patient(db, patient_id)
    if patient is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient '{patient_id}' not found",
        )
    ensure_patient_access(patient_id=patient_id, current_user=current_user, db=db)

    lat = payload.latitude if payload else None
    lon = payload.longitude if payload else None
    loc_note = (
        f" Phone GPS: ({lat:.5f}, {lon:.5f})."
        if lat is not None and lon is not None
        else " Phone GPS unavailable."
    )
    msg = f"SOS Emergency triggered in NeuroWatch Companion App for patient {patient.patient_id}.{loc_note}"
    alert = ScreeningAlert(
        patient_id=patient.patient_id,
        alert_level=AlertLevel.critical,
        message=msg,
    )
    db.add(alert)
    db.commit()
    db.refresh(alert)
    notify_caregiver("NeuroScreen Companion SOS", msg)
    return PatientActionAlertResponse(
        alert_id=alert.id,
        patient_id=alert.patient_id,
        alert_level=alert.alert_level.value,
        message=alert.message,
        created_at=alert.created_at,
    )
