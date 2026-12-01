"""Secure sensor data API routes."""

import logging
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.api.dependencies import (
    ensure_patient_access,
    get_current_user,
    require_sensor_device,
)
from app.core.config import get_settings
from app.database.auth_models import User
from app.database.database import get_db
from app.database.schemas import (
    PatientLocationResponse,
    SensorBatchCreate,
    SensorBatchResponse,
    SensorDataCreate,
    SensorDataResponse,
)
from app.services.exceptions import PatientNotFoundError
from app.services.patient_service import patient_exists
from app.services.sensor_service import (
    create_sensor_batch,
    create_sensor_record,
    get_latest_patient_location,
    get_sensor_records,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/sensor-data", tags=["sensor-data"])


@router.post(
    "",
    response_model=SensorDataResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_sensor_data_endpoint(
    payload: SensorDataCreate,
    db: Session = Depends(get_db),
    _: None = Depends(require_sensor_device),
) -> SensorDataResponse:
    """Ingest a validated sensor reading from an authenticated device."""

    try:
        record = create_sensor_record(db, payload)

        logger.info(
            "Stored sensor record id=%s patient=%s timestamp=%s",
            record.id,
            record.patient_id,
            record.timestamp.isoformat(),
        )

        return SensorDataResponse.model_validate(record)

    except PatientNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception(
            "Failed to store sensor data for patient %s",
            payload.patient_id,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to store sensor data.",
        ) from exc


@router.post(
    "/batch",
    response_model=SensorBatchResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_sensor_batch_endpoint(
    payload: SensorBatchCreate,
    db: Session = Depends(get_db),
    _: None = Depends(require_sensor_device),
) -> SensorBatchResponse:
    """Ingest a batch of up to 512 sensor readings from an authenticated device."""
    try:
        result = create_sensor_batch(db, payload)
        logger.info(
            "Stored sensor batch count=%s patients=%s",
            result["inserted_count"],
            result["patient_ids"],
        )
        return SensorBatchResponse(**result)
    except PatientNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        db.rollback()
        logger.exception("Failed to store sensor batch")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to store sensor batch.",
        ) from exc


@router.get(
    "",
    response_model=list[SensorDataResponse],
)
def list_sensor_data_endpoint(
    patient_id: str = Query(..., min_length=1),
    start_time: datetime | None = Query(default=None),
    end_time: datetime | None = Query(default=None),
    limit: int | None = Query(default=None, ge=1),
    latest: bool = Query(default=False),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[SensorDataResponse]:
    """Retrieve only sensor readings the authenticated user may access."""

    settings = get_settings()

    if limit is not None and limit > settings.sensor_query_max_limit:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"limit must not exceed {settings.sensor_query_max_limit}",
        )

    if start_time is not None and end_time is not None and start_time > end_time:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="start_time must be before or equal to end_time",
        )

    cleaned_patient_id = patient_id.strip()

    if not cleaned_patient_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="patient_id must not be empty",
        )

    if not patient_exists(db, cleaned_patient_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient '{cleaned_patient_id}' not found",
        )

    ensure_patient_access(
        cleaned_patient_id,
        current_user,
        db,
    )

    records = get_sensor_records(
        db,
        patient_id=cleaned_patient_id,
        start_time=start_time,
        end_time=end_time,
        limit=limit,
        latest=latest,
    )

    return [
        SensorDataResponse.model_validate(record)
        for record in records
    ]


@router.get(
    "/location/{patient_id}",
    response_model=PatientLocationResponse,
)
def get_patient_location_endpoint(
    patient_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> PatientLocationResponse:
    """Return the latest recorded GPS coordinates for an authorized patient."""
    cleaned_id = patient_id.strip()
    if not patient_exists(db, cleaned_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient '{cleaned_id}' not found",
        )

    ensure_patient_access(cleaned_id, current_user, db)
    loc = get_latest_patient_location(db, cleaned_id)
    return PatientLocationResponse(**loc)
