"""Sensor data API routes."""

import logging
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.database.database import get_db
from app.database.schemas import SensorDataCreate, SensorDataResponse
from app.services.exceptions import PatientNotFoundError
from app.services.sensor_service import create_sensor_record, get_sensor_records

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/sensor-data", tags=["sensor-data"])


@router.post("", response_model=SensorDataResponse, status_code=status.HTTP_201_CREATED)
def create_sensor_data_endpoint(
    payload: SensorDataCreate,
    db: Session = Depends(get_db),
) -> SensorDataResponse:
    """Ingest a validated sensor reading for an existing patient."""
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
        logger.exception("Failed to store sensor data for patient %s", payload.patient_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to store sensor data.",
        ) from exc


@router.get("", response_model=list[SensorDataResponse])
def list_sensor_data_endpoint(
    patient_id: str | None = Query(default=None, min_length=1),
    start_time: datetime | None = Query(default=None),
    end_time: datetime | None = Query(default=None),
    limit: int | None = Query(default=None, ge=1),
    db: Session = Depends(get_db),
) -> list[SensorDataResponse]:
    """Retrieve sensor readings with optional filters, ordered chronologically."""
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

    if patient_id is not None:
        patient_id = patient_id.strip()
        if not patient_id:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="patient_id must not be empty",
            )

    records = get_sensor_records(
        db,
        patient_id=patient_id,
        start_time=start_time,
        end_time=end_time,
        limit=limit,
    )
    return [SensorDataResponse.model_validate(record) for record in records]
