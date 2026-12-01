"""
Prediction result persistence and query operations.

Stores CNN screening results associated with NeuroScreen patients.

This module handles database persistence only.
CNN inference remains in prediction_service.py.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Select, select
from sqlalchemy.orm import Session

from app.database.models import PredictionResult
from app.database.schemas import PredictionResultCreate
from app.services.exceptions import PatientNotFoundError
from app.services.patient_service import patient_exists


def create_prediction_result(
    db: Session,
    payload: PredictionResultCreate,
) -> PredictionResult:
    """
    Store a CNN prediction result for an existing patient.

    A prediction result represents one 512-sample,
    6-channel sensor window.
    """

    if not patient_exists(db, payload.patient_id):
        raise PatientNotFoundError(
            f"Patient '{payload.patient_id}' not found"
        )

    result = PredictionResult(
        patient_id=payload.patient_id,
        probability=payload.probability,
        predicted_label=payload.predicted_label,
        predicted_condition=payload.predicted_condition,
        threshold=payload.threshold,
        window_size=payload.window_size,
        channels=payload.channels,
    )

    db.add(result)
    db.commit()
    db.refresh(result)

    return result


def get_prediction_result(
    db: Session,
    prediction_id: int,
) -> PredictionResult | None:
    """
    Return one prediction result by its database ID.
    """

    return db.get(
        PredictionResult,
        prediction_id,
    )


def get_prediction_results(
    db: Session,
    *,
    patient_id: str | None = None,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
    limit: int = 100,
) -> list[PredictionResult]:
    """
    Retrieve prediction results.

    Optional filters:

    - patient_id
    - start_time
    - end_time
    - limit

    Results are ordered from newest to oldest.
    """

    if start_time is not None and end_time is not None:
        if start_time > end_time:
            raise ValueError(
                "start_time must not be later than end_time"
            )

    effective_limit = min(
        max(limit, 1),
        500,
    )

    query: Select[tuple[PredictionResult]] = select(
        PredictionResult
    )

    if patient_id is not None:
        query = query.where(
            PredictionResult.patient_id == patient_id
        )

    if start_time is not None:
        query = query.where(
            PredictionResult.created_at >= start_time
        )

    if end_time is not None:
        query = query.where(
            PredictionResult.created_at <= end_time
        )

    query = (
        query
        .order_by(
            PredictionResult.created_at.desc(),
            PredictionResult.id.desc(),
        )
        .limit(effective_limit)
    )

    return list(
        db.scalars(query).all()
    )