"""Persistence and query operations for multiclass predictions."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Select, select
from sqlalchemy.orm import Session

from app.database.models import MulticlassPredictionResult
from app.database.schemas import MulticlassPredictionCreate
from app.services.exceptions import PatientNotFoundError
from app.services.patient_service import patient_exists


def create_multiclass_prediction_result(
    db: Session,
    payload: MulticlassPredictionCreate,
) -> MulticlassPredictionResult:
    """Save a multiclass prediction for an existing patient."""

    if not patient_exists(db, payload.patient_id):
        raise PatientNotFoundError(
            f"Patient '{payload.patient_id}' not found"
        )

    result = MulticlassPredictionResult(
        patient_id=payload.patient_id,
        predicted_label=payload.predicted_label,
        predicted_condition=payload.predicted_condition,
        class_probabilities=payload.class_probabilities,
        model_name=payload.model_name,
        model_version=payload.model_version,
        window_size=payload.window_size,
        channels=payload.channels,
        sample_rate=payload.sample_rate,
        probabilities_calibrated=payload.probabilities_calibrated,
        research_only=payload.research_only,
    )

    try:
        db.add(result)
        db.commit()
        db.refresh(result)
    except Exception:
        db.rollback()
        raise

    return result


def get_multiclass_prediction_result(
    db: Session,
    prediction_id: int,
) -> MulticlassPredictionResult | None:
    """Retrieve one multiclass prediction by its database ID."""

    return db.get(
        MulticlassPredictionResult,
        prediction_id,
    )


def get_multiclass_prediction_results(
    db: Session,
    *,
    patient_id: str | None = None,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
    limit: int = 100,
) -> list[MulticlassPredictionResult]:
    """Retrieve multiclass prediction history, newest first."""

    if start_time is not None and end_time is not None:
        if start_time > end_time:
            raise ValueError(
                "start_time must not be later than end_time"
            )

    effective_limit = min(max(limit, 1), 500)

    query: Select[tuple[MulticlassPredictionResult]] = select(
        MulticlassPredictionResult
    )

    if patient_id is not None:
        query = query.where(
            MulticlassPredictionResult.patient_id == patient_id
        )

    if start_time is not None:
        query = query.where(
            MulticlassPredictionResult.created_at >= start_time
        )

    if end_time is not None:
        query = query.where(
            MulticlassPredictionResult.created_at <= end_time
        )

    query = (
        query
        .order_by(
            MulticlassPredictionResult.created_at.desc(),
            MulticlassPredictionResult.id.desc(),
        )
        .limit(effective_limit)
    )

    return list(db.scalars(query).all())
