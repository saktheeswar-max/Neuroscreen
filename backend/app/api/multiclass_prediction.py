"""Six-class XGBoost research prediction API."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.api.dependencies import ensure_patient_access, get_current_user
from app.database.auth_models import User
from app.database.database import get_db
from app.database.schemas import (
    MulticlassPredictionCreate,
    MulticlassPredictionResponse,
)
from app.services.exceptions import PatientNotFoundError
from app.services.multiclass_prediction_result_service import (
    create_multiclass_prediction_result,
    get_multiclass_prediction_results,
)
from app.services.patient_service import patient_exists
from app.services.sensor_service import get_latest_sensor_window, get_sensor_records
from app.services.stress_sleep_service import evaluate_stress_and_sleep
from app.services.xgboost_prediction_service import (
    CHANNEL_NAMES,
    NUM_CHANNELS,
    SAMPLING_RATE,
    WINDOW_SIZE,
    xgboost_prediction_service,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/prediction/xgboost",
    tags=["Multiclass XGBoost Prediction"],
)


class MulticlassPredictionRequest(BaseModel):
    """Direct prediction request containing one 512 x 6 sensor window."""

    model_config = ConfigDict(extra="forbid")

    patient_id: str = Field(..., min_length=1, max_length=64)
    sensor_data: list[list[float]]


class MulticlassPredictionAPIResponse(MulticlassPredictionResponse):
    """Persisted prediction plus inference details."""

    channel_names: list[str]
    feature_count: int
    window_duration_seconds: float
    diagnostic_disclaimer: str


def _ensure_model_loaded() -> None:
    """Ensure the model is available without crashing the API."""

    if xgboost_prediction_service.is_loaded:
        return

    try:
        xgboost_prediction_service.load_model()
    except Exception as exc:
        logger.exception("XGBoost model is unavailable.")
        raise HTTPException(
            status_code=503,
            detail="XGBoost prediction service is currently unavailable.",
        ) from exc


def _run_and_store_prediction(
    db: Session,
    patient_id: str,
    sensor_data: Any,
) -> MulticlassPredictionAPIResponse:
    """Run inference and persist its validated research result."""

    _ensure_model_loaded()

    try:
        prediction = xgboost_prediction_service.predict(sensor_data)

        payload = MulticlassPredictionCreate(
            patient_id=patient_id,
            predicted_label=prediction["predicted_label"],
            predicted_condition=prediction["predicted_condition"],
            class_probabilities=prediction["class_probabilities"],
            model_name=prediction["model_name"],
            model_version=prediction["model_version"],
            window_size=prediction["window_size"],
            channels=prediction["channels"],
            sample_rate=prediction["sampling_rate_hz"],
            probabilities_calibrated=False,
            research_only=True,
        )

        saved = create_multiclass_prediction_result(db, payload)

        return MulticlassPredictionAPIResponse(
            id=saved.id,
            patient_id=saved.patient_id,
            predicted_label=saved.predicted_label,
            predicted_condition=saved.predicted_condition,
            class_probabilities=saved.class_probabilities,
            model_name=saved.model_name,
            model_version=saved.model_version,
            window_size=saved.window_size,
            channels=saved.channels,
            sample_rate=saved.sample_rate,
            probabilities_calibrated=saved.probabilities_calibrated,
            research_only=saved.research_only,
            created_at=saved.created_at,
            channel_names=prediction["channel_names"],
            feature_count=prediction["feature_count"],
            window_duration_seconds=prediction["window_duration_seconds"],
            diagnostic_disclaimer=prediction["diagnostic_disclaimer"],
        )

    except ValueError as exc:
        logger.warning(
            "Invalid XGBoost prediction input for patient %s: %s",
            patient_id,
            exc,
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    except PatientNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception(
            "XGBoost prediction or persistence failed for patient %s.",
            patient_id,
        )
        raise HTTPException(
            status_code=500,
            detail="XGBoost prediction could not be completed.",
        ) from exc


@router.get(
    "/status",
    summary="Get multiclass XGBoost model status",
)
def xgboost_prediction_status() -> dict[str, object]:
    """Report model availability and expected input configuration."""

    return {
        "service": "NeuroScreen Multiclass XGBoost Prediction",
        "model_loaded": xgboost_prediction_service.is_loaded,
        "window_size": WINDOW_SIZE,
        "channels": NUM_CHANNELS,
        "channel_names": CHANNEL_NAMES,
        "sampling_rate_hz": SAMPLING_RATE,
        "classes": 6,
        "feature_count": 96,
        "probabilities_calibrated": False,
        "research_only": True,
    }


@router.post(
    "/predict",
    response_model=MulticlassPredictionAPIResponse,
    summary="Run and store a six-class XGBoost prediction",
)
def predict_multiclass(
    request: MulticlassPredictionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MulticlassPredictionAPIResponse:
    """Predict from a caller-supplied sensor window."""

    patient_id = request.patient_id.strip()

    if not patient_id:
        raise HTTPException(
            status_code=400,
            detail="patient_id must not be empty.",
        )

    if not patient_exists(db, patient_id):
        raise HTTPException(
            status_code=404,
            detail=f"Patient '{patient_id}' not found",
        )

    ensure_patient_access(patient_id, current_user, db)

    return _run_and_store_prediction(
        db,
        patient_id,
        request.sensor_data,
    )


@router.post(
    "/predict-from-sensors/{patient_id}",
    response_model=MulticlassPredictionAPIResponse,
    summary="Predict from the latest stored sensor readings",
)
def predict_multiclass_from_sensors(
    patient_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MulticlassPredictionAPIResponse:
    """Build the latest valid 512 x 6 window and run XGBoost."""

    cleaned_patient_id = patient_id.strip()

    if not cleaned_patient_id:
        raise HTTPException(
            status_code=400,
            detail="patient_id must not be empty.",
        )

    if not patient_exists(db, cleaned_patient_id):
        raise HTTPException(
            status_code=404,
            detail=f"Patient '{cleaned_patient_id}' not found",
        )

    ensure_patient_access(cleaned_patient_id, current_user, db)

    try:
        sensor_window = get_latest_sensor_window(
            db,
            cleaned_patient_id,
            window_size=WINDOW_SIZE,
            sample_rate=float(SAMPLING_RATE),
        )
    except PatientNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return _run_and_store_prediction(
        db,
        cleaned_patient_id,
        sensor_window,
    )


@router.post(
    "/predict-3class-from-sensors/{patient_id}",
    summary="Run 3-class clinical grouping XGBoost prediction from latest sensors",
)
def predict_3class_from_stored_sensors(
    patient_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Run the improved 3-class XGBoost model (Healthy / PD / Non-PD Movement Disorders)."""
    cleaned_patient_id = patient_id.strip()
    if not cleaned_patient_id:
        raise HTTPException(status_code=400, detail="patient_id must not be empty.")
    if not patient_exists(db, cleaned_patient_id):
        raise HTTPException(status_code=404, detail=f"Patient '{cleaned_patient_id}' not found")

    ensure_patient_access(cleaned_patient_id, current_user, db)
    _ensure_model_loaded()

    try:
        sensor_window = get_latest_sensor_window(
            db,
            cleaned_patient_id,
            window_size=WINDOW_SIZE,
            sample_rate=float(SAMPLING_RATE),
        )
        result = xgboost_prediction_service.predict_3class(sensor_window)
        result["patient_id"] = cleaned_patient_id
        return result
    except PatientNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get(
    "/stress-sleep/{patient_id}",
    summary="Run CNN-LSTM autonomic stress and sleep restfulness screening",
)
def get_stress_sleep_screening(
    patient_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Evaluate 4-class autonomic stress & sleep restfulness from stored sensor readings."""
    cleaned_patient_id = patient_id.strip()
    if not cleaned_patient_id:
        raise HTTPException(status_code=400, detail="patient_id must not be empty.")
    if not patient_exists(db, cleaned_patient_id):
        raise HTTPException(status_code=404, detail=f"Patient '{cleaned_patient_id}' not found")

    ensure_patient_access(cleaned_patient_id, current_user, db)
    readings = get_sensor_records(db, patient_id=cleaned_patient_id, limit=150, latest=True)
    try:
        res = evaluate_stress_and_sleep(readings)
        res["patient_id"] = cleaned_patient_id
        return res
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get(
    "/results/{patient_id}",
    response_model=list[MulticlassPredictionResponse],
    summary="Get a patient's multiclass prediction history",
)
def multiclass_prediction_history(
    patient_id: str,
    current_user: User = Depends(get_current_user),
    start_time: datetime | None = None,
    end_time: datetime | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
) -> list[MulticlassPredictionResponse]:
    """Return stored XGBoost results, newest first."""

    cleaned_patient_id = patient_id.strip()

    if not cleaned_patient_id:
        raise HTTPException(
            status_code=400,
            detail="patient_id must not be empty.",
        )

    if not patient_exists(db, cleaned_patient_id):
        raise HTTPException(
            status_code=404,
            detail=f"Patient '{cleaned_patient_id}' not found",
        )

    ensure_patient_access(cleaned_patient_id, current_user, db)

    try:
        results = get_multiclass_prediction_results(
            db,
            patient_id=cleaned_patient_id,
            start_time=start_time,
            end_time=end_time,
            limit=limit,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return [
        MulticlassPredictionResponse.model_validate(result)
        for result in results
    ]
