"""
NeuroScreen prediction API routes.

Provides CNN-based neurological screening inference
for a single 512-sample smartwatch sensor window.

This endpoint is part of a research/screening prototype
and is NOT a clinically validated diagnostic system.
"""

from __future__ import annotations

import logging
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.database.database import get_db
from app.database.schemas import (
    PredictionResultCreate,
    PredictionResultResponse,
)
from app.services.exceptions import PatientNotFoundError
from app.services.prediction_result_service import (
    create_prediction_result,
    get_prediction_results,
)
from app.services.prediction_service import (
    CHANNEL_NAMES,
    WINDOW_SIZE,
    prediction_service,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/prediction",
    tags=["Prediction"],
)


# ============================================================
# REQUEST SCHEMA
# ============================================================


class PredictionRequest(BaseModel):
    """
    Request body for CNN prediction.

    sensor_data must contain exactly:

        512 rows × 6 channels

    Channel order:

        Accelerometer_X
        Accelerometer_Y
        Accelerometer_Z
        Gyroscope_X
        Gyroscope_Y
        Gyroscope_Z
    """

    patient_id: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Synthetic patient identifier.",
    )

    sensor_data: list[list[float]] = Field(
        ...,
        description=(
            "512 sensor samples, each containing 6 values in the "
            "order Accelerometer_X, Accelerometer_Y, "
            "Accelerometer_Z, Gyroscope_X, Gyroscope_Y, Gyroscope_Z."
        ),
    )


# ============================================================
# RESPONSE SCHEMA
# ============================================================


class PredictionResponse(BaseModel):
    """
    Response returned by the CNN prediction endpoint.
    """

    id: int
    patient_id: str

    probability: float
    predicted_label: int
    predicted_condition: str

    threshold: float
    window_size: int
    channels: int
    channel_names: list[str]

    created_at: datetime


# ============================================================
# HEALTH / MODEL STATUS
# ============================================================


@router.get(
    "/status",
    summary="Get CNN prediction service status",
)
def prediction_status() -> dict[str, object]:
    """
    Return the current CNN service status.
    """

    return {
        "service": "NeuroScreen CNN Prediction",
        "model_loaded": prediction_service.is_loaded,
        "window_size": WINDOW_SIZE,
        "channels": len(CHANNEL_NAMES),
        "channel_names": CHANNEL_NAMES,
    }


# ============================================================
# PREDICTION ENDPOINT
# ============================================================


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predict and store neurological screening result",
)
def predict(
    request: PredictionRequest,
    db: Session = Depends(get_db),
) -> PredictionResponse:
    """
    Run the NeuroScreen CNN on one sensor window.

    The prediction is associated with the supplied patient
    and persisted in the prediction_results database table.
    """

    try:
        # ----------------------------------------------------
        # RUN CNN INFERENCE
        # ----------------------------------------------------

        result = prediction_service.predict(
            request.sensor_data
        )

        # ----------------------------------------------------
        # PREPARE DATABASE RECORD
        # ----------------------------------------------------

        prediction_payload = PredictionResultCreate(
            patient_id=request.patient_id,
            probability=result["probability"],
            predicted_label=result["predicted_label"],
            predicted_condition=result["predicted_condition"],
            threshold=result["threshold"],
            window_size=result["window_size"],
            channels=result["channels"],
        )

        # ----------------------------------------------------
        # SAVE PREDICTION RESULT
        # ----------------------------------------------------

        saved_result = create_prediction_result(
            db,
            prediction_payload,
        )

        # ----------------------------------------------------
        # RETURN STORED RESULT
        # ----------------------------------------------------

        return PredictionResponse(
            id=saved_result.id,
            patient_id=saved_result.patient_id,
            probability=saved_result.probability,
            predicted_label=saved_result.predicted_label,
            predicted_condition=saved_result.predicted_condition,
            threshold=saved_result.threshold,
            window_size=saved_result.window_size,
            channels=saved_result.channels,
            channel_names=CHANNEL_NAMES,
            created_at=saved_result.created_at,
        )

    except PatientNotFoundError as exc:
        logger.warning(
            "Prediction requested for unknown patient: %s",
            request.patient_id,
        )

        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        logger.warning(
            "Invalid prediction input: %s",
            exc,
        )

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except FileNotFoundError as exc:
        logger.error(
            "CNN model file not found: %s",
            exc,
        )

        raise HTTPException(
            status_code=500,
            detail="CNN model file was not found.",
        ) from exc

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception(
            "CNN prediction failed."
        )

        raise HTTPException(
            status_code=500,
            detail="CNN prediction failed.",
        ) from exc


# ============================================================
# PATIENT PREDICTION HISTORY
# ============================================================


@router.get(
    "/results/{patient_id}",
    response_model=list[PredictionResultResponse],
    summary="Get patient prediction history",
)
def prediction_history(
    patient_id: str,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
    limit: int = 100,
    db: Session = Depends(get_db),
) -> list[PredictionResultResponse]:
    """
    Return stored CNN prediction results for one patient.

    Results are ordered newest first.
    """

    cleaned_patient_id = patient_id.strip()

    if not cleaned_patient_id:
        raise HTTPException(
            status_code=400,
            detail="patient_id must not be empty.",
        )

    try:
        results = get_prediction_results(
            db,
            patient_id=cleaned_patient_id,
            start_time=start_time,
            end_time=end_time,
            limit=limit,
        )

        return [
            PredictionResultResponse.model_validate(
                result
            )
            for result in results
        ]

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc