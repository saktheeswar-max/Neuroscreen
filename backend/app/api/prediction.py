"""
NeuroScreen prediction API routes.

Provides CNN-based neurological screening inference
for a single 512-sample smartwatch sensor window.

This endpoint is part of a research/screening prototype
and is NOT a clinically validated diagnostic system.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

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

    probability: float
    predicted_label: int
    predicted_condition: str
    threshold: float
    window_size: int
    channels: int
    channel_names: list[str]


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
    summary="Predict neurological screening result",
)
def predict(request: PredictionRequest) -> PredictionResponse:
    """
    Run the NeuroScreen CNN on one sensor window.
    """

    try:
        result = prediction_service.predict(
            request.sensor_data
        )

        return PredictionResponse(
            **result
        )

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

    except Exception as exc:
        logger.exception(
            "CNN prediction failed."
        )

        raise HTTPException(
            status_code=500,
            detail="CNN prediction failed.",
        ) from exc