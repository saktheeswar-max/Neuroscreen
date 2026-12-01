"""
NeuroScreen prediction API routes.

Provides CNN-based neurological screening inference
for smartwatch sensor data.

The API supports:

1. Direct prediction from a supplied 512 x 6 sensor window.
2. Prediction from sensor readings already stored in the database.
3. Patient prediction history.

This endpoint is part of a research/screening prototype
and is NOT a clinically validated diagnostic system.
"""

from __future__ import annotations

import logging
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.dependencies import ensure_patient_access, get_current_user
from app.database.auth_models import User
from app.database.database import get_db
from app.database.schemas import (
    PredictionResultCreate,
    PredictionResultResponse,
)
from app.services.exceptions import PatientNotFoundError
from app.services.patient_service import patient_exists
from app.services.prediction_pipeline_service import (
    InsufficientSensorDataError,
    predict_from_sensor_data,
)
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
    Request body for direct CNN prediction.

    sensor_data must contain exactly:

        512 rows x 6 channels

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


class SensorPipelinePredictionResponse(BaseModel):
    """
    Response returned when prediction is generated directly
    from stored patient sensor readings.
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

    samples_used: int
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
# DIRECT PREDICTION ENDPOINT
# ============================================================


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predict and store neurological screening result",
)
def predict(
    request: PredictionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> PredictionResponse:
    """
    Run the NeuroScreen CNN on one supplied sensor window.

    The prediction is associated with the supplied patient
    and persisted in the prediction_results database table.
    """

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
            patient_id=patient_id,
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
# SENSOR DATABASE -> CNN PIPELINE
# ============================================================


@router.post(
    "/predict-from-sensors/{patient_id}",
    response_model=SensorPipelinePredictionResponse,
    summary="Predict from stored patient sensor data",
)
def predict_from_stored_sensors(
    patient_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SensorPipelinePredictionResponse:
    """
    Build a 512 x 6 CNN window from the patient's stored
    sensor readings and run the NeuroScreen CNN.

    Pipeline:

        database sensor readings
                ↓
        latest 512 samples
                ↓
             6 channels
                ↓
           CNN prediction
                ↓
        save prediction result
    """

    cleaned_patient_id = patient_id.strip()

    if not cleaned_patient_id:
        raise HTTPException(
            status_code=400,
            detail="patient_id must not be empty.",
        )

    # --------------------------------------------------------
    # VERIFY PATIENT
    # --------------------------------------------------------

    if not patient_exists(
        db,
        cleaned_patient_id,
    ):
        raise HTTPException(
            status_code=404,
            detail=f"Patient '{cleaned_patient_id}' not found",
        )

    ensure_patient_access(cleaned_patient_id, current_user, db)

    try:
        # ----------------------------------------------------
        # RUN SENSOR -> CNN PIPELINE
        # ----------------------------------------------------

        pipeline_result = predict_from_sensor_data(
            db,
            cleaned_patient_id,
        )

        prediction = pipeline_result["prediction"]
        saved_result = pipeline_result["prediction_result"]

        # ----------------------------------------------------
        # RETURN RESULT
        # ----------------------------------------------------

        return SensorPipelinePredictionResponse(
            id=saved_result.id,
            patient_id=saved_result.patient_id,
            probability=prediction["probability"],
            predicted_label=prediction["predicted_label"],
            predicted_condition=prediction["predicted_condition"],
            threshold=prediction["threshold"],
            window_size=prediction["window_size"],
            channels=prediction["channels"],
            channel_names=CHANNEL_NAMES,
            samples_used=pipeline_result["samples_used"],
            created_at=saved_result.created_at,
        )

    except InsufficientSensorDataError as exc:
        logger.warning(
            "Insufficient sensor data for patient %s: %s",
            cleaned_patient_id,
            exc,
        )

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        logger.warning(
            "Invalid sensor data for patient %s: %s",
            cleaned_patient_id,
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
            "Sensor-to-CNN prediction failed for patient %s",
            cleaned_patient_id,
        )

        raise HTTPException(
            status_code=500,
            detail="Sensor-to-CNN prediction failed.",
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
    limit: int = Query(default=100, ge=1, le=500),
    current_user: User = Depends(get_current_user),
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

    if not patient_exists(db, cleaned_patient_id):
        raise HTTPException(
            status_code=404,
            detail=f"Patient '{cleaned_patient_id}' not found",
        )

    ensure_patient_access(cleaned_patient_id, current_user, db)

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