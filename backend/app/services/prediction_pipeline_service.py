"""
NeuroScreen sensor-to-CNN prediction pipeline.

Builds a 512 x 6 CNN input window from stored sensor
records and runs the existing prediction service.

This is a research/screening prototype and is NOT
a clinically validated diagnostic system.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from app.services.prediction_result_service import (
    create_prediction_result,
)
from app.services.prediction_service import (
    CHANNEL_NAMES,
    NUM_CHANNELS,
    WINDOW_SIZE,
    prediction_service,
)
from app.services.sensor_service import get_sensor_records


class InsufficientSensorDataError(ValueError):
    """Raised when a patient does not have enough sensor samples."""


def build_cnn_sequence(
    sensor_records: list[Any],
) -> np.ndarray:
    """
    Convert stored sensor records into a CNN input sequence.

    Expected output shape:

        (512, 6)

    Channel order:

        Accelerometer_X
        Accelerometer_Y
        Accelerometer_Z
        Gyroscope_X
        Gyroscope_Y
        Gyroscope_Z
    """

    if len(sensor_records) < WINDOW_SIZE:
        raise InsufficientSensorDataError(
            f"Insufficient sensor data. "
            f"At least {WINDOW_SIZE} samples are required, "
            f"but only {len(sensor_records)} were found."
        )

    # Use the most recent 512 chronologically ordered samples.
    records = sensor_records[-WINDOW_SIZE:]

    sequence = np.array(
        [
            [
                record.accel_x,
                record.accel_y,
                record.accel_z,
                record.gyro_x,
                record.gyro_y,
                record.gyro_z,
            ]
            for record in records
        ],
        dtype=np.float32,
    )

    expected_shape = (
        WINDOW_SIZE,
        NUM_CHANNELS,
    )

    if sequence.shape != expected_shape:
        raise ValueError(
            "Invalid CNN sequence shape. "
            f"Expected {expected_shape}, "
            f"got {sequence.shape}."
        )

    if not np.all(np.isfinite(sequence)):
        raise ValueError(
            "Sensor sequence contains NaN or infinite values."
        )

    return sequence


def predict_from_sensor_data(
    db: Session,
    patient_id: str,
) -> dict[str, Any]:
    """
    Build a CNN window from stored sensor data,
    run prediction, and persist the result.
    """

    # --------------------------------------------------------
    # GET SENSOR DATA
    # --------------------------------------------------------

    records = get_sensor_records(
        db,
        patient_id=patient_id,
        limit=WINDOW_SIZE,
    )

    # --------------------------------------------------------
    # BUILD CNN SEQUENCE
    # --------------------------------------------------------

    sequence = build_cnn_sequence(
        records
    )

    # --------------------------------------------------------
    # RUN CNN
    # --------------------------------------------------------

    prediction = prediction_service.predict(
        sequence
    )

    # --------------------------------------------------------
    # CREATE DATABASE PAYLOAD
    # --------------------------------------------------------

    from app.database.schemas import PredictionResultCreate

    prediction_payload = PredictionResultCreate(
        patient_id=patient_id,
        probability=prediction["probability"],
        predicted_label=prediction["predicted_label"],
        predicted_condition=prediction["predicted_condition"],
        threshold=prediction["threshold"],
        window_size=prediction["window_size"],
        channels=prediction["channels"],
    )

    # --------------------------------------------------------
    # SAVE RESULT
    # --------------------------------------------------------

    prediction_result = create_prediction_result(
        db,
        prediction_payload,
    )

    # --------------------------------------------------------
    # RETURN PIPELINE RESULT
    # --------------------------------------------------------

    return {
        "prediction": prediction,
        "prediction_result": prediction_result,
        "samples_used": WINDOW_SIZE,
        "channel_names": CHANNEL_NAMES,
    }