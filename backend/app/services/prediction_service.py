"""
NeuroScreen CNN prediction service.

Loads the trained 1D CNN and performs inference on
512-sample, 6-channel smartwatch sensor sequences.

This is a research/screening prototype and is NOT
a clinically validated diagnostic system.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from app.core.config import get_settings

logger = logging.getLogger(__name__)


# ============================================================
# MODEL CONFIGURATION
# ============================================================

WINDOW_SIZE = 512
NUM_CHANNELS = 6
CLASSIFICATION_THRESHOLD = 0.70

CHANNEL_NAMES = [
    "Accelerometer_X",
    "Accelerometer_Y",
    "Accelerometer_Z",
    "Gyroscope_X",
    "Gyroscope_Y",
    "Gyroscope_Z",
]


# These values come directly from the PADS training
# normalization_statistics.csv.
NORMALIZATION_MEAN = np.array(
    [
        -0.002181266,
        0.006049686,
        0.0052553103,
        -0.0021254001,
        -0.001444774,
        0.000886225,
    ],
    dtype=np.float32,
)

NORMALIZATION_STD = np.array(
    [
        0.11312505,
        0.1464377,
        0.14908694,
        0.7480558,
        0.7048887,
        0.88078666,
    ],
    dtype=np.float32,
)


class PredictionService:
    """
    Service responsible for NeuroScreen CNN inference.
    """

    def __init__(self) -> None:
        self.model: tf.keras.Model | None = None
        self.model_path: Path | None = None

    # ========================================================
    # MODEL LOADING
    # ========================================================

    def load_model(self) -> None:
        """
        Load the trained CNN model from the configured path.
        """

        settings = get_settings()

        configured_path = settings.model_path.strip()

        if configured_path:
            model_path = Path(configured_path)
        else:
            # Project root:
            # backend/app/services/prediction_service.py
            #
            # parents[0] = services
            # parents[1] = app
            # parents[2] = backend
            # parents[3] = NeuroScreen
            project_root = Path(__file__).resolve().parents[3]

            model_path = (
                project_root
                / "ai"
                / "models"
                / "baseline_cnn.keras"
            )

        if not model_path.exists():
            raise FileNotFoundError(
                f"CNN model was not found: {model_path}"
            )

        logger.info("Loading NeuroScreen CNN model: %s", model_path)

        self.model = tf.keras.models.load_model(model_path)
        self.model_path = model_path

        logger.info(
            "CNN model loaded successfully. Input shape=%s, Output shape=%s",
            self.model.input_shape,
            self.model.output_shape,
        )

        self._validate_model_shape()

    def _validate_model_shape(self) -> None:
        """
        Validate that the loaded model expects the sequence
        shape used during training.
        """

        if self.model is None:
            raise RuntimeError("CNN model has not been loaded.")

        expected_shape = (None, WINDOW_SIZE, NUM_CHANNELS)

        if self.model.input_shape != expected_shape:
            raise ValueError(
                "Unexpected CNN input shape. "
                f"Expected {expected_shape}, "
                f"got {self.model.input_shape}."
            )

        output_shape = self.model.output_shape

        if output_shape != (None, 1):
            raise ValueError(
                "Unexpected CNN output shape. "
                f"Expected (None, 1), got {output_shape}."
            )

    # ========================================================
    # SERVICE STATUS
    # ========================================================

    @property
    def is_loaded(self) -> bool:
        """Return True if the CNN model is loaded."""

        return self.model is not None

    # ========================================================
    # INPUT VALIDATION
    # ========================================================

    @staticmethod
    def validate_sequence(sequence: Any) -> np.ndarray:
        """
        Convert and validate a sensor sequence.

        Expected shape:

            (512, 6)

        Channel order:

            Accelerometer_X
            Accelerometer_Y
            Accelerometer_Z
            Gyroscope_X
            Gyroscope_Y
            Gyroscope_Z
        """

        try:
            array = np.asarray(sequence, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Sensor sequence must contain numeric values."
            ) from exc

        if array.shape != (WINDOW_SIZE, NUM_CHANNELS):
            raise ValueError(
                "Invalid sensor sequence shape. "
                f"Expected ({WINDOW_SIZE}, {NUM_CHANNELS}), "
                f"got {array.shape}."
            )

        if not np.all(np.isfinite(array)):
            raise ValueError(
                "Sensor sequence contains NaN or infinite values."
            )

        return array

    # ========================================================
    # NORMALIZATION
    # ========================================================

    @staticmethod
    def normalize_sequence(sequence: np.ndarray) -> np.ndarray:
        """
        Normalize the sensor sequence using the exact
        training-set statistics.
        """

        sequence = PredictionService.validate_sequence(sequence)

        normalized = (
            sequence - NORMALIZATION_MEAN
        ) / NORMALIZATION_STD

        if not np.all(np.isfinite(normalized)):
            raise ValueError(
                "Normalization produced NaN or infinite values."
            )

        return normalized.astype(np.float32)

    # ========================================================
    # PREDICTION
    # ========================================================

    def predict(self, sequence: Any) -> dict[str, Any]:
        """
        Run CNN prediction for one 512x6 sensor sequence.

        Returns:
            probability:
                Probability of Parkinson's class.

            predicted_label:
                0 = Healthy
                1 = Parkinson's

            predicted_condition:
                Human-readable prediction.

            threshold:
                Classification threshold used by the system.
        """

        if self.model is None:
            self.load_model()

        if self.model is None:
            raise RuntimeError("CNN model could not be loaded.")

        normalized = self.normalize_sequence(sequence)

        # Add batch dimension:
        #
        # (512, 6)
        #     ↓
        # (1, 512, 6)
        batch = np.expand_dims(normalized, axis=0)

        prediction = self.model.predict(
            batch,
            verbose=0,
        )

        probability = float(prediction[0][0])

        if not np.isfinite(probability):
            raise RuntimeError(
                "CNN model returned a non-finite probability."
            )

        # Keep probability safely within [0, 1].
        probability = float(
            np.clip(probability, 0.0, 1.0)
        )

        predicted_label = int(
            probability >= CLASSIFICATION_THRESHOLD
        )

        predicted_condition = (
            "Parkinson's"
            if predicted_label == 1
            else "Healthy"
        )

        return {
            "probability": probability,
            "predicted_label": predicted_label,
            "predicted_condition": predicted_condition,
            "threshold": CLASSIFICATION_THRESHOLD,
            "window_size": WINDOW_SIZE,
            "channels": NUM_CHANNELS,
            "channel_names": CHANNEL_NAMES,
        }


# ============================================================
# SINGLETON SERVICE
# ============================================================

prediction_service = PredictionService()