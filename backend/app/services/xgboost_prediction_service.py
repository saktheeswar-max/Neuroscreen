
"""
NeuroScreen - Multiclass XGBoost Prediction Service.

Loads the final PADS XGBoost model and performs inference
on 512-sample, 6-channel IMU sensor windows.

Pipeline:
    Raw IMU window (512, 6)
        -> Signal validation
        -> Linear detrending
        -> Welch PSD
        -> 96 frequency-domain features
        -> Feature schema validation
        -> XGBoost multiclass prediction
        -> Six class probabilities

This is a research prototype, not a clinically validated
diagnostic system.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb
from scipy.signal import detrend, welch

from app.core.config import get_settings


logger = logging.getLogger(__name__)


# ============================================================
# MODEL AND SIGNAL CONFIGURATION
# ============================================================

WINDOW_SIZE = 512
NUM_CHANNELS = 6
SAMPLING_RATE = 100

CHANNEL_NAMES = [
    "acc_x",
    "acc_y",
    "acc_z",
    "gyro_x",
    "gyro_y",
    "gyro_z",
]

NUM_CLASSES = 6

CLASS_NAMES = {
    0: "Healthy",
    1: "Parkinson's",
    2: "Essential Tremor",
    3: "Atypical Parkinsonism",
    4: "Multiple Sclerosis",
    5: "Other Movement Disorders",
}

FREQUENCY_BANDS = {
    "very_low": (0.5, 3.0),
    "low": (3.0, 8.0),
    "mid": (8.0, 12.0),
    "high": (12.0, 30.0),
    "very_high": (30.0, 45.0),
}

WELCH_SEGMENT_LENGTH = 256
WELCH_OVERLAP = 128

MIN_ANALYSIS_FREQUENCY = 0.5
MAX_ANALYSIS_FREQUENCY = 45.0

EXPECTED_FEATURE_COUNT = 96


# ============================================================
# MODEL SERVICE
# ============================================================

class XGBoostPredictionService:
    """Loads the XGBoost model and performs multiclass inference."""

    def __init__(self) -> None:
        self.model: xgb.XGBClassifier | None = None

        configured_dir = get_settings().xgboost_model_dir.strip()
        if configured_dir:
            self.model_dir = Path(configured_dir)
        else:
            self.model_dir = (
                Path(__file__).resolve().parents[3]
                / "ai"
                / "models"
                / "multiclass"
                / "final_pads_xgboost_v1"
            )

        self.model_path = self.model_dir / "model.json"
        self.schema_path = self.model_dir / "feature_schema.json"
        self.metadata_path = self.model_dir / "model_metadata.json"

        self.feature_names: list[str] = []
        self.metadata: dict[str, Any] = {}

    # ========================================================
    # MODEL LOADING
    # ========================================================

    def load_model(self) -> None:
        """Load model, schema and metadata exactly once."""

        if self.model is not None:
            return

        required_files = [
            self.model_path,
            self.schema_path,
            self.metadata_path,
        ]

        for path in required_files:
            if not path.is_file():
                raise FileNotFoundError(
                    f"Required XGBoost artifact not found: {path}"
                )

        logger.info("Loading NeuroScreen XGBoost model.")

        try:
            with self.schema_path.open(
                "r",
                encoding="utf-8",
            ) as file:
                schema = json.load(file)

            with self.metadata_path.open(
                "r",
                encoding="utf-8",
            ) as file:
                metadata = json.load(file)

        except (json.JSONDecodeError, OSError) as exc:
            raise ValueError(
                "Unable to read XGBoost model metadata or feature schema."
            ) from exc

        if schema.get("feature_count") != EXPECTED_FEATURE_COUNT:
            raise ValueError(
                "Unexpected feature count in feature schema."
            )

        feature_names = schema.get("features")

        if not isinstance(feature_names, list):
            raise ValueError("Feature schema must contain a feature list.")

        if len(feature_names) != EXPECTED_FEATURE_COUNT:
            raise ValueError(
                f"Expected {EXPECTED_FEATURE_COUNT} features, "
                f"found {len(feature_names)}."
            )

        if len(set(feature_names)) != EXPECTED_FEATURE_COUNT:
            raise ValueError("Duplicate feature names found in schema.")

        if schema.get("feature_dtype") != "float32":
            raise ValueError("Expected float32 feature dtype.")

        dataset = metadata.get("dataset", {})

        if dataset.get("sampling_rate_hz") != SAMPLING_RATE:
            raise ValueError("Model sampling rate does not match service.")

        if dataset.get("window_samples") != WINDOW_SIZE:
            raise ValueError("Model window size does not match service.")

        if dataset.get("channels") != CHANNEL_NAMES:
            raise ValueError("Model channel order does not match service.")

        if metadata.get("classes") != {
            str(index): name
            for index, name in CLASS_NAMES.items()
        }:
            raise ValueError("Model class definitions do not match service.")

        if metadata.get("model_version") != "1.0.0":
            raise ValueError("Unexpected model version.")

        candidate = xgb.XGBClassifier()

        try:
            candidate.load_model(str(self.model_path))
        except Exception as exc:
            raise RuntimeError(
                "Failed to load the XGBoost model."
            ) from exc

        if candidate.n_features_in_ != EXPECTED_FEATURE_COUNT:
            raise ValueError(
                "XGBoost model feature count mismatch. "
                f"Expected {EXPECTED_FEATURE_COUNT}, "
                f"got {candidate.n_features_in_}."
            )

        model_classes = np.asarray(candidate.classes_)

        if not np.array_equal(
            model_classes,
            np.arange(NUM_CLASSES),
        ):
            raise ValueError(
                f"Unexpected XGBoost class labels: {model_classes.tolist()}"
            )

        self.model = candidate
        self.feature_names = feature_names
        self.metadata = metadata

        logger.info(
            "XGBoost model loaded: version=%s, features=%s, classes=%s",
            metadata["model_version"],
            len(feature_names),
            NUM_CLASSES,
        )

    # ========================================================
    # STATUS
    # ========================================================

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    # ========================================================
    # INPUT VALIDATION
    # ========================================================

    @staticmethod
    def validate_sequence(sequence: Any) -> np.ndarray:
        """Validate one raw 512 x 6 sensor window."""

        try:
            array = np.asarray(sequence, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Sensor sequence must contain numeric values."
            ) from exc

        expected_shape = (WINDOW_SIZE, NUM_CHANNELS)

        if array.shape != expected_shape:
            raise ValueError(
                f"Invalid sensor sequence shape. "
                f"Expected {expected_shape}, got {array.shape}."
            )

        if not np.isfinite(array).all():
            raise ValueError(
                "Sensor sequence contains NaN or infinite values."
            )

        return array

    # ========================================================
    # SPECTRAL ENTROPY
    # ========================================================

    @staticmethod
    def calculate_spectral_entropy(psd: np.ndarray) -> float:
        """Calculate normalized spectral entropy."""

        total_power = np.sum(psd)

        if total_power <= 0:
            raise ValueError(
                "Cannot calculate spectral entropy for a zero-power signal."
            )

        probabilities = psd / total_power
        probabilities = probabilities[probabilities > 0]

        if len(probabilities) <= 1:
            return 0.0

        entropy = -np.sum(
            probabilities * np.log2(probabilities)
        )

        return float(
            entropy / np.log2(len(probabilities))
        )

    # ========================================================
    # PER-CHANNEL FREQUENCY FEATURES
    # ========================================================

    @classmethod
    def extract_channel_frequency_features(
        cls,
        signal: np.ndarray,
    ) -> dict[str, float]:
        """
        Extract 16 frequency-domain features from one channel.

        The calculations intentionally match the PADS
        training feature-generation implementation.
        """

        signal = np.asarray(signal, dtype=np.float64)

        if signal.shape != (WINDOW_SIZE,):
            raise ValueError("Invalid individual channel length.")

        if not np.isfinite(signal).all():
            raise ValueError("NaN or Inf detected in sensor signal.")

        signal = detrend(signal, type="linear")

        frequencies, psd = welch(
            signal,
            fs=SAMPLING_RATE,
            window="hann",
            nperseg=WELCH_SEGMENT_LENGTH,
            noverlap=WELCH_OVERLAP,
            detrend="constant",
            scaling="density",
            average="mean",
        )

        valid = (
            (frequencies >= MIN_ANALYSIS_FREQUENCY)
            & (frequencies <= MAX_ANALYSIS_FREQUENCY)
        )

        frequencies = frequencies[valid]
        psd = psd[valid]

        if len(frequencies) < 2:
            raise ValueError("Insufficient frequency bins.")

        total_power = float(
            np.trapezoid(psd, frequencies)
        )

        if not np.isfinite(total_power) or total_power <= 0:
            raise ValueError(
                "Sensor channel has zero or invalid spectral power."
            )

        centroid = float(
            np.sum(frequencies * psd) / np.sum(psd)
        )

        bandwidth = float(
            np.sqrt(
                np.sum(
                    ((frequencies - centroid) ** 2) * psd
                ) / np.sum(psd)
            )
        )

        dominant_index = int(np.argmax(psd))

        dominant_frequency = float(
            frequencies[dominant_index]
        )

        peak_psd = float(
            psd[dominant_index]
        )

        entropy = cls.calculate_spectral_entropy(psd)

        features = {
            "total_spectral_power": total_power,
            "dominant_frequency": dominant_frequency,
            "peak_psd": peak_psd,
            "spectral_centroid": centroid,
            "spectral_bandwidth": bandwidth,
            "spectral_entropy": entropy,
        }

        for band_name, (low, high) in FREQUENCY_BANDS.items():

            band_mask = (
                (frequencies >= low)
                & (frequencies < high)
            )

            band_frequencies = frequencies[band_mask]
            band_psd = psd[band_mask]

            if len(band_frequencies) >= 2:
                band_power = float(
                    np.trapezoid(
                        band_psd,
                        band_frequencies,
                    )
                )
            else:
                band_power = 0.0

            relative_power = band_power / total_power

            features[f"{band_name}_absolute_power"] = band_power
            features[f"{band_name}_relative_power"] = float(
                relative_power
            )

        if not all(np.isfinite(value) for value in features.values()):
            raise ValueError(
                "Frequency feature extraction produced NaN or Inf."
            )

        return features

    # ========================================================
    # WINDOW FEATURE EXTRACTION
    # ========================================================

    @classmethod
    def extract_window_features(
        cls,
        sequence: Any,
    ) -> dict[str, float]:
        """Extract all 96 features in channel-by-channel order."""

        sequence = cls.validate_sequence(sequence)

        result: dict[str, float] = {}

        for channel_index, channel_name in enumerate(CHANNEL_NAMES):

            signal = sequence[:, channel_index]

            channel_features = cls.extract_channel_frequency_features(
                signal
            )

            for feature_name, value in channel_features.items():
                result[f"{channel_name}_{feature_name}"] = value

        if len(result) != EXPECTED_FEATURE_COUNT:
            raise ValueError(
                f"Expected {EXPECTED_FEATURE_COUNT} features, "
                f"generated {len(result)}."
            )

        return result

    # ========================================================
    # FEATURE SCHEMA VALIDATION
    # ========================================================

    def build_feature_vector(
        self,
        sequence: Any,
    ) -> np.ndarray:
        """Build one float32 feature vector in saved schema order."""

        if not self.feature_names:
            raise RuntimeError(
                "Feature schema has not been loaded."
            )

        extracted = self.extract_window_features(sequence)

        if set(extracted) != set(self.feature_names):
            missing = set(self.feature_names) - set(extracted)
            unexpected = set(extracted) - set(self.feature_names)

            raise ValueError(
                "Extracted features do not match model schema. "
                f"Missing={sorted(missing)}, "
                f"Unexpected={sorted(unexpected)}."
            )

        vector = np.asarray(
            [extracted[name] for name in self.feature_names],
            dtype=np.float32,
        )

        if vector.shape != (EXPECTED_FEATURE_COUNT,):
            raise ValueError("Invalid feature vector shape.")

        if not np.isfinite(vector).all():
            raise ValueError(
                "Feature vector contains NaN or infinite values."
            )

        return vector

    # ========================================================
    # PREDICTION
    # ========================================================

    def predict(self, sequence: Any) -> dict[str, Any]:
        """Predict one sensor window across six movement classes."""

        if self.model is None:
            self.load_model()

        if self.model is None:
            raise RuntimeError("XGBoost model could not be loaded.")

        feature_vector = self.build_feature_vector(sequence)

        probabilities = self.model.predict_proba(
            feature_vector.reshape(1, -1)
        )[0]

        probabilities = np.asarray(
            probabilities,
            dtype=np.float64,
        )

        if probabilities.shape != (NUM_CLASSES,):
            raise RuntimeError(
                "Unexpected probability output shape: "
                f"{probabilities.shape}."
            )

        if not np.isfinite(probabilities).all():
            raise RuntimeError(
                "Model returned non-finite probabilities."
            )

        if (
            np.any(probabilities < 0)
            or np.any(probabilities > 1)
        ):
            raise RuntimeError(
                "Model returned probabilities outside [0, 1]."
            )

        probability_sum = float(np.sum(probabilities))

        if not np.isclose(probability_sum, 1.0, atol=1e-5):
            raise RuntimeError(
                "Model probabilities do not sum to one."
            )

        predicted_label = int(np.argmax(probabilities))

        probability_by_class = {
            CLASS_NAMES[index]: float(probabilities[index])
            for index in range(NUM_CLASSES)
        }

        return {
            "predicted_label": predicted_label,
            "predicted_condition": CLASS_NAMES[predicted_label],
            "class_probabilities": probability_by_class,
            "window_size": WINDOW_SIZE,
            "channels": NUM_CHANNELS,
            "channel_names": CHANNEL_NAMES.copy(),
            "feature_count": EXPECTED_FEATURE_COUNT,
            "sampling_rate_hz": SAMPLING_RATE,
            "window_duration_seconds": WINDOW_SIZE / SAMPLING_RATE,
            "model_name": self.metadata["model_name"],
            "model_version": self.metadata["model_version"],
            "probabilities_calibrated": False,
            "research_only": True,
            "diagnostic_disclaimer": (
                "Research prototype only. This prediction is not "
                "a clinical diagnosis."
            ),
        }

    def predict_3class(self, sensor_window: Any) -> dict[str, Any]:
        """
        Run 3-class clinical grouping inference:
          0: Healthy | 1: Parkinson's | 2: Non-PD Movement Disorders.
        """
        class_names_3 = [
            "Healthy",
            "Parkinson's",
            "Non-PD Movement Disorders",
        ]
        model_3_path = (
            Path(__file__).resolve().parents[3]
            / "ai"
            / "models"
            / "experiments"
            / "pads_xgboost_3class_v1"
            / "xgboost_3class_model.json"
        )
        if model_3_path.exists():
            if not self.feature_names:
                self.load_model()
            feature_vector = self.build_feature_vector(sensor_window)
            clf3 = xgb.XGBClassifier()
            clf3.load_model(str(model_3_path))
            probs = np.asarray(clf3.predict_proba(feature_vector.reshape(1, -1))[0], dtype=np.float64)
            model_label = "PADS 3-Class XGBoost (v1)"
        else:
            res6 = self.predict(sensor_window)
            p6 = res6["class_probabilities"]
            probs = np.array(
                [
                    p6["Healthy"],
                    p6["Parkinson's"],
                    p6["Essential Tremor"]
                    + p6["Atypical Parkinsonism"]
                    + p6["Multiple Sclerosis"]
                    + p6["Other Movement Disorders"],
                ],
                dtype=np.float64,
            )
            model_label = "PADS 6-to-3 Aggregated XGBoost"

        pred_idx = int(np.argmax(probs))
        return {
            "predicted_label": pred_idx,
            "predicted_condition": class_names_3[pred_idx],
            "class_probabilities": {
                class_names_3[i]: float(probs[i]) for i in range(3)
            },
            "model_name": model_label,
            "cv_macro_f1": 0.5961,
            "cv_accuracy": 0.6480,
            "research_only": True,
        }


# ============================================================
# SINGLETON
# ============================================================

xgboost_prediction_service = XGBoostPredictionService()
