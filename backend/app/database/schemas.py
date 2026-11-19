"""Pydantic schemas for API request and response validation."""

from datetime import datetime
from math import isfinite

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from app.core.config import get_settings


# ============================================================
# PATIENT SCHEMAS
# ============================================================


class PatientCreate(BaseModel):
    """Payload for creating a demo patient."""

    patient_id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=255)
    age: int = Field(..., gt=0, lt=150)

    @field_validator("patient_id", "name")
    @classmethod
    def strip_and_validate_non_empty(cls, value: str) -> str:
        cleaned = value.strip()

        if not cleaned:
            raise ValueError("must not be empty")

        return cleaned


class PatientResponse(BaseModel):
    """Patient record returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    patient_id: str
    name: str
    age: int
    created_at: datetime


# ============================================================
# SENSOR DATA SCHEMAS
# ============================================================


def _validate_finite_float(value: float, field_name: str) -> float:
    """Validate that a numeric value is finite."""

    if not isfinite(value):
        raise ValueError(f"{field_name} must be a finite number")

    return value


class SensorDataCreate(BaseModel):
    """Payload for ingesting a single sensor reading."""

    patient_id: str = Field(..., min_length=1, max_length=64)
    timestamp: datetime

    heart_rate: float
    spo2: float

    accel_x: float
    accel_y: float
    accel_z: float

    gyro_x: float
    gyro_y: float
    gyro_z: float

    @field_validator("patient_id")
    @classmethod
    def validate_patient_id(cls, value: str) -> str:
        cleaned = value.strip()

        if not cleaned:
            raise ValueError("patient_id must not be empty")

        return cleaned

    @field_validator(
        "heart_rate",
        "spo2",
        "accel_x",
        "accel_y",
        "accel_z",
        "gyro_x",
        "gyro_y",
        "gyro_z",
    )
    @classmethod
    def validate_finite_numeric(
        cls,
        value: float,
        info: ValidationInfo,
    ) -> float:
        field_name = info.field_name or "value"

        return _validate_finite_float(
            value,
            field_name,
        )

    @field_validator("heart_rate")
    @classmethod
    def validate_heart_rate_range(cls, value: float) -> float:
        settings = get_settings()

        if not (
            settings.sensor_heart_rate_min
            <= value
            <= settings.sensor_heart_rate_max
        ):
            raise ValueError(
                "heart_rate must be within configured technical bounds "
                f"({settings.sensor_heart_rate_min}-"
                f"{settings.sensor_heart_rate_max})"
            )

        return value

    @field_validator("spo2")
    @classmethod
    def validate_spo2_range(cls, value: float) -> float:
        settings = get_settings()

        if not (
            settings.sensor_spo2_min
            <= value
            <= settings.sensor_spo2_max
        ):
            raise ValueError(
                "spo2 must be within configured technical bounds "
                f"({settings.sensor_spo2_min}-"
                f"{settings.sensor_spo2_max})"
            )

        return value


class SensorDataResponse(BaseModel):
    """Stored sensor reading returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    patient_id: str
    timestamp: datetime

    heart_rate: float
    spo2: float

    accel_x: float
    accel_y: float
    accel_z: float

    gyro_x: float
    gyro_y: float
    gyro_z: float

    created_at: datetime


# ============================================================
# PREDICTION RESULT SCHEMAS
# ============================================================


class PredictionResultCreate(BaseModel):
    """
    Payload for storing a CNN prediction result.

    One prediction represents one 512-sample,
    6-channel sensor window.
    """

    patient_id: str = Field(
        ...,
        min_length=1,
        max_length=64,
    )

    probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
    )

    predicted_label: int = Field(
        ...,
        ge=0,
        le=1,
    )

    predicted_condition: str = Field(
        ...,
        min_length=1,
        max_length=64,
    )

    threshold: float = Field(
        ...,
        ge=0.0,
        le=1.0,
    )

    window_size: int = Field(
        ...,
        gt=0,
    )

    channels: int = Field(
        ...,
        gt=0,
    )

    @field_validator("patient_id")
    @classmethod
    def validate_prediction_patient_id(
        cls,
        value: str,
    ) -> str:
        cleaned = value.strip()

        if not cleaned:
            raise ValueError(
                "patient_id must not be empty"
            )

        return cleaned

    @field_validator("probability", "threshold")
    @classmethod
    def validate_prediction_probability(
        cls,
        value: float,
        info: ValidationInfo,
    ) -> float:
        field_name = info.field_name or "value"

        return _validate_finite_float(
            value,
            field_name,
        )

    @field_validator("predicted_condition")
    @classmethod
    def validate_predicted_condition(
        cls,
        value: str,
    ) -> str:
        cleaned = value.strip()

        if not cleaned:
            raise ValueError(
                "predicted_condition must not be empty"
            )

        return cleaned


class PredictionResultResponse(BaseModel):
    """Stored CNN prediction result returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    patient_id: str

    probability: float
    predicted_label: int
    predicted_condition: str

    threshold: float
    window_size: int
    channels: int

    created_at: datetime


# ============================================================
# MULTICLASS XGBOOST PREDICTION SCHEMAS
# ============================================================

MULTICLASS_CLASS_NAMES = {
    0: "Healthy",
    1: "Parkinson's",
    2: "Essential Tremor",
    3: "Atypical Parkinsonism",
    4: "Multiple Sclerosis",
    5: "Other Movement Disorders",
}

MULTICLASS_CLASS_KEYS = set(MULTICLASS_CLASS_NAMES.values())


class MulticlassPredictionCreate(BaseModel):
    """Validated payload for storing a six-class XGBoost prediction."""

    patient_id: str = Field(..., min_length=1, max_length=64)

    predicted_label: int = Field(..., ge=0, le=5)

    predicted_condition: str = Field(
        ...,
        min_length=1,
        max_length=64,
    )

    class_probabilities: dict[str, float]

    model_name: str = Field(..., min_length=1, max_length=128)
    model_version: str = Field(..., min_length=1, max_length=32)

    window_size: int = Field(..., gt=0)
    channels: int = Field(..., gt=0)
    sample_rate: float = Field(..., gt=0)

    probabilities_calibrated: bool = False
    research_only: bool = True

    @field_validator("patient_id")
    @classmethod
    def validate_multiclass_patient_id(cls, value: str) -> str:
        cleaned = value.strip()

        if not cleaned:
            raise ValueError("patient_id must not be empty")

        return cleaned

    @field_validator("predicted_condition")
    @classmethod
    def validate_multiclass_condition(cls, value: str) -> str:
        cleaned = value.strip()

        if cleaned not in MULTICLASS_CLASS_KEYS:
            raise ValueError("Unknown multiclass prediction condition")

        return cleaned

    @field_validator("model_name", "model_version")
    @classmethod
    def validate_model_metadata(cls, value: str) -> str:
        cleaned = value.strip()

        if not cleaned:
            raise ValueError("Model metadata must not be empty")

        return cleaned

    @field_validator("sample_rate")
    @classmethod
    def validate_sample_rate(cls, value: float) -> float:
        return _validate_finite_float(value, "sample_rate")

    @field_validator("class_probabilities")
    @classmethod
    def validate_class_probabilities(
        cls,
        value: dict[str, float],
    ) -> dict[str, float]:

        if set(value.keys()) != MULTICLASS_CLASS_KEYS:
            raise ValueError(
                "class_probabilities must contain exactly the six "
                "configured class names"
            )

        cleaned = {}

        for class_name, probability in value.items():
            finite_probability = _validate_finite_float(
                probability,
                f"class_probabilities[{class_name}]",
            )

            if not 0.0 <= finite_probability <= 1.0:
                raise ValueError(
                    f"Probability for {class_name} must be between 0 and 1"
                )

            cleaned[class_name] = finite_probability

        if abs(sum(cleaned.values()) - 1.0) > 1e-5:
            raise ValueError(
                "Class probabilities must sum to approximately 1.0"
            )

        return cleaned

    @model_validator(mode="after")
    def validate_label_condition_consistency(self):
        expected_condition = MULTICLASS_CLASS_NAMES[self.predicted_label]

        if self.predicted_condition != expected_condition:
            raise ValueError(
                "predicted_condition does not match predicted_label"
            )

        if self.probabilities_calibrated:
            raise ValueError(
                "The current research model has not been calibrated"
            )

        if not self.research_only:
            raise ValueError(
                "The current model must be marked as research_only"
            )

        return self


class MulticlassPredictionResponse(BaseModel):
    """Stored multiclass prediction returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    patient_id: str

    predicted_label: int
    predicted_condition: str
    class_probabilities: dict[str, float]

    model_name: str
    model_version: str

    window_size: int
    channels: int
    sample_rate: float

    probabilities_calibrated: bool
    research_only: bool

    created_at: datetime
