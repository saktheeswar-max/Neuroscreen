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

    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    event_flag: str | None = Field(default=None, max_length=32)
    step_count: int | None = Field(default=None, ge=0)
    distance_meters: float | None = Field(default=None, ge=0.0)
    activity_mode: str | None = Field(default=None, max_length=32)
    skin_temp_c: float | None = Field(default=None, ge=25.0, le=45.0)
    sleep_state: str | None = Field(default=None, max_length=32)
    medication_taken: bool | None = None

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

    latitude: float | None = None
    longitude: float | None = None
    event_flag: str | None = None
    step_count: int | None = None
    distance_meters: float | None = None
    activity_mode: str | None = None
    skin_temp_c: float | None = None
    sleep_state: str | None = None
    medication_taken: bool | None = None

    created_at: datetime


# ============================================================
# PREDICTION RESULT SCHEMAS
# ============================================================


class SensorBatchCreate(BaseModel):
    """Payload for ingesting a batch of up to 512 sensor readings."""

    readings: list[SensorDataCreate] = Field(..., min_length=1, max_length=512)


class SensorBatchResponse(BaseModel):
    """Summary returned after storing a batch of sensor readings."""

    inserted_count: int
    patient_ids: list[str]
    latest_timestamp: datetime | None = None


class PatientLocationResponse(BaseModel):
    """Latest known GPS fix and safety event for a patient."""

    patient_id: str
    has_fix: bool
    latitude: float | None = None
    longitude: float | None = None
    event_flag: str | None = None
    timestamp: datetime | None = None
    map_url: str | None = None


class GeofenceConfigUpdate(BaseModel):
    """Payload for configuring a patient's home safe-zone geofence."""

    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    radius_meters: float = Field(..., ge=50.0, le=50000.0)


class GeofenceConfigResponse(BaseModel):
    """Stored home safe-zone geofence configuration."""

    patient_id: str
    configured: bool
    latitude: float | None = None
    longitude: float | None = None
    radius_meters: float | None = None


class PatientSosRequest(BaseModel):
    """Optional phone GPS payload when patient triggers SOS from Companion App."""

    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)


class PatientActionAlertResponse(BaseModel):
    """Response returned after logging medication or SOS from Companion App."""

    alert_id: int
    patient_id: str
    alert_level: str
    message: str
    created_at: datetime


class PersonalBaselineProfileResponse(BaseModel):
    """Activity-conditioned personal baseline profile."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    patient_id: str
    activity_mode: str
    sample_windows_count: int
    baseline_locked: bool
    consecutive_deviations: int
    last_deviation_score: float | None = None
    last_evaluated_at: datetime | None = None
    feature_medians: dict[str, float] = Field(default_factory=dict)


class PersonalDeviationEventResponse(BaseModel):
    """Single personal deviation evaluation event."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    patient_id: str
    activity_mode: str
    deviation_score: float
    sqi_score: int
    is_anomalous: bool
    persistent_alert_triggered: bool
    top_deviating_features: list[dict[str, object]] = Field(default_factory=list)
    created_at: datetime


class PersonalBaselineSummaryResponse(BaseModel):
    """Combined personal baseline profiles and recent deviation events."""

    patient_id: str
    min_windows_required: int
    profiles: list[PersonalBaselineProfileResponse] = Field(default_factory=list)
    recent_events: list[PersonalDeviationEventResponse] = Field(default_factory=list)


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


# ============================================================
# AUTOMATED INFERENCE & ALERTS SCHEMAS
# ============================================================


class InferenceStatusResponse(BaseModel):
    """Window readiness and latest automated inference status."""

    patient_id: str
    window_ready: bool
    reason: str
    samples_count: int
    estimated_hz: float | None = None
    last_processed_sensor_id: int | None = None
    last_cnn_inference_at: datetime | None = None
    last_xgb_inference_at: datetime | None = None
    signal_quality_score: int = 0
    signal_quality_label: str = "Poor"
    signal_quality_issues: list[str] = Field(default_factory=list)
    xai_top_features: list[dict[str, object]] = Field(default_factory=list)
    motor_symptom_profile: dict[str, object] = Field(default_factory=dict)
    multi_condition_indicators: list[dict[str, object]] = Field(default_factory=list)


class ScreeningAlertResponse(BaseModel):
    """Persisted automated screening alert returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    patient_id: str
    alert_level: str
    message: str
    prediction_id: int | None = None
    multiclass_prediction_id: int | None = None
    acknowledged: bool
    created_at: datetime


class InferenceTriggerResponse(BaseModel):
    """Summary returned after an automated or manual inference cycle."""

    patient_id: str
    window_ready: bool
    skipped: bool
    reason: str
    cnn_prediction_id: int | None = None
    xgb_prediction_id: int | None = None
    alerts_generated: list[ScreeningAlertResponse] = Field(default_factory=list)


class AlertAcknowledgeResponse(BaseModel):
    """Response returned after acknowledging a screening alert."""

    id: int
    patient_id: str
    acknowledged: bool
