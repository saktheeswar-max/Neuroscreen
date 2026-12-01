"""SQLAlchemy ORM models for NeuroScreen."""

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.database import Base

import enum


class AlertLevel(str, enum.Enum):
    """Severity levels for automated screening alerts."""

    info = "info"
    warning = "warning"
    alert = "alert"
    critical = "critical"


def utcnow() -> datetime:
    """Return the current UTC datetime."""
    return datetime.now(timezone.utc)


class Patient(Base):
    """Demo/research patient record using a synthetic identifier."""

    __tablename__ = "patients"

    patient_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    age: Mapped[int] = mapped_column(Integer, nullable=False)
    geofence_lat: Mapped[float | None] = mapped_column(Float, nullable=True)
    geofence_lon: Mapped[float | None] = mapped_column(Float, nullable=True)
    geofence_radius_m: Mapped[float | None] = mapped_column(Float, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
    )

    sensor_readings: Mapped[list["SensorData"]] = relationship(
        back_populates="patient",
        cascade="all, delete-orphan",
    )

    prediction_results: Mapped[list["PredictionResult"]] = relationship(
        back_populates="patient",
        cascade="all, delete-orphan",
    )

    multiclass_prediction_results: Mapped[
        list["MulticlassPredictionResult"]
    ] = relationship(
        back_populates="patient",
        cascade="all, delete-orphan",
    )

    inference_job: Mapped["InferenceJob | None"] = relationship(
        back_populates="patient",
        uselist=False,
        cascade="all, delete-orphan",
    )

    screening_alerts: Mapped[list["ScreeningAlert"]] = relationship(
        back_populates="patient",
        cascade="all, delete-orphan",
    )

    personal_baselines: Mapped[list["PersonalBaseline"]] = relationship(
        back_populates="patient",
        cascade="all, delete-orphan",
    )

    personal_deviation_events: Mapped[list["PersonalDeviationEvent"]] = relationship(
        back_populates="patient",
        cascade="all, delete-orphan",
    )


class SensorData(Base):
    """Single sensor reading from a wearable device."""

    __tablename__ = "sensor_data"

    __table_args__ = (
        Index("ix_sensor_data_patient_id", "patient_id"),
        Index("ix_sensor_data_timestamp", "timestamp"),
        Index("ix_sensor_data_patient_timestamp", "patient_id", "timestamp"),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    patient_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("patients.patient_id", ondelete="CASCADE"),
        nullable=False,
    )

    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    heart_rate: Mapped[float] = mapped_column(Float, nullable=False)
    spo2: Mapped[float] = mapped_column(Float, nullable=False)

    accel_x: Mapped[float] = mapped_column(Float, nullable=False)
    accel_y: Mapped[float] = mapped_column(Float, nullable=False)
    accel_z: Mapped[float] = mapped_column(Float, nullable=False)

    gyro_x: Mapped[float] = mapped_column(Float, nullable=False)
    gyro_y: Mapped[float] = mapped_column(Float, nullable=False)
    gyro_z: Mapped[float] = mapped_column(Float, nullable=False)

    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    event_flag: Mapped[str | None] = mapped_column(String(32), nullable=True)
    step_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    distance_meters: Mapped[float | None] = mapped_column(Float, nullable=True)
    activity_mode: Mapped[str | None] = mapped_column(String(32), nullable=True)
    skin_temp_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    sleep_state: Mapped[str | None] = mapped_column(String(32), nullable=True)
    medication_taken: Mapped[bool | None] = mapped_column(Boolean, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
    )

    patient: Mapped["Patient"] = relationship(
        back_populates="sensor_readings",
    )


class PredictionResult(Base):
    """
    Legacy CNN neurological screening prediction.

    This table is retained for backward compatibility.
    """

    __tablename__ = "prediction_results"

    __table_args__ = (
        Index("ix_prediction_results_patient_id", "patient_id"),
        Index("ix_prediction_results_created_at", "created_at"),
        Index(
            "ix_prediction_results_patient_created_at",
            "patient_id",
            "created_at",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    patient_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("patients.patient_id", ondelete="CASCADE"),
        nullable=False,
    )

    probability: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    predicted_label: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    predicted_condition: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    threshold: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    window_size: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    channels: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
    )

    patient: Mapped["Patient"] = relationship(
        back_populates="prediction_results",
    )


class MulticlassPredictionResult(Base):
    """
    Six-class XGBoost research prediction.

    Stores all class probabilities separately from the legacy
    binary CNN prediction table. These probabilities are model
    outputs and are not calibrated clinical confidence values.
    """

    __tablename__ = "multiclass_prediction_results"

    __table_args__ = (
        Index(
            "ix_multiclass_prediction_patient_id",
            "patient_id",
        ),
        Index(
            "ix_multiclass_prediction_created_at",
            "created_at",
        ),
        Index(
            "ix_multiclass_prediction_patient_created_at",
            "patient_id",
            "created_at",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    patient_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("patients.patient_id", ondelete="CASCADE"),
        nullable=False,
    )

    predicted_label: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    predicted_condition: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    class_probabilities: Mapped[dict[str, float]] = mapped_column(
        JSON,
        nullable=False,
    )

    model_name: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
    )

    model_version: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
    )

    window_size: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    channels: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    sample_rate: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    probabilities_calibrated: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
    )

    research_only: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
    )

    patient: Mapped["Patient"] = relationship(
        back_populates="multiclass_prediction_results",
    )


class InferenceJob(Base):
    """
    Tracks automated inference state per patient.

    Records the last sensor sample processed, so the scheduler
    can skip patients whose data has not changed since the last run.
    """

    __tablename__ = "inference_jobs"

    __table_args__ = (
        Index("ix_inference_jobs_patient_id", "patient_id"),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    patient_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("patients.patient_id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )

    last_processed_sensor_id: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    last_cnn_inference_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    last_xgb_inference_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    window_ready: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        onupdate=utcnow,
    )

    patient: Mapped["Patient"] = relationship(back_populates="inference_job")


class ScreeningAlert(Base):
    """
    Automated alert generated from CNN or XGBoost inference results.

    Alerts are research outputs only and must not be interpreted
    as clinical diagnoses.
    """

    __tablename__ = "screening_alerts"

    __table_args__ = (
        Index("ix_screening_alerts_patient_id", "patient_id"),
        Index("ix_screening_alerts_created_at", "created_at"),
        Index(
            "ix_screening_alerts_patient_created_at",
            "patient_id",
            "created_at",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    patient_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("patients.patient_id", ondelete="CASCADE"),
        nullable=False,
    )

    alert_level: Mapped[str] = mapped_column(
        Enum(AlertLevel, name="alertlevel"),
        nullable=False,
    )

    message: Mapped[str] = mapped_column(
        String(512),
        nullable=False,
    )

    # Optional link to the prediction that triggered the alert.
    prediction_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("prediction_results.id", ondelete="SET NULL"),
        nullable=True,
    )

    multiclass_prediction_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("multiclass_prediction_results.id", ondelete="SET NULL"),
        nullable=True,
    )

    acknowledged: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
    )

    patient: Mapped["Patient"] = relationship(back_populates="screening_alerts")


class PersonalBaseline(Base):
    """
    Activity-conditioned personal neurological movement baseline.

    Stores robust per-feature Medians and MADs from verified clean
    512-sample windows, with controlled adaptation to prevent
    gradual deterioration from poisoning the reference profile.
    """

    __tablename__ = "personal_baselines"

    __table_args__ = (
        Index("ix_personal_baselines_patient_id", "patient_id"),
        Index(
            "ix_personal_baselines_patient_activity",
            "patient_id",
            "activity_mode",
            unique=True,
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    patient_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("patients.patient_id", ondelete="CASCADE"),
        nullable=False,
    )
    activity_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="resting")
    sample_windows_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    baseline_locked: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    feature_history: Mapped[list[dict[str, float]]] = mapped_column(JSON, nullable=False, default=list)
    feature_medians: Mapped[dict[str, float]] = mapped_column(JSON, nullable=False, default=dict)
    feature_mads: Mapped[dict[str, float]] = mapped_column(JSON, nullable=False, default=dict)
    consecutive_deviations: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_deviation_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    last_evaluated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )

    patient: Mapped["Patient"] = relationship(back_populates="personal_baselines")


class PersonalDeviationEvent(Base):
    """Logs each personal baseline deviation evaluation for longitudinal review."""

    __tablename__ = "personal_deviation_events"

    __table_args__ = (
        Index("ix_personal_deviation_events_patient_id", "patient_id"),
        Index("ix_personal_deviation_events_created_at", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    patient_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("patients.patient_id", ondelete="CASCADE"),
        nullable=False,
    )
    activity_mode: Mapped[str] = mapped_column(String(32), nullable=False)
    deviation_score: Mapped[float] = mapped_column(Float, nullable=False)
    sqi_score: Mapped[int] = mapped_column(Integer, nullable=False)
    is_anomalous: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    persistent_alert_triggered: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    top_deviating_features: Mapped[list[dict[str, object]]] = mapped_column(
        JSON, nullable=False, default=list
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)

    patient: Mapped["Patient"] = relationship(back_populates="personal_deviation_events")
