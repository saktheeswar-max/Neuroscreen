"""SQLAlchemy ORM models for NeuroScreen."""

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.database import Base


def utcnow() -> datetime:
    """Return the current UTC datetime."""
    return datetime.now(timezone.utc)


class Patient(Base):
    """Demo/research patient record using a synthetic identifier."""

    __tablename__ = "patients"

    patient_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    age: Mapped[int] = mapped_column(Integer, nullable=False)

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
