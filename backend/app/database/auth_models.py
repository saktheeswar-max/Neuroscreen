"""Authentication and doctor-patient authorization database models."""

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.database.database import Base


def utcnow() -> datetime:
    """Return the current UTC datetime."""
    return datetime.now(timezone.utc)


class User(Base):
    """Login account, separate from patient health records."""

    __tablename__ = "users"

    __table_args__ = (
        Index("ix_users_email", "email", unique=True),
        Index("ix_users_patient_id", "patient_id"),
        Index("ix_users_role", "role"),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    email: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    password_hash: Mapped[str] = mapped_column(
        String(512),
        nullable=False,
    )

    role: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    patient_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("patients.patient_id", ondelete="CASCADE"),
        nullable=True,
    )

    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
    )


class DoctorPatientAssignment(Base):
    """Explicit authorization link between a doctor and a patient."""

    __tablename__ = "doctor_patient_assignments"

    __table_args__ = (
        UniqueConstraint(
            "doctor_user_id",
            "patient_id",
            name="uq_doctor_patient_assignment",
        ),
        Index(
            "ix_doctor_patient_assignments_patient_id",
            "patient_id",
        ),
    )

    doctor_user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        primary_key=True,
    )

    patient_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("patients.patient_id", ondelete="CASCADE"),
        primary_key=True,
    )

    assigned_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
    )
