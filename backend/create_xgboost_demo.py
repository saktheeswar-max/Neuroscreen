"""Create an isolated 100 Hz synthetic XGBoost demo patient."""

from datetime import datetime, timedelta, timezone

import numpy as np
from sqlalchemy import func

from app.database.database import SessionLocal
from app.database.models import Patient, SensorData
from app.database.auth_models import User, DoctorPatientAssignment


PATIENT_ID = "P002"
PATIENT_NAME = "XGBoost Demo Patient"
PATIENT_AGE = 25
DOCTOR_ID = 1

SAMPLE_COUNT = 512
SAMPLE_RATE = 100
INTERVAL = 1.0 / SAMPLE_RATE
RANDOM_SEED = 42


def main():
    rng = np.random.default_rng(RANDOM_SEED)
    db = SessionLocal()

    try:
        # Refuse to overwrite or append to an existing patient.
        existing = db.get(Patient, PATIENT_ID)

        if existing:
            raise RuntimeError(
                f"{PATIENT_ID} already exists. No data was changed."
            )

        doctor = db.get(User, DOCTOR_ID)

        if (
            doctor is None
            or doctor.role != "doctor"
            or not doctor.is_active
        ):
            raise RuntimeError("Doctor account is missing or inactive.")

        # Build a synthetic 100 Hz recording.
        start = datetime.now(timezone.utc) - timedelta(
            seconds=(SAMPLE_COUNT - 1) * INTERVAL
        )

        records = []

        for i in range(SAMPLE_COUNT):
            t = i * INTERVAL

            # Synthetic movement signals with mild periodic variation.
            accel_x = (
                0.08 * np.sin(2 * np.pi * 3.0 * t)
                + rng.normal(0, 0.015)
            )
            accel_y = (
                0.06 * np.sin(2 * np.pi * 2.0 * t + 0.4)
                + rng.normal(0, 0.015)
            )
            accel_z = (
                9.81
                + 0.05 * np.sin(2 * np.pi * 1.0 * t)
                + rng.normal(0, 0.02)
            )

            gyro_x = (
                0.025 * np.sin(2 * np.pi * 4.0 * t)
                + rng.normal(0, 0.005)
            )
            gyro_y = (
                0.020 * np.sin(2 * np.pi * 3.0 * t + 0.3)
                + rng.normal(0, 0.005)
            )
            gyro_z = (
                0.015 * np.sin(2 * np.pi * 2.0 * t)
                + rng.normal(0, 0.005)
            )

            records.append(
                SensorData(
                    patient_id=PATIENT_ID,
                    timestamp=start + timedelta(seconds=t),
                    heart_rate=float(rng.uniform(68, 82)),
                    spo2=float(rng.uniform(96, 99)),
                    accel_x=float(accel_x),
                    accel_y=float(accel_y),
                    accel_z=float(accel_z),
                    gyro_x=float(gyro_x),
                    gyro_y=float(gyro_y),
                    gyro_z=float(gyro_z),
                )
            )

        # Create patient, assignment, and readings atomically.
        patient = Patient(
            patient_id=PATIENT_ID,
            name=PATIENT_NAME,
            age=PATIENT_AGE,
        )

        assignment = DoctorPatientAssignment(
            doctor_user_id=DOCTOR_ID,
            patient_id=PATIENT_ID,
        )

        db.add(patient)
        db.flush()

        db.add(assignment)
        db.add_all(records)

        db.commit()

        print("\nSynthetic XGBoost demo dataset created.")
        print("Patient:", PATIENT_ID)
        print("Name:", PATIENT_NAME)
        print("Doctor ID:", DOCTOR_ID)
        print("Records inserted:", SAMPLE_COUNT)
        print("Sampling rate:", SAMPLE_RATE, "Hz")
        print("Interval:", INTERVAL, "seconds")
        print("Duration:", (SAMPLE_COUNT - 1) / SAMPLE_RATE, "seconds")
        print("Source: SYNTHETIC DEMO DATA")
        print("Clinical use: NOT VALIDATED")

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


if __name__ == "__main__":
    main()
