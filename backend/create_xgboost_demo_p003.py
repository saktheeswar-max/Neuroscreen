"""Create an isolated 100 Hz synthetic XGBoost demo patient P003."""

from datetime import datetime, timedelta, timezone

import numpy as np

from app.database.database import SessionLocal
from app.database.models import Patient, SensorData
from app.database.auth_models import User, DoctorPatientAssignment


PATIENT_ID = "P003"
PATIENT_NAME = "XGBoost Demo Patient 2"
PATIENT_AGE = 28
DOCTOR_ID = 1

SAMPLE_COUNT = 512
SAMPLE_RATE = 100
INTERVAL = 1.0 / SAMPLE_RATE

# Different seed from P002 to produce a separate synthetic recording.
RANDOM_SEED = 123


def main():
    rng = np.random.default_rng(RANDOM_SEED)
    db = SessionLocal()

    try:
        # Safety: never overwrite an existing patient.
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
            raise RuntimeError(
                "Doctor account is missing or inactive."
            )

        # Generate a continuous synthetic 100 Hz recording.
        start = datetime.now(timezone.utc) - timedelta(
            seconds=(SAMPLE_COUNT - 1) * INTERVAL
        )

        records = []

        for i in range(SAMPLE_COUNT):
            t = i * INTERVAL

            # Synthetic accelerometer signals.
            accel_x = (
                0.10 * np.sin(2 * np.pi * 2.5 * t + 0.2)
                + 0.025 * np.sin(2 * np.pi * 5.0 * t)
                + rng.normal(0, 0.018)
            )

            accel_y = (
                0.07 * np.sin(2 * np.pi * 3.5 * t + 0.8)
                + 0.02 * np.sin(2 * np.pi * 1.5 * t)
                + rng.normal(0, 0.018)
            )

            accel_z = (
                9.81
                + 0.08 * np.sin(2 * np.pi * 1.2 * t + 0.5)
                + rng.normal(0, 0.025)
            )

            # Synthetic gyroscope signals.
            gyro_x = (
                0.035 * np.sin(2 * np.pi * 3.0 * t)
                + rng.normal(0, 0.007)
            )

            gyro_y = (
                0.025 * np.sin(2 * np.pi * 4.0 * t + 0.6)
                + rng.normal(0, 0.007)
            )

            gyro_z = (
                0.020 * np.sin(2 * np.pi * 2.0 * t + 0.3)
                + rng.normal(0, 0.007)
            )

            records.append(
                SensorData(
                    patient_id=PATIENT_ID,
                    timestamp=start + timedelta(seconds=t),
                    heart_rate=float(rng.uniform(70, 85)),
                    spo2=float(rng.uniform(96, 99)),
                    accel_x=float(accel_x),
                    accel_y=float(accel_y),
                    accel_z=float(accel_z),
                    gyro_x=float(gyro_x),
                    gyro_y=float(gyro_y),
                    gyro_z=float(gyro_z),
                )
            )

        # Create patient, assignment, and records atomically.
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

        print("\n" + "=" * 60)
        print("SYNTHETIC XGBOOST DEMO PATIENT CREATED")
        print("=" * 60)
        print(f"Patient ID:       {PATIENT_ID}")
        print(f"Name:             {PATIENT_NAME}")
        print(f"Age:              {PATIENT_AGE}")
        print(f"Doctor ID:        {DOCTOR_ID}")
        print(f"Records inserted: {SAMPLE_COUNT}")
        print(f"Sampling rate:    {SAMPLE_RATE} Hz")
        print(f"Sample interval:  {INTERVAL} seconds")
        print(
            "Duration:         "
            f"{(SAMPLE_COUNT - 1) / SAMPLE_RATE:.2f} seconds"
        )
        print("Source:           SYNTHETIC DEMO DATA")
        print("Clinical validity: NOT VALIDATED")
        print("=" * 60)

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


if __name__ == "__main__":
    main()