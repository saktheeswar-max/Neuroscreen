#!/usr/bin/env python3
"""
Generate SYNTHETIC / DEMO sensor data for NeuroScreen software testing.

Synthetic data is generated only for software development and testing.
It must not be used for clinical conclusions or medical claims.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

# Allow imports from backend application modules.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

DEFAULT_DB_PATH = BACKEND_ROOT / "neuroscreen.db"
os.environ.setdefault("DATABASE_URL", f"sqlite:///{DEFAULT_DB_PATH.as_posix()}")

from app.core.config import get_settings  # noqa: E402

get_settings.cache_clear()
from app.database.database import SessionLocal, init_db  # noqa: E402
from app.database.schemas import PatientCreate, SensorDataCreate  # noqa: E402
from app.services.exceptions import PatientAlreadyExistsError  # noqa: E402
from app.services.patient_service import create_patient, patient_exists  # noqa: E402
from app.services.sensor_service import create_sensor_record  # noqa: E402


def ensure_demo_patient(db, patient_id: str, name: str, age: int) -> None:
    """Create the demo patient if it does not already exist."""
    if patient_exists(db, patient_id):
        return

    try:
        create_patient(
            db,
            PatientCreate(patient_id=patient_id, name=name, age=age),
        )
    except PatientAlreadyExistsError:
        pass


def generate_readings(
    patient_id: str,
    samples: int,
    interval_seconds: float,
    seed: int | None,
) -> list[SensorDataCreate]:
    """Generate synthetic sensor readings with simple bounded random values."""
    rng = np.random.default_rng(seed)
    start_time = datetime.now(timezone.utc) - timedelta(seconds=interval_seconds * samples)
    readings: list[SensorDataCreate] = []

    for index in range(samples):
        timestamp = start_time + timedelta(seconds=interval_seconds * index)
        accel = rng.normal(loc=[0.0, 0.0, 9.81], scale=[0.05, 0.05, 0.05])
        gyro = rng.normal(loc=0.0, scale=0.03, size=3)

        readings.append(
            SensorDataCreate(
                patient_id=patient_id,
                timestamp=timestamp,
                heart_rate=float(rng.uniform(65, 95)),
                spo2=float(rng.uniform(95, 99)),
                accel_x=float(accel[0]),
                accel_y=float(accel[1]),
                accel_z=float(accel[2]),
                gyro_x=float(gyro[0]),
                gyro_y=float(gyro[1]),
                gyro_z=float(gyro[2]),
            )
        )

    return readings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate SYNTHETIC / DEMO sensor data for NeuroScreen software testing. "
            "Not clinical data."
        )
    )
    parser.add_argument("--samples", type=int, default=100, help="Number of readings")
    parser.add_argument("--patient", type=str, default="P001", help="Synthetic patient ID")
    parser.add_argument(
        "--name",
        type=str,
        default="Demo Patient",
        help="Demo patient name (created if missing)",
    )
    parser.add_argument("--age", type=int, default=25, help="Demo patient age")
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Seconds between synthetic timestamps",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.samples < 1:
        print("samples must be >= 1", file=sys.stderr)
        return 1

    settings = get_settings()
    init_db()

    db = SessionLocal()
    try:
        ensure_demo_patient(db, args.patient, args.name, args.age)
        readings = generate_readings(
            patient_id=args.patient,
            samples=args.samples,
            interval_seconds=args.interval,
            seed=args.seed,
        )
        for reading in readings:
            create_sensor_record(db, reading)
    finally:
        db.close()

    db_name = Path(settings.database_url.replace("sqlite:///", "")).name
    print("Synthetic data generation completed.\n")
    print(f"Patient: {args.patient}")
    print(f"Samples: {args.samples}")
    print(f"Database: {db_name}\n")
    print("WARNING:")
    print("Synthetic/demo data only.")
    print("Not clinical data.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
