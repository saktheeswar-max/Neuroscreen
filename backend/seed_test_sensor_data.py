"""
Seed synthetic sensor data for NeuroScreen testing.

Adds sensor readings to an existing patient so that
the sensor -> CNN prediction pipeline can be tested.

This is synthetic research/demo data.
"""

from __future__ import annotations

import math
import random
from datetime import datetime, timedelta, timezone

import requests


# ============================================================
# CONFIGURATION
# ============================================================

BASE_URL = "http://127.0.0.1:8000"

PATIENT_ID = "P001"

# P001 already has 101 records.
# We need 411 more to reach 512 total.
NUM_SAMPLES = 411

SAMPLE_INTERVAL_SECONDS = 0.02


# ============================================================
# SENSOR DATA GENERATION
# ============================================================


def generate_sensor_reading(index: int) -> dict:
    """
    Generate one synthetic smartwatch sensor reading.

    Channels used by the CNN:

        accel_x
        accel_y
        accel_z
        gyro_x
        gyro_y
        gyro_z
    """

    t = index * SAMPLE_INTERVAL_SECONDS

    # Small deterministic movement patterns
    # plus a small amount of random noise.

    accel_x = (
        0.05 * math.sin(2 * math.pi * 1.2 * t)
        + random.uniform(-0.01, 0.01)
    )

    accel_y = (
        0.04 * math.sin(2 * math.pi * 0.9 * t)
        + random.uniform(-0.01, 0.01)
    )

    accel_z = (
        0.10 * math.sin(2 * math.pi * 0.7 * t)
        + random.uniform(-0.01, 0.01)
    )

    gyro_x = (
        0.30 * math.sin(2 * math.pi * 1.0 * t)
        + random.uniform(-0.05, 0.05)
    )

    gyro_y = (
        0.25 * math.sin(2 * math.pi * 0.8 * t)
        + random.uniform(-0.05, 0.05)
    )

    gyro_z = (
        0.20 * math.sin(2 * math.pi * 0.6 * t)
        + random.uniform(-0.05, 0.05)
    )

    return {
        "patient_id": PATIENT_ID,
        "timestamp": (
            datetime.now(timezone.utc)
            + timedelta(seconds=index * SAMPLE_INTERVAL_SECONDS)
        ).isoformat(),

        # Required by SensorDataCreate
        "heart_rate": 72.0 + random.uniform(-2.0, 2.0),
        "spo2": 98.0 + random.uniform(-0.5, 0.5),

        # CNN channels
        "accel_x": accel_x,
        "accel_y": accel_y,
        "accel_z": accel_z,
        "gyro_x": gyro_x,
        "gyro_y": gyro_y,
        "gyro_z": gyro_z,
    }


# ============================================================
# UPLOAD
# ============================================================


def upload_sensor_reading(payload: dict) -> None:
    """Upload one sensor reading to the NeuroScreen API."""

    response = requests.post(
        f"{BASE_URL}/api/sensor-data",
        json=payload,
        timeout=10,
    )

    if response.status_code not in (200, 201):
        print("ERROR uploading sensor reading")
        print("Status:", response.status_code)
        print("Response:", response.text)
        response.raise_for_status()


# ============================================================
# MAIN
# ============================================================


def main() -> None:
    """Generate and upload synthetic sensor readings."""

    print("=" * 60)
    print("NeuroScreen Sensor Data Seeder")
    print("=" * 60)

    print(f"Patient: {PATIENT_ID}")
    print(f"Samples to upload: {NUM_SAMPLES}")
    print()

    # Verify API is available.
    try:
        response = requests.get(
            f"{BASE_URL}/health",
            timeout=5,
        )

        if response.status_code != 200:
            print("NeuroScreen API is not healthy.")
            print(response.text)
            return

    except requests.RequestException as exc:
        print("Could not connect to NeuroScreen API.")
        print("Make sure Uvicorn is running.")
        print(exc)
        return

    print("API connection: OK")
    print()

    successful = 0

    for i in range(NUM_SAMPLES):
        payload = generate_sensor_reading(i)

        try:
            upload_sensor_reading(payload)
            successful += 1

        except requests.RequestException as exc:
            print(f"Failed at sample {i + 1}: {exc}")
            break

        # Show progress every 25 records.
        if (
            (i + 1) % 25 == 0
            or i == 0
            or i == NUM_SAMPLES - 1
        ):
            print(
                f"Uploaded {i + 1}/{NUM_SAMPLES}"
            )

    print()
    print("=" * 60)
    print("UPLOAD COMPLETE")
    print("=" * 60)
    print(f"Successfully uploaded: {successful}")
    print(f"Expected upload:       {NUM_SAMPLES}")

    if successful == NUM_SAMPLES:
        print()
        print("SUCCESS: 411 sensor readings added.")
        print("Existing records: 101")
        print("Expected total:    512")
    else:
        print()
        print("WARNING: Not all readings were uploaded.")


if __name__ == "__main__":
    main()