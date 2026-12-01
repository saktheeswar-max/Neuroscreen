"""Signal Quality Index (SQI) and Explainable AI (XAI) frequency attribution."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import detrend, welch

from app.database.models import SensorData

BANDS = (
    ("very_low", "0.5–3 Hz (Postural/Slow)", 0.5, 3.0),
    ("low", "3–8 Hz (Tremor Band)", 3.0, 8.0),
    ("mid", "8–12 Hz (Physiological)", 8.0, 12.0),
    ("high", "12–30 Hz (High-Freq Motion)", 12.0, 30.0),
)

IMU_CHANNELS = (
    "accel_x",
    "accel_y",
    "accel_z",
    "gyro_x",
    "gyro_y",
    "gyro_z",
)


def compute_signal_quality(records: list[SensorData]) -> dict[str, Any]:
    """Compute a 0-100 Signal Quality Index (SQI) for a sensor window."""
    if not records:
        return {
            "score": 0,
            "label": "Poor",
            "issues": ["No sensor samples available."],
        }

    issues: list[str] = []
    # 1. Window completeness (0..40 pts)
    completeness = min(1.0, len(records) / 512.0)
    score = 40.0 * completeness
    if len(records) < 512:
        issues.append(f"Incomplete window ({len(records)}/512 samples).")

    # 2. Sampling regularity around 100 Hz (0..30 pts)
    if len(records) >= 2:
        intervals = np.array(
            [
                (records[i].timestamp - records[i - 1].timestamp).total_seconds()
                for i in range(1, len(records))
            ],
            dtype=np.float64,
        )
        valid_int = intervals[(intervals >= 0.008) & (intervals <= 0.012)]
        reg_ratio = float(len(valid_int)) / float(len(intervals))
        score += 30.0 * reg_ratio
        if reg_ratio < 0.9:
            issues.append("Irregular sampling intervals detected.")
    else:
        issues.append("Too few samples to verify sampling rate.")

    # 3. IMU dynamic activity / non-flatline check (0..20 pts)
    imu = np.array(
        [[getattr(r, ch) for ch in IMU_CHANNELS] for r in records],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(imu)):
        issues.append("Non-finite IMU values detected.")
    else:
        stds = np.std(imu, axis=0)
        active_axes = int(np.sum(stds > 1e-5))
        score += 20.0 * (active_axes / 6.0)
        if active_axes < 3:
            issues.append("Low/flatline IMU variance across axes.")

    # 4. Vitals plausibility (0..10 pts)
    latest = records[-1]
    if 35.0 <= latest.heart_rate <= 200.0 and 75.0 <= latest.spo2 <= 100.0:
        score += 10.0
    else:
        issues.append("Vitals outside typical wearable range.")

    final_score = int(round(max(0.0, min(100.0, score))))
    if final_score >= 80:
        label = "Good"
    elif final_score >= 50:
        label = "Fair"
    else:
        label = "Poor"

    return {
        "score": final_score,
        "label": label,
        "issues": issues,
    }


def compute_xai_top_features(
    records: list[SensorData],
    *,
    sample_rate: float = 100.0,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Return top-k dominant IMU frequency-band features via Welch PSD."""
    if len(records) < 32:
        return []

    imu = np.array(
        [[getattr(r, ch) for ch in IMU_CHANNELS] for r in records],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(imu)):
        return []

    nperseg = min(256, len(records))
    noverlap = nperseg // 2
    candidates: list[dict[str, Any]] = []

    for idx, ch_name in enumerate(IMU_CHANNELS):
        sig = detrend(imu[:, idx])
        if np.std(sig) < 1e-8:
            continue
        freqs, psd = welch(
            sig,
            fs=sample_rate,
            nperseg=nperseg,
            noverlap=noverlap,
        )
        total_mask = (freqs >= 0.5) & (freqs <= 30.0)
        total_power = float(np.trapezoid(psd[total_mask], freqs[total_mask]))
        if total_power <= 1e-12:
            continue

        for band_key, band_label, f_low, f_high in BANDS:
            mask = (freqs >= f_low) & (freqs < f_high)
            if not np.any(mask):
                continue
            band_power = float(np.trapezoid(psd[mask], freqs[mask]))
            share_pct = (band_power / total_power) * 100.0
            candidates.append(
                {
                    "channel": ch_name,
                    "band": band_key,
                    "description": f"{ch_name} · {band_label}",
                    "share_pct": round(share_pct, 1),
                }
            )

    candidates.sort(key=lambda item: item["share_pct"], reverse=True)
    return candidates[:top_k]
