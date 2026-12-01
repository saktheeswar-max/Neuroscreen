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


def compute_motor_symptom_profile(
    records: list[SensorData],
    *,
    sample_rate: float = 100.0,
) -> dict[str, Any]:
    """
    Experimental signal-based separation of 3.5-7.5 Hz rhythmic tremor vs.
    0.5-3.5 Hz irregular dyskinesia-like wrist motion.

    Not a clinical diagnosis; intended as a research indicator.
    """
    if len(records) < 64:
        return {
            "tremor_score": 0.0,
            "dyskinesia_score": 0.0,
            "dominant_motor_pattern": "Insufficient Data",
            "experimental": True,
        }

    accel = np.array([[r.accel_x, r.accel_y, r.accel_z] for r in records], dtype=np.float64)
    gyro = np.array([[r.gyro_x, r.gyro_y, r.gyro_z] for r in records], dtype=np.float64)
    if not (np.all(np.isfinite(accel)) and np.all(np.isfinite(gyro))):
        return {
            "tremor_score": 0.0,
            "dyskinesia_score": 0.0,
            "dominant_motor_pattern": "Invalid Signal",
            "experimental": True,
        }

    accel_det = detrend(accel, axis=0)
    gyro_det = detrend(gyro, axis=0)
    gyro_mag = np.sqrt(np.sum(gyro_det**2, axis=1))
    accel_mag = np.sqrt(np.sum(accel_det**2, axis=1))

    # Overall motion energy gate: if wrist is completely still, both scores are low
    gyro_rms = float(np.sqrt(np.mean(gyro_mag**2)))
    accel_rms = float(np.sqrt(np.mean(accel_mag**2)))
    if gyro_rms < 0.05 and accel_rms < 0.12:
        return {
            "tremor_score": 0.0,
            "dyskinesia_score": 0.0,
            "dominant_motor_pattern": "Low / Normal Motion",
            "experimental": True,
        }

    nperseg = min(256, len(records))
    freqs = None
    psd = None
    for axis in range(3):
        f_ax, p_ax = welch(gyro_det[:, axis], fs=sample_rate, nperseg=nperseg, noverlap=nperseg // 2)
        freqs = f_ax
        psd = p_ax if psd is None else (psd + p_ax)
    tot_mask = (freqs >= 0.5) & (freqs <= 20.0)
    trem_mask = (freqs >= 3.5) & (freqs <= 7.5)
    dysk_mask = (freqs >= 0.5) & (freqs < 3.5)

    tot_p = float(np.trapezoid(psd[tot_mask], freqs[tot_mask])) if np.any(tot_mask) else 0.0
    if tot_p <= 1e-12:
        return {
            "tremor_score": 0.0,
            "dyskinesia_score": 0.0,
            "dominant_motor_pattern": "Low / Normal Motion",
            "experimental": True,
        }

    trem_ratio = float(np.trapezoid(psd[trem_mask], freqs[trem_mask])) / tot_p if np.any(trem_mask) else 0.0
    dysk_ratio = float(np.trapezoid(psd[dysk_mask], freqs[dysk_mask])) / tot_p if np.any(dysk_mask) else 0.0

    # Spectral peak sharpness (rhythmic tremor is narrow-band; dyskinesia is broader/irregular)
    band_psd = psd[tot_mask]
    sharpness = float(np.max(band_psd) / (np.mean(band_psd) + 1e-12)) if len(band_psd) else 1.0
    rhythmic_factor = min(1.0, sharpness / 12.0)

    # Suppress dyskinesia flag if user is actively walking/running
    latest_mode = (records[-1].activity_mode or "resting").strip().lower()
    walking_damp = 0.25 if latest_mode in {"walking", "sport"} else 1.0

    tremor_score = round(min(1.0, trem_ratio * (0.6 + 0.4 * rhythmic_factor)), 3)
    dyskinesia_score = round(min(1.0, dysk_ratio * (1.1 - 0.5 * rhythmic_factor) * walking_damp), 3)

    if tremor_score >= 0.35 and tremor_score >= dyskinesia_score:
        pattern = "Tremor-Dominant (3.5-7.5 Hz)"
    elif dyskinesia_score >= 0.35:
        pattern = "Dyskinesia-Like (0.5-3.5 Hz)"
    else:
        pattern = "Low / Normal Motion"

    return {
        "tremor_score": tremor_score,
        "dyskinesia_score": dyskinesia_score,
        "dominant_motor_pattern": pattern,
        "experimental": True,
    }


def compute_multi_condition_indicators(
    records: list[SensorData],
) -> list[dict[str, Any]]:
    """
    Experimental signal-based screening indicators for 6 additional
    cardiorespiratory, autonomic, sleep, and safety conditions using
    existing IMU, PPG (HR/SpO2), and skin temperature channels.

    Not clinically validated; for research decision-support only.
    """
    if not records:
        return []

    hrs = np.array([float(r.heart_rate) for r in records], dtype=np.float64)
    spo2s = np.array([float(r.spo2) for r in records], dtype=np.float64)
    accel = np.array([[r.accel_x, r.accel_y, r.accel_z] for r in records], dtype=np.float64)
    gyro = np.array([[r.gyro_x, r.gyro_y, r.gyro_z] for r in records], dtype=np.float64)

    hr_mean = float(np.mean(hrs))
    hr_std = float(np.std(hrs))
    hr_span = float(np.max(hrs) - np.min(hrs))
    spo2_min = float(np.min(spo2s))
    accel_mag_max = float(np.max(np.sqrt(np.sum(accel**2, axis=1))))
    gyro_rms = float(np.sqrt(np.mean(detrend(gyro, axis=0) ** 2))) if len(records) >= 8 else 0.0

    latest = records[-1]
    mode = (latest.activity_mode or "resting").strip().lower()
    sleep_state = (latest.sleep_state or "awake").strip().lower()
    temps = [float(r.skin_temp_c) for r in records if r.skin_temp_c is not None]
    temp_max = max(temps) if temps else None
    has_fall = any((r.event_flag or "").strip().lower() == "fall" for r in records)

    # 1. AFib / Irregular Rhythm (resting HR variability / extreme resting rate)
    afib_elevated = mode == "resting" and (hr_std >= 8.0 or hr_mean >= 115.0 or hr_mean <= 45.0)
    afib_watch = mode == "resting" and not afib_elevated and (hr_std >= 4.5 or hr_mean >= 100.0)
    afib_status = "Elevated" if afib_elevated else ("Watch" if afib_watch else "Low")

    # 2. Sleep Apnea / Nocturnal Hypoxia
    apnea_elevated = spo2_min < 90.0
    apnea_watch = not apnea_elevated and spo2_min < 94.0
    apnea_status = "Elevated" if apnea_elevated else ("Watch" if apnea_watch else "Low")

    # 3. Fever / Infection Early Warning
    if temp_max is not None and temp_max >= 38.0 and (mode == "resting" and hr_mean >= 95.0):
        fever_status = "Elevated"
    elif temp_max is not None and temp_max >= 37.5:
        fever_status = "Watch"
    else:
        fever_status = "Low"

    # 4. Nocturnal Restlessness / RBD
    if "sleep" in sleep_state and gyro_rms >= 0.35:
        rbd_status = "Elevated"
    elif "sleep" in sleep_state and gyro_rms >= 0.15:
        rbd_status = "Watch"
    else:
        rbd_status = "Low"

    # 5. Autonomic / HRV Stress
    if mode == "resting" and (hr_mean >= 100.0 or hr_std < 0.35):
        stress_status = "Elevated"
    elif mode == "resting" and hr_mean >= 88.0:
        stress_status = "Watch"
    else:
        stress_status = "Low"

    # 6. Fall & Syncope Risk
    if has_fall or accel_mag_max >= 24.0:
        fall_status = "Elevated"
    elif hr_span >= 25.0 and accel_mag_max >= 16.0:
        fall_status = "Watch"
    else:
        fall_status = "Low"

    return [
        {
            "key": "afib_rhythm",
            "name": "AFib / Irregular Rhythm",
            "status": afib_status,
            "detail": f"Resting HR {hr_mean:.0f} BPM (std {hr_std:.1f})",
        },
        {
            "key": "sleep_apnea",
            "name": "Sleep Apnea / Hypoxia",
            "status": apnea_status,
            "detail": f"Min SpO2 {spo2_min:.1f}%",
        },
        {
            "key": "fever_infection",
            "name": "Fever / Infection Risk",
            "status": fever_status,
            "detail": f"Skin Temp {temp_max:.1f} C" if temp_max is not None else "Temp sensor pending",
        },
        {
            "key": "nocturnal_rbd",
            "name": "Nocturnal Restlessness / RBD",
            "status": rbd_status,
            "detail": f"Sleep: {sleep_state}, Gyro RMS {gyro_rms:.2f}",
        },
        {
            "key": "autonomic_stress",
            "name": "Autonomic / HRV Stress",
            "status": stress_status,
            "detail": f"HR {hr_mean:.0f} BPM, var {hr_std:.1f}",
        },
        {
            "key": "fall_syncope",
            "name": "Fall & Syncope Risk",
            "status": fall_status,
            "detail": f"Peak |a| {accel_mag_max:.1f} m/s2",
        },
    ]
