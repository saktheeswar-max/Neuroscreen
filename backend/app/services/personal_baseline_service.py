"""Personal Neurological Baseline Engine (NeuroSense Core).

Builds activity-conditioned personal movement profiles using robust
Median + Median Absolute Deviation (MAD) statistics over verified
high-SQI 512-sample windows, with:
  - SQI gating (rejects poor-quality windows)
  - Controlled baseline adaptation (never absorbs anomalous windows)
  - Multimodal HR + IMU exertion context damping
  - Multi-session persistent deviation verification before alerting

All outputs are research/screening decision-support only.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import detrend, welch
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.database.models import (
    AlertLevel,
    PersonalBaseline,
    PersonalDeviationEvent,
    ScreeningAlert,
    SensorData,
    utcnow,
)
from app.services.exceptions import PatientNotFoundError
from app.services.patient_service import patient_exists

MAX_HISTORY_WINDOWS = 30
MIN_MAD_EPS = 1e-4


def extract_personal_features(
    records: list[SensorData],
    *,
    sample_rate: float = 100.0,
) -> dict[str, float]:
    """Extract an interpretable 8-feature movement & vitals vector from 512 samples."""
    accel = np.array(
        [[r.accel_x, r.accel_y, r.accel_z] for r in records], dtype=np.float64
    )
    gyro = np.array(
        [[r.gyro_x, r.gyro_y, r.gyro_z] for r in records], dtype=np.float64
    )

    accel_det = detrend(accel, axis=0)
    gyro_det = detrend(gyro, axis=0)

    accel_rms = float(np.sqrt(np.mean(accel_det**2)))
    gyro_rms = float(np.sqrt(np.mean(gyro_det**2)))

    # Smoothness / jerk proxy (first finite difference)
    accel_jerk = float(np.sqrt(np.mean(np.diff(accel_det, axis=0) ** 2)))
    gyro_jerk = float(np.sqrt(np.mean(np.diff(gyro_det, axis=0) ** 2)))

    # Tremor-band (3-8 Hz) relative power on accel & gyro magnitudes
    accel_mag = np.sqrt(np.sum(accel_det**2, axis=1))
    gyro_mag = np.sqrt(np.sum(gyro_det**2, axis=1))
    nperseg = min(256, len(records))
    noverlap = nperseg // 2

    def _band_metrics(sig: np.ndarray) -> tuple[float, float]:
        if np.std(sig) < 1e-8:
            return 0.0, 0.0
        freqs, psd = welch(sig, fs=sample_rate, nperseg=nperseg, noverlap=noverlap)
        tot_mask = (freqs >= 0.5) & (freqs <= 30.0)
        trem_mask = (freqs >= 3.0) & (freqs <= 8.0)
        tot_p = float(np.trapezoid(psd[tot_mask], freqs[tot_mask])) if np.any(tot_mask) else 0.0
        trem_p = float(np.trapezoid(psd[trem_mask], freqs[trem_mask])) if np.any(trem_mask) else 0.0
        ratio = (trem_p / tot_p) if tot_p > 1e-12 else 0.0
        dom_freq = float(freqs[int(np.argmax(psd))]) if len(freqs) else 0.0
        return ratio, dom_freq

    accel_tremor_ratio, dom_freq_hz = _band_metrics(accel_mag)
    gyro_tremor_ratio, _ = _band_metrics(gyro_mag)
    hr_mean = float(np.mean([r.heart_rate for r in records]))

    return {
        "accel_rms": round(accel_rms, 6),
        "gyro_rms": round(gyro_rms, 6),
        "accel_jerk": round(accel_jerk, 6),
        "gyro_jerk": round(gyro_jerk, 6),
        "accel_tremor_ratio": round(accel_tremor_ratio, 6),
        "gyro_tremor_ratio": round(gyro_tremor_ratio, 6),
        "dominant_freq_hz": round(dom_freq_hz, 4),
        "hr_mean": round(hr_mean, 3),
    }


def _recompute_median_mad(
    history: list[dict[str, float]],
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute exact per-feature Median and MAD across clean calibration windows."""
    if not history:
        return {}, {}
    keys = list(history[0].keys())
    medians: dict[str, float] = {}
    mads: dict[str, float] = {}
    for k in keys:
        vals = np.array([float(row[k]) for row in history], dtype=np.float64)
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        medians[k] = round(med, 6)
        # Floor MAD with 5% of median magnitude (or MIN_MAD_EPS) to avoid zero-division
        floor = max(MIN_MAD_EPS, abs(med) * 0.05)
        mads[k] = round(max(mad, floor), 6)
    return medians, mads


def _resolve_activity_mode(records: list[SensorData]) -> str:
    """Resolve the active movement context from the latest sensor samples."""
    for rec in reversed(records):
        if rec.activity_mode and rec.activity_mode.strip():
            return rec.activity_mode.strip().lower()
    return "resting"


def evaluate_personal_baseline(
    db: Session,
    patient_id: str,
    records: list[SensorData],
    sqi: dict[str, Any],
    *,
    sample_rate: float = 100.0,
) -> dict[str, Any]:
    """
    Evaluate a 512-sample window against the patient's activity-conditioned baseline.

    - Enforces SQI >= 80 gate before calibration or deviation scoring.
    - Locks baseline once `baseline_min_windows` clean windows are collected.
    - Prevents baseline poisoning by skipping adaptation on anomalous windows.
    - Requires `baseline_persistence_count` consecutive anomalous windows to alert.
    """
    settings = get_settings()
    cleaned_id = patient_id.strip()
    activity_mode = _resolve_activity_mode(records)

    if len(records) < 512 or int(sqi.get("score", 0)) < 80:
        return {
            "evaluated": False,
            "activity_mode": activity_mode,
            "reason": "Skipped personal baseline update: SQI < 80 or incomplete window.",
            "baseline_locked": False,
            "deviation_score": None,
            "persistent_alert_triggered": False,
        }

    feats = extract_personal_features(records, sample_rate=sample_rate)
    baseline = db.scalar(
        select(PersonalBaseline).where(
            PersonalBaseline.patient_id == cleaned_id,
            PersonalBaseline.activity_mode == activity_mode,
        )
    )
    if baseline is None:
        baseline = PersonalBaseline(
            patient_id=cleaned_id,
            activity_mode=activity_mode,
            sample_windows_count=0,
            baseline_locked=False,
            feature_history=[],
            feature_medians={},
            feature_mads={},
            consecutive_deviations=0,
        )
        db.add(baseline)
        db.flush()

    now = utcnow()
    baseline.last_evaluated_at = now

    # Calibration phase
    if not baseline.baseline_locked:
        history = list(baseline.feature_history or [])
        history.append(feats)
        history = history[-MAX_HISTORY_WINDOWS:]
        medians, mads = _recompute_median_mad(history)

        baseline.feature_history = history
        baseline.feature_medians = medians
        baseline.feature_mads = mads
        baseline.sample_windows_count = baseline.sample_windows_count + 1
        if baseline.sample_windows_count >= settings.baseline_min_windows:
            baseline.baseline_locked = True

        db.commit()
        return {
            "evaluated": True,
            "activity_mode": activity_mode,
            "reason": (
                f"Baseline calibrated ({baseline.sample_windows_count}/"
                f"{settings.baseline_min_windows} windows)."
                if baseline.baseline_locked
                else f"Calibrating baseline ({baseline.sample_windows_count}/"
                f"{settings.baseline_min_windows} windows)."
            ),
            "baseline_locked": baseline.baseline_locked,
            "deviation_score": 0.0,
            "persistent_alert_triggered": False,
        }

    # Deviation scoring phase against locked baseline
    z_details: list[dict[str, object]] = []
    for k, val in feats.items():
        if k == "hr_mean":
            continue
        med = float(baseline.feature_medians.get(k, val))
        mad = float(baseline.feature_mads.get(k, MIN_MAD_EPS))
        z = abs(val - med) / (1.4826 * mad + MIN_MAD_EPS)
        z_details.append(
            {
                "feature": k,
                "z_score": round(float(z), 3),
                "current": round(float(val), 4),
                "baseline_median": round(float(med), 4),
            }
        )

    z_details.sort(key=lambda d: float(d["z_score"]), reverse=True)
    top_3 = z_details[:3]
    raw_dev_score = float(np.mean([float(d["z_score"]) for d in top_3])) if top_3 else 0.0

    # Multimodal HR + Activity context damping for vigorous exertion
    if activity_mode in {"walking", "sport"} and feats["hr_mean"] >= 115.0:
        raw_dev_score *= 0.8

    dev_score = round(raw_dev_score, 3)
    is_anomalous = dev_score >= settings.baseline_deviation_z_threshold
    persistent_alert = False

    if is_anomalous:
        # Controlled adaptation: NEVER absorb anomalous windows into baseline
        baseline.consecutive_deviations = baseline.consecutive_deviations + 1
        if baseline.consecutive_deviations >= settings.baseline_persistence_count:
            persistent_alert = True
            top_desc = ", ".join(
                f"{d['feature']} (z={d['z_score']})" for d in top_3[:2]
            )
            db.add(
                ScreeningAlert(
                    patient_id=cleaned_id,
                    alert_level=AlertLevel.warning,
                    message=(
                        f"NeuroSense Personal Baseline Alert: Persistent movement deviation "
                        f"(z={dev_score:.2f}) across {baseline.consecutive_deviations} clean "
                        f"'{activity_mode}' sessions ({top_desc}). For clinical review only."
                    ),
                )
            )
    else:
        # Normal window: reset persistence counter & gently adapt rolling baseline
        baseline.consecutive_deviations = 0
        history = list(baseline.feature_history or [])
        history.append(feats)
        history = history[-MAX_HISTORY_WINDOWS:]
        medians, mads = _recompute_median_mad(history)
        baseline.feature_history = history
        baseline.feature_medians = medians
        baseline.feature_mads = mads
        baseline.sample_windows_count = baseline.sample_windows_count + 1

    baseline.last_deviation_score = dev_score

    event = PersonalDeviationEvent(
        patient_id=cleaned_id,
        activity_mode=activity_mode,
        deviation_score=dev_score,
        sqi_score=int(sqi.get("score", 0)),
        is_anomalous=is_anomalous,
        persistent_alert_triggered=persistent_alert,
        top_deviating_features=top_3,
    )
    db.add(event)
    db.commit()

    return {
        "evaluated": True,
        "activity_mode": activity_mode,
        "reason": (
            f"Persistent deviation detected (z={dev_score:.2f})."
            if persistent_alert
            else (
                f"Single-session deviation noted (z={dev_score:.2f}, awaiting persistence)."
                if is_anomalous
                else f"Within personal baseline (z={dev_score:.2f})."
            )
        ),
        "baseline_locked": True,
        "deviation_score": dev_score,
        "persistent_alert_triggered": persistent_alert,
    }


def get_personal_baseline_summary(db: Session, patient_id: str) -> dict[str, Any]:
    """Return all personal baseline profiles and recent deviation events for a patient."""
    cleaned_id = patient_id.strip()
    if not patient_exists(db, cleaned_id):
        raise PatientNotFoundError(f"Patient '{cleaned_id}' not found")

    settings = get_settings()
    profiles = list(
        db.scalars(
            select(PersonalBaseline)
            .where(PersonalBaseline.patient_id == cleaned_id)
            .order_by(PersonalBaseline.activity_mode.asc())
        ).all()
    )
    events = list(
        db.scalars(
            select(PersonalDeviationEvent)
            .where(PersonalDeviationEvent.patient_id == cleaned_id)
            .order_by(
                PersonalDeviationEvent.created_at.desc(),
                PersonalDeviationEvent.id.desc(),
            )
            .limit(20)
        ).all()
    )
    return {
        "patient_id": cleaned_id,
        "min_windows_required": settings.baseline_min_windows,
        "profiles": profiles,
        "recent_events": events,
    }


def reset_personal_baseline(
    db: Session, patient_id: str, *, activity_mode: str | None = None
) -> int:
    """Clear personal baseline profile(s) so recalibration can begin cleanly."""
    cleaned_id = patient_id.strip()
    if not patient_exists(db, cleaned_id):
        raise PatientNotFoundError(f"Patient '{cleaned_id}' not found")

    stmt = delete(PersonalBaseline).where(PersonalBaseline.patient_id == cleaned_id)
    if activity_mode:
        stmt = stmt.where(PersonalBaseline.activity_mode == activity_mode.strip().lower())
    result = db.execute(stmt)
    db.commit()
    return int(result.rowcount or 0)
