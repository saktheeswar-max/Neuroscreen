"""Automated cloud inference pipeline for NeuroScreen.

Detects when a patient has a valid 512-sample (100 Hz) sensor window,
deduplicates against the last processed sensor ID, runs both CNN and
XGBoost inference, persists results, and generates research alerts.

All outputs are research prototype results and not clinical diagnoses.
"""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import (
    AlertLevel,
    InferenceJob,
    MulticlassPredictionResult,
    PredictionResult,
    ScreeningAlert,
    SensorData,
    utcnow,
)
from app.database.schemas import MulticlassPredictionCreate
from app.services.exceptions import PatientNotFoundError
from app.services.multiclass_prediction_result_service import (
    create_multiclass_prediction_result,
)
from app.services.patient_service import patient_exists
from app.services.prediction_pipeline_service import (
    SAMPLING_RATE_HZ,
    predict_from_sensor_data,
)
from app.services.prediction_service import WINDOW_SIZE, prediction_service
from app.services.personal_baseline_service import evaluate_personal_baseline
from app.services.sensor_service import get_latest_sensor_window
from app.services.signal_quality_service import (
    compute_motor_symptom_profile,
    compute_multi_condition_indicators,
    compute_signal_quality,
    compute_xai_top_features,
)
from app.services.xgboost_prediction_service import xgboost_prediction_service

logger = logging.getLogger(__name__)


def _estimate_hz(records: list[SensorData]) -> float | None:
    """Estimate sampling frequency (Hz) across chronologically ordered records."""
    if len(records) < 2:
        return None
    span_seconds = (records[-1].timestamp - records[0].timestamp).total_seconds()
    if span_seconds <= 0:
        return None
    return (len(records) - 1) / span_seconds


def check_window_readiness(db: Session, patient_id: str) -> dict[str, Any]:
    """Check whether a patient has a valid 512-sample 100 Hz window."""
    cleaned_id = patient_id.strip()
    if not cleaned_id:
        raise ValueError("patient_id must not be empty.")
    if not patient_exists(db, cleaned_id):
        raise PatientNotFoundError(f"Patient '{cleaned_id}' not found")

    query = (
        select(SensorData)
        .where(SensorData.patient_id == cleaned_id)
        .order_by(SensorData.timestamp.desc(), SensorData.id.desc())
        .limit(WINDOW_SIZE)
    )
    records = list(db.scalars(query).all())
    records.reverse()

    samples_count = len(records)
    latest_sensor_id = records[-1].id if records else None
    estimated_hz = _estimate_hz(records)

    if samples_count < WINDOW_SIZE:
        return {
            "window_ready": False,
            "reason": (
                f"Insufficient sensor data: {samples_count}/{WINDOW_SIZE} "
                "samples available."
            ),
            "samples_count": samples_count,
            "estimated_hz": estimated_hz,
            "latest_sensor_id": latest_sensor_id,
        }

    try:
        get_latest_sensor_window(
            db,
            cleaned_id,
            window_size=WINDOW_SIZE,
            sample_rate=SAMPLING_RATE_HZ,
        )
    except ValueError as exc:
        return {
            "window_ready": False,
            "reason": str(exc),
            "samples_count": samples_count,
            "estimated_hz": estimated_hz,
            "latest_sensor_id": latest_sensor_id,
        }

    return {
        "window_ready": True,
        "reason": "512-sample 100 Hz window is ready for inference.",
        "samples_count": samples_count,
        "estimated_hz": estimated_hz,
        "latest_sensor_id": latest_sensor_id,
    }


def _get_or_create_job(db: Session, patient_id: str) -> InferenceJob:
    """Return the InferenceJob row for a patient, creating one if absent."""
    job = db.scalar(
        select(InferenceJob).where(InferenceJob.patient_id == patient_id)
    )
    if job is None:
        job = InferenceJob(patient_id=patient_id, window_ready=False)
        db.add(job)
        db.flush()
    return job


def generate_alerts_from_predictions(
    db: Session,
    patient_id: str,
    cnn_result: PredictionResult | None,
    xgb_result: MulticlassPredictionResult | None,
) -> list[ScreeningAlert]:
    """Create persisted research screening alerts from model outputs."""
    created: list[ScreeningAlert] = []

    if cnn_result is not None and cnn_result.predicted_label == 1:
        alert = ScreeningAlert(
            patient_id=patient_id,
            alert_level=AlertLevel.alert,
            message=(
                f"Automated CNN screening flagged {cnn_result.predicted_condition} "
                f"(score {cnn_result.probability:.3f} >= {cnn_result.threshold:.2f}). "
                "Research prototype output — requires clinical assessment."
            ),
            prediction_id=cnn_result.id,
        )
        db.add(alert)
        created.append(alert)

    if xgb_result is not None and xgb_result.predicted_label != 0:
        top_prob = xgb_result.class_probabilities.get(
            xgb_result.predicted_condition, 0.0
        )
        alert = ScreeningAlert(
            patient_id=patient_id,
            alert_level=AlertLevel.warning,
            message=(
                f"Automated 6-class XGBoost research output: "
                f"{xgb_result.predicted_condition} (raw score {top_prob:.3f}). "
                "Uncalibrated experimental model — not a clinical diagnosis."
            ),
            multiclass_prediction_id=xgb_result.id,
        )
        db.add(alert)
        created.append(alert)

    if created:
        db.commit()
        for alert in created:
            db.refresh(alert)

    return created


def _run_xgb_for_patient(
    db: Session,
    patient_id: str,
) -> MulticlassPredictionResult | None:
    """Run and persist multiclass XGBoost inference for a ready patient window."""
    if not xgboost_prediction_service.is_loaded:
        try:
            xgboost_prediction_service.load_model()
        except Exception:
            logger.warning("XGBoost model unavailable; skipping automated XGBoost inference.")
            return None

    raw_window = get_latest_sensor_window(
        db,
        patient_id,
        window_size=WINDOW_SIZE,
        sample_rate=SAMPLING_RATE_HZ,
    )
    prediction = xgboost_prediction_service.predict(raw_window)
    payload = MulticlassPredictionCreate(
        patient_id=patient_id,
        predicted_label=prediction["predicted_label"],
        predicted_condition=prediction["predicted_condition"],
        class_probabilities=prediction["class_probabilities"],
        model_name=prediction["model_name"],
        model_version=prediction["model_version"],
        window_size=prediction["window_size"],
        channels=prediction["channels"],
        sample_rate=prediction["sampling_rate_hz"],
        probabilities_calibrated=False,
        research_only=True,
    )
    return create_multiclass_prediction_result(db, payload)


def run_automated_inference(
    db: Session,
    patient_id: str,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Run automated CNN + XGBoost inference if window is ready and new."""
    cleaned_id = patient_id.strip()
    readiness = check_window_readiness(db, cleaned_id)
    job = _get_or_create_job(db, cleaned_id)
    job.window_ready = readiness["window_ready"]

    if not readiness["window_ready"]:
        db.commit()
        return {
            "patient_id": cleaned_id,
            "window_ready": False,
            "skipped": True,
            "reason": readiness["reason"],
            "cnn_result": None,
            "xgb_result": None,
            "alerts_generated": [],
        }

    latest_sensor_id = readiness["latest_sensor_id"]
    if not force and job.last_processed_sensor_id == latest_sensor_id:
        db.commit()
        return {
            "patient_id": cleaned_id,
            "window_ready": True,
            "skipped": True,
            "reason": "No new sensor samples since last inference.",
            "cnn_result": None,
            "xgb_result": None,
            "alerts_generated": [],
        }

    cnn_saved: PredictionResult | None = None
    xgb_saved: MulticlassPredictionResult | None = None

    if not prediction_service.is_loaded:
        try:
            prediction_service.load_model()
        except Exception:
            logger.warning("CNN model unavailable; skipping automated CNN inference.")

    if prediction_service.is_loaded:
        cnn_output = predict_from_sensor_data(db, cleaned_id)
        cnn_saved = cnn_output["prediction_result"]
        job.last_cnn_inference_at = utcnow()

    xgb_saved = _run_xgb_for_patient(db, cleaned_id)
    if xgb_saved is not None:
        job.last_xgb_inference_at = utcnow()

    if cnn_saved is not None or xgb_saved is not None:
        job.last_processed_sensor_id = latest_sensor_id

    db.commit()

    alerts = generate_alerts_from_predictions(
        db, cleaned_id, cnn_saved, xgb_saved
    )

    records_query = (
        select(SensorData)
        .where(SensorData.patient_id == cleaned_id)
        .order_by(SensorData.timestamp.desc(), SensorData.id.desc())
        .limit(WINDOW_SIZE)
    )
    window_records = list(db.scalars(records_query).all())
    window_records.reverse()
    sqi = compute_signal_quality(window_records)
    baseline_eval = evaluate_personal_baseline(
        db,
        cleaned_id,
        window_records,
        sqi,
        sample_rate=readiness["estimated_hz"] or SAMPLING_RATE_HZ,
    )

    return {
        "patient_id": cleaned_id,
        "window_ready": True,
        "skipped": False,
        "reason": "Automated inference completed.",
        "cnn_result": cnn_saved,
        "xgb_result": xgb_saved,
        "alerts_generated": alerts,
        "baseline_evaluation": baseline_eval,
    }


def get_inference_status(db: Session, patient_id: str) -> dict[str, Any]:
    """Return combined window readiness, SQI, XAI features, and job timestamps."""
    cleaned_id = patient_id.strip()
    readiness = check_window_readiness(db, cleaned_id)
    job = db.scalar(
        select(InferenceJob).where(InferenceJob.patient_id == cleaned_id)
    )

    records_query = (
        select(SensorData)
        .where(SensorData.patient_id == cleaned_id)
        .order_by(SensorData.timestamp.desc(), SensorData.id.desc())
        .limit(WINDOW_SIZE)
    )
    records = list(db.scalars(records_query).all())
    records.reverse()

    sqi = compute_signal_quality(records)
    hz = readiness["estimated_hz"] or SAMPLING_RATE_HZ
    xai_features = compute_xai_top_features(records, sample_rate=hz, top_k=3)
    motor_profile = compute_motor_symptom_profile(records, sample_rate=hz)
    multi_conditions = compute_multi_condition_indicators(records)

    return {
        "patient_id": cleaned_id,
        "window_ready": readiness["window_ready"],
        "reason": readiness["reason"],
        "samples_count": readiness["samples_count"],
        "estimated_hz": readiness["estimated_hz"],
        "last_processed_sensor_id": job.last_processed_sensor_id if job else None,
        "last_cnn_inference_at": job.last_cnn_inference_at if job else None,
        "last_xgb_inference_at": job.last_xgb_inference_at if job else None,
        "signal_quality_score": sqi["score"],
        "signal_quality_label": sqi["label"],
        "signal_quality_issues": sqi["issues"],
        "xai_top_features": xai_features,
        "motor_symptom_profile": motor_profile,
        "multi_condition_indicators": multi_conditions,
    }


def get_patient_alerts(
    db: Session,
    patient_id: str,
    *,
    limit: int = 50,
    acknowledged: bool | None = None,
) -> list[ScreeningAlert]:
    """Return newest-first screening alerts for a patient."""
    cleaned_id = patient_id.strip()
    if not patient_exists(db, cleaned_id):
        raise PatientNotFoundError(f"Patient '{cleaned_id}' not found")

    query = select(ScreeningAlert).where(ScreeningAlert.patient_id == cleaned_id)
    if acknowledged is not None:
        query = query.where(ScreeningAlert.acknowledged == acknowledged)

    query = query.order_by(
        ScreeningAlert.created_at.desc(), ScreeningAlert.id.desc()
    ).limit(min(max(limit, 1), 200))
    return list(db.scalars(query).all())


def acknowledge_alert(db: Session, alert_id: int) -> ScreeningAlert | None:
    """Mark a screening alert as acknowledged."""
    alert = db.get(ScreeningAlert, alert_id)
    if alert is None:
        return None
    alert.acknowledged = True
    db.commit()
    db.refresh(alert)
    return alert
