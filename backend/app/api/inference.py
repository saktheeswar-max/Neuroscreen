"""Automated inference status, trigger, and screening alerts API routes."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.api.dependencies import (
    ensure_patient_access,
    get_current_user,
    require_doctor,
)
from app.database.auth_models import User
from app.database.database import get_db
from app.database.models import ScreeningAlert
from app.database.schemas import (
    AlertAcknowledgeResponse,
    InferenceStatusResponse,
    InferenceTriggerResponse,
    PersonalBaselineSummaryResponse,
    ScreeningAlertResponse,
)
from app.services.exceptions import PatientNotFoundError
from app.services.inference_pipeline_service import (
    acknowledge_alert,
    get_inference_status,
    get_patient_alerts,
    run_automated_inference,
)
from app.services.personal_baseline_service import (
    get_personal_baseline_summary,
    reset_personal_baseline,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Automated Inference & Alerts"])


@router.get(
    "/inference/status/{patient_id}",
    response_model=InferenceStatusResponse,
)
def inference_status_endpoint(
    patient_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> InferenceStatusResponse:
    """Return window readiness and last automated inference timestamps."""
    cleaned_id = patient_id.strip()
    try:
        status_data = get_inference_status(db, cleaned_id)
    except PatientNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    ensure_patient_access(cleaned_id, current_user, db)
    return InferenceStatusResponse(**status_data)


@router.post(
    "/inference/trigger/{patient_id}",
    response_model=InferenceTriggerResponse,
)
def trigger_inference_endpoint(
    patient_id: str,
    force: bool = Query(default=True),
    current_user: User = Depends(require_doctor),
    db: Session = Depends(get_db),
) -> InferenceTriggerResponse:
    """Manually trigger automated CNN + XGBoost inference for an assigned patient."""
    cleaned_id = patient_id.strip()
    ensure_patient_access(cleaned_id, current_user, db)

    try:
        result = run_automated_inference(db, cleaned_id, force=force)
    except PatientNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    cnn_res = result["cnn_result"]
    xgb_res = result["xgb_result"]
    return InferenceTriggerResponse(
        patient_id=result["patient_id"],
        window_ready=result["window_ready"],
        skipped=result["skipped"],
        reason=result["reason"],
        cnn_prediction_id=cnn_res.id if cnn_res else None,
        xgb_prediction_id=xgb_res.id if xgb_res else None,
        alerts_generated=[
            ScreeningAlertResponse.model_validate(a)
            for a in result["alerts_generated"]
        ],
    )


@router.get(
    "/alerts/{patient_id}",
    response_model=list[ScreeningAlertResponse],
)
def list_alerts_endpoint(
    patient_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    acknowledged: bool | None = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[ScreeningAlertResponse]:
    """List automated screening alerts for an authorized patient."""
    cleaned_id = patient_id.strip()
    try:
        alerts = get_patient_alerts(
            db, cleaned_id, limit=limit, acknowledged=acknowledged
        )
    except PatientNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    ensure_patient_access(cleaned_id, current_user, db)
    return [ScreeningAlertResponse.model_validate(a) for a in alerts]


@router.post(
    "/alerts/{alert_id}/acknowledge",
    response_model=AlertAcknowledgeResponse,
)
def acknowledge_alert_endpoint(
    alert_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AlertAcknowledgeResponse:
    """Mark an automated screening alert as acknowledged."""
    alert = db.get(ScreeningAlert, alert_id)
    if alert is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Alert '{alert_id}' not found",
        )

    ensure_patient_access(alert.patient_id, current_user, db)
    updated = acknowledge_alert(db, alert_id)
    return AlertAcknowledgeResponse(
        id=updated.id,
        patient_id=updated.patient_id,
        acknowledged=updated.acknowledged,
    )


@router.get(
    "/baseline/{patient_id}",
    response_model=PersonalBaselineSummaryResponse,
)
def get_personal_baseline_endpoint(
    patient_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> PersonalBaselineSummaryResponse:
    """Return activity-conditioned personal neurological baseline profiles and recent deviations."""
    cleaned_id = patient_id.strip()
    try:
        summary = get_personal_baseline_summary(db, cleaned_id)
    except PatientNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    ensure_patient_access(cleaned_id, current_user, db)
    return PersonalBaselineSummaryResponse(**summary)


@router.post("/baseline/{patient_id}/reset")
def reset_personal_baseline_endpoint(
    patient_id: str,
    activity_mode: str | None = Query(default=None),
    current_user: User = Depends(require_doctor),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    """Reset personal baseline profile(s) for an assigned patient (doctor only)."""
    cleaned_id = patient_id.strip()
    ensure_patient_access(cleaned_id, current_user, db)
    try:
        deleted = reset_personal_baseline(db, cleaned_id, activity_mode=activity_mode)
    except PatientNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    return {
        "patient_id": cleaned_id,
        "reset_profiles": deleted,
        "activity_mode": activity_mode,
    }
