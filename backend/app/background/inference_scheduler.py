"""Background APScheduler job for automated cloud inference."""

from __future__ import annotations

import logging

from apscheduler.schedulers.background import BackgroundScheduler
from sqlalchemy import select

from app.core.config import get_settings
from app.database.database import SessionLocal
from app.database.models import Patient
from app.services.inference_pipeline_service import run_automated_inference

logger = logging.getLogger(__name__)

_scheduler: BackgroundScheduler | None = None


def run_scheduled_inference_cycle() -> None:
    """Poll patients and run automated inference when a new window is ready."""
    db = SessionLocal()
    try:
        patient_ids = list(db.scalars(select(Patient.patient_id)).all())
        for patient_id in patient_ids:
            try:
                result = run_automated_inference(db, patient_id, force=False)
                if not result["skipped"]:
                    logger.info(
                        "Scheduled inference completed for patient=%s alerts=%d",
                        patient_id,
                        len(result["alerts_generated"]),
                    )
            except Exception:
                db.rollback()
                logger.exception(
                    "Scheduled inference failed for patient %s", patient_id
                )
    finally:
        db.close()


def start_scheduler() -> None:
    """Start the background inference scheduler if enabled and not running."""
    global _scheduler
    settings = get_settings()
    if (
        not settings.inference_scheduler_enabled
        or settings.app_env.strip().lower() == "test"
    ):
        return

    if _scheduler is not None and _scheduler.running:
        return

    _scheduler = BackgroundScheduler(daemon=True)
    _scheduler.add_job(
        run_scheduled_inference_cycle,
        "interval",
        seconds=settings.inference_poll_interval_seconds,
        id="neuroscreen_automated_inference",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
    _scheduler.start()
    logger.info(
        "Automated inference scheduler started (interval=%ss).",
        settings.inference_poll_interval_seconds,
    )


def stop_scheduler() -> None:
    """Shut down the background inference scheduler if running."""
    global _scheduler
    if _scheduler is not None:
        if _scheduler.running:
            _scheduler.shutdown(wait=False)
        _scheduler = None
        logger.info("Automated inference scheduler stopped.")
