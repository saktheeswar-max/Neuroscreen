"""Optional caregiver push notification helper (Webhook / Telegram)."""

from __future__ import annotations

import logging

import httpx

from app.core.config import get_settings

logger = logging.getLogger(__name__)


def notify_caregiver(title: str, message: str) -> dict[str, bool]:
    """Send an emergency notification if webhook or Telegram is configured."""
    settings = get_settings()
    sent = {"webhook": False, "telegram": False}

    if settings.app_env.strip().lower() == "test":
        return sent

    if settings.caregiver_webhook_url.strip():
        try:
            resp = httpx.post(
                settings.caregiver_webhook_url.strip(),
                json={"title": title, "message": message},
                timeout=3.0,
            )
            sent["webhook"] = resp.is_success
        except Exception:
            logger.warning("Caregiver webhook notification failed.", exc_info=True)

    if settings.telegram_bot_token.strip() and settings.telegram_chat_id.strip():
        try:
            url = (
                f"https://api.telegram.org/bot"
                f"{settings.telegram_bot_token.strip()}/sendMessage"
            )
            resp = httpx.post(
                url,
                json={
                    "chat_id": settings.telegram_chat_id.strip(),
                    "text": f"{title}\n{message}",
                },
                timeout=3.0,
            )
            sent["telegram"] = resp.is_success
        except Exception:
            logger.warning("Telegram caregiver notification failed.", exc_info=True)

    return sent
