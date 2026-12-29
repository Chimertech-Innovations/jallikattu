"""Auto-publish client & combined-threshold decision engine for 10-15s Jallikattu highlight clips."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib import error as urlerror
from urllib import request as urlrequest

from app.config import settings
from app.schemas.models import InteractionEvent
from app.utils.logging_utils import logger

FOUL_REGIONS = ("bull_horn", "bull_tail", "bull_hind_legs")


@dataclass
class PublishResult:
    event_id: str
    decision: str  # "auto_publish" | "manual_review" | "ignore"
    combined_confidence: float
    status: str  # "published" | "dry_run" | "queued_for_review" | "ignored" | "failed"
    http_status: Optional[int] = None
    attempts: int = 0
    error: Optional[str] = None


class HighlightPublisher:
    """Evaluates final combined prediction threshold and publishes 10-15s highlight clips with retries."""

    def __init__(
        self,
        endpoint_url: Optional[str] = None,
        api_key: Optional[str] = None,
        auth_header: Optional[str] = None,
        auto_publish_min_conf: Optional[float] = None,
        review_min_conf: Optional[float] = None,
        timeout_seconds: Optional[float] = None,
        max_retries: Optional[int] = None,
    ) -> None:
        self.endpoint_url = (endpoint_url if endpoint_url is not None else settings.PUBLISH_ENDPOINT_URL).strip()
        self.api_key = (api_key if api_key is not None else settings.PUBLISH_API_KEY).strip()
        self.auth_header = (auth_header or settings.PUBLISH_AUTH_HEADER or "Authorization").strip()
        self.auto_publish_min_conf = float(
            auto_publish_min_conf if auto_publish_min_conf is not None else settings.AUTO_PUBLISH_MIN_CONF
        )
        self.review_min_conf = float(
            review_min_conf if review_min_conf is not None else settings.AUTO_PUBLISH_REVIEW_MIN_CONF
        )
        self.timeout_seconds = float(timeout_seconds or settings.PUBLISH_TIMEOUT_SECONDS)
        self.max_retries = max(1, int(max_retries or settings.PUBLISH_MAX_RETRIES))

    @property
    def is_configured(self) -> bool:
        return bool(self.endpoint_url)

    @staticmethod
    def is_foul_event(event: InteractionEvent) -> bool:
        """Return True if event is a horn/tail/hind-leg foul (strictly excluded from auto-publish)."""
        if event.anatomical_region in FOUL_REGIONS:
            return True
        if event.safety_review_flag and "FOUL" in (event.safety_reason or "").upper():
            return True
        return False

    def evaluate_decision(self, event: InteractionEvent) -> tuple[str, float]:
        """Classify a highlight event using the final combined confidence threshold.

        Per v0.3 spec, fouls (tail/horn/hind-legs) are strictly excluded from auto-publish
        even when confidence >= auto_publish_min_conf; they are routed to manual_review only.
        Only valid highlights (e.g. bull_hump holds / valid highlights) may auto-publish.
        """
        conf = round(float(event.confidence or 0.0), 3)
        if self.is_foul_event(event):
            return ("manual_review" if conf >= self.review_min_conf else "ignore"), conf
        is_valid_highlight = (
            event.anatomical_region == "bull_hump"
            or event.event_type == "sustained_apparent_contact"
            or event.action_label in ("bull_holding", "hump_hold_valid", "highlight")
        )
        if is_valid_highlight and conf >= self.auto_publish_min_conf:
            return "auto_publish", conf
        if conf >= self.review_min_conf:
            return "manual_review", conf
        return "ignore", conf

    def build_payload(
        self,
        session_id: str,
        event: InteractionEvent,
        bull_map: Dict[str, Any],
        decision: str,
        combined_conf: float,
    ) -> Dict[str, Any]:
        bull = bull_map.get(event.bull_id)
        return {
            "session_id": session_id,
            "event_id": event.event_id,
            "bull_id": event.bull_id,
            "breed": getattr(bull, "breed", None) if bull is not None else None,
            "breed_confidence": getattr(bull, "breed_confidence", None) if bull is not None else None,
            "tamer_id": event.tamer_id,
            "event_type": event.event_type,
            "anatomical_region": event.anatomical_region,
            "is_foul": bool(event.safety_review_flag and event.anatomical_region in FOUL_REGIONS),
            "safety_reason": event.safety_reason,
            "start_seconds": event.start_seconds,
            "end_seconds": event.end_seconds,
            "duration_seconds": event.duration_seconds,
            "confidence": combined_conf,
            "auto_publish_decision": decision,
            "auto_publish_threshold": self.auto_publish_min_conf,
            "clip_path": event.evidence_clip_path,
            "thumbnail_path": event.screenshot_path,
        }

    def publish_event(
        self,
        session_id: str,
        event: InteractionEvent,
        bull_map: Dict[str, Any],
    ) -> PublishResult:
        decision, combined_conf = self.evaluate_decision(event)
        if decision == "ignore":
            return PublishResult(
                event_id=event.event_id,
                decision=decision,
                combined_confidence=combined_conf,
                status="ignored",
            )
        if decision == "manual_review":
            return PublishResult(
                event_id=event.event_id,
                decision=decision,
                combined_confidence=combined_conf,
                status="queued_for_review",
            )
        if not self.is_configured:
            return PublishResult(
                event_id=event.event_id,
                decision=decision,
                combined_confidence=combined_conf,
                status="dry_run",
                error="PUBLISH_ENDPOINT_URL not configured",
            )

        payload = self.build_payload(session_id, event, bull_map, decision, combined_conf)
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            if self.auth_header.lower() == "authorization" and not self.api_key.lower().startswith("bearer "):
                headers[self.auth_header] = f"Bearer {self.api_key}"
            else:
                headers[self.auth_header] = self.api_key

        last_err: Optional[str] = None
        last_status: Optional[int] = None
        for attempt in range(1, self.max_retries + 1):
            req = urlrequest.Request(self.endpoint_url, data=body, headers=headers, method="POST")
            try:
                with urlrequest.urlopen(req, timeout=self.timeout_seconds) as resp:
                    status_code = int(getattr(resp, "status", 200))
                    if 200 <= status_code < 300:
                        logger.info(
                            "Auto-published highlight %s (%s, conf=%.3f) to %s (HTTP %d)",
                            event.event_id,
                            event.anatomical_region,
                            combined_conf,
                            self.endpoint_url,
                            status_code,
                        )
                        return PublishResult(
                            event_id=event.event_id,
                            decision=decision,
                            combined_confidence=combined_conf,
                            status="published",
                            http_status=status_code,
                            attempts=attempt,
                        )
                    last_status = status_code
                    last_err = f"Unexpected HTTP {status_code}"
            except urlerror.HTTPError as exc:
                last_status = int(exc.code)
                last_err = f"HTTPError {exc.code}: {exc.reason}"
            except Exception as exc:
                last_err = str(exc)

            if attempt < self.max_retries:
                time.sleep(min(4.0, 0.5 * (2 ** (attempt - 1))))

        logger.warning(
            "Auto-publish failed for %s after %d attempts: %s",
            event.event_id,
            self.max_retries,
            last_err,
        )
        return PublishResult(
            event_id=event.event_id,
            decision=decision,
            combined_confidence=combined_conf,
            status="failed",
            http_status=last_status,
            attempts=self.max_retries,
            error=last_err,
        )

    def publish_session_highlights(
        self,
        session_id: str,
        events: List[InteractionEvent],
        bulls: List[Any],
        report_path: Optional[Path] = None,
    ) -> List[PublishResult]:
        """Evaluate all events with highlight clips, optionally POST auto-publish items, and save report."""
        bull_map = {b.bull_id: b for b in bulls}
        results: List[PublishResult] = []
        for ev in events:
            if not ev.evidence_clip_path or not Path(ev.evidence_clip_path).exists():
                continue
            results.append(self.publish_event(session_id, ev, bull_map))

        if report_path is not None:
            try:
                report_path.parent.mkdir(parents=True, exist_ok=True)
                summary = {
                    "session_id": session_id,
                    "auto_publish_min_conf": self.auto_publish_min_conf,
                    "review_min_conf": self.review_min_conf,
                    "endpoint_configured": self.is_configured,
                    "counts": {
                        "total_clips": len(results),
                        "auto_publish": sum(1 for r in results if r.decision == "auto_publish"),
                        "manual_review": sum(1 for r in results if r.decision == "manual_review"),
                        "ignored": sum(1 for r in results if r.decision == "ignore"),
                        "published": sum(1 for r in results if r.status == "published"),
                        "dry_run": sum(1 for r in results if r.status == "dry_run"),
                        "failed": sum(1 for r in results if r.status == "failed"),
                    },
                    "items": [asdict(r) for r in results],
                }
                report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            except Exception as exc:
                logger.warning("Failed to save publish_report.json for %s: %s", session_id, exc)
        return results
