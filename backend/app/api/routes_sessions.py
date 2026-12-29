"""Session lifecycle, configuration, analytics, review, export, and annotated stream routes."""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse

from app.analytics.event_counter import build_charts_payload
from app.analytics.report_generator import (
    build_json_report,
    export_csv_bytes,
    export_threshold_analysis_csv_bytes,
    export_xlsx_bytes,
)
from app.analytics.winner_analyzer import BullTrajectoryTracker, evaluate_session_winners
from app.api.streaming import build_range_video_response
from app.config import settings
from app.inference.model_manager import get_model_manager
from app.repositories.local_repository import get_repository
from app.schemas.models import (
    AnalysisConfiguration,
    BullRecord,
    InteractionEvent,
    PaginatedEventsResponse,
    ProgressState,
    ReviewUpdateRequest,
    SessionCreateRequest,
    SessionDetailResponse,
    SessionMetadata,
    SessionSummary,
    TamerRecord,
    WinnerAnalysisResult,
    WinnerJudgeUpdateRequest,
)
from app.services.job_manager import get_job_manager
from app.utils.file_utils import ensure_within_directory

router = APIRouter(prefix="/api", tags=["Sessions & Analytics"])


def _generate_session_id() -> str:
    repo = get_repository()
    date_part = datetime.now().strftime("%Y%m%d")
    existing = repo.list_sessions()
    prefix = f"JLK-{date_part}-"
    seq = 1
    for s in existing:
        if s.session_id.startswith(prefix):
            try:
                num = int(s.session_id.split("-")[-1])
                seq = max(seq, num + 1)
            except ValueError:
                pass
    return f"{prefix}{seq:04d}"


@router.post("/sessions", response_model=SessionDetailResponse)
def create_session(payload: SessionCreateRequest) -> SessionDetailResponse:
    repo = get_repository()
    video = repo.get_video(payload.video_id)
    if not video:
        raise HTTPException(status_code=404, detail=f"Video '{payload.video_id}' not found.")

    session_id = _generate_session_id()
    mm = get_model_manager()
    anat_info = mm.get_model_info("anatomy", payload.configuration.anatomy_model_name)

    meta = SessionMetadata(
        session_id=session_id,
        video_id=video.video_id,
        video_name=video.original_filename,
        status="created",
        duration_seconds=video.duration_seconds,
        total_frames=video.total_frames,
        processed_frames=0,
        fps=video.fps,
        width=video.width,
        height=video.height,
        anatomy_available=anat_info.available and anat_info.loaded,
    )
    repo.create_session(meta, payload.configuration)
    progress = repo.get_progress(session_id) or ProgressState(session_id=session_id)
    return SessionDetailResponse(
        metadata=meta,
        configuration=payload.configuration,
        progress=progress,
        video=video,
    )


@router.get("/sessions", response_model=List[SessionMetadata])
def list_sessions() -> List[SessionMetadata]:
    return get_repository().list_sessions()


@router.get("/sessions/{session_id}", response_model=SessionDetailResponse)
def get_session(session_id: str) -> SessionDetailResponse:
    repo = get_repository()
    meta = repo.get_session(session_id)
    if not meta:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    config = repo.get_configuration(session_id) or AnalysisConfiguration()
    progress = repo.get_progress(session_id) or ProgressState(session_id=session_id)
    video = repo.get_video(meta.video_id)
    return SessionDetailResponse(
        metadata=meta,
        configuration=config,
        progress=progress,
        video=video,
    )


@router.delete("/sessions/{session_id}")
def delete_session(session_id: str) -> dict:
    jm = get_job_manager()
    if jm.active_session_id == session_id:
        jm.cancel_job(session_id)
        raise HTTPException(
            status_code=409,
            detail="Cancellation requested for active session. Retry deletion once stopped.",
        )
    repo = get_repository()
    meta = repo.get_session(session_id)
    if not meta:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    if meta.annotated_video_path:
        ap = Path(meta.annotated_video_path)
        if ap.exists():
            ap.unlink(missing_ok=True)
    repo.delete_session(session_id)
    return {"deleted": True, "session_id": session_id}


@router.put("/sessions/{session_id}/configuration", response_model=AnalysisConfiguration)
def update_configuration(
    session_id: str, configuration: AnalysisConfiguration
) -> AnalysisConfiguration:
    repo = get_repository()
    meta = repo.get_session(session_id)
    if not meta:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return repo.save_configuration(session_id, configuration)


@router.post("/sessions/{session_id}/start")
def start_session(session_id: str) -> dict:
    jm = get_job_manager()
    try:
        jm.start_job(session_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"session_id": session_id, "status": "started"}


@router.post("/sessions/{session_id}/pause")
def pause_session(session_id: str) -> dict:
    if not get_job_manager().pause_job(session_id):
        raise HTTPException(status_code=409, detail="Session is not currently running.")
    return {"session_id": session_id, "status": "pause_requested"}


@router.post("/sessions/{session_id}/resume")
def resume_session(session_id: str) -> dict:
    if not get_job_manager().resume_job(session_id):
        raise HTTPException(status_code=409, detail="Session is not currently paused in memory.")
    return {"session_id": session_id, "status": "resume_requested"}


@router.post("/sessions/{session_id}/cancel")
def cancel_session(session_id: str) -> dict:
    jm = get_job_manager()
    if jm.cancel_job(session_id):
        return {"session_id": session_id, "status": "cancel_requested"}
    repo = get_repository()
    meta = repo.get_session(session_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Session not found.")
    if meta.status in ("paused", "queued"):
        meta.status = "cancelled"
        repo.update_session(meta)
        return {"session_id": session_id, "status": "cancelled"}
    raise HTTPException(status_code=409, detail="Session is not active.")


@router.get("/sessions/{session_id}/progress", response_model=ProgressState)
def get_session_progress(session_id: str) -> ProgressState:
    repo = get_repository()
    prog = repo.get_progress(session_id)
    if not prog:
        raise HTTPException(status_code=404, detail=f"Progress not found for '{session_id}'.")
    return prog


@router.get("/sessions/{session_id}/summary", response_model=SessionSummary)
def get_session_summary(session_id: str) -> SessionSummary:
    repo = get_repository()
    summary = repo.get_summary(session_id)
    if not summary:
        raise HTTPException(status_code=404, detail=f"Summary not found for '{session_id}'.")
    return summary


@router.get("/sessions/{session_id}/bulls", response_model=List[BullRecord])
def get_session_bulls(session_id: str) -> List[BullRecord]:
    repo = get_repository()
    if not repo.get_session(session_id):
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return repo.get_bulls(session_id)


@router.get("/sessions/{session_id}/bulls/{bull_id}")
def get_bull_detail(session_id: str, bull_id: str) -> dict:
    repo = get_repository()
    bull = repo.get_bull(session_id, bull_id)
    if not bull:
        raise HTTPException(status_code=404, detail=f"Bull '{bull_id}' not found in '{session_id}'.")
    events, _ = repo.get_events(session_id, bull_id=bull_id, page=1, page_size=500)
    return {"bull": bull.model_dump(), "events": [e.model_dump() for e in events]}


@router.get("/sessions/{session_id}/tamers", response_model=List[TamerRecord])
def get_session_tamers(session_id: str) -> List[TamerRecord]:
    repo = get_repository()
    if not repo.get_session(session_id):
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return repo.get_tamers(session_id)


@router.get("/sessions/{session_id}/tamers/{tamer_id}")
def get_tamer_detail(session_id: str, tamer_id: str) -> dict:
    repo = get_repository()
    tamer = repo.get_tamer(session_id, tamer_id)
    if not tamer:
        raise HTTPException(status_code=404, detail=f"Tamer '{tamer_id}' not found in '{session_id}'.")
    events, _ = repo.get_events(session_id, tamer_id=tamer_id, page=1, page_size=500)
    return {"tamer": tamer.model_dump(), "events": [e.model_dump() for e in events]}


@router.get("/sessions/{session_id}/events", response_model=PaginatedEventsResponse)
def get_session_events(
    session_id: str,
    bull_id: Optional[str] = None,
    tamer_id: Optional[str] = None,
    event_type: Optional[str] = None,
    action_label: Optional[str] = None,
    review_status: Optional[str] = None,
    safety_only: Optional[bool] = None,
    foul_only: Optional[bool] = None,
    min_confidence: Optional[float] = None,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=2000),
) -> PaginatedEventsResponse:
    repo = get_repository()
    if not repo.get_session(session_id):
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    items, total = repo.get_events(
        session_id=session_id,
        bull_id=bull_id,
        tamer_id=tamer_id,
        event_type=event_type,
        action_label=action_label,
        review_status=review_status,
        safety_only=safety_only,
        foul_only=foul_only,
        min_confidence=min_confidence,
        start_time=start_time,
        end_time=end_time,
        page=page,
        page_size=page_size,
    )
    total_pages = max(1, math.ceil(total / page_size))
    return PaginatedEventsResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


@router.patch("/events/{event_id}/review", response_model=InteractionEvent)
def review_event(
    event_id: str,
    payload: ReviewUpdateRequest,
    session_id: Optional[str] = None,
) -> InteractionEvent:
    repo = get_repository()
    updated = repo.update_review_status(
        event_id=event_id,
        review_status=payload.review_status,
        review_note=payload.review_note,
        session_id=session_id,
    )
    if not updated:
        raise HTTPException(status_code=404, detail=f"Event '{event_id}' not found.")
    # Update uncertain count in summary
    summary = repo.get_summary(updated.session_id)
    if summary:
        all_evs = repo.get_all_events(updated.session_id)
        summary.uncertain_events = sum(
            1
            for e in all_evs
            if e.review_status == "uncertain"
            or (e.event_type == "uncertain_interaction" and e.review_status == "pending")
        )
        repo.save_summary(updated.session_id, summary)
    return updated


@router.get("/sessions/{session_id}/charts")
def get_session_charts(session_id: str) -> dict:
    repo = get_repository()
    meta = repo.get_session(session_id)
    if not meta:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    bulls = repo.get_bulls(session_id)
    tamers = repo.get_tamers(session_id)
    events = repo.get_all_events(session_id)
    return build_charts_payload(meta.duration_seconds, bulls, tamers, events)


@router.get("/sessions/{session_id}/assets/{filename}")
def get_session_asset(session_id: str, filename: str) -> FileResponse:
    repo = get_repository()
    sdir = repo.session_path(session_id)
    screenshots_dir = sdir / "screenshots"
    target = ensure_within_directory(screenshots_dir, screenshots_dir / Path(filename).name)
    if not target.exists():
        raise HTTPException(status_code=404, detail="Screenshot asset not found.")
    return FileResponse(str(target), media_type="image/jpeg")


@router.get("/sessions/{session_id}/clips/{filename}")
def stream_evidence_clip(session_id: str, filename: str, request: Request):
    repo = get_repository()
    sdir = repo.session_path(session_id)
    clips_dir = sdir / "clips"
    target = ensure_within_directory(clips_dir, clips_dir / Path(filename).name)
    return build_range_video_response(target, request)


@router.get("/sessions/{session_id}/winners", response_model=List[WinnerAnalysisResult])
def get_session_winners(session_id: str) -> List[WinnerAnalysisResult]:
    repo = get_repository()
    meta = repo.get_session(session_id)
    if not meta:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    winners = repo.get_winners(session_id)
    if winners:
        return winners
    if meta.status in ("completed", "cancelled"):
        bulls = repo.get_bulls(session_id)
        if not bulls:
            return []
        events = repo.get_all_events(session_id)
        cfg = repo.get_configuration(session_id) or AnalysisConfiguration()
        video = repo.get_video(meta.video_id)
        from app.analytics.arena_analyzer import ArenaAnalyzer

        aa = ArenaAnalyzer(cfg.arena, meta.width or 1280, meta.height or 720)
        tt = BullTrajectoryTracker(meta.width or 1280, meta.height or 720)
        src_vid = (
            Path(meta.annotated_video_path)
            if meta.annotated_video_path and Path(meta.annotated_video_path).exists()
            else (Path(video.file_path) if video and Path(video.file_path).exists() else None)
        )
        winners = evaluate_session_winners(
            session_id=session_id,
            bulls=bulls,
            events=events,
            trajectory_tracker=tt,
            arena_analyzer=aa,
            anatomy_available=meta.anatomy_available,
            video_duration_seconds=meta.duration_seconds,
            clips_dir=repo.session_path(session_id) / "clips",
            evidence_source_video=src_vid,
        )
        repo.save_winners(session_id, winners)
        return winners
    return []


@router.patch("/sessions/{session_id}/winners/{bull_id}/verify", response_model=WinnerAnalysisResult)
def verify_winner_result(
    session_id: str, bull_id: str, payload: WinnerJudgeUpdateRequest
) -> WinnerAnalysisResult:
    repo = get_repository()
    if not repo.get_session(session_id):
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    updated = repo.update_winner_judge_status(session_id, bull_id, payload)
    if not updated:
        raise HTTPException(
            status_code=404,
            detail=f"Winner evaluation for bull '{bull_id}' not found in '{session_id}'.",
        )
    return updated


@router.get("/sessions/{session_id}/annotated-video")
def stream_annotated_video(session_id: str, request: Request):
    repo = get_repository()
    meta = repo.get_session(session_id)
    if not meta:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    if not meta.annotated_video_path:
        raise HTTPException(status_code=404, detail="Annotated video not generated for this session yet.")
    fpath = ensure_within_directory(settings.processed_dir, Path(meta.annotated_video_path))
    return build_range_video_response(fpath, request)


def _load_report_inputs(session_id: str):
    repo = get_repository()
    meta = repo.get_session(session_id)
    if not meta:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    summary = repo.get_summary(session_id) or meta.summary
    bulls = repo.get_bulls(session_id)
    tamers = repo.get_tamers(session_id)
    events = repo.get_all_events(session_id)
    winners = repo.get_winners(session_id)
    return meta, summary, bulls, tamers, events, winners


@router.get("/sessions/{session_id}/export/csv")
def export_session_csv(session_id: str) -> Response:
    meta, summary, bulls, tamers, events, winners = _load_report_inputs(session_id)
    data = export_csv_bytes(meta, summary, bulls, tamers, events, winners=winners)
    return Response(
        content=data,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{session_id}_report.csv"'},
    )


@router.get("/sessions/{session_id}/export/threshold-csv")
def export_session_threshold_csv(session_id: str) -> Response:
    meta, _summary, _bulls, _tamers, events, _winners = _load_report_inputs(session_id)
    data = export_threshold_analysis_csv_bytes(meta, events)
    stem = Path(meta.video_name or session_id).stem.replace('"', "").replace(" ", "_")
    filename = f"{stem}_{session_id}_analysis.csv"
    return Response(
        content=data,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/sessions/{session_id}/export/xlsx")
def export_session_xlsx(session_id: str) -> Response:
    meta, summary, bulls, tamers, events, winners = _load_report_inputs(session_id)
    data = export_xlsx_bytes(meta, summary, bulls, tamers, events, winners=winners)
    return Response(
        content=data,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{session_id}_report.xlsx"'},
    )


@router.get("/sessions/{session_id}/export/json")
def export_session_json(session_id: str) -> JSONResponse:
    meta, summary, bulls, tamers, events, winners = _load_report_inputs(session_id)
    payload = build_json_report(meta, summary, bulls, tamers, events, winners=winners)
    return JSONResponse(
        content=payload,
        headers={"Content-Disposition": f'attachment; filename="{session_id}_report.json"'},
    )
