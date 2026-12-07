"""FastAPI application entry point for Jallikattu AI."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes_sessions import router as sessions_router
from app.api.routes_system import router as system_router
from app.api.routes_videos import router as videos_router
from app.api.routes_ws import router as ws_router
from app.config import settings
from app.repositories.local_repository import get_repository
from app.services.job_manager import get_job_manager
from app.utils.logging_utils import logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.ensure_directories()
    repo = get_repository()
    recovered = repo.recover_interrupted_sessions()
    if recovered:
        logger.info("Recovered %d interrupted session(s) from previous run.", recovered)
    jm = get_job_manager()
    jm.broadcaster.set_event_loop(asyncio.get_running_loop())
    logger.info("%s backend initialized.", settings.APP_NAME)
    yield
    logger.info("%s backend shutting down.", settings.APP_NAME)


app = FastAPI(
    title="Jallikattu AI — Intelligent Event Video Analytics Platform",
    description=(
        "Offline-capable AI video analytics API for Jallikattu events: "
        "YOLOv8 object detection, YOLOv8-Pose wrist/skeleton tracking, "
        "custom bull anatomy detection, ByteTrack/BoT-SORT tracking, "
        "arena crossing analytics, interaction & safety observations."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(system_router)
app.include_router(videos_router)
app.include_router(sessions_router)
app.include_router(ws_router)
