import os
import asyncio
import logging

from contextlib import asynccontextmanager

from fastapi import FastAPI, Response, status
from fastapi.middleware.cors import CORSMiddleware

from api.database import check_database

from api.schemas import (
    HealthResponse,
    ReadinessResponse,
)

from api.routes.auth import router as auth_router
from api.routes.jobs import router as jobs_router
from api.routes.resumes import router as resumes_router
from api.routes.interviews import router as interviews_router


from api.services.recovery_service import (
    run_recovery,
    RECOVERY_INTERVAL_SECONDS,
)


logger = logging.getLogger(__name__)


async def recovery_loop():
    """Periodically recover expired interview sessions."""

    while True:

        try:

            await asyncio.to_thread(run_recovery)

        except asyncio.CancelledError:
            raise

        except Exception as exc:

            logger.warning(
                "Background recovery failed: %s",
                type(exc).__name__,
            )

        await asyncio.sleep(
            RECOVERY_INTERVAL_SECONDS
        )


@asynccontextmanager
async def lifespan(app):

    enabled = os.getenv(
        "SESSION_RECOVERY_ENABLED",
        "false",
    ).strip().lower() == "true"

    task = None

    if enabled:

        task = asyncio.create_task(
            recovery_loop()
        )

    try:

        yield

    finally:

        if task is not None:

            task.cancel()

            await asyncio.gather(
                task,
                return_exceptions=True,
            )


app = FastAPI(
    lifespan=lifespan,
    title="HireLens AI",
    version="0.1.0",
    description=(
        "AI-powered adaptive technical interview platform "
        "with resume-grounded questions and "
        "evidence-based evaluation."
    ),
)


allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]


app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


app.include_router(auth_router)
app.include_router(jobs_router)
app.include_router(resumes_router)
app.include_router(interviews_router)


@app.get("/")
def root():

    return {
        "service": "HireLens AI",
        "message": "HireLens backend is running.",
        "documentation": "/docs",
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
)
def health():

    return HealthResponse(
        status="ok",
        service=app.title,
        version=app.version,
    )


@app.get(
    "/ready",
    response_model=ReadinessResponse,
    tags=["Health"],
    responses={
        503: {
            "model": ReadinessResponse,
            "description": "Database unavailable",
        }
    },
)
def readiness(response: Response):

    if check_database():

        return ReadinessResponse(
            status="ready",
            database="connected",
        )

    response.status_code = (
        status.HTTP_503_SERVICE_UNAVAILABLE
    )

    return ReadinessResponse(
        status="not_ready",
        database="unavailable",
    )