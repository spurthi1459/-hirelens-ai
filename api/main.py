import os

from fastapi import FastAPI, Response, status
from fastapi.middleware.cors import CORSMiddleware

from api.database import check_database

from api.schemas import (
    HealthResponse,
    ReadinessResponse,
)

from api.routes.jobs import router as jobs_router
from api.routes.resumes import router as resumes_router
from api.routes.interviews import router as interviews_router


app = FastAPI(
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