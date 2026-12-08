from fastapi import FastAPI, Response, status

from api.config import get_settings
from api.database import check_database
from api.schemas import HealthResponse, ReadinessResponse


app = FastAPI(
    title="HireLens AI",
    version="0.1.0",
    description=(
        "AI-powered adaptive technical interview platform "
        "with resume-grounded questions and "
        "evidence-based evaluation."
    ),
)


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