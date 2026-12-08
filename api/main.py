from fastapi import FastAPI, Response, status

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