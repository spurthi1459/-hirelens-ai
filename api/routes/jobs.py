from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    status,
)
from sqlalchemy.orm import Session

from api.auth import AuthIdentity
from api.auth_dependencies import (
    require_identity,
    ownership_kwargs,
)
from api.database import get_db
from api.schemas import JobCreate, JobResponse
from api.services import job_service


router = APIRouter(
    prefix="/jobs",
    tags=["Jobs"],
)


@router.post(
    "",
    response_model=JobResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_job(
    payload: JobCreate,
    db: Session = Depends(get_db),
    identity: AuthIdentity | None = Depends(require_identity),
):

    return job_service.create_job(
        db,
        payload,
        **ownership_kwargs(identity),
    )


@router.get(
    "",
    response_model=list[JobResponse],
)
def list_jobs(
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
    identity: AuthIdentity | None = Depends(require_identity),
):

    return job_service.list_jobs(
        db,
        offset=offset,
        limit=limit,
        **ownership_kwargs(identity),
    )


@router.get(
    "/{job_id}",
    response_model=JobResponse,
)
def get_job(
    job_id: UUID,
    db: Session = Depends(get_db),
    identity: AuthIdentity | None = Depends(require_identity),
):

    job = job_service.get_job(
        db,
        job_id,
        **ownership_kwargs(identity),
    )

    if job is None:
        raise HTTPException(
            status_code=404,
            detail="Job not found.",
        )

    return job