from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from api.models import Job
from api.schemas import JobCreate


def create_job(
    db: Session,
    payload: JobCreate,
    owner_id: UUID | None = None,
) -> Job:

    job = Job(
        title=payload.title,
        description=payload.description,
        skills=payload.skills,
    )

    if owner_id is not None:
        job.owner_id = owner_id

    db.add(job)
    db.commit()
    db.refresh(job)

    return job


def list_jobs(
    db: Session,
    offset: int = 0,
    limit: int = 20,
    owner_id: UUID | None = None,
) -> list[Job]:

    statement = (
        select(Job)
        .order_by(Job.created_at.desc(), Job.id)
        .offset(offset)
        .limit(limit)
    )

    if owner_id is not None:
        statement = statement.where(Job.owner_id == owner_id)

    return list(
        db.scalars(statement).all()
    )


def get_job(
    db: Session,
    job_id: UUID,
    owner_id: UUID | None = None,
) -> Job | None:

    job = db.get(Job, job_id)

    if (
        job is not None
        and owner_id is not None
        and job.owner_id != owner_id
    ):
        return None

    return job