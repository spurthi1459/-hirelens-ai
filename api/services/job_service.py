from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from api.models import Job
from api.schemas import JobCreate


def create_job(
    db: Session,
    payload: JobCreate,
) -> Job:

    job = Job(
        title=payload.title,
        description=payload.description,
        skills=payload.skills,
    )

    db.add(job)
    db.commit()
    db.refresh(job)

    return job


def list_jobs(
    db: Session,
    offset: int = 0,
    limit: int = 20,
) -> list[Job]:

    statement = (
        select(Job)
        .order_by(Job.created_at.desc(), Job.id)
        .offset(offset)
        .limit(limit)
    )

    return list(
        db.scalars(statement).all()
    )


def get_job(
    db: Session,
    job_id: UUID,
) -> Job | None:

    return db.get(Job, job_id)