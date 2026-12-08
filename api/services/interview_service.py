from uuid import UUID, uuid4

from sqlalchemy.orm import Session

from api.models import Interview, Job, Resume
from api.schemas import InterviewCreate


class JobNotFoundError(ValueError):
    pass


class ResumeNotFoundError(ValueError):
    pass


class InterviewValidationError(ValueError):
    pass


def create_interview(
    db: Session,
    payload: InterviewCreate,
) -> Interview:

    job = db.get(Job, payload.job_id)

    if job is None:
        raise JobNotFoundError(
            "Job not found."
        )

    resume = db.get(Resume, payload.resume_id)

    if resume is None:
        raise ResumeNotFoundError(
            "Resume not found."
        )

    if not job.skills:
        raise InterviewValidationError(
            "Job has no configured skills."
        )

    if (
        resume.chunk_count <= 0
        or not resume.chunks
    ):
        raise InterviewValidationError(
            "Resume has no usable content."
        )

    interview_id = uuid4()

    interview = Interview(
        id=interview_id,
        job_id=payload.job_id,
        resume_id=payload.resume_id,
        status="created",
        room_name=f"hirelens-{interview_id.hex}",
    )

    db.add(interview)
    db.commit()
    db.refresh(interview)

    return interview


def get_interview(
    db: Session,
    interview_id: UUID,
) -> Interview | None:

    return db.get(
        Interview,
        interview_id,
    )