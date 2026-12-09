from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from api.auth import OWNER_ID
from api.services.quota_service import enforce_demo_quota

from api.models import (
    Interview,
    Job,
    Resume,
    Transcript,
    Report,
)

from api.schemas import (
    InterviewCreate,
    InterviewStatus,
    InterviewHistoryItem,
    InterviewHistoryResponse,
)


class JobNotFoundError(ValueError):
    pass


class ResumeNotFoundError(ValueError):
    pass


class InterviewValidationError(ValueError):
    pass


def create_interview(
    db: Session,
    payload: InterviewCreate,
    owner_id: UUID | None = None,
) -> Interview:

    job = db.get(Job, payload.job_id)

    if job is None or (
        owner_id is not None
        and job.owner_id != owner_id
    ):
        raise JobNotFoundError(
            "Job not found."
        )

    resume = db.get(Resume, payload.resume_id)

    if resume is None or (
        owner_id is not None
        and resume.owner_id != owner_id
    ):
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

    demo_created_at = None

    if owner_id is not None and owner_id != OWNER_ID:

        demo_created_at = enforce_demo_quota(db)

    interview_id = uuid4()

    interview = Interview(
        id=interview_id,
        job_id=payload.job_id,
        resume_id=payload.resume_id,
        status="created",
        room_name=f"hirelens-{interview_id.hex}",
    )

    if owner_id is not None:
        interview.owner_id = owner_id

    if demo_created_at is not None:
        interview.created_at = demo_created_at

    db.add(interview)
    db.commit()
    db.refresh(interview)

    return interview


def get_interview(
    db: Session,
    interview_id: UUID,
    owner_id: UUID | None = None,
) -> Interview | None:

    interview = db.get(
        Interview,
        interview_id,
    )

    if (
        interview is not None
        and owner_id is not None
        and interview.owner_id != owner_id
    ):
        return None

    return interview


def list_interviews(
    db: Session,
    offset: int = 0,
    limit: int = 10,
    interview_status: InterviewStatus | None = None,
    owner_id: UUID | None = None,
) -> InterviewHistoryResponse:

    if offset < 0:
        raise ValueError(
            "Offset cannot be negative."
        )

    if not 1 <= limit <= 100:
        raise ValueError(
            "Limit must be between 1 and 100."
        )

    has_transcript = (
        select(Transcript.id)
        .where(
            Transcript.interview_id == Interview.id
        )
        .correlate(Interview)
        .exists()
    )

    has_report = (
        select(Report.id)
        .where(
            Report.interview_id == Interview.id
        )
        .correlate(Interview)
        .exists()
    )

    statement = (
        select(
            Interview.id,
            Interview.job_id,
            Interview.resume_id,
            Job.title.label("job_title"),
            Interview.status,
            Interview.duration_seconds,
            Interview.end_reason,
            Interview.created_at,
            Interview.started_at,
            Interview.ended_at,
            has_transcript.label("has_transcript"),
            has_report.label("has_report"),
        )
        .join(
            Job,
            Job.id == Interview.job_id,
        )
    )

    if owner_id is not None:
        statement = statement.where(
            Interview.owner_id == owner_id
        )

    if interview_status is not None:

        statement = statement.where(
            Interview.status == interview_status
        )

    statement = (
        statement
        .order_by(
            Interview.created_at.desc(),
            Interview.id.desc(),
        )
        .offset(offset)
        .limit(limit + 1)
    )

    rows = (
        db.execute(statement)
        .mappings()
        .all()
    )

    has_more = len(rows) > limit

    items = [
        InterviewHistoryItem.model_validate(
            dict(row)
        )
        for row in rows[:limit]
    ]

    return InterviewHistoryResponse(
        items=items,
        offset=offset,
        limit=limit,
        has_more=has_more,
    )