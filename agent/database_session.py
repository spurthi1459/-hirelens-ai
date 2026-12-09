
"""Database-backed interview session management."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy import update
from sqlalchemy.orm import Session

from agent.limits import (
    InterviewLimits,
    limits_for_owner,
)

from api.database import get_engine
from api.models import Interview, Job, Resume


PRIORITY_ORDER = {
    "must": 0,
    "should": 1,
    "nice": 2,
}

TERMINAL_STATUSES = {
    "completed",
    "cancelled",
    "failed",
}


class InterviewSessionError(RuntimeError):
    """Invalid or unavailable database interview."""


@dataclass(frozen=True)
class InterviewSessionData:
    interview_id: str
    job_id: str
    resume_id: str
    room_name: str
    job_title: str
    skills: dict[str, str]
    resume_chunks: list[dict]
    limits: InterviewLimits


def order_skills(
    skills: dict[str, str],
) -> dict[str, str]:

    if not isinstance(skills, dict) or not skills:
        raise InterviewSessionError(
            "Job has no valid skill requirements."
        )

    for skill, priority in skills.items():

        if not isinstance(skill, str) or not skill.strip():
            raise InterviewSessionError(
                "Invalid skill name."
            )

        if (
            not isinstance(priority, str)
            or priority not in PRIORITY_ORDER
        ):
            raise InterviewSessionError(
                "Invalid skill priority."
            )

    return dict(
        sorted(
            skills.items(),
            key=lambda item: (
                PRIORITY_ORDER[item[1]],
                item[0].casefold(),
            ),
        )
    )


def claim_interview(
    interview_id: str | UUID,
    room_name: str,
) -> InterviewSessionData:
    """Atomically claim and load one database interview."""

    try:
        interview_uuid = UUID(str(interview_id))

    except (ValueError, TypeError) as exc:
        raise InterviewSessionError(
            "Invalid interview ID."
        ) from exc

    expected_room = f"hirelens-{interview_uuid.hex}"

    if room_name != expected_room:
        raise InterviewSessionError(
            "Interview room does not match its ID."
        )

    with Session(
        get_engine(),
        expire_on_commit=False,
    ) as db:

        with db.begin():

            statement = (
                update(Interview)
                .where(
                    Interview.id == interview_uuid,
                    Interview.room_name == room_name,
                    Interview.status == "created",
                )
                .values(
                    status="in_progress",
                    started_at=datetime.now(timezone.utc),
                )
                .returning(
                    Interview.job_id,
                    Interview.resume_id,
                    Interview.owner_id,
                )
            )

            claimed = db.execute(
                statement
            ).one_or_none()

            if claimed is None:
                raise InterviewSessionError(
                    "Interview does not exist or "
                    "is no longer available."
                )

            job = db.get(
                Job,
                claimed.job_id,
            )

            resume = db.get(
                Resume,
                claimed.resume_id,
            )

            if job is None:
                raise InterviewSessionError(
                    "Interview job was not found."
                )

            if resume is None:
                raise InterviewSessionError(
                    "Interview resume was not found."
                )

            if (
                job.owner_id != claimed.owner_id
                or resume.owner_id != claimed.owner_id
            ):
                raise InterviewSessionError(
                    "Interview resource ownership mismatch."
                )

            try:
                limits = limits_for_owner(
                    claimed.owner_id
                )

            except ValueError as exc:
                raise InterviewSessionError(
                    "Invalid interview limits configuration."
                ) from exc

            if (
                not isinstance(resume.chunks, list)
                or not resume.chunks
                or resume.chunk_count != len(resume.chunks)
            ):
                raise InterviewSessionError(
                    "Interview resume contains invalid chunks."
                )

            data = InterviewSessionData(
                interview_id=str(interview_uuid),
                job_id=str(job.id),
                resume_id=str(resume.id),
                room_name=room_name,
                job_title=job.title,
                skills=order_skills(job.skills),
                resume_chunks=resume.chunks,
                limits=limits,
            )

        return data


def finish_interview(
    interview_id: str | UUID,
    *,
    status: str,
    end_reason: str,
    duration_seconds: float,
) -> bool:
    """Finalize a claimed interview exactly once."""

    if status not in TERMINAL_STATUSES:
        raise ValueError(
            "Invalid terminal interview status."
        )

    if (
        not isinstance(end_reason, str)
        or not end_reason.strip()
        or len(end_reason) > 100
    ):
        raise ValueError(
            "Invalid interview end reason."
        )

    if (
        isinstance(duration_seconds, bool)
        or not isinstance(duration_seconds, (int, float))
        or not math.isfinite(duration_seconds)
        or duration_seconds < 0
    ):
        raise ValueError(
            "Invalid interview duration."
        )

    interview_uuid = UUID(str(interview_id))

    with Session(get_engine()) as db:

        with db.begin():

            statement = (
                update(Interview)
                .where(
                    Interview.id == interview_uuid,
                    Interview.status == "in_progress",
                )
                .values(
                    status=status,
                    end_reason=end_reason.strip(),
                    duration_seconds=float(
                        duration_seconds
                    ),
                    ended_at=datetime.now(timezone.utc),
                )
                .returning(Interview.id)
            )

            result = db.execute(
                statement
            ).scalar_one_or_none()

        return result is not None


def resolve_terminal_status(
    end_reason: str | None,
    *,
    finished: bool,
) -> str:
    """Translate agent termination into database status."""

    if not finished:
        return "failed"

    if end_reason == "candidate_requested":
        return "cancelled"

    if not end_reason:
        return "failed"

    if end_reason in (
        "question_delivery_failed",
        "llm_provider_failure",
        "session_shutdown",
        "worker_startup_failed",
    ):
        return "failed"

    return "completed"
