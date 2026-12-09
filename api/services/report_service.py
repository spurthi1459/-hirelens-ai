"""Generate and persist evidence-based interview reports."""

from __future__ import annotations

import asyncio
import json
import os

from threading import Lock
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from api.services.report_retry import (
    ReportRetryLimitError,
    report_retry_guard,
)

from api.database import get_engine
from api.models import Interview, Job, Report, Transcript

from report.transcript import parse_transcript

from report.evaluator import (
    evaluate_transcript,
    gemini_json_call,
    generate_followups,
)

from report.generator import build_report


TERMINAL_STATUSES = {
    "completed",
    "cancelled",
    "failed",
}


# Bounded collection of locks to prevent simultaneous
# report generation within one API process.
_GENERATION_LOCKS = [
    Lock() for _ in range(256)
]


class ReportInterviewNotFoundError(ValueError):
    """Interview does not exist."""


class ReportNotReadyError(ValueError):
    """Interview or transcript is not ready."""


class ReportGenerationError(RuntimeError):
    """Report generation failed."""


class ReportGenerationInProgressError(RuntimeError):
    """Report generation is already running."""


def get_report(
    db: Session,
    interview_id: UUID,
) -> Report | None:
    """Retrieve an existing report."""

    statement = select(Report).where(
        Report.interview_id == interview_id
    )

    return db.execute(
        statement
    ).scalar_one_or_none()


def load_report_input(
    interview_id: UUID,
) -> tuple[dict, str]:
    """Load the finalized transcript and job title."""

    with Session(get_engine()) as db:

        interview = db.get(
            Interview,
            interview_id,
        )

        if interview is None:
            raise ReportInterviewNotFoundError(
                "Interview not found."
            )

        if interview.status not in TERMINAL_STATUSES:
            raise ReportNotReadyError(
                "Interview has not finished."
            )

        statement = select(Transcript).where(
            Transcript.interview_id == interview_id
        )

        transcript = db.execute(
            statement
        ).scalar_one_or_none()

        if transcript is None:
            raise ReportNotReadyError(
                "Interview transcript is not available."
            )

        job = db.get(
            Job,
            interview.job_id,
        )

        if job is None:
            raise ReportNotReadyError(
                "Interview job is not available."
            )

        payload = transcript.transcript_data

        if (
            payload.get("interview_id")
            != str(interview_id)
        ):
            raise ReportGenerationError(
                "Transcript interview ID does not match."
            )

        if (
            payload.get("job_id")
            != str(interview.job_id)
        ):
            raise ReportGenerationError(
                "Transcript job ID does not match."
            )

        if (
            payload.get("resume_id")
            != str(interview.resume_id)
        ):
            raise ReportGenerationError(
                "Transcript resume ID does not match."
            )

        return payload, job.title


async def generate_report_data(
    payload: dict,
    job_title: str,
    *,
    model: str | None = None,
    enable_ai_followups: bool = True,
) -> dict:
    """Reuse the existing interview evaluation pipeline."""

    transcript = parse_transcript(payload)

    model = (
        model
        or os.getenv("GEMINI_MODEL")
        or "gemini-2.5-flash"
    )

    caller = None

    async def llm_call(prompt: str) -> str:

        nonlocal caller

        if caller is None:
            caller = gemini_json_call(
                model=model
            )

        return await caller(prompt)

    evaluation = await evaluate_transcript(
        transcript,
        llm_call,
        model=model,
    )

    # Do not permanently cache a completely failed
    # evaluation. Allow the user to retry later.
    if evaluation.status == "failed":
        raise ReportGenerationError(
            "Technical evaluation failed. "
            "Please retry report generation."
        )

    report = build_report(
        transcript,
        evaluation,
        job_title=job_title,
    )

    if (
        enable_ai_followups
        and evaluation.status in (
            "completed",
            "partial",
        )
    ):

        followups = await generate_followups(
            transcript,
            report,
            llm_call,
        )

        report["follow_up_topics"] = (
            followups.pop("items")
        )

        report["followup_generation"] = followups

    return report


def save_report(
    interview_id: UUID,
    payload: dict,
) -> Report:
    """Save one report per interview."""

    if not isinstance(payload, dict):
        raise ReportGenerationError(
            "Report must be a JSON object."
        )

    metadata = payload.get("interview")

    if (
        not isinstance(metadata, dict)
        or metadata.get("interview_id")
        != str(interview_id)
    ):
        raise ReportGenerationError(
            "Report interview ID does not match."
        )

    try:

        normalized = json.loads(
            json.dumps(
                payload,
                ensure_ascii=False,
                allow_nan=False,
            )
        )

    except (ValueError, TypeError) as exc:
        raise ReportGenerationError(
            "Report contains invalid JSON data."
        ) from exc

    with Session(
        get_engine(),
        expire_on_commit=False,
    ) as db:

        with db.begin():

            statement = (
                insert(Report)
                .values(
                    id=uuid4(),
                    interview_id=interview_id,
                    report_data=normalized,
                )
                .on_conflict_do_nothing(
                    index_elements=[
                        Report.interview_id
                    ],
                )
            )

            db.execute(statement)

            result = get_report(
                db,
                interview_id,
            )

            if result is None:
                raise ReportGenerationError(
                    "Report persistence failed."
                )

        return result


def generate_and_save_report(
    interview_id: UUID,
) -> Report:
    """Return an existing report or generate a new one."""

    # Existing reports require no additional LLM calls.
    with Session(
        get_engine(),
        expire_on_commit=False,
    ) as db:

        existing = get_report(
            db,
            interview_id,
        )

        if existing is not None:
            return existing

    lock = _GENERATION_LOCKS[
        interview_id.int % len(_GENERATION_LOCKS)
    ]

    if not lock.acquire(blocking=False):
        raise ReportGenerationInProgressError(
            "Report generation is busy. "
            "Please retry shortly."
        )

    try:

        # Recheck after acquiring the generation lock.
        with Session(
            get_engine(),
            expire_on_commit=False,
        ) as db:

            existing = get_report(
                db,
                interview_id,
            )

            if existing is not None:
                return existing

        payload, job_title = load_report_input(
            interview_id
        )

        report_retry_guard.check(interview_id)

        # No database session is held open while
        # waiting for the external evaluation provider.
        try:

            report = asyncio.run(
                generate_report_data(
                    payload,
                    job_title,
                )
            )

        except ReportGenerationError:
            report_retry_guard.record_failure(interview_id)
            raise

        except Exception as exc:
            report_retry_guard.record_failure(interview_id)

            raise ReportGenerationError(
                "Unable to generate interview report."
            ) from exc

        try:
            result = save_report(
                interview_id,
                report,
            )

        except ReportGenerationError:
            report_retry_guard.record_failure(interview_id)
            raise

        except Exception as exc:
            report_retry_guard.record_failure(interview_id)

            raise ReportGenerationError(
                "Unable to save interview report."
            ) from exc

        report_retry_guard.clear(interview_id)

        return result

    finally:
        lock.release()