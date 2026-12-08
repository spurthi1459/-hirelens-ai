"""Database persistence for interview transcripts."""

from __future__ import annotations

import json
import math

from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from api.database import get_engine
from api.models import Interview, Transcript
from report.transcript import parse_transcript


MAX_TRANSCRIPT_BYTES = 5 * 1024 * 1024


class TranscriptValidationError(ValueError):
    """Invalid interview transcript."""


class TranscriptInterviewNotFoundError(ValueError):
    """Interview does not exist."""


def validate_transcript(
    interview_id: UUID,
    payload: dict,
) -> dict:
    """Validate and normalize a transcript for JSONB storage."""

    if not isinstance(payload, dict):
        raise TranscriptValidationError(
            "Transcript must be a JSON object."
        )

    if payload.get("checkpoint"):
        raise TranscriptValidationError(
            "Checkpoint cannot be stored as a final transcript."
        )

    try:
        payload_id = UUID(
            str(payload["interview_id"])
        )

    except (KeyError, ValueError, TypeError) as exc:
        raise TranscriptValidationError(
            "Invalid transcript interview ID."
        ) from exc

    if payload_id != interview_id:
        raise TranscriptValidationError(
            "Transcript interview ID does not match."
        )

    try:
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
        )

        if len(encoded.encode("utf-8")) > MAX_TRANSCRIPT_BYTES:
            raise TranscriptValidationError(
                "Transcript exceeds the maximum size."
            )

        normalized = json.loads(encoded)

        parsed = parse_transcript(normalized)

        UUID(parsed.job_id)
        UUID(parsed.resume_id)

        if (
            not math.isfinite(parsed.elapsed_minutes)
            or parsed.elapsed_minutes < 0
        ):
            raise TranscriptValidationError(
                "Invalid transcript duration."
            )

        if not parsed.skills:
            raise TranscriptValidationError(
                "Transcript contains no interview skills."
            )

    except TranscriptValidationError:
        raise

    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OverflowError,
    ) as exc:
        raise TranscriptValidationError(
            "Invalid transcript structure."
        ) from exc

    return normalized


def save_transcript(
    interview_id: UUID | str,
    payload: dict,
) -> UUID:
    """Persist one final transcript per interview."""

    interview_uuid = UUID(str(interview_id))

    normalized = validate_transcript(
        interview_uuid,
        payload,
    )

    with Session(get_engine()) as db:

        with db.begin():

            interview = db.get(
                Interview,
                interview_uuid,
            )

            if interview is None:
                raise TranscriptInterviewNotFoundError(
                    "Interview not found."
                )

            if interview.status == "created":
                raise TranscriptValidationError(
                    "Interview has not started."
                )

            if UUID(normalized["job_id"]) != interview.job_id:
                raise TranscriptValidationError(
                    "Transcript job ID does not match."
                )

            if UUID(normalized["resume_id"]) != interview.resume_id:
                raise TranscriptValidationError(
                    "Transcript resume ID does not match."
                )

            statement = (
                insert(Transcript)
                .values(
                    id=uuid4(),
                    interview_id=interview_uuid,
                    transcript_data=normalized,
                )
                .on_conflict_do_nothing(
                    index_elements=[
                        Transcript.interview_id
                    ],
                )
                .returning(Transcript.id)
            )

            transcript_id = db.execute(
                statement
            ).scalar_one_or_none()

            if transcript_id is None:

                transcript_id = db.execute(
                    select(Transcript.id).where(
                        Transcript.interview_id
                        == interview_uuid
                    )
                ).scalar_one()

        return transcript_id


def get_transcript(
    db: Session,
    interview_id: UUID,
) -> Transcript | None:
    """Retrieve the persisted interview transcript."""

    statement = select(Transcript).where(
        Transcript.interview_id == interview_id
    )

    return db.execute(
        statement
    ).scalar_one_or_none()