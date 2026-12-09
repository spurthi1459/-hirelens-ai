
"""Recover locally retained interview transcripts."""

from __future__ import annotations

import json
import logging

from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from sqlalchemy.orm import Session

from api.database import get_engine
from api.models import Interview

from api.services.transcript_service import (
    MAX_TRANSCRIPT_BYTES,
    get_transcript,
    save_transcript,
    validate_transcript,
)


logger = logging.getLogger(__name__)

TERMINAL_STATUSES = {
    "completed",
    "cancelled",
    "failed",
}


@dataclass(frozen=True)
class TranscriptRecoveryResult:

    recovered: int = 0
    skipped: int = 0
    errors: int = 0


def read_recovery_payload(
    path: Path,
    interview_id: UUID,
    *,
    checkpoint: bool = False,
) -> dict:

    path = Path(path)

    with path.open("rb") as file:
        raw = file.read(MAX_TRANSCRIPT_BYTES + 1)

    if len(raw) > MAX_TRANSCRIPT_BYTES:
        raise ValueError("Recovery file exceeds size limit.")

    payload = json.loads(
        raw.decode("utf-8-sig")
    )

    if not isinstance(payload, dict):
        raise ValueError("Invalid recovery payload.")

    if checkpoint:

        if payload.get("checkpoint") is not True:
            raise ValueError("Invalid checkpoint marker.")

        payload.pop("checkpoint")

        payload["phase"] = "ended"
        payload["end_reason"] = "checkpoint_recovered"
        payload["recovered_from_checkpoint"] = True

    elif payload.get("checkpoint"):
        raise ValueError(
            "Checkpoint cannot be treated as a final transcript."
        )

    return validate_transcript(
        interview_id,
        payload,
    )


def recover_transcript_file(
    path: Path,
    *,
    checkpoint: bool = False,
) -> str:

    path = Path(path)

    suffix = (
        ".checkpoint.json"
        if checkpoint
        else ".json"
    )

    if not path.name.endswith(suffix):
        return "skipped"

    try:
        interview_id = UUID(
            path.name[:-len(suffix)]
        )

    except ValueError:
        return "skipped"

    with Session(get_engine()) as db:

        interview = db.get(
            Interview,
            interview_id,
        )

        if interview is None:
            return "skipped"

        if interview.status not in TERMINAL_STATUSES:
            return "skipped"

        if interview.started_at is None:
            return "skipped"

        if checkpoint and (
            interview.status != "failed"
            or interview.end_reason != "stale_session"
        ):
            return "skipped"

        if get_transcript(db, interview_id) is not None:
            return "skipped"

    payload = read_recovery_payload(
        path,
        interview_id,
        checkpoint=checkpoint,
    )

    save_transcript(
        interview_id,
        payload,
    )

    return "recovered"


def recover_local_transcripts(
    transcript_dir: Path,
    *,
    include_checkpoints: bool = False,
) -> TranscriptRecoveryResult:

    transcript_dir = Path(transcript_dir)

    recovered = 0
    skipped = 0
    errors = 0

    if not transcript_dir.is_dir():
        return TranscriptRecoveryResult()

    final_files = sorted(
        transcript_dir.glob("*.json")
    )

    checkpoint_files = []

    if include_checkpoints:

        checkpoint_files = sorted(
            (transcript_dir / "checkpoints")
            .glob("*.checkpoint.json")
        )

    final_ids = {
        path.stem
        for path in final_files
    }

    candidates = [
        (path, False)
        for path in final_files
    ]

    for path in checkpoint_files:

        interview_id = path.name[
            :-len(".checkpoint.json")
        ]

        if interview_id in final_ids:
            skipped += 1
            continue

        candidates.append(
            (path, True)
        )

    for path, checkpoint in candidates:

        try:
            result = recover_transcript_file(
                path,
                checkpoint=checkpoint,
            )

            if result == "recovered":
                recovered += 1
            else:
                skipped += 1

        except Exception as exc:

            errors += 1

            logger.warning(
                "Transcript recovery failed: error=%s",
                type(exc).__name__,
            )

    return TranscriptRecoveryResult(
        recovered=recovered,
        skipped=skipped,
        errors=errors,
    )
