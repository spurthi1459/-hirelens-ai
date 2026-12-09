
"""Coordinate stale session and transcript recovery."""

from __future__ import annotations

import logging

from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.orm import Session

from api.database import get_engine

from api.services.session_recovery import (
    RecoveryResult,
    recover_stale_sessions,
)

from api.services.transcript_recovery import (
    TranscriptRecoveryResult,
    recover_local_transcripts,
)


logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]

TRANSCRIPT_DIR = ROOT / "data" / "transcripts"

RECOVERY_INTERVAL_SECONDS = 300


@dataclass(frozen=True)
class RecoverySummary:

    sessions: RecoveryResult
    transcripts: TranscriptRecoveryResult


def run_recovery(
    transcript_dir: Path = TRANSCRIPT_DIR,
    *,
    include_checkpoints: bool = False,
) -> RecoverySummary:
    """Expire stale sessions and recover available transcripts."""

    with Session(get_engine()) as db:

        with db.begin():

            sessions = recover_stale_sessions(db)

    transcripts = recover_local_transcripts(
        transcript_dir,
        include_checkpoints=include_checkpoints,
    )

    logger.info(
        "Recovery complete: expired_created=%s "
        "expired_active=%s recovered=%s "
        "skipped=%s errors=%s",
        sessions.expired_created,
        sessions.expired_active,
        transcripts.recovered,
        transcripts.skipped,
        transcripts.errors,
    )

    return RecoverySummary(
        sessions=sessions,
        transcripts=transcripts,
    )
