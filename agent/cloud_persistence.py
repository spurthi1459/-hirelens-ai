"""Persist cloud interview transcripts in PostgreSQL."""

from __future__ import annotations

import asyncio
import json
import logging

from pathlib import Path
from uuid import UUID

from api.services.transcript_service import save_transcript


logger = logging.getLogger(__name__)


async def persist_cloud_transcript(
    interview_id: UUID | str,
    transcript_path: Path,
) -> UUID:
    """Persist an existing final transcript without blocking audio."""

    def persist() -> UUID:

        with Path(transcript_path).open(
            "r",
            encoding="utf-8-sig",
        ) as file:

            payload = json.load(file)

        return save_transcript(
            interview_id,
            payload,
        )

    transcript_id = await asyncio.to_thread(
        persist
    )

    logger.info(
        "Cloud transcript persisted: interview_id=%s transcript_id=%s",
        interview_id,
        transcript_id,
    )

    return transcript_id