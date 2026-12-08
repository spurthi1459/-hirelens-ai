
"""Cloud interview runtime and lifecycle management."""

from __future__ import annotations

import asyncio
import json
import logging
import time

from uuid import UUID

from agent.cloud_interviewer import (
    build_cloud_interviewer,
)

from agent.database_session import (
    InterviewSessionError,
    claim_interview,
    finish_interview,
    resolve_terminal_status,
)


logger = logging.getLogger(__name__)


def parse_dispatch_metadata(
    metadata: str,
    room_name: str,
) -> UUID:
    """Validate LiveKit interview dispatch metadata."""

    if not isinstance(metadata, str):
        raise InterviewSessionError(
            "Invalid dispatch metadata."
        )

    try:
        payload = json.loads(metadata)

    except (ValueError, TypeError) as exc:
        raise InterviewSessionError(
            "Invalid dispatch metadata JSON."
        ) from exc

    if not isinstance(payload, dict):
        raise InterviewSessionError(
            "Dispatch metadata must be an object."
        )

    try:
        interview_id = UUID(
            str(payload["interview_id"])
        )

    except (KeyError, ValueError, TypeError) as exc:
        raise InterviewSessionError(
            "Missing or invalid interview ID."
        ) from exc

    expected_room = (
        f"hirelens-{interview_id.hex}"
    )

    if room_name != expected_room:
        raise InterviewSessionError(
            "Dispatch room does not match interview."
        )

    return interview_id


class CloudInterviewRuntime:
    """Manage one claimed cloud interview."""

    def __init__(
        self,
        interview_id: UUID,
        room_name: str,
    ):

        self.interview_id = interview_id
        self.room_name = room_name

        self.claimed = False
        self.finalized = False

        self.interviewer = None
        self.state = None

        self.started_at = None

        self._finalize_lock = asyncio.Lock()

    async def initialize(self):

        if self.claimed:
            raise InterviewSessionError(
                "Interview already initialized."
            )

        data = await asyncio.to_thread(
            claim_interview,
            self.interview_id,
            self.room_name,
        )

        self.claimed = True

        try:
            interviewer, state = (
                await asyncio.to_thread(
                    build_cloud_interviewer,
                    data,
                    enable_semantic=True,
                )
            )

        except BaseException:

            await self.finalize(
                end_reason="initialization_failed",
                duration_seconds=0,
                force_failed=True,
            )

            raise

        self.interviewer = interviewer
        self.state = state

        return interviewer, state

    def mark_started(self):
        """Start measuring the actual voice session."""

        if self.started_at is None:
            self.started_at = time.monotonic()

    async def finalize(
        self,
        *,
        end_reason: str | None = None,
        duration_seconds: float | None = None,
        force_failed: bool = False,
    ) -> bool:
        """Finalize database status without duplicate updates."""

        async with self._finalize_lock:

            if not self.claimed:
                return False

            if self.finalized:
                return False

            interviewer = self.interviewer

            if end_reason is None:
                end_reason = (
                    getattr(
                        interviewer,
                        "end_reason",
                        None,
                    )
                    or "session_shutdown"
                )

            finished = bool(
                interviewer is not None
                and interviewer.finished.is_set()
            )

            if force_failed:
                status = "failed"

            else:
                status = resolve_terminal_status(
                    end_reason,
                    finished=finished,
                )

            if duration_seconds is None:

                if self.started_at is None:
                    duration_seconds = 0.0

                else:
                    duration_seconds = max(
                        0.0,
                        time.monotonic()
                        - self.started_at,
                    )

            updated = await asyncio.to_thread(
                finish_interview,
                self.interview_id,
                status=status,
                end_reason=end_reason[:100],
                duration_seconds=duration_seconds,
            )

            self.finalized = True

            logger.info(
                "Cloud interview finalized: "
                "id=%s status=%s reason=%s updated=%s",
                self.interview_id,
                status,
                end_reason,
                updated,
            )

            return updated
