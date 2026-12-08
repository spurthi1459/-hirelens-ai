from __future__ import annotations

import asyncio
import json
import logging
import os
import time

from pathlib import Path
from uuid import uuid4


logger = logging.getLogger(__name__)

CHECKPOINT_INTERVAL_SECONDS = 5.0


class InterviewCheckpoint:
    """Maintain an atomic recovery snapshot of an interview."""

    def __init__(
        self,
        interview_id: str,
        directory: Path,
    ):
        self.interview_id = interview_id

        self.directory = Path(directory)

        self.path = (
            self.directory
            / f"{interview_id}.checkpoint.json"
        )

    def write(self, state) -> Path:
        """Save the current interview state atomically."""

        self.directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        payload = state.to_dict()

        payload["interview_id"] = self.interview_id
        payload["end_reason"] = None
        payload["checkpoint"] = True
        payload["checkpoint_saved_at"] = time.time()

        payload["elapsed_minutes"] = round(
            max(0.0, state.elapsed_minutes()),
            3,
        )

        temporary_path = self.directory / (
            f".{self.interview_id}.{uuid4().hex}.tmp"
        )

        try:
            with temporary_path.open(
                "w",
                encoding="utf-8",
            ) as file:

                json.dump(
                    payload,
                    file,
                    indent=2,
                    ensure_ascii=False,
                )

                file.flush()
                os.fsync(file.fileno())

            temporary_path.replace(self.path)

        finally:
            temporary_path.unlink(missing_ok=True)

        return self.path

    def remove(self) -> None:
        """Remove recovery data after final persistence."""

        self.path.unlink(missing_ok=True)


async def run_checkpoint_loop(
    checkpoint: InterviewCheckpoint,
    state,
    interval: float = CHECKPOINT_INTERVAL_SECONDS,
) -> None:
    """Periodically persist recovery state."""

    if interval <= 0:
        raise ValueError(
            "Checkpoint interval must be positive."
        )

    while True:

        if state.phase == "ended":
            return

        try:
            checkpoint.write(state)

        except Exception:
            logger.warning(
                "Interview checkpoint failed.",
                exc_info=True,
            )

        await asyncio.sleep(interval)