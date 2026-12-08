import asyncio
import json

import pytest

from agent.checkpoints import (
    InterviewCheckpoint,
    run_checkpoint_loop,
)


class FakeState:

    def __init__(self):
        self.phase = "active"
        self.turn_count = 0

    def to_dict(self):
        return {
            "phase": self.phase,
            "turn_count": self.turn_count,
        }

    def elapsed_minutes(self):
        return 1.25


def test_checkpoint_creates_file(tmp_path):

    checkpoint = InterviewCheckpoint(
        "interview-test",
        tmp_path,
    )

    path = checkpoint.write(FakeState())

    assert path.exists()

    assert path.name == (
        "interview-test.checkpoint.json"
    )


def test_checkpoint_contains_state(tmp_path):

    state = FakeState()
    state.turn_count = 4

    checkpoint = InterviewCheckpoint(
        "interview-test",
        tmp_path,
    )

    path = checkpoint.write(state)

    payload = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert payload["turn_count"] == 4
    assert payload["checkpoint"] is True
    assert payload["end_reason"] is None
    assert payload["elapsed_minutes"] == 1.25
    assert payload["interview_id"] == "interview-test"


def test_checkpoint_overwrites_previous_state(tmp_path):

    state = FakeState()

    checkpoint = InterviewCheckpoint(
        "interview-test",
        tmp_path,
    )

    checkpoint.write(state)

    state.turn_count = 7

    checkpoint.write(state)

    payload = json.loads(
        checkpoint.path.read_text(
            encoding="utf-8"
        )
    )

    assert payload["turn_count"] == 7

    assert len(list(tmp_path.iterdir())) == 1


def test_checkpoint_removal(tmp_path):

    checkpoint = InterviewCheckpoint(
        "interview-test",
        tmp_path,
    )

    checkpoint.write(FakeState())

    checkpoint.remove()

    assert not checkpoint.path.exists()


def test_remove_missing_checkpoint(tmp_path):

    checkpoint = InterviewCheckpoint(
        "interview-test",
        tmp_path,
    )

    checkpoint.remove()


def test_no_temporary_files_after_save(tmp_path):

    checkpoint = InterviewCheckpoint(
        "interview-test",
        tmp_path,
    )

    checkpoint.write(FakeState())

    assert list(tmp_path.glob("*.tmp")) == []


def test_failed_write_preserves_previous_checkpoint(
    tmp_path,
):

    state = FakeState()

    checkpoint = InterviewCheckpoint(
        "interview-test",
        tmp_path,
    )

    checkpoint.write(state)

    original = checkpoint.path.read_text(
        encoding="utf-8"
    )

    state.to_dict = lambda: {
        "invalid": object(),
    }

    with pytest.raises(TypeError):
        checkpoint.write(state)

    assert checkpoint.path.read_text(
        encoding="utf-8"
    ) == original

    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.asyncio
async def test_checkpoint_loop(tmp_path):

    state = FakeState()

    checkpoint = InterviewCheckpoint(
        "interview-test",
        tmp_path,
    )

    task = asyncio.create_task(
        run_checkpoint_loop(
            checkpoint,
            state,
            interval=0.01,
        )
    )

    try:
        await asyncio.sleep(0.03)

        assert checkpoint.path.exists()

        state.turn_count = 5

        await asyncio.sleep(0.03)

        payload = json.loads(
            checkpoint.path.read_text(
                encoding="utf-8"
            )
        )

        assert payload["turn_count"] == 5

    finally:
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_ended_interview_does_not_checkpoint(
    tmp_path,
):

    state = FakeState()
    state.phase = "ended"

    checkpoint = InterviewCheckpoint(
        "interview-test",
        tmp_path,
    )

    await run_checkpoint_loop(
        checkpoint,
        state,
    )

    assert not checkpoint.path.exists()


@pytest.mark.asyncio
async def test_invalid_checkpoint_interval(tmp_path):

    checkpoint = InterviewCheckpoint(
        "interview-test",
        tmp_path,
    )

    with pytest.raises(ValueError):

        await run_checkpoint_loop(
            checkpoint,
            FakeState(),
            interval=0,
        )