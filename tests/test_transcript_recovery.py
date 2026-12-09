
import json

from types import SimpleNamespace
from unittest.mock import Mock, MagicMock
from uuid import uuid4

import pytest

from api.services import transcript_recovery as recovery


def make_file(
    directory,
    interview_id,
    *,
    checkpoint=False,
):

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    suffix = (
        ".checkpoint.json"
        if checkpoint
        else ".json"
    )

    path = directory / f"{interview_id}{suffix}"

    payload = {
        "interview_id": str(interview_id),
        "checkpoint": checkpoint,
        "phase": "assessing",
        "end_reason": None,
        "elapsed_minutes": 2.0,
    }

    path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    return path


@pytest.fixture
def environment(monkeypatch):

    db = MagicMock()

    db.get.return_value = SimpleNamespace(
        status="failed",
        end_reason="stale_session",
        started_at=object(),
    )

    session = MagicMock()
    session.__enter__.return_value = db

    monkeypatch.setattr(
        recovery,
        "Session",
        Mock(return_value=session),
    )

    monkeypatch.setattr(
        recovery,
        "get_engine",
        Mock(),
    )

    existing = Mock(return_value=None)

    monkeypatch.setattr(
        recovery,
        "get_transcript",
        existing,
    )

    validate = Mock(
        side_effect=lambda interview_id, payload: payload
    )

    monkeypatch.setattr(
        recovery,
        "validate_transcript",
        validate,
    )

    save = Mock(return_value=uuid4())

    monkeypatch.setattr(
        recovery,
        "save_transcript",
        save,
    )

    return SimpleNamespace(
        db=db,
        existing=existing,
        validate=validate,
        save=save,
    )


def test_final_transcript_recovery(
    tmp_path,
    environment,
):

    interview_id = uuid4()

    path = make_file(
        tmp_path,
        interview_id,
    )

    assert recovery.recover_transcript_file(
        path
    ) == "recovered"

    environment.save.assert_called_once()

    assert path.exists()

    args = environment.save.call_args.args

    assert args[0] == interview_id


@pytest.mark.parametrize(
    "status",
    ["created", "in_progress"],
)
def test_active_interviews_are_not_recovered(
    tmp_path,
    environment,
    status,
):

    environment.db.get.return_value.status = status

    path = make_file(
        tmp_path,
        uuid4(),
    )

    assert recovery.recover_transcript_file(
        path
    ) == "skipped"

    environment.save.assert_not_called()


def test_missing_interview_is_skipped(
    tmp_path,
    environment,
):

    environment.db.get.return_value = None

    path = make_file(
        tmp_path,
        uuid4(),
    )

    assert recovery.recover_transcript_file(
        path
    ) == "skipped"

    environment.save.assert_not_called()


def test_existing_transcript_is_preserved(
    tmp_path,
    environment,
):

    environment.existing.return_value = object()

    path = make_file(
        tmp_path,
        uuid4(),
    )

    assert recovery.recover_transcript_file(
        path
    ) == "skipped"

    environment.save.assert_not_called()


def test_unstarted_interview_is_skipped(
    tmp_path,
    environment,
):

    environment.db.get.return_value.started_at = None

    path = make_file(
        tmp_path,
        uuid4(),
    )

    assert recovery.recover_transcript_file(
        path
    ) == "skipped"

    environment.save.assert_not_called()


def test_console_interview_is_skipped(
    tmp_path,
    environment,
):

    path = tmp_path / "interview-console.json"

    path.write_text("{}", encoding="utf-8")

    assert recovery.recover_transcript_file(
        path
    ) == "skipped"

    environment.db.get.assert_not_called()


def test_checkpoint_recovery(
    tmp_path,
    environment,
):

    path = make_file(
        tmp_path,
        uuid4(),
        checkpoint=True,
    )

    assert recovery.recover_transcript_file(
        path,
        checkpoint=True,
    ) == "recovered"

    payload = environment.save.call_args.args[1]

    assert "checkpoint" not in payload
    assert payload["phase"] == "ended"
    assert payload["recovered_from_checkpoint"] is True

    assert payload["end_reason"] == (
        "checkpoint_recovered"
    )

    assert path.exists()


@pytest.mark.parametrize(
    "status, reason",
    [
        ("completed", "time_cap"),
        ("cancelled", "candidate_requested"),
        ("failed", "worker_startup_failed"),
    ],
)
def test_checkpoint_requires_stale_failure(
    tmp_path,
    environment,
    status,
    reason,
):

    interview = environment.db.get.return_value

    interview.status = status
    interview.end_reason = reason

    path = make_file(
        tmp_path,
        uuid4(),
        checkpoint=True,
    )

    assert recovery.recover_transcript_file(
        path,
        checkpoint=True,
    ) == "skipped"

    environment.save.assert_not_called()


def test_invalid_json_is_retained(
    tmp_path,
    environment,
):

    path = tmp_path / f"{uuid4()}.json"

    path.write_text(
        "{invalid json",
        encoding="utf-8",
    )

    result = recovery.recover_local_transcripts(
        tmp_path
    )

    assert result.errors == 1
    assert result.recovered == 0
    assert path.exists()

    environment.save.assert_not_called()


def test_database_failure_retains_file(
    tmp_path,
    environment,
):

    path = make_file(
        tmp_path,
        uuid4(),
    )

    environment.save.side_effect = RuntimeError(
        "Database unavailable"
    )

    result = recovery.recover_local_transcripts(
        tmp_path
    )

    assert result.errors == 1
    assert path.exists()


def test_final_transcript_takes_priority(
    tmp_path,
    environment,
):

    interview_id = uuid4()

    make_file(
        tmp_path,
        interview_id,
    )

    make_file(
        tmp_path / "checkpoints",
        interview_id,
        checkpoint=True,
    )

    result = recovery.recover_local_transcripts(
        tmp_path,
        include_checkpoints=True,
    )

    assert result.recovered == 1
    assert result.skipped == 1

    environment.save.assert_called_once()


def test_checkpoint_recovery_disabled_by_default(
    tmp_path,
    environment,
):

    make_file(
        tmp_path / "checkpoints",
        uuid4(),
        checkpoint=True,
    )

    result = recovery.recover_local_transcripts(
        tmp_path
    )

    assert result.recovered == 0

    environment.save.assert_not_called()


def test_checkpoint_recovery_explicitly_enabled(
    tmp_path,
    environment,
):

    make_file(
        tmp_path / "checkpoints",
        uuid4(),
        checkpoint=True,
    )

    result = recovery.recover_local_transcripts(
        tmp_path,
        include_checkpoints=True,
    )

    assert result.recovered == 1


def test_missing_directory():

    result = recovery.recover_local_transcripts(
        PathThatDoesNotExist()
    )

    assert result.recovered == 0


def PathThatDoesNotExist():

    from pathlib import Path

    return Path(
        f"nonexistent-{uuid4()}"
    )


def test_oversized_file_rejected(
    tmp_path,
    monkeypatch,
):

    monkeypatch.setattr(
        recovery,
        "MAX_TRANSCRIPT_BYTES",
        10,
    )

    interview_id = uuid4()

    path = make_file(
        tmp_path,
        interview_id,
    )

    with pytest.raises(
        ValueError,
        match="size limit",
    ):

        recovery.read_recovery_payload(
            path,
            interview_id,
        )


def test_invalid_checkpoint_marker(
    tmp_path,
    environment,
):

    interview_id = uuid4()

    path = make_file(
        tmp_path,
        interview_id,
    )

    with pytest.raises(
        ValueError,
        match="checkpoint marker",
    ):

        recovery.read_recovery_payload(
            path,
            interview_id,
            checkpoint=True,
        )


def test_checkpoint_cannot_be_final_transcript(
    tmp_path,
    environment,
):

    interview_id = uuid4()

    path = make_file(
        tmp_path,
        interview_id,
        checkpoint=True,
    )

    with pytest.raises(
        ValueError,
        match="final transcript",
    ):

        recovery.read_recovery_payload(
            path,
            interview_id,
        )
