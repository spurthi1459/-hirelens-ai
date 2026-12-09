
from unittest.mock import MagicMock, Mock

import pytest

from api.services import recovery_service as recovery

from api.services.session_recovery import RecoveryResult

from api.services.transcript_recovery import (
    TranscriptRecoveryResult,
)


@pytest.fixture
def environment(monkeypatch):

    db = MagicMock()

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

    sessions = Mock(
        return_value=RecoveryResult(
            expired_created=2,
            expired_active=1,
        )
    )

    transcripts = Mock(
        return_value=TranscriptRecoveryResult(
            recovered=1,
            skipped=2,
            errors=0,
        )
    )

    monkeypatch.setattr(
        recovery,
        "recover_stale_sessions",
        sessions,
    )

    monkeypatch.setattr(
        recovery,
        "recover_local_transcripts",
        transcripts,
    )

    return db, sessions, transcripts


def test_recovery_summary(
    environment,
    tmp_path,
):

    db, sessions, transcripts = environment

    result = recovery.run_recovery(tmp_path)

    assert result.sessions.total == 3
    assert result.transcripts.recovered == 1
    assert result.transcripts.skipped == 2
    assert result.transcripts.errors == 0

    sessions.assert_called_once_with(db)


def test_recovery_uses_transaction(
    environment,
    tmp_path,
):

    db, sessions, transcripts = environment

    recovery.run_recovery(tmp_path)

    db.begin.assert_called_once()


def test_checkpoint_recovery_disabled(
    environment,
    tmp_path,
):

    db, sessions, transcripts = environment

    recovery.run_recovery(tmp_path)

    transcripts.assert_called_once_with(
        tmp_path,
        include_checkpoints=False,
    )


def test_checkpoint_recovery_explicitly_enabled(
    environment,
    tmp_path,
):

    db, sessions, transcripts = environment

    recovery.run_recovery(
        tmp_path,
        include_checkpoints=True,
    )

    transcripts.assert_called_once_with(
        tmp_path,
        include_checkpoints=True,
    )


def test_session_recovery_failure_stops_pipeline(
    environment,
    tmp_path,
):

    db, sessions, transcripts = environment

    sessions.side_effect = RuntimeError(
        "Database unavailable"
    )

    with pytest.raises(RuntimeError):

        recovery.run_recovery(tmp_path)

    transcripts.assert_not_called()


def test_transcript_recovery_runs_after_transaction(
    environment,
    tmp_path,
):

    db, sessions, transcripts = environment

    def recover_transcripts(*args, **kwargs):

        db.begin.return_value.__exit__.assert_called_once()

        return TranscriptRecoveryResult()

    transcripts.side_effect = recover_transcripts

    recovery.run_recovery(tmp_path)

    transcripts.assert_called_once()
