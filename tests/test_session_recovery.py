
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock
from uuid import uuid4

import pytest

from sqlalchemy.dialects import postgresql

from api.services.session_recovery import (
    RecoveryResult,
    recover_stale_sessions,
)


NOW = datetime(
    2026, 12, 9, 12, 0,
    tzinfo=timezone.utc,
)


def make_result(count):

    result = Mock()

    result.scalars.return_value.all.return_value = [
        uuid4()
        for _ in range(count)
    ]

    return result


def make_db(created=0, active=0):

    db = Mock()

    db.execute.side_effect = [
        make_result(created),
        make_result(active),
    ]

    return db


def compile_statement(statement):

    return statement.compile(
        dialect=postgresql.dialect()
    )


def test_empty_recovery_result():

    result = RecoveryResult()

    assert result.expired_created == 0
    assert result.expired_active == 0
    assert result.total == 0


def test_recovery_result_total():

    result = RecoveryResult(
        expired_created=3,
        expired_active=2,
    )

    assert result.total == 5


def test_no_expired_interviews():

    db = make_db()

    result = recover_stale_sessions(
        db,
        now=NOW,
    )

    assert result.total == 0
    assert db.execute.call_count == 2


def test_recovery_counts_expired_interviews():

    db = make_db(
        created=3,
        active=2,
    )

    result = recover_stale_sessions(
        db,
        now=NOW,
    )

    assert result.expired_created == 3
    assert result.expired_active == 2
    assert result.total == 5


def test_created_session_update_conditions():

    db = make_db()

    recover_stale_sessions(
        db,
        now=NOW,
    )

    statement = db.execute.call_args_list[0].args[0]

    compiled = compile_statement(statement)

    sql = str(compiled)
    params = compiled.params

    assert "UPDATE interviews" in sql
    assert "interviews.status =" in sql
    assert "interviews.created_at <=" in sql
    assert "interviews.started_at IS NULL" in sql
    assert "interviews.ended_at IS NULL" in sql

    assert "created" in params.values()
    assert "failed" in params.values()

    assert params["end_reason"] == (
        "session_not_started"
    )

    assert params["duration_seconds"] == 0.0

    assert params["ended_at"] == NOW

    assert NOW - timedelta(minutes=60) in (
        params.values()
    )


def test_active_session_update_conditions():

    db = make_db()

    recover_stale_sessions(
        db,
        now=NOW,
    )

    statement = db.execute.call_args_list[1].args[0]

    compiled = compile_statement(statement)

    sql = str(compiled)
    params = compiled.params

    assert "interviews.status =" in sql
    assert "interviews.started_at IS NOT NULL" in sql
    assert "interviews.started_at <=" in sql
    assert "interviews.ended_at IS NULL" in sql

    assert "in_progress" in params.values()
    assert "failed" in params.values()

    assert params["end_reason"] == "stale_session"

    assert params["ended_at"] == NOW

    assert "duration_seconds" not in params

    assert NOW - timedelta(minutes=60) in (
        params.values()
    )


def test_custom_conservative_timeouts():

    db = make_db()

    recover_stale_sessions(
        db,
        now=NOW,
        created_timeout_minutes=90,
        active_timeout_minutes=120,
    )

    created = compile_statement(
        db.execute.call_args_list[0].args[0]
    )

    active = compile_statement(
        db.execute.call_args_list[1].args[0]
    )

    assert NOW - timedelta(minutes=90) in (
        created.params.values()
    )

    assert NOW - timedelta(minutes=120) in (
        active.params.values()
    )


@pytest.mark.parametrize(
    "timeout",
    [
        -1,
        0,
        15,
        59,
        True,
        60.5,
        "60",
        None,
    ],
)
@pytest.mark.parametrize(
    "parameter",
    [
        "created_timeout_minutes",
        "active_timeout_minutes",
    ],
)
def test_invalid_timeout_rejected(
    timeout,
    parameter,
):

    db = make_db()

    with pytest.raises(ValueError):

        recover_stale_sessions(
            db,
            now=NOW,
            **{parameter: timeout},
        )

    db.execute.assert_not_called()


@pytest.mark.parametrize(
    "invalid_now",
    [
        datetime(2026, 12, 9),
        "2026-12-09",
        123,
    ],
)
def test_invalid_recovery_time(invalid_now):

    db = make_db()

    with pytest.raises(ValueError):

        recover_stale_sessions(
            db,
            now=invalid_now,
        )

    db.execute.assert_not_called()


def test_timezone_normalization():

    db = make_db()

    local_timezone = timezone(
        timedelta(hours=5, minutes=30)
    )

    recover_stale_sessions(
        db,
        now=NOW.astimezone(local_timezone),
    )

    statement = compile_statement(
        db.execute.call_args_list[0].args[0]
    )

    assert statement.params["ended_at"] == NOW

    assert (
        statement.params["ended_at"].tzinfo
        == timezone.utc
    )


def test_caller_controls_transaction():

    db = make_db()

    recover_stale_sessions(
        db,
        now=NOW,
    )

    db.commit.assert_not_called()
    db.rollback.assert_not_called()
    db.close.assert_not_called()


def test_database_error_propagates():

    db = Mock()

    db.execute.side_effect = RuntimeError(
        "Database unavailable"
    )

    with pytest.raises(
        RuntimeError,
        match="Database unavailable",
    ):

        recover_stale_sessions(
            db,
            now=NOW,
        )

    db.commit.assert_not_called()


def test_repeated_recovery_reports_no_new_expirations():

    db = Mock()

    db.execute.side_effect = [
        make_result(2),
        make_result(1),
        make_result(0),
        make_result(0),
    ]

    first = recover_stale_sessions(
        db,
        now=NOW,
    )

    second = recover_stale_sessions(
        db,
        now=NOW,
    )

    assert first.total == 3
    assert second.total == 0
