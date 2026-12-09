"""Demo quota and cost protection tests."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from sqlalchemy.dialects import postgresql

from api.auth import OWNER_ID
from api.models import Job, Resume
from api.schemas import InterviewCreate

from api.services import (
    quota_service,
    interview_service,
)

from api.routes.interviews import (
    create_interview as create_interview_route,
)

from api.auth import AuthIdentity
from fastapi import HTTPException


NOW = datetime(
    2026, 12, 9, 12, 0,
    tzinfo=timezone.utc,
)

DEMO_ID = uuid4()

PAYLOAD = InterviewCreate(
    job_id=uuid4(),
    resume_id=uuid4(),
)


@pytest.fixture(autouse=True)
def configure_quota(monkeypatch):

    monkeypatch.setenv(
        "DEMO_DAILY_LIMIT",
        "10",
    )


def quota_db(count, now=NOW):

    db = MagicMock()

    db.scalar.side_effect = [
        now,
        count,
    ]

    return db


def interview_db(owner_id, count=0):

    db = quota_db(count)

    job = SimpleNamespace(
        owner_id=owner_id,
        skills={"Python": "must"},
    )

    resume = SimpleNamespace(
        owner_id=owner_id,
        chunk_count=1,
        chunks=[
            {
                "id": "c1",
                "section": "skills",
                "text": "Python",
                "is_claim": False,
            }
        ],
    )

    records = {
        Job: job,
        Resume: resume,
    }

    db.get.side_effect = (
        lambda model, record_id:
        records.get(model)
    )

    return db


# --------------------------------------------------
# Configuration
# --------------------------------------------------

def test_default_daily_limit(monkeypatch):

    monkeypatch.delenv(
        "DEMO_DAILY_LIMIT",
        raising=False,
    )

    assert quota_service.get_daily_limit() == 10


@pytest.mark.parametrize(
    "value",
    ["0", "-1", "abc", "1.5", "1001", ""],
)
def test_invalid_daily_limit(monkeypatch, value):

    monkeypatch.setenv(
        "DEMO_DAILY_LIMIT",
        value,
    )

    with pytest.raises(
        quota_service.QuotaConfigurationError
    ):

        quota_service.get_daily_limit()


def test_custom_daily_limit(monkeypatch):

    monkeypatch.setenv(
        "DEMO_DAILY_LIMIT",
        "5",
    )

    assert quota_service.get_daily_limit() == 5


# --------------------------------------------------
# UTC daily reset
# --------------------------------------------------

def test_utc_day_bounds():

    start, end = quota_service.utc_day_bounds(NOW)

    assert start == datetime(
        2026, 12, 9,
        tzinfo=timezone.utc,
    )

    assert end == datetime(
        2026, 12, 10,
        tzinfo=timezone.utc,
    )


def test_non_utc_timezone_normalized():

    local = datetime(
        2026, 12, 10, 2, 0,
        tzinfo=timezone(
            timedelta(hours=5, minutes=30)
        ),
    )

    start, end = quota_service.utc_day_bounds(local)

    assert start.day == 9
    assert end.day == 10


def test_naive_datetime_rejected():

    with pytest.raises(ValueError):

        quota_service.utc_day_bounds(
            datetime(2026, 12, 9)
        )


# --------------------------------------------------
# Quota boundaries
# --------------------------------------------------

@pytest.mark.parametrize(
    "count",
    [0, 1, 5, 9],
)
def test_quota_allows_available_capacity(count):

    db = quota_db(count)

    result = quota_service.enforce_demo_quota(db)

    assert result == NOW

    db.commit.assert_not_called()


@pytest.mark.parametrize(
    "count",
    [10, 11, 100],
)
def test_quota_blocks_exhausted_capacity(count):

    db = quota_db(count)

    with pytest.raises(
        quota_service.DemoQuotaExceededError
    ) as exc:

        quota_service.enforce_demo_quota(db)

    assert exc.value.retry_after > 0

    db.commit.assert_not_called()


def test_custom_limit_enforced(monkeypatch):

    monkeypatch.setenv(
        "DEMO_DAILY_LIMIT",
        "3",
    )

    db = quota_db(3)

    with pytest.raises(
        quota_service.DemoQuotaExceededError
    ):

        quota_service.enforce_demo_quota(db)


def test_retry_after_near_midnight():

    now = datetime(
        2026, 12, 9,
        23, 59, 59,
        tzinfo=timezone.utc,
    )

    db = quota_db(10, now)

    with pytest.raises(
        quota_service.DemoQuotaExceededError
    ) as exc:

        quota_service.enforce_demo_quota(db)

    assert 1 <= exc.value.retry_after <= 2


# --------------------------------------------------
# SQL and transaction protection
# --------------------------------------------------

def test_transaction_lock_acquired_before_count():

    db = quota_db(0)

    quota_service.enforce_demo_quota(db)

    calls = db.method_calls

    assert calls[0][0] == "execute"

    assert "pg_advisory_xact_lock" in str(
        calls[0][1][0]
    )

    assert calls[1][0] == "scalar"
    assert calls[2][0] == "scalar"


def test_count_is_global_and_excludes_owner():

    db = quota_db(0)

    quota_service.enforce_demo_quota(db)

    statement = db.scalar.call_args_list[1].args[0]

    compiled = statement.compile(
        dialect=postgresql.dialect()
    )

    sql = str(compiled)
    values = list(compiled.params.values())

    start, end = quota_service.utc_day_bounds(NOW)

    assert "interviews.owner_id !=" in sql

    assert OWNER_ID in values
    assert start in values
    assert end in values

    assert "interviews.created_at >=" in sql
    assert "interviews.created_at <" in sql

    # Every status counts, including abandoned attempts.
    assert "interviews.status" not in sql


def test_missing_database_clock_fails_closed():

    db = quota_db(0, now=None)

    with pytest.raises(
        quota_service.QuotaConfigurationError
    ):

        quota_service.enforce_demo_quota(db)


def test_missing_count_fails_closed():

    db = quota_db(None)

    with pytest.raises(
        quota_service.QuotaConfigurationError
    ):

        quota_service.enforce_demo_quota(db)


# --------------------------------------------------
# Interview creation integration
# --------------------------------------------------

def test_demo_creation_below_limit():

    db = interview_db(DEMO_ID, count=9)

    interview = interview_service.create_interview(
        db,
        PAYLOAD,
        owner_id=DEMO_ID,
    )

    assert interview.owner_id == DEMO_ID
    assert interview.created_at == NOW

    db.add.assert_called_once_with(interview)
    db.commit.assert_called_once()


def test_demo_creation_blocked_at_limit():

    db = interview_db(DEMO_ID, count=10)

    with pytest.raises(
        quota_service.DemoQuotaExceededError
    ):

        interview_service.create_interview(
            db,
            PAYLOAD,
            owner_id=DEMO_ID,
        )

    db.add.assert_not_called()
    db.commit.assert_not_called()


def test_owner_exempt_from_demo_quota():

    db = interview_db(OWNER_ID, count=10)

    interview = interview_service.create_interview(
        db,
        PAYLOAD,
        owner_id=OWNER_ID,
    )

    assert interview.owner_id == OWNER_ID

    db.execute.assert_not_called()
    db.scalar.assert_not_called()
    db.commit.assert_called_once()


def test_invalid_job_does_not_consume_quota():

    db = interview_db(DEMO_ID)

    db.get.side_effect = None
    db.get.return_value = None

    with pytest.raises(
        interview_service.JobNotFoundError
    ):

        interview_service.create_interview(
            db,
            PAYLOAD,
            owner_id=DEMO_ID,
        )

    db.execute.assert_not_called()
    db.commit.assert_not_called()


def test_foreign_resume_does_not_consume_quota():

    db = interview_db(DEMO_ID)

    db.get.side_effect = [
        SimpleNamespace(
            owner_id=DEMO_ID,
            skills={"Python": "must"},
        ),
        SimpleNamespace(
            owner_id=uuid4(),
            chunk_count=1,
            chunks=[{"text": "Python"}],
        ),
    ]

    with pytest.raises(
        interview_service.ResumeNotFoundError
    ):

        interview_service.create_interview(
            db,
            PAYLOAD,
            owner_id=DEMO_ID,
        )

    db.execute.assert_not_called()
    db.commit.assert_not_called()


# --------------------------------------------------
# Route error handling
# --------------------------------------------------

def test_quota_error_returns_429():

    db = interview_db(DEMO_ID, count=10)

    identity = AuthIdentity(
        session_id=DEMO_ID,
        role="demo",
    )

    with pytest.raises(HTTPException) as exc:

        create_interview_route(
            payload=PAYLOAD,
            db=db,
            identity=identity,
        )

    assert exc.value.status_code == 429

    assert int(
        exc.value.headers["Retry-After"]
    ) > 0

    db.rollback.assert_called_once()
    db.commit.assert_not_called()


def test_invalid_quota_config_returns_503(monkeypatch):

    monkeypatch.setenv(
        "DEMO_DAILY_LIMIT",
        "invalid",
    )

    db = interview_db(DEMO_ID)

    identity = AuthIdentity(
        session_id=DEMO_ID,
        role="demo",
    )

    with pytest.raises(HTTPException) as exc:

        create_interview_route(
            payload=PAYLOAD,
            db=db,
            identity=identity,
        )

    assert exc.value.status_code == 503

    db.rollback.assert_called_once()
    db.commit.assert_not_called()
