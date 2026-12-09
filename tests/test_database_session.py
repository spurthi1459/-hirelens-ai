
"""Tests for database interview session management."""

from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from agent import database_session as service
from api.models import Job, Resume
from api.auth import OWNER_ID
from agent.limits import OWNER_LIMITS, DEMO_LIMITS
from sqlalchemy.dialects import postgresql


@pytest.fixture
def mock_database(monkeypatch):

    db = MagicMock()

    session = MagicMock()

    session.__enter__.return_value = db

    monkeypatch.setattr(
        service,
        "Session",
        MagicMock(return_value=session),
    )

    monkeypatch.setattr(
        service,
        "get_engine",
        MagicMock(),
    )

    return db


def test_skill_order():

    result = service.order_skills(
        {
            "Docker": "nice",
            "RAG": "should",
            "Python": "must",
            "FastAPI": "should",
            "LLM tool calling": "must",
        }
    )

    assert list(result) == [
        "LLM tool calling",
        "Python",
        "FastAPI",
        "RAG",
        "Docker",
    ]


@pytest.mark.parametrize(
    "skills",
    [
        {},
        [],
        {"Python": "unknown"},
        {"": "must"},
        {"Python": None},
    ],
)
def test_invalid_skills(skills):

    with pytest.raises(
        service.InterviewSessionError
    ):
        service.order_skills(skills)


def test_claim_interview(mock_database):

    interview_id = uuid4()
    job_id = uuid4()
    resume_id = uuid4()

    room_name = f"hirelens-{interview_id.hex}"

    mock_database.execute.return_value.one_or_none.return_value = (
        SimpleNamespace(
            job_id=job_id,
            resume_id=resume_id,
            owner_id=OWNER_ID,
        )
    )

    job = SimpleNamespace(
        id=job_id,
        owner_id=OWNER_ID,
        title="AI Engineer",
        skills={"Python": "must"},
    )

    resume = SimpleNamespace(
        id=resume_id,
        owner_id=OWNER_ID,
        chunk_count=1,
        chunks=[
            {
                "id": "c1",
                "section": "projects",
                "text": "Python generator project",
                "is_claim": True,
            }
        ],
    )

    def get_record(model, record_id):

        if model is Job:
            return job

        if model is Resume:
            return resume

        return None

    mock_database.get.side_effect = get_record

    result = service.claim_interview(
        interview_id,
        room_name,
    )

    assert result.interview_id == str(interview_id)
    assert result.job_id == str(job_id)
    assert result.resume_id == str(resume_id)
    assert result.skills == {"Python": "must"}
    assert len(result.resume_chunks) == 1
    assert result.limits == OWNER_LIMITS

    mock_database.execute.assert_called_once()


def test_claim_invalid_uuid():

    with pytest.raises(
        service.InterviewSessionError,
        match="Invalid interview ID",
    ):
        service.claim_interview(
            "invalid",
            "invalid-room",
        )


def test_claim_wrong_room():

    with pytest.raises(
        service.InterviewSessionError,
        match="room does not match",
    ):
        service.claim_interview(
            uuid4(),
            "wrong-room",
        )


def test_duplicate_claim(mock_database):

    interview_id = uuid4()

    mock_database.execute.return_value.one_or_none.return_value = None

    with pytest.raises(
        service.InterviewSessionError,
        match="no longer available",
    ):
        service.claim_interview(
            interview_id,
            f"hirelens-{interview_id.hex}",
        )


@pytest.mark.parametrize(
    "status",
    [
        "completed",
        "cancelled",
        "failed",
    ],
)
def test_finish_interview(
    mock_database,
    status,
):

    interview_id = uuid4()

    mock_database.execute.return_value.scalar_one_or_none.return_value = (
        interview_id
    )

    result = service.finish_interview(
        interview_id,
        status=status,
        end_reason="test_reason",
        duration_seconds=120.5,
    )

    assert result is True


def test_duplicate_finish(mock_database):

    mock_database.execute.return_value.scalar_one_or_none.return_value = None

    result = service.finish_interview(
        uuid4(),
        status="completed",
        end_reason="completed",
        duration_seconds=100,
    )

    assert result is False


def test_invalid_terminal_status():

    with pytest.raises(ValueError):
        service.finish_interview(
            uuid4(),
            status="created",
            end_reason="invalid",
            duration_seconds=10,
        )


@pytest.mark.parametrize(
    "duration",
    [
        -1,
        float("nan"),
        float("inf"),
        True,
    ],
)
def test_invalid_duration(duration):

    with pytest.raises(ValueError):
        service.finish_interview(
            uuid4(),
            status="completed",
            end_reason="completed",
            duration_seconds=duration,
        )


@pytest.mark.parametrize(
    "reason,finished,expected",
    [
        ("candidate_requested", True, "cancelled"),
        ("time_cap", True, "completed"),
        ("turn_cap", True, "completed"),
        ("completed", True, "completed"),
        ("session_shutdown", False, "failed"),
        (None, False, "failed"),
        (None, True, "failed"),
    ],
)
def test_terminal_status(
    reason,
    finished,
    expected,
):

    assert service.resolve_terminal_status(
        reason,
        finished=finished,
    ) == expected



# ==================================================
# DATABASE-BACKED INTERVIEW LIMITS
# ==================================================

@pytest.fixture
def owned_interview(mock_database, monkeypatch):

    monkeypatch.setenv("DEMO_MAX_MINUTES", "5")
    monkeypatch.setenv("DEMO_MAX_QUESTIONS", "6")

    interview_id = uuid4()
    owner_id = uuid4()
    job_id = uuid4()
    resume_id = uuid4()

    claimed = SimpleNamespace(
        job_id=job_id,
        resume_id=resume_id,
        owner_id=owner_id,
    )

    job = SimpleNamespace(
        id=job_id,
        owner_id=owner_id,
        title="AI Engineer",
        skills={"Python": "must"},
    )

    resume = SimpleNamespace(
        id=resume_id,
        owner_id=owner_id,
        chunk_count=1,
        chunks=[
            {
                "id": "c1",
                "section": "projects",
                "text": "Python project",
                "is_claim": True,
            }
        ],
    )

    mock_database.execute.return_value.one_or_none.return_value = (
        claimed
    )

    records = {
        (Job, job_id): job,
        (Resume, resume_id): resume,
    }

    mock_database.get.side_effect = (
        lambda model, record_id:
        records.get((model, record_id))
    )

    return SimpleNamespace(
        interview_id=interview_id,
        room_name=f"hirelens-{interview_id.hex}",
        claimed=claimed,
        job=job,
        resume=resume,
        db=mock_database,
    )


def claim_owned(data):

    return service.claim_interview(
        data.interview_id,
        data.room_name,
    )


def test_claim_demo_limits(owned_interview):

    result = claim_owned(owned_interview)

    assert result.limits == DEMO_LIMITS
    assert result.limits.max_minutes == 5
    assert result.limits.max_questions == 6
    assert result.limits.warning_minutes == 4


def test_claim_owner_limits(owned_interview):

    owned_interview.claimed.owner_id = OWNER_ID
    owned_interview.job.owner_id = OWNER_ID
    owned_interview.resume.owner_id = OWNER_ID

    result = claim_owned(owned_interview)

    assert result.limits == OWNER_LIMITS


def test_claim_reduced_demo_limits(
    owned_interview,
    monkeypatch,
):

    monkeypatch.setenv("DEMO_MAX_MINUTES", "3")
    monkeypatch.setenv("DEMO_MAX_QUESTIONS", "4")

    result = claim_owned(owned_interview)

    assert result.limits.max_minutes == 3
    assert result.limits.max_questions == 4
    assert result.limits.warning_minutes == 2


@pytest.mark.parametrize(
    "minutes,questions",
    [
        ("6", "6"),
        ("5", "7"),
        ("invalid", "6"),
        ("5", "invalid"),
    ],
)
def test_claim_invalid_demo_limits(
    owned_interview,
    monkeypatch,
    minutes,
    questions,
):

    monkeypatch.setenv("DEMO_MAX_MINUTES", minutes)
    monkeypatch.setenv("DEMO_MAX_QUESTIONS", questions)

    with pytest.raises(
        service.InterviewSessionError,
        match="Invalid interview limits configuration",
    ):
        claim_owned(owned_interview)


@pytest.mark.parametrize(
    "resource",
    ["job", "resume"],
)
def test_claim_foreign_resource(
    owned_interview,
    resource,
):

    record = getattr(owned_interview, resource)
    record.owner_id = uuid4()

    with pytest.raises(
        service.InterviewSessionError,
        match="ownership mismatch",
    ):
        claim_owned(owned_interview)


def test_claim_invalid_owner(owned_interview):

    owned_interview.claimed.owner_id = None
    owned_interview.job.owner_id = None
    owned_interview.resume.owner_id = None

    with pytest.raises(
        service.InterviewSessionError,
        match="Invalid interview limits configuration",
    ):
        claim_owned(owned_interview)


def test_claim_returns_database_owner(owned_interview):

    claim_owned(owned_interview)

    statement = (
        owned_interview.db.execute.call_args.args[0]
    )

    sql = str(
        statement.compile(
            dialect=postgresql.dialect()
        )
    ).lower()

    assert "returning" in sql

    returning = sql.split("returning", 1)[1]

    assert "owner_id" in returning
    assert "job_id" in returning
    assert "resume_id" in returning


def test_owner_ignores_invalid_demo_configuration(
    owned_interview,
    monkeypatch,
):

    owned_interview.claimed.owner_id = OWNER_ID
    owned_interview.job.owner_id = OWNER_ID
    owned_interview.resume.owner_id = OWNER_ID

    monkeypatch.setenv("DEMO_MAX_MINUTES", "invalid")

    result = claim_owned(owned_interview)

    assert result.limits == OWNER_LIMITS
