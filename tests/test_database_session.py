
"""Tests for database interview session management."""

from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from agent import database_session as service
from api.models import Job, Resume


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
        )
    )

    job = SimpleNamespace(
        id=job_id,
        title="AI Engineer",
        skills={"Python": "must"},
    )

    resume = SimpleNamespace(
        id=resume_id,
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
