"""Tests for database transcript persistence."""

import json

from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from api.services import transcript_service as service


@pytest.fixture
def interview_id():
    return uuid4()


@pytest.fixture
def payload(interview_id):

    return {
        "interview_id": str(interview_id),
        "job_id": str(uuid4()),
        "resume_id": str(uuid4()),
        "skills": {
            "Python": {
                "priority": "must",
                "evidence": [],
            },
        },
        "utterances": [],
        "question_history": [],
        "non_answer_turns": {},
        "skipped_questions": {},
        "elapsed_minutes": 1.5,
        "end_reason": "candidate_requested",
    }


@pytest.fixture
def database(monkeypatch, payload):

    db = MagicMock()

    db.get.return_value = SimpleNamespace(
        id=payload["interview_id"],
        job_id=service.UUID(payload["job_id"]),
        resume_id=service.UUID(payload["resume_id"]),
        status="completed",
    )

    session_factory = MagicMock()

    session_factory.return_value.__enter__.return_value = db

    monkeypatch.setattr(
        service,
        "Session",
        session_factory,
    )

    monkeypatch.setattr(
        service,
        "get_engine",
        MagicMock(),
    )

    return db


def test_valid_transcript(
    interview_id,
    payload,
):

    result = service.validate_transcript(
        interview_id,
        payload,
    )

    assert result == payload


def test_invalid_payload(interview_id):

    with pytest.raises(
        service.TranscriptValidationError
    ):

        service.validate_transcript(
            interview_id,
            [],
        )


def test_mismatched_interview_id(
    interview_id,
    payload,
):

    payload["interview_id"] = str(uuid4())

    with pytest.raises(
        service.TranscriptValidationError
    ):

        service.validate_transcript(
            interview_id,
            payload,
        )


def test_missing_interview_id(
    interview_id,
    payload,
):

    del payload["interview_id"]

    with pytest.raises(
        service.TranscriptValidationError
    ):

        service.validate_transcript(
            interview_id,
            payload,
        )


def test_checkpoint_rejected(
    interview_id,
    payload,
):

    payload["checkpoint"] = True

    with pytest.raises(
        service.TranscriptValidationError
    ):

        service.validate_transcript(
            interview_id,
            payload,
        )


@pytest.mark.parametrize(
    "duration",
    [-1, float("nan"), float("inf")],
)
def test_invalid_duration(
    interview_id,
    payload,
    duration,
):

    payload["elapsed_minutes"] = duration

    with pytest.raises(
        service.TranscriptValidationError
    ):

        service.validate_transcript(
            interview_id,
            payload,
        )


@pytest.mark.parametrize(
    "field",
    ["job_id", "resume_id"],
)
def test_invalid_related_id(
    interview_id,
    payload,
    field,
):

    payload[field] = "invalid-id"

    with pytest.raises(
        service.TranscriptValidationError
    ):

        service.validate_transcript(
            interview_id,
            payload,
        )


def test_empty_skills(
    interview_id,
    payload,
):

    payload["skills"] = {}

    with pytest.raises(
        service.TranscriptValidationError
    ):

        service.validate_transcript(
            interview_id,
            payload,
        )


def test_transcript_size_limit(
    monkeypatch,
    interview_id,
    payload,
):

    monkeypatch.setattr(
        service,
        "MAX_TRANSCRIPT_BYTES",
        10,
    )

    with pytest.raises(
        service.TranscriptValidationError
    ):

        service.validate_transcript(
            interview_id,
            payload,
        )


def test_json_keys_normalized(
    interview_id,
    payload,
):

    payload["non_answer_turns"] = {
        1: "candidate_requested",
    }

    result = service.validate_transcript(
        interview_id,
        payload,
    )

    assert result["non_answer_turns"] == {
        "1": "candidate_requested",
    }

    json.dumps(result, allow_nan=False)


def test_save_transcript(
    interview_id,
    payload,
    database,
):

    transcript_id = uuid4()

    database.execute.return_value.scalar_one_or_none.return_value = (
        transcript_id
    )

    result = service.save_transcript(
        interview_id,
        payload,
    )

    assert result == transcript_id

    database.execute.assert_called_once()

    statement = database.execute.call_args.args[0]

    assert "ON CONFLICT" in str(statement)
    assert "DO NOTHING" in str(statement)


def test_duplicate_transcript_returns_existing_id(
    interview_id,
    payload,
    database,
):

    existing_id = uuid4()

    insert_result = MagicMock()

    insert_result.scalar_one_or_none.return_value = None

    select_result = MagicMock()

    select_result.scalar_one.return_value = existing_id

    database.execute.side_effect = [
        insert_result,
        select_result,
    ]

    result = service.save_transcript(
        interview_id,
        payload,
    )

    assert result == existing_id
    assert database.execute.call_count == 2


def test_missing_interview(
    interview_id,
    payload,
    database,
):

    database.get.return_value = None

    with pytest.raises(
        service.TranscriptInterviewNotFoundError
    ):

        service.save_transcript(
            interview_id,
            payload,
        )

    database.execute.assert_not_called()


def test_unstarted_interview(
    interview_id,
    payload,
    database,
):

    database.get.return_value.status = "created"

    with pytest.raises(
        service.TranscriptValidationError
    ):

        service.save_transcript(
            interview_id,
            payload,
        )

    database.execute.assert_not_called()


def test_job_id_mismatch(
    interview_id,
    payload,
    database,
):

    database.get.return_value.job_id = uuid4()

    with pytest.raises(
        service.TranscriptValidationError
    ):

        service.save_transcript(
            interview_id,
            payload,
        )

    database.execute.assert_not_called()


def test_resume_id_mismatch(
    interview_id,
    payload,
    database,
):

    database.get.return_value.resume_id = uuid4()

    with pytest.raises(
        service.TranscriptValidationError
    ):

        service.save_transcript(
            interview_id,
            payload,
        )

    database.execute.assert_not_called()


def test_get_transcript(interview_id):

    db = MagicMock()

    expected = SimpleNamespace(
        interview_id=interview_id,
        transcript_data={},
    )

    db.execute.return_value.scalar_one_or_none.return_value = (
        expected
    )

    result = service.get_transcript(
        db,
        interview_id,
    )

    assert result is expected


def test_get_missing_transcript(interview_id):

    db = MagicMock()

    db.execute.return_value.scalar_one_or_none.return_value = None

    assert service.get_transcript(
        db,
        interview_id,
    ) is None