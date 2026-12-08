"""Tests for cloud transcript persistence."""

import json

from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from agent import cloud_persistence as service


@pytest.fixture
def interview_id():
    return uuid4()


@pytest.fixture
def transcript_file(
    tmp_path,
    interview_id,
):

    path = tmp_path / "transcript.json"

    payload = {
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
        "elapsed_minutes": 1.5,
        "end_reason": "candidate_requested",
    }

    path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    return path


@pytest.mark.asyncio
async def test_persist_cloud_transcript(
    monkeypatch,
    interview_id,
    transcript_file,
):

    expected_id = uuid4()

    saver = MagicMock(
        return_value=expected_id
    )

    monkeypatch.setattr(
        service,
        "save_transcript",
        saver,
    )

    result = await service.persist_cloud_transcript(
        interview_id,
        transcript_file,
    )

    assert result == expected_id

    expected_payload = json.loads(
        transcript_file.read_text(
            encoding="utf-8"
        )
    )

    saver.assert_called_once_with(
        interview_id,
        expected_payload,
    )


@pytest.mark.asyncio
async def test_missing_transcript_file(
    monkeypatch,
    interview_id,
    tmp_path,
):

    saver = MagicMock()

    monkeypatch.setattr(
        service,
        "save_transcript",
        saver,
    )

    with pytest.raises(FileNotFoundError):

        await service.persist_cloud_transcript(
            interview_id,
            tmp_path / "missing.json",
        )

    saver.assert_not_called()


@pytest.mark.asyncio
async def test_invalid_transcript_json(
    monkeypatch,
    interview_id,
    tmp_path,
):

    path = tmp_path / "invalid.json"

    path.write_text(
        "invalid JSON",
        encoding="utf-8",
    )

    saver = MagicMock()

    monkeypatch.setattr(
        service,
        "save_transcript",
        saver,
    )

    with pytest.raises(json.JSONDecodeError):

        await service.persist_cloud_transcript(
            interview_id,
            path,
        )

    saver.assert_not_called()


@pytest.mark.asyncio
async def test_database_failure_preserves_local_file(
    monkeypatch,
    interview_id,
    transcript_file,
):

    original_content = transcript_file.read_text(
        encoding="utf-8"
    )

    saver = MagicMock(
        side_effect=RuntimeError(
            "Database unavailable."
        )
    )

    monkeypatch.setattr(
        service,
        "save_transcript",
        saver,
    )

    with pytest.raises(
        RuntimeError,
        match="Database unavailable",
    ):

        await service.persist_cloud_transcript(
            interview_id,
            transcript_file,
        )

    assert transcript_file.exists()

    assert (
        transcript_file.read_text(
            encoding="utf-8"
        )
        == original_content
    )


@pytest.mark.asyncio
async def test_duplicate_persistence(
    monkeypatch,
    interview_id,
    transcript_file,
):

    expected_id = uuid4()

    saver = MagicMock(
        return_value=expected_id
    )

    monkeypatch.setattr(
        service,
        "save_transcript",
        saver,
    )

    first = await service.persist_cloud_transcript(
        interview_id,
        transcript_file,
    )

    second = await service.persist_cloud_transcript(
        interview_id,
        transcript_file,
    )

    assert first == second

    assert saver.call_count == 2