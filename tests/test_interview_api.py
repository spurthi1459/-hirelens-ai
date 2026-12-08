from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from fastapi.testclient import TestClient

from api.database import get_db
from api.main import app
from api.models import Job, Resume
from api.schemas import InterviewCreate

from api.services import (
    interview_service,
    livekit_service,
)


JOB_ID = uuid4()
RESUME_ID = uuid4()
INTERVIEW_ID = uuid4()

ROOM_NAME = f"hirelens-{INTERVIEW_ID.hex}"

PAYLOAD = {
    "job_id": str(JOB_ID),
    "resume_id": str(RESUME_ID),
}


def sample_interview(status="created"):

    return SimpleNamespace(
        id=INTERVIEW_ID,
        job_id=JOB_ID,
        resume_id=RESUME_ID,
        status=status,
        room_name=ROOM_NAME,
        end_reason=None,
        duration_seconds=None,
        created_at=datetime.now(timezone.utc),
        started_at=None,
        ended_at=None,
    )


@pytest.fixture
def client():

    app.dependency_overrides[get_db] = lambda: object()

    try:

        with TestClient(app) as test_client:
            yield test_client

    finally:

        app.dependency_overrides.pop(
            get_db,
            None,
        )


def test_create_interview(client, monkeypatch):

    monkeypatch.setattr(
        interview_service,
        "create_interview",
        lambda db, payload: sample_interview(),
    )

    response = client.post(
        "/interviews",
        json=PAYLOAD,
    )

    assert response.status_code == 201

    data = response.json()

    assert data["id"] == str(INTERVIEW_ID)
    assert data["status"] == "created"
    assert data["room_name"] == ROOM_NAME


@pytest.mark.parametrize(
    "error",
    [
        interview_service.JobNotFoundError(
            "Job not found."
        ),
        interview_service.ResumeNotFoundError(
            "Resume not found."
        ),
    ],
)
def test_missing_reference(
    client,
    monkeypatch,
    error,
):

    def fail(db, payload):
        raise error

    monkeypatch.setattr(
        interview_service,
        "create_interview",
        fail,
    )

    response = client.post(
        "/interviews",
        json=PAYLOAD,
    )

    assert response.status_code == 404


def test_invalid_interview_content(
    client,
    monkeypatch,
):

    def fail(db, payload):

        raise interview_service.InterviewValidationError(
            "Resume has no usable content."
        )

    monkeypatch.setattr(
        interview_service,
        "create_interview",
        fail,
    )

    response = client.post(
        "/interviews",
        json=PAYLOAD,
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"job_id": str(JOB_ID)},
        {"resume_id": str(RESUME_ID)},
        {
            "job_id": "invalid",
            "resume_id": str(RESUME_ID),
        },
        {
            **PAYLOAD,
            "status": "completed",
        },
    ],
)
def test_invalid_create_payload(client, payload):

    response = client.post(
        "/interviews",
        json=payload,
    )

    assert response.status_code == 422


def test_get_interview(client, monkeypatch):

    monkeypatch.setattr(
        interview_service,
        "get_interview",
        lambda db, interview_id: sample_interview(),
    )

    response = client.get(
        f"/interviews/{INTERVIEW_ID}"
    )

    assert response.status_code == 200
    assert response.json()["id"] == str(INTERVIEW_ID)


def test_interview_not_found(client, monkeypatch):

    monkeypatch.setattr(
        interview_service,
        "get_interview",
        lambda db, interview_id: None,
    )

    response = client.get(
        f"/interviews/{uuid4()}"
    )

    assert response.status_code == 404


def test_invalid_interview_id(client):

    response = client.get(
        "/interviews/invalid"
    )

    assert response.status_code == 422


def test_create_token(client, monkeypatch):

    monkeypatch.setattr(
        interview_service,
        "get_interview",
        lambda db, interview_id: sample_interview(),
    )

    monkeypatch.setenv(
        "LIVEKIT_URL",
        "wss://example.livekit.cloud",
    )

    monkeypatch.setenv(
        "LIVEKIT_API_KEY",
        "test-key",
    )

    monkeypatch.setenv(
        "LIVEKIT_API_SECRET",
        "test-secret-at-least-32-characters-long",
    )

    response = client.post(
        f"/interviews/{INTERVIEW_ID}/token"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["token"]
    assert data["room_name"] == ROOM_NAME
    assert data["expires_in"] == 300

    assert (
        response.headers["Cache-Control"]
        == "no-store"
    )


@pytest.mark.parametrize(
    "interview_status",
    [
        "in_progress",
        "completed",
        "cancelled",
        "failed",
    ],
)
def test_token_invalid_status(
    client,
    monkeypatch,
    interview_status,
):

    monkeypatch.setattr(
        interview_service,
        "get_interview",
        lambda db, interview_id: sample_interview(
            interview_status
        ),
    )

    response = client.post(
        f"/interviews/{INTERVIEW_ID}/token"
    )

    assert response.status_code == 409


def test_token_interview_not_found(
    client,
    monkeypatch,
):

    monkeypatch.setattr(
        interview_service,
        "get_interview",
        lambda db, interview_id: None,
    )

    response = client.post(
        f"/interviews/{uuid4()}/token"
    )

    assert response.status_code == 404


def test_token_missing_configuration(
    client,
    monkeypatch,
):

    monkeypatch.setattr(
        interview_service,
        "get_interview",
        lambda db, interview_id: sample_interview(),
    )

    def fail(**kwargs):

        raise livekit_service.LiveKitConfigurationError(
            "Missing configuration."
        )

    monkeypatch.setattr(
        livekit_service,
        "create_candidate_token",
        fail,
    )

    response = client.post(
        f"/interviews/{INTERVIEW_ID}/token"
    )

    assert response.status_code == 503


def test_service_creates_interview():

    db = MagicMock()

    job = SimpleNamespace(
        skills={"Python": "must"}
    )

    resume = SimpleNamespace(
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

    def lookup(model, record_id):

        if model is Job:
            return job

        if model is Resume:
            return resume

        return None

    db.get.side_effect = lookup

    result = interview_service.create_interview(
        db,
        InterviewCreate(**PAYLOAD),
    )

    assert result.status == "created"
    assert result.job_id == JOB_ID
    assert result.resume_id == RESUME_ID

    assert (
        result.room_name
        == f"hirelens-{result.id.hex}"
    )

    db.add.assert_called_once_with(result)
    db.commit.assert_called_once()
    db.refresh.assert_called_once_with(result)


def test_service_rejects_missing_job():

    db = MagicMock()
    db.get.return_value = None

    with pytest.raises(
        interview_service.JobNotFoundError
    ):

        interview_service.create_interview(
            db,
            InterviewCreate(**PAYLOAD),
        )

    db.add.assert_not_called()
    db.commit.assert_not_called()


def test_service_rejects_missing_resume():

    db = MagicMock()

    db.get.side_effect = [
        SimpleNamespace(
            skills={"Python": "must"}
        ),
        None,
    ]

    with pytest.raises(
        interview_service.ResumeNotFoundError
    ):

        interview_service.create_interview(
            db,
            InterviewCreate(**PAYLOAD),
        )

    db.commit.assert_not_called()


def test_service_rejects_empty_resume():

    db = MagicMock()

    db.get.side_effect = [
        SimpleNamespace(
            skills={"Python": "must"}
        ),
        SimpleNamespace(
            chunk_count=0,
            chunks=[],
        ),
    ]

    with pytest.raises(
        interview_service.InterviewValidationError
    ):

        interview_service.create_interview(
            db,
            InterviewCreate(**PAYLOAD),
        )

    db.commit.assert_not_called()