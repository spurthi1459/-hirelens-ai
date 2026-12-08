from datetime import datetime, timezone
from uuid import uuid4

import pytest

from fastapi.testclient import TestClient

from api.database import get_db
from api.main import app


JOB_ID = uuid4()

VALID_JOB = {
    "title": "AI Engineer (Agentic)",
    "description": "Build AI agents and RAG systems.",
    "skills": {
        "Python": "must",
        "LLM tool calling": "must",
        "RAG / retrieval": "should",
        "FastAPI": "should",
        "Docker": "nice",
    },
}


def sample_job():
    return {
        "id": JOB_ID,
        **VALID_JOB,
        "created_at": datetime.now(timezone.utc),
    }


@pytest.fixture
def client():

    app.dependency_overrides[get_db] = lambda: object()

    try:
        with TestClient(app) as test_client:
            yield test_client

    finally:
        app.dependency_overrides.pop(get_db, None)


def test_create_job(client, monkeypatch):

    monkeypatch.setattr(
        "api.services.job_service.create_job",
        lambda db, payload: sample_job(),
    )

    response = client.post(
        "/jobs",
        json=VALID_JOB,
    )

    assert response.status_code == 201
    assert response.json()["id"] == str(JOB_ID)
    assert response.json()["skills"] == VALID_JOB["skills"]


@pytest.mark.parametrize(
    "skills",
    [
        {},
        {"Python": "invalid"},
        {"": "must"},
        {"   ": "must"},
        {"Python": "must", "python": "should"},
        ["Python"],
    ],
)
def test_invalid_skills(client, skills):

    response = client.post(
        "/jobs",
        json={
            **VALID_JOB,
            "skills": skills,
        },
    )

    assert response.status_code == 422


def test_empty_title(client):

    response = client.post(
        "/jobs",
        json={
            **VALID_JOB,
            "title": "   ",
        },
    )

    assert response.status_code == 422


def test_missing_title(client):

    response = client.post(
        "/jobs",
        json={"skills": {"Python": "must"}},
    )

    assert response.status_code == 422


def test_list_jobs(client, monkeypatch):

    monkeypatch.setattr(
        "api.services.job_service.list_jobs",
        lambda db, offset, limit: [sample_job()],
    )

    response = client.get("/jobs")

    assert response.status_code == 200
    assert len(response.json()) == 1


def test_invalid_pagination(client):

    response = client.get("/jobs?limit=101")

    assert response.status_code == 422


def test_get_job(client, monkeypatch):

    monkeypatch.setattr(
        "api.services.job_service.get_job",
        lambda db, job_id: sample_job(),
    )

    response = client.get(f"/jobs/{JOB_ID}")

    assert response.status_code == 200
    assert response.json()["id"] == str(JOB_ID)


def test_job_not_found(client, monkeypatch):

    monkeypatch.setattr(
        "api.services.job_service.get_job",
        lambda db, job_id: None,
    )

    response = client.get(f"/jobs/{uuid4()}")

    assert response.status_code == 404


def test_invalid_job_id(client):

    response = client.get("/jobs/not-a-uuid")

    assert response.status_code == 422