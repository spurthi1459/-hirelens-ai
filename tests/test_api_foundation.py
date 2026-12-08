from fastapi.testclient import TestClient

from api.main import app
from api.database import Base
from api.models import (
    Job,
    Resume,
    Interview,
    Transcript,
    Report,
)


client = TestClient(app)


def test_root():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["service"] == "HireLens AI"


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_readiness_database_connected(monkeypatch):
    monkeypatch.setattr(
        "api.main.check_database",
        lambda: True,
    )

    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "database": "connected",
    }


def test_readiness_database_unavailable(monkeypatch):
    monkeypatch.setattr(
        "api.main.check_database",
        lambda: False,
    )

    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "database": "unavailable",
    }


def test_database_models_registered():
    expected_tables = {
        "jobs",
        "resumes",
        "interviews",
        "transcripts",
        "reports",
    }

    assert expected_tables.issubset(
        Base.metadata.tables.keys()
    )


def test_interview_foreign_keys():
    foreign_keys = {
        fk.target_fullname
        for fk in Interview.__table__.foreign_keys
    }

    assert foreign_keys == {
        "jobs.id",
        "resumes.id",
    }


def test_transcript_unique_interview():
    assert Transcript.__table__.c.interview_id.unique


def test_report_unique_interview():
    assert Report.__table__.c.interview_id.unique


def test_primary_keys():
    for model in (
        Job,
        Resume,
        Interview,
        Transcript,
        Report,
    ):
        assert model.__table__.c.id.primary_key


def test_swagger_documentation():
    response = client.get("/docs")

    assert response.status_code == 200