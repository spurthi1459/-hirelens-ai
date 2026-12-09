"""Authentication and cross-session resource isolation tests."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from fastapi.testclient import TestClient
from sqlalchemy.dialects import postgresql

from api.auth import (
    OWNER_ID,
    AuthIdentity,
    get_auth_settings,
    issue_token,
)

from api.database import get_db
from api.main import app
from api.models import Job, Resume, Interview
from api.schemas import InterviewCreate

from api.services import (
    job_service,
    resume_service,
    interview_service,
    livekit_service,
    report_service,
)


SESSION_A = uuid4()
SESSION_B = uuid4()

JOB_ID = uuid4()
RESUME_ID = uuid4()
INTERVIEW_ID = uuid4()

NOW = datetime.now(timezone.utc)

JOB_PAYLOAD = {
    "title": "AI Engineer",
    "description": "Build AI applications.",
    "skills": {"Python": "must"},
}

INTERVIEW_PAYLOAD = {
    "job_id": str(JOB_ID),
    "resume_id": str(RESUME_ID),
}

RESUME_CONTENT = b"""
Sample Candidate

Skills
Python, FastAPI, SQL

Projects
Document Assistant
- Built a RAG pipeline using Python and FAISS.
"""


def headers(session_id=SESSION_A, role="demo"):

    identity = AuthIdentity(
        session_id=session_id,
        role=role,
    )

    token = issue_token(
        identity,
        get_auth_settings(),
    )

    return {
        "Authorization": f"Bearer {token}"
    }


def sample_job(owner_id=SESSION_A):

    return Job(
        id=JOB_ID,
        owner_id=owner_id,
        title=JOB_PAYLOAD["title"],
        description=JOB_PAYLOAD["description"],
        skills=JOB_PAYLOAD["skills"],
        created_at=NOW,
    )


def sample_resume(owner_id=SESSION_A):

    return Resume(
        id=RESUME_ID,
        owner_id=owner_id,
        filename="resume.txt",
        parsed_content="Python",
        chunks=[
            {
                "id": "c1",
                "section": "skills",
                "text": "Python",
                "is_claim": False,
            }
        ],
        chunk_count=1,
        created_at=NOW,
    )


def sample_interview(
    owner_id=SESSION_A,
    status="created",
):

    return Interview(
        id=INTERVIEW_ID,
        owner_id=owner_id,
        job_id=JOB_ID,
        resume_id=RESUME_ID,
        status=status,
        room_name=f"hirelens-{INTERVIEW_ID.hex}",
        created_at=NOW,
    )


@pytest.fixture
def db():

    database = MagicMock()

    database.scalar.side_effect = [
        NOW,
        0,
    ]

    records = {
        (Job, JOB_ID): sample_job(),
        (Resume, RESUME_ID): sample_resume(),
        (Interview, INTERVIEW_ID): sample_interview(),
    }

    database.get.side_effect = (
        lambda model, record_id:
        records.get((model, record_id))
    )

    return database


@pytest.fixture
def client(monkeypatch, db):

    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("SESSION_RECOVERY_ENABLED", "false")

    monkeypatch.setenv(
        "AUTH_SIGNING_SECRET",
        "test-signing-secret-" * 4,
    )

    monkeypatch.setenv(
        "DEMO_ACCESS_CODE",
        "test-demo-access-code-12345",
    )

    monkeypatch.setenv(
        "OWNER_ACCESS_CODE",
        "test-owner-access-code-12345",
    )

    monkeypatch.setenv(
        "AUTH_TOKEN_TTL_SECONDS",
        "3600",
    )

    previous = app.dependency_overrides.copy()

    app.dependency_overrides[get_db] = lambda: db

    try:

        with TestClient(app) as test_client:
            yield test_client

    finally:

        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous)


# --------------------------------------------------
# Authentication required on every resource route
# --------------------------------------------------

PROTECTED_ROUTES = [
    ("POST", "/jobs", {"json": JOB_PAYLOAD}),
    ("GET", "/jobs", {}),
    ("GET", f"/jobs/{JOB_ID}", {}),
    (
        "POST",
        "/resumes/upload",
        {
            "files": {
                "file": (
                    "resume.txt",
                    RESUME_CONTENT,
                    "text/plain",
                )
            }
        },
    ),
    ("GET", f"/resumes/{RESUME_ID}", {}),
    (
        "POST",
        "/interviews",
        {"json": INTERVIEW_PAYLOAD},
    ),
    ("GET", "/interviews", {}),
    ("GET", f"/interviews/{INTERVIEW_ID}", {}),
    ("POST", f"/interviews/{INTERVIEW_ID}/token", {}),
    ("GET", f"/interviews/{INTERVIEW_ID}/transcript", {}),
    ("POST", f"/interviews/{INTERVIEW_ID}/report", {}),
    ("GET", f"/interviews/{INTERVIEW_ID}/report", {}),
]


@pytest.mark.parametrize(
    "method,path,kwargs",
    PROTECTED_ROUTES,
)
def test_missing_token_rejected(
    client, db, method, path, kwargs
):

    response = client.request(
        method,
        path,
        **kwargs,
    )

    assert response.status_code == 401

    db.get.assert_not_called()
    db.commit.assert_not_called()


@pytest.mark.parametrize(
    "method,path,kwargs",
    PROTECTED_ROUTES,
)
def test_invalid_token_rejected(
    client, db, method, path, kwargs
):

    response = client.request(
        method,
        path,
        headers={
            "Authorization": "Bearer invalid-token"
        },
        **kwargs,
    )

    assert response.status_code == 401

    db.get.assert_not_called()
    db.commit.assert_not_called()


# --------------------------------------------------
# Individual resource ownership
# --------------------------------------------------

RESOURCE_PATHS = [
    f"/jobs/{JOB_ID}",
    f"/resumes/{RESUME_ID}",
    f"/interviews/{INTERVIEW_ID}",
]


@pytest.mark.parametrize("path", RESOURCE_PATHS)
def test_own_resource_accessible(client, path):

    response = client.get(
        path,
        headers=headers(SESSION_A),
    )

    assert response.status_code == 200


@pytest.mark.parametrize("path", RESOURCE_PATHS)
def test_other_session_resource_hidden(client, path):

    response = client.get(
        path,
        headers=headers(SESSION_B),
    )

    assert response.status_code == 404


@pytest.mark.parametrize("path", RESOURCE_PATHS)
def test_owner_cannot_read_demo_resources(client, path):

    response = client.get(
        path,
        headers=headers(OWNER_ID, "owner"),
    )

    assert response.status_code == 404


def test_owner_can_read_personal_job(client, db):

    db.get.side_effect = None
    db.get.return_value = sample_job(OWNER_ID)

    response = client.get(
        f"/jobs/{JOB_ID}",
        headers=headers(OWNER_ID, "owner"),
    )

    assert response.status_code == 200


def test_demo_cannot_read_owner_job(client, db):

    db.get.side_effect = None
    db.get.return_value = sample_job(OWNER_ID)

    response = client.get(
        f"/jobs/{JOB_ID}",
        headers=headers(SESSION_A),
    )

    assert response.status_code == 404


# --------------------------------------------------
# Ownership assigned during resource creation
# --------------------------------------------------

def test_job_creation_assigns_verified_owner(client, db):

    def refresh(record):

        record.id = JOB_ID
        record.created_at = NOW

    db.refresh.side_effect = refresh

    response = client.post(
        "/jobs",
        json=JOB_PAYLOAD,
        headers=headers(SESSION_B),
    )

    assert response.status_code == 201

    created = db.add.call_args.args[0]

    assert created.owner_id == SESSION_B

    db.commit.assert_called_once()


def test_resume_creation_assigns_verified_owner(
    client, db
):

    def refresh(record):

        record.id = RESUME_ID
        record.created_at = NOW

    db.refresh.side_effect = refresh

    response = client.post(
        "/resumes/upload",
        files={
            "file": (
                "resume.txt",
                RESUME_CONTENT,
                "text/plain",
            )
        },
        headers=headers(SESSION_B),
    )

    assert response.status_code == 201

    created = db.add.call_args.args[0]

    assert created.owner_id == SESSION_B

    db.commit.assert_called_once()


def test_interview_creation_assigns_verified_owner(
    client, db
):

    def refresh(record):
        record.created_at = NOW

    db.refresh.side_effect = refresh

    response = client.post(
        "/interviews",
        json=INTERVIEW_PAYLOAD,
        headers=headers(SESSION_A),
    )

    assert response.status_code == 201

    created = db.add.call_args.args[0]

    assert created.owner_id == SESSION_A

    db.commit.assert_called_once()


def test_interview_rejects_foreign_job(client, db):

    db.get.side_effect = [
        sample_job(SESSION_B),
    ]

    response = client.post(
        "/interviews",
        json=INTERVIEW_PAYLOAD,
        headers=headers(SESSION_A),
    )

    assert response.status_code == 404

    db.add.assert_not_called()
    db.commit.assert_not_called()


def test_interview_rejects_foreign_resume(client, db):

    db.get.side_effect = [
        sample_job(SESSION_A),
        sample_resume(SESSION_B),
    ]

    response = client.post(
        "/interviews",
        json=INTERVIEW_PAYLOAD,
        headers=headers(SESSION_A),
    )

    assert response.status_code == 404

    db.add.assert_not_called()
    db.commit.assert_not_called()


def test_interview_owner_cannot_be_spoofed(client, db):

    response = client.post(
        "/interviews",
        json={
            **INTERVIEW_PAYLOAD,
            "owner_id": str(SESSION_B),
        },
        headers=headers(SESSION_A),
    )

    assert response.status_code == 422

    db.add.assert_not_called()
    db.commit.assert_not_called()


# --------------------------------------------------
# Protect expensive operations
# --------------------------------------------------

def test_foreign_livekit_token_blocked(
    client, monkeypatch
):

    provider = MagicMock()

    monkeypatch.setattr(
        livekit_service,
        "create_candidate_token",
        provider,
    )

    response = client.post(
        f"/interviews/{INTERVIEW_ID}/token",
        headers=headers(SESSION_B),
    )

    assert response.status_code == 404

    provider.assert_not_called()


@pytest.mark.parametrize(
    "suffix",
    ["transcript", "report"],
)
def test_foreign_interview_artifact_blocked(
    client, suffix
):

    response = client.get(
        f"/interviews/{INTERVIEW_ID}/{suffix}",
        headers=headers(SESSION_B),
    )

    assert response.status_code == 404


def test_foreign_report_generation_blocked(
    client, db, monkeypatch
):

    provider = MagicMock()

    monkeypatch.setattr(
        report_service,
        "generate_and_save_report",
        provider,
    )

    session_factory = MagicMock()

    session_factory.return_value.__enter__.return_value = db

    monkeypatch.setattr(
        "api.routes.interviews.Session",
        session_factory,
    )

    monkeypatch.setattr(
        "api.routes.interviews.get_engine",
        lambda: object(),
    )

    response = client.post(
        f"/interviews/{INTERVIEW_ID}/report",
        headers=headers(SESSION_B),
    )

    assert response.status_code == 404

    provider.assert_not_called()


# --------------------------------------------------
# Database query ownership and pagination
# --------------------------------------------------

def assert_scoped_query(
    statement,
    table_name,
    owner_id,
    offset,
    limit,
):

    compiled = statement.compile(
        dialect=postgresql.dialect()
    )

    sql = str(compiled)
    params = compiled.params

    assert f"{table_name}.owner_id =" in sql

    assert owner_id in params.values()

    assert "WHERE" in sql
    assert "LIMIT" in sql
    assert "OFFSET" in sql

    assert sql.index("WHERE") < sql.index("LIMIT")
    assert sql.index("WHERE") < sql.index("OFFSET")

    assert statement._offset_clause.value == offset
    assert statement._limit_clause.value == limit


def test_job_list_scoped_before_pagination(client, db):

    db.scalars.return_value.all.return_value = []

    response = client.get(
        "/jobs?offset=5&limit=3",
        headers=headers(SESSION_B),
    )

    assert response.status_code == 200
    assert response.json() == []

    statement = db.scalars.call_args.args[0]

    assert_scoped_query(
        statement,
        "jobs",
        SESSION_B,
        offset=5,
        limit=3,
    )


def test_interview_history_scoped_before_pagination(
    client, db
):

    db.execute.return_value.mappings.return_value.all.return_value = []

    response = client.get(
        "/interviews?offset=5&limit=3",
        headers=headers(SESSION_B),
    )

    assert response.status_code == 200
    assert response.json()["items"] == []

    statement = db.execute.call_args.args[0]

    assert_scoped_query(
        statement,
        "interviews",
        SESSION_B,
        offset=5,
        limit=4,
    )


# --------------------------------------------------
# Production fail-closed behavior
# --------------------------------------------------

@pytest.mark.parametrize(
    "method,path,kwargs",
    PROTECTED_ROUTES,
)
def test_production_cannot_bypass_authentication(
    client, db, monkeypatch, method, path, kwargs
):

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("AUTH_ENABLED", "false")

    response = client.request(
        method,
        path,
        **kwargs,
    )

    assert response.status_code == 503

    db.get.assert_not_called()
    db.commit.assert_not_called()


def test_public_health_remains_available(client):

    response = client.get("/health")

    assert response.status_code == 200
