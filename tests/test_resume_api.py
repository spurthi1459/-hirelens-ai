from datetime import datetime, timezone
from io import BytesIO
from uuid import uuid4

import pytest

from fastapi.testclient import TestClient

from api.database import get_db
from api.main import app
from api.services import resume_service


RESUME_ID = uuid4()

SAMPLE_RESUME = b"""
Sample Candidate
candidate@example.com

Skills
Python, FastAPI, SQL

Projects
Document Q&A Assistant
- Built a RAG pipeline using FAISS.
- Processed documents using Python.
"""


def sample_resume(filename, records):
    return {
        "id": RESUME_ID,
        "filename": filename,
        "chunks": records,
        "chunk_count": len(records),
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


@pytest.fixture
def mock_persistence(monkeypatch):

    def fake_create_resume(db, filename, file):

        filename, records = (
            resume_service.process_resume(
                filename,
                file,
            )
        )

        return sample_resume(filename, records)

    monkeypatch.setattr(
        "api.services.resume_service.create_resume",
        fake_create_resume,
    )


def test_process_text_resume():

    filename, records = (
        resume_service.process_resume(
            "resume.txt",
            BytesIO(SAMPLE_RESUME),
        )
    )

    assert filename == "resume.txt"
    assert len(records) > 0

    assert all(
        set(record) == {
            "id",
            "section",
            "text",
            "is_claim",
        }
        for record in records
    )


def test_resume_contact_removed():

    _, records = resume_service.process_resume(
        "resume.txt",
        BytesIO(SAMPLE_RESUME),
    )

    combined = " ".join(
        record["text"]
        for record in records
    )

    assert "candidate@example.com" not in combined


def test_upload_resume(client, mock_persistence):

    response = client.post(
        "/resumes/upload",
        files={
            "file": (
                "resume.txt",
                SAMPLE_RESUME,
                "text/plain",
            )
        },
    )

    assert response.status_code == 201

    data = response.json()

    assert data["id"] == str(RESUME_ID)
    assert data["chunk_count"] > 0
    assert data["chunk_count"] == len(data["chunks"])


def test_unsupported_extension(
    client,
    mock_persistence,
):

    response = client.post(
        "/resumes/upload",
        files={
            "file": (
                "resume.exe",
                b"invalid",
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 422


def test_empty_resume(client, mock_persistence):

    response = client.post(
        "/resumes/upload",
        files={
            "file": (
                "resume.txt",
                b"",
                "text/plain",
            )
        },
    )

    assert response.status_code == 422


def test_oversized_resume(
    client,
    mock_persistence,
    monkeypatch,
):

    monkeypatch.setattr(
        resume_service,
        "MAX_UPLOAD_BYTES",
        100,
    )

    response = client.post(
        "/resumes/upload",
        files={
            "file": (
                "resume.txt",
                b"x" * 101,
                "text/plain",
            )
        },
    )

    assert response.status_code == 413


def test_service_upload_size_limit(monkeypatch):

    monkeypatch.setattr(
        resume_service,
        "MAX_UPLOAD_BYTES",
        100,
    )

    with pytest.raises(
        resume_service.ResumeTooLargeError
    ):

        resume_service.process_resume(
            "resume.txt",
            BytesIO(b"x" * 101),
        )


def test_missing_resume_file(client):

    response = client.post("/resumes/upload")

    assert response.status_code == 422


def test_filename_sanitization():

    result = resume_service.validate_filename(
        "../../resume.pdf"
    )

    assert result == "resume.pdf"


def test_windows_filename_sanitization():

    result = resume_service.validate_filename(
        r"C:\Users\candidate\resume.pdf"
    )

    assert result == "resume.pdf"


def test_invalid_resume_content(
    client,
    mock_persistence,
):

    response = client.post(
        "/resumes/upload",
        files={
            "file": (
                "resume.txt",
                b"random content without resume sections",
                "text/plain",
            )
        },
    )

    assert response.status_code == 422


def test_get_resume(client, monkeypatch):

    _, records = resume_service.process_resume(
        "resume.txt",
        BytesIO(SAMPLE_RESUME),
    )

    monkeypatch.setattr(
        "api.services.resume_service.get_resume",
        lambda db, resume_id: sample_resume(
            "resume.txt",
            records,
        ),
    )

    response = client.get(
        f"/resumes/{RESUME_ID}"
    )

    assert response.status_code == 200
    assert response.json()["id"] == str(RESUME_ID)


def test_resume_not_found(client, monkeypatch):

    monkeypatch.setattr(
        "api.services.resume_service.get_resume",
        lambda db, resume_id: None,
    )

    response = client.get(
        f"/resumes/{uuid4()}"
    )

    assert response.status_code == 404


def test_invalid_resume_id(client):

    response = client.get(
        "/resumes/invalid-uuid"
    )

    assert response.status_code == 422