from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.routes import interviews
from api.services import report_service


@pytest.fixture
def client():

    app = FastAPI()
    app.include_router(interviews.router)

    app.dependency_overrides[
        interviews.require_identity
    ] = lambda: None

    with TestClient(app) as test_client:
        yield test_client


def test_report_retry_returns_429(
    client,
    monkeypatch,
):

    generator = MagicMock(
        side_effect=report_service.ReportRetryLimitError(30)
    )

    monkeypatch.setattr(
        report_service,
        "generate_and_save_report",
        generator,
    )

    interview_id = uuid4()

    response = client.post(
        f"/interviews/{interview_id}/report"
    )

    assert response.status_code == 429
    assert response.headers["Retry-After"] == "30"
    assert response.headers["Cache-Control"] == "no-store"
    assert "30 seconds" in response.json()["detail"]

    generator.assert_called_once_with(interview_id)


def test_report_long_retry_returns_429(
    client,
    monkeypatch,
):

    monkeypatch.setattr(
        report_service,
        "generate_and_save_report",
        MagicMock(
            side_effect=report_service.ReportRetryLimitError(810)
        ),
    )

    response = client.post(
        f"/interviews/{uuid4()}/report"
    )

    assert response.status_code == 429
    assert response.headers["Retry-After"] == "810"
    assert response.headers["Cache-Control"] == "no-store"


@pytest.mark.parametrize(
    "error,expected_status",
    [
        (
            report_service.ReportGenerationError("Provider unavailable."),
            503,
        ),
        (
            report_service.ReportGenerationInProgressError("Report busy."),
            409,
        ),
        (
            report_service.ReportNotReadyError("Transcript unavailable."),
            409,
        ),
        (
            report_service.ReportInterviewNotFoundError("Interview not found."),
            404,
        ),
    ],
)
def test_existing_report_error_behavior_preserved(
    client,
    monkeypatch,
    error,
    expected_status,
):

    monkeypatch.setattr(
        report_service,
        "generate_and_save_report",
        MagicMock(side_effect=error),
    )

    response = client.post(
        f"/interviews/{uuid4()}/report"
    )

    assert response.status_code == expected_status
    assert response.json()["detail"] == str(error)
    assert "Retry-After" not in response.headers
