from pathlib import Path

import pytest
from dotenv import load_dotenv


load_dotenv()


LEGACY_API_TEST_MODULES = {
    "test_interview_api.py",
    "test_job_api.py",
    "test_resume_api.py",
}


@pytest.fixture(autouse=True)
def isolate_legacy_api_authentication(request, monkeypatch):
    """Isolate authentication for legacy endpoint functionality tests."""

    module_name = Path(request.node.path).name

    if module_name in LEGACY_API_TEST_MODULES:
        monkeypatch.setenv("APP_ENV", "development")
        monkeypatch.setenv("AUTH_ENABLED", "false")
        monkeypatch.setenv("SESSION_RECOVERY_ENABLED", "false")