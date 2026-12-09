import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.auth import OWNER_ID
from api.routes.auth import router

from api.services.login_rate_limit import (
    LoginRateLimiter,
)


DEMO_CODE = "test-demo-access-code-12345"
OWNER_CODE = "test-owner-access-code-12345"


@pytest.fixture
def client(monkeypatch):

    monkeypatch.setattr(
        "api.routes.auth.login_rate_limiter",
        LoginRateLimiter(),
    )

    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("AUTH_ENABLED", "true")

    monkeypatch.setenv(
        "AUTH_SIGNING_SECRET",
        "test-signing-secret-" * 4,
    )

    monkeypatch.setenv(
        "DEMO_ACCESS_CODE",
        DEMO_CODE,
    )

    monkeypatch.setenv(
        "OWNER_ACCESS_CODE",
        OWNER_CODE,
    )

    monkeypatch.setenv(
        "AUTH_TOKEN_TTL_SECONDS",
        "3600",
    )

    app = FastAPI()
    app.include_router(router)

    with TestClient(app) as test_client:
        yield test_client


def login(client, code=DEMO_CODE):

    return client.post(
        "/auth/login",
        json={"access_code": code},
    )


def test_demo_login(client):

    response = login(client)

    assert response.status_code == 200

    data = response.json()

    assert data["role"] == "demo"
    assert data["token_type"] == "bearer"
    assert data["access_token"]
    assert data["expires_in"] == 3600

    assert response.headers["Cache-Control"] == "no-store"


def test_owner_login(client):

    response = login(client, OWNER_CODE)

    assert response.status_code == 200
    assert response.json()["role"] == "owner"
    assert response.json()["session_id"] == str(OWNER_ID)


def test_unique_demo_sessions(client):

    first = login(client).json()
    second = login(client).json()

    assert first["session_id"] != second["session_id"]


def test_invalid_access_code(client):

    response = login(client, "incorrect")

    assert response.status_code == 401


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"access_code": ""},
        {"access_code": "x" * 257},
        {"access_code": DEMO_CODE, "role": "owner"},
    ],
)
def test_invalid_login_payload(client, payload):

    response = client.post(
        "/auth/login",
        json=payload,
    )

    assert response.status_code == 422


def test_authenticated_session(client):

    data = login(client).json()

    response = client.get(
        "/auth/me",
        headers={
            "Authorization": f"Bearer {data['access_token']}"
        },
    )

    assert response.status_code == 200
    assert response.json()["role"] == "demo"

    assert (
        response.json()["session_id"]
        == data["session_id"]
    )

    assert response.headers["Cache-Control"] == "no-store"


def test_missing_token(client):

    response = client.get("/auth/me")

    assert response.status_code == 401


def test_invalid_token(client):

    response = client.get(
        "/auth/me",
        headers={
            "Authorization": "Bearer invalid-token"
        },
    )

    assert response.status_code == 401


def test_disabled_authentication(client, monkeypatch):

    monkeypatch.setenv("AUTH_ENABLED", "false")

    assert login(client).status_code == 503
    assert client.get("/auth/me").status_code == 503


def test_production_cannot_disable_auth(
    client,
    monkeypatch,
):

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("AUTH_ENABLED", "false")

    assert login(client).status_code == 503
    assert client.get("/auth/me").status_code == 503


def test_missing_signing_secret(client, monkeypatch):

    monkeypatch.setenv("AUTH_SIGNING_SECRET", "")

    assert login(client).status_code == 503


def test_invalid_auth_configuration(
    client,
    monkeypatch,
):

    monkeypatch.setenv("AUTH_ENABLED", "invalid")

    assert login(client).status_code == 503


def test_login_rate_limit(client):

    for _ in range(10):
        response = login(client, "incorrect")
        assert response.status_code == 401

    response = login(client, "incorrect")

    assert response.status_code == 429
    assert "Too many login attempts" in response.json()["detail"]


def test_rate_limit_retry_header(client):

    for _ in range(10):
        login(client, "incorrect")

    response = login(client, "incorrect")

    assert response.status_code == 429
    assert 1 <= int(response.headers["Retry-After"]) <= 300
    assert response.headers["Cache-Control"] == "no-store"


def test_successful_logins_count_towards_limit(client):

    for _ in range(10):
        assert login(client).status_code == 200

    assert login(client).status_code == 429


def test_owner_login_is_also_rate_limited(client):

    for _ in range(10):
        login(client, "incorrect")

    response = login(client, OWNER_CODE)

    assert response.status_code == 429


def test_login_allowed_after_window(client, monkeypatch):

    now = [1000.0]

    monkeypatch.setattr(
        "api.routes.auth.login_rate_limiter",
        LoginRateLimiter(
            max_attempts=2,
            window_seconds=60,
            clock=lambda: now[0],
        ),
    )

    assert login(client, "incorrect").status_code == 401
    assert login(client, "incorrect").status_code == 401
    assert login(client).status_code == 429

    now[0] += 60

    assert login(client).status_code == 200


def test_existing_session_works_when_login_limited(client):

    authenticated = login(client)

    assert authenticated.status_code == 200

    token = authenticated.json()["access_token"]

    for _ in range(9):
        login(client, "incorrect")

    assert login(client).status_code == 429

    response = client.get(
        "/auth/me",
        headers={
            "Authorization": f"Bearer {token}"
        },
    )

    assert response.status_code == 200


def test_rate_limit_prevents_credential_validation(
    client,
    monkeypatch,
):

    for _ in range(10):
        login(client, "incorrect")

    def unexpected_validation(*args, **kwargs):
        pytest.fail(
            "Credentials must not be checked after rate limit."
        )

    monkeypatch.setattr(
        "api.routes.auth.authenticate_access_code",
        unexpected_validation,
    )

    response = login(client)

    assert response.status_code == 429
