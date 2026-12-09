import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.auth import OWNER_ID
from api.routes.auth import router


DEMO_CODE = "test-demo-access-code-12345"
OWNER_CODE = "test-owner-access-code-12345"


@pytest.fixture
def client(monkeypatch):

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
