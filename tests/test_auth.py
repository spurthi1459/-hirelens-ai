
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import jwt
import pytest

from api.auth import (
    AUDIENCE,
    ISSUER,
    OWNER_ID,
    AuthIdentity,
    AuthSettings,
    AuthenticationError,
    AuthConfigurationError,
    authenticate_access_code,
    get_auth_settings,
    issue_token,
    verify_token,
)


@pytest.fixture
def settings():

    return AuthSettings(
        signing_secret="test-signing-secret-" * 4,
        demo_access_code="test-demo-code-123456789",
        owner_access_code="test-owner-code-123456789",
        token_ttl_seconds=3600,
    )


def test_owner_authentication(settings):

    identity = authenticate_access_code(
        settings.owner_access_code,
        settings,
    )

    assert identity.role == "owner"
    assert identity.session_id == OWNER_ID
    assert identity.is_owner


def test_demo_authentication(settings):

    identity = authenticate_access_code(
        settings.demo_access_code,
        settings,
    )

    assert identity.role == "demo"
    assert identity.session_id != OWNER_ID
    assert not identity.is_owner


def test_demo_sessions_are_isolated(settings):

    first = authenticate_access_code(
        settings.demo_access_code,
        settings,
    )

    second = authenticate_access_code(
        settings.demo_access_code,
        settings,
    )

    assert first.session_id != second.session_id


def test_owner_identity_is_stable(settings):

    first = authenticate_access_code(
        settings.owner_access_code,
        settings,
    )

    second = authenticate_access_code(
        settings.owner_access_code,
        settings,
    )

    assert first.session_id == second.session_id


@pytest.mark.parametrize(
    "code",
    ["", "wrong-code", " ", None, 123, "x" * 257],
)
def test_invalid_access_code(settings, code):

    with pytest.raises(AuthenticationError):

        authenticate_access_code(code, settings)


@pytest.mark.parametrize("role", ["owner", "demo"])
def test_token_round_trip(settings, role):

    identity = AuthIdentity(
        session_id=OWNER_ID if role == "owner" else uuid4(),
        role=role,
    )

    token = issue_token(identity, settings)

    assert verify_token(token, settings) == identity


def test_wrong_signing_secret(settings):

    identity = AuthIdentity(uuid4(), "demo")

    token = issue_token(identity, settings)

    wrong_settings = replace(
        settings,
        signing_secret="different-signing-secret-" * 4,
    )

    with pytest.raises(AuthenticationError):
        verify_token(token, wrong_settings)


@pytest.mark.parametrize(
    "token",
    ["", "invalid", None, 123, "x" * 4097],
)
def test_invalid_token(settings, token):

    with pytest.raises(AuthenticationError):
        verify_token(token, settings)


def test_expired_token(settings):

    expired = replace(
        settings,
        token_ttl_seconds=-60,
    )

    token = issue_token(
        AuthIdentity(uuid4(), "demo"),
        expired,
    )

    with pytest.raises(AuthenticationError):
        verify_token(token, settings)


def test_invalid_owner_identity(settings):

    token = issue_token(
        AuthIdentity(uuid4(), "owner"),
        settings,
    )

    with pytest.raises(AuthenticationError):
        verify_token(token, settings)


def test_demo_cannot_use_owner_id(settings):

    token = issue_token(
        AuthIdentity(OWNER_ID, "demo"),
        settings,
    )

    with pytest.raises(AuthenticationError):
        verify_token(token, settings)


def test_invalid_role(settings):

    token = issue_token(
        AuthIdentity(uuid4(), "admin"),
        settings,
    )

    with pytest.raises(AuthenticationError):
        verify_token(token, settings)


def test_missing_claims(settings):

    token = jwt.encode(
        {"sub": str(uuid4())},
        settings.signing_secret,
        algorithm="HS256",
    )

    with pytest.raises(AuthenticationError):
        verify_token(token, settings)


@pytest.mark.parametrize(
    "claim,value",
    [
        ("iss", "other-service"),
        ("aud", "other-client"),
        ("sub", "invalid-uuid"),
    ],
)
def test_invalid_claim(settings, claim, value):

    token = issue_token(
        AuthIdentity(uuid4(), "demo"),
        settings,
    )

    payload = jwt.decode(
        token,
        options={"verify_signature": False},
    )

    payload[claim] = value

    invalid = jwt.encode(
        payload,
        settings.signing_secret,
        algorithm="HS256",
    )

    with pytest.raises(AuthenticationError):
        verify_token(invalid, settings)


@pytest.fixture
def configured_environment(monkeypatch, settings):

    monkeypatch.setenv(
        "AUTH_SIGNING_SECRET",
        settings.signing_secret,
    )

    monkeypatch.setenv(
        "DEMO_ACCESS_CODE",
        settings.demo_access_code,
    )

    monkeypatch.setenv(
        "OWNER_ACCESS_CODE",
        settings.owner_access_code,
    )

    monkeypatch.setenv(
        "AUTH_TOKEN_TTL_SECONDS",
        str(settings.token_ttl_seconds),
    )


def test_valid_configuration(
    configured_environment,
    settings,
):

    assert get_auth_settings() == settings


@pytest.mark.parametrize(
    "key,value",
    [
        ("AUTH_SIGNING_SECRET", ""),
        ("AUTH_SIGNING_SECRET", "short"),
        ("DEMO_ACCESS_CODE", ""),
        ("OWNER_ACCESS_CODE", ""),
        ("AUTH_TOKEN_TTL_SECONDS", "invalid"),
        ("AUTH_TOKEN_TTL_SECONDS", "299"),
        ("AUTH_TOKEN_TTL_SECONDS", "86401"),
    ],
)
def test_invalid_configuration(
    configured_environment,
    monkeypatch,
    key,
    value,
):

    monkeypatch.setenv(key, value)

    with pytest.raises(AuthConfigurationError):
        get_auth_settings()


def test_identical_access_codes(
    configured_environment,
    monkeypatch,
    settings,
):

    monkeypatch.setenv(
        "DEMO_ACCESS_CODE",
        settings.owner_access_code,
    )

    with pytest.raises(AuthConfigurationError):
        get_auth_settings()
