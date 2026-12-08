import base64
import json
from uuid import uuid4

import pytest

from api.services import livekit_service


INTERVIEW_ID = uuid4()

ROOM_NAME = (
    f"hirelens-{INTERVIEW_ID.hex}"
)


@pytest.fixture
def livekit_environment(monkeypatch):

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


def decode_payload(token):

    encoded = token.split(".")[1]

    encoded += "=" * (
        -len(encoded) % 4
    )

    return json.loads(
        base64.urlsafe_b64decode(encoded)
    )


def test_generate_candidate_token(
    livekit_environment,
):

    result = livekit_service.create_candidate_token(
        INTERVIEW_ID,
        ROOM_NAME,
    )

    assert result.interview_id == INTERVIEW_ID
    assert result.room_name == ROOM_NAME

    assert result.server_url == (
        "wss://example.livekit.cloud"
    )

    assert result.token.count(".") == 2


def test_token_identity(
    livekit_environment,
):

    result = livekit_service.create_candidate_token(
        INTERVIEW_ID,
        ROOM_NAME,
    )

    payload = decode_payload(result.token)

    assert payload["sub"] == (
        f"candidate-{INTERVIEW_ID.hex}"
    )

    assert payload["iss"] == "test-key"


def test_room_permissions(
    livekit_environment,
):

    result = livekit_service.create_candidate_token(
        INTERVIEW_ID,
        ROOM_NAME,
    )

    payload = decode_payload(result.token)

    grants = payload["video"]

    assert grants["room"] == ROOM_NAME
    assert grants["roomJoin"] is True
    assert grants["canPublish"] is True
    assert grants["canSubscribe"] is True
    assert grants["canPublishData"] is False

    assert not grants.get("roomAdmin", False)
    assert not grants.get("roomCreate", False)
    assert not grants.get("roomList", False)


def test_token_expiration(
    livekit_environment,
):

    result = livekit_service.create_candidate_token(
        INTERVIEW_ID,
        ROOM_NAME,
    )

    payload = decode_payload(result.token)

    assert result.expires_in == 300

    assert (
        payload["exp"] - payload["nbf"]
        == 300
    )


@pytest.mark.parametrize(
    "variable",
    [
        "LIVEKIT_URL",
        "LIVEKIT_API_KEY",
        "LIVEKIT_API_SECRET",
    ],
)
def test_missing_configuration(
    livekit_environment,
    monkeypatch,
    variable,
):

    monkeypatch.delenv(
        variable,
        raising=False,
    )

    with pytest.raises(
        livekit_service.LiveKitConfigurationError
    ):

        livekit_service.create_candidate_token(
            INTERVIEW_ID,
            ROOM_NAME,
        )


def test_invalid_websocket_url(
    livekit_environment,
    monkeypatch,
):

    monkeypatch.setenv(
        "LIVEKIT_URL",
        "http://example.com",
    )

    with pytest.raises(
        livekit_service.LiveKitConfigurationError
    ):

        livekit_service.create_candidate_token(
            INTERVIEW_ID,
            ROOM_NAME,
        )


def test_wrong_room_rejected(
    livekit_environment,
):

    with pytest.raises(ValueError):

        livekit_service.create_candidate_token(
            INTERVIEW_ID,
            "another-interview-room",
        )