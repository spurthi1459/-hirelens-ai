
"""Tests for LiveKit named agent dispatch."""

import base64
import json

from uuid import uuid4

import pytest

from api.services.livekit_service import (
    AGENT_NAME,
    create_candidate_token,
)


@pytest.fixture
def token_payload(monkeypatch):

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
        "test-secret-at-least-32-characters",
    )

    interview_id = uuid4()

    response = create_candidate_token(
        interview_id,
        f"hirelens-{interview_id.hex}",
    )

    encoded = response.token.split(".")[1]

    encoded += "=" * (
        -len(encoded) % 4
    )

    payload = json.loads(
        base64.urlsafe_b64decode(encoded)
    )

    return interview_id, payload


def test_room_configuration_present(token_payload):

    _, payload = token_payload

    assert "roomConfig" in payload


def test_named_agent_dispatch(token_payload):

    _, payload = token_payload

    agents = payload["roomConfig"]["agents"]

    assert len(agents) == 1

    assert agents[0]["agentName"] == AGENT_NAME


def test_dispatch_metadata(token_payload):

    interview_id, payload = token_payload

    metadata = json.loads(
        payload["roomConfig"]["agents"][0]["metadata"]
    )

    assert metadata == {
        "interview_id": str(interview_id),
    }


def test_dispatch_room_name(token_payload):

    interview_id, payload = token_payload

    expected = f"hirelens-{interview_id.hex}"

    assert payload["roomConfig"]["name"] == expected

    assert payload["video"]["room"] == expected
