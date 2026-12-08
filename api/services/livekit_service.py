
"""LiveKit access token and agent dispatch service."""

from __future__ import annotations

import json
import os
from datetime import timedelta
from uuid import UUID

from livekit import api

from api.schemas import InterviewTokenResponse


TOKEN_TTL_SECONDS = 300

AGENT_NAME = "hirelens-interviewer"


class LiveKitConfigurationError(RuntimeError):
    """Missing or invalid LiveKit configuration."""


def get_livekit_configuration() -> tuple[str, str, str]:

    server_url = os.getenv(
        "LIVEKIT_URL", ""
    ).strip()

    api_key = os.getenv(
        "LIVEKIT_API_KEY", ""
    ).strip()

    api_secret = os.getenv(
        "LIVEKIT_API_SECRET", ""
    ).strip()

    if not all(
        (server_url, api_key, api_secret)
    ):
        raise LiveKitConfigurationError(
            "LiveKit configuration is incomplete."
        )

    if not server_url.startswith("wss://"):
        raise LiveKitConfigurationError(
            "LiveKit URL must use wss://."
        )

    return server_url, api_key, api_secret


def create_candidate_token(
    interview_id: UUID,
    room_name: str,
) -> InterviewTokenResponse:
    """Create a candidate token with named agent dispatch."""

    expected_room = (
        f"hirelens-{interview_id.hex}"
    )

    if room_name != expected_room:
        raise ValueError(
            "Invalid interview room name."
        )

    server_url, api_key, api_secret = (
        get_livekit_configuration()
    )

    participant_identity = (
        f"candidate-{interview_id.hex}"
    )

    metadata = json.dumps(
        {
            "interview_id": str(interview_id),
        }
    )

    room_configuration = api.RoomConfiguration(
        name=room_name,
        agents=[
            api.RoomAgentDispatch(
                agent_name=AGENT_NAME,
                metadata=metadata,
            )
        ],
    )

    grants = api.VideoGrants(
        room_join=True,
        room=room_name,
        can_publish=True,
        can_subscribe=True,
        can_publish_data=False,
    )

    token = (
        api.AccessToken(
            api_key,
            api_secret,
        )
        .with_identity(participant_identity)
        .with_name("Candidate")
        .with_ttl(
            timedelta(
                seconds=TOKEN_TTL_SECONDS
            )
        )
        .with_grants(grants)
        .with_room_config(room_configuration)
        .to_jwt()
    )

    return InterviewTokenResponse(
        interview_id=interview_id,
        server_url=server_url,
        room_name=room_name,
        participant_identity=participant_identity,
        token=token,
        expires_in=TOKEN_TTL_SECONDS,
    )
