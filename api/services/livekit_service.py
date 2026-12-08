import os

from datetime import timedelta
from uuid import UUID

from livekit import api

from api.schemas import InterviewTokenResponse


TOKEN_TTL_SECONDS = 300


class LiveKitConfigurationError(RuntimeError):
    pass


def get_livekit_configuration() -> tuple[str, str, str]:

    url = os.getenv(
        "LIVEKIT_URL", ""
    ).strip()

    key = os.getenv(
        "LIVEKIT_API_KEY", ""
    ).strip()

    secret = os.getenv(
        "LIVEKIT_API_SECRET", ""
    ).strip()

    if not all((url, key, secret)):
        raise LiveKitConfigurationError(
            "LiveKit configuration is incomplete."
        )

    if not url.startswith("wss://"):
        raise LiveKitConfigurationError(
            "LiveKit Cloud requires a secure WebSocket URL."
        )

    return url, key, secret


def create_candidate_token(
    interview_id: UUID,
    room_name: str,
) -> InterviewTokenResponse:

    expected_room = (
        f"hirelens-{interview_id.hex}"
    )

    if room_name != expected_room:
        raise ValueError(
            "Invalid interview room."
        )

    url, key, secret = (
        get_livekit_configuration()
    )

    identity = (
        f"candidate-{interview_id.hex}"
    )

    token = (
        api.AccessToken(key, secret)
        .with_identity(identity)
        .with_name("Candidate")
        .with_ttl(
            timedelta(
                seconds=TOKEN_TTL_SECONDS
            )
        )
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=room_name,
                can_publish=True,
                can_subscribe=True,
                can_publish_data=False,
            )
        )
        .to_jwt()
    )

    return InterviewTokenResponse(
        interview_id=interview_id,
        server_url=url,
        room_name=room_name,
        participant_identity=identity,
        token=token,
        expires_in=TOKEN_TTL_SECONDS,
    )