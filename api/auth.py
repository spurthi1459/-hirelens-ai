
"""Authentication primitives for HireLens."""

from __future__ import annotations

import hmac
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal
from uuid import UUID, uuid4

import jwt


Role = Literal["owner", "demo"]

ISSUER = "hirelens-api"
AUDIENCE = "hirelens-web"

OWNER_ID = UUID("00000000-0000-4000-8000-000000000001")

DEFAULT_TOKEN_TTL_SECONDS = 86400


class AuthenticationError(ValueError):
    """Invalid credentials or authentication token."""


class AuthConfigurationError(RuntimeError):
    """Missing or invalid authentication configuration."""


@dataclass(frozen=True)
class AuthIdentity:

    session_id: UUID
    role: Role

    @property
    def is_owner(self) -> bool:
        return self.role == "owner"


@dataclass(frozen=True)
class AuthSettings:

    signing_secret: str
    demo_access_code: str
    owner_access_code: str
    token_ttl_seconds: int


def get_auth_settings() -> AuthSettings:

    secret = os.getenv("AUTH_SIGNING_SECRET", "")
    demo_code = os.getenv("DEMO_ACCESS_CODE", "")
    owner_code = os.getenv("OWNER_ACCESS_CODE", "")

    if len(secret.encode("utf-8")) < 32:
        raise AuthConfigurationError(
            "Authentication signing secret is invalid."
        )

    if min(len(demo_code), len(owner_code)) < 16:
        raise AuthConfigurationError(
            "Authentication access codes are invalid."
        )

    if hmac.compare_digest(
        demo_code.encode("utf-8"),
        owner_code.encode("utf-8"),
    ):
        raise AuthConfigurationError(
            "Owner and demo access codes must differ."
        )

    try:
        ttl = int(
            os.getenv(
                "AUTH_TOKEN_TTL_SECONDS",
                str(DEFAULT_TOKEN_TTL_SECONDS),
            )
        )

    except ValueError as exc:
        raise AuthConfigurationError(
            "Authentication token lifetime is invalid."
        ) from exc

    if not 300 <= ttl <= 86400:
        raise AuthConfigurationError(
            "Authentication token lifetime is invalid."
        )

    return AuthSettings(
        signing_secret=secret,
        demo_access_code=demo_code,
        owner_access_code=owner_code,
        token_ttl_seconds=ttl,
    )


def authenticate_access_code(
    access_code: str,
    settings: AuthSettings,
) -> AuthIdentity:

    if not isinstance(access_code, str):
        raise AuthenticationError("Invalid access code.")

    if not access_code or len(access_code) > 256:
        raise AuthenticationError("Invalid access code.")

    supplied = access_code.encode("utf-8")

    owner_match = hmac.compare_digest(
        supplied,
        settings.owner_access_code.encode("utf-8"),
    )

    demo_match = hmac.compare_digest(
        supplied,
        settings.demo_access_code.encode("utf-8"),
    )

    if owner_match:
        return AuthIdentity(
            session_id=OWNER_ID,
            role="owner",
        )

    if demo_match:
        return AuthIdentity(
            session_id=uuid4(),
            role="demo",
        )

    raise AuthenticationError("Invalid access code.")


def issue_token(
    identity: AuthIdentity,
    settings: AuthSettings,
) -> str:

    now = datetime.now(timezone.utc)

    payload = {
        "sub": str(identity.session_id),
        "role": identity.role,
        "iss": ISSUER,
        "aud": AUDIENCE,
        "iat": now,
        "nbf": now,
        "exp": now + timedelta(
            seconds=settings.token_ttl_seconds
        ),
        "jti": str(uuid4()),
    }

    return jwt.encode(
        payload,
        settings.signing_secret,
        algorithm="HS256",
    )


def verify_token(
    token: str,
    settings: AuthSettings,
) -> AuthIdentity:

    if not isinstance(token, str):
        raise AuthenticationError(
            "Invalid authentication token."
        )

    if not token or len(token) > 4096:
        raise AuthenticationError(
            "Invalid authentication token."
        )

    try:

        payload = jwt.decode(
            token,
            settings.signing_secret,
            algorithms=["HS256"],
            issuer=ISSUER,
            audience=AUDIENCE,
            options={
                "require": [
                    "sub",
                    "role",
                    "iss",
                    "aud",
                    "iat",
                    "nbf",
                    "exp",
                    "jti",
                ]
            },
        )

        session_id = UUID(payload["sub"])
        role = payload["role"]

        if role not in ("owner", "demo"):
            raise ValueError("Invalid role.")

        if role == "owner" and session_id != OWNER_ID:
            raise ValueError("Invalid owner identity.")

        if role == "demo" and session_id == OWNER_ID:
            raise ValueError("Invalid demo identity.")

        return AuthIdentity(
            session_id=session_id,
            role=role,
        )

    except (
        jwt.InvalidTokenError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
    ) as exc:

        raise AuthenticationError(
            "Invalid or expired authentication token."
        ) from exc
