"""FastAPI authentication dependencies."""

import os

from fastapi import Depends, HTTPException
from fastapi.security import (
    HTTPAuthorizationCredentials,
    HTTPBearer,
)

from api.auth import (
    AuthIdentity,
    AuthenticationError,
    AuthConfigurationError,
    get_auth_settings,
    verify_token,
)


bearer_scheme = HTTPBearer(auto_error=False)


def authentication_enabled() -> bool:

    value = os.getenv(
        "AUTH_ENABLED", "true"
    ).strip().lower()

    environment = os.getenv(
        "APP_ENV", "development"
    ).strip().lower()

    if environment == "production" and value != "true":
        raise HTTPException(
            status_code=503,
            detail="Authentication must be enabled.",
        )

    if value not in ("true", "false"):
        raise HTTPException(
            status_code=503,
            detail="Invalid authentication configuration.",
        )

    return value == "true"


def require_identity(
    credentials: HTTPAuthorizationCredentials | None = Depends(
        bearer_scheme
    ),
) -> AuthIdentity | None:

    if not authentication_enabled():
        return None

    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        settings = get_auth_settings()

        return verify_token(
            credentials.credentials,
            settings,
        )

    except AuthConfigurationError as exc:
        raise HTTPException(
            status_code=503,
            detail="Authentication service unavailable.",
        ) from exc

    except AuthenticationError as exc:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired session.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def ownership_kwargs(
    identity: AuthIdentity | None,
) -> dict:
    """Pass verified ownership to resource services."""

    if identity is None:
        return {}

    return {"owner_id": identity.session_id}
