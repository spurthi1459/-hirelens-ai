"""Access code login endpoints."""

from typing import Literal
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    Response,
)

from pydantic import BaseModel, ConfigDict, Field

from api.auth import (
    AuthIdentity,
    AuthenticationError,
    AuthConfigurationError,
    authenticate_access_code,
    get_auth_settings,
    issue_token,
)

from api.services.login_rate_limit import (
    LoginRateLimitExceeded,
    login_rate_limiter,
)

from api.auth_dependencies import (
    authentication_enabled,
    require_identity,
)


router = APIRouter(
    prefix="/auth",
    tags=["Authentication"],
)


class LoginRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    access_code: str = Field(
        min_length=1,
        max_length=256,
    )


class LoginResponse(BaseModel):

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    role: Literal["owner", "demo"]
    session_id: UUID
    expires_in: int


class SessionResponse(BaseModel):

    session_id: UUID
    role: Literal["owner", "demo"]


@router.post(
    "/login",
    response_model=LoginResponse,
)
def login(
    payload: LoginRequest,
    response: Response,
    request: Request,
):

    if not authentication_enabled():
        raise HTTPException(
            status_code=503,
            detail="Authentication is disabled.",
        )

    client_key = (
        request.client.host
        if request.client is not None
        else "unknown"
    )

    try:
        login_rate_limiter.check(client_key)

    except LoginRateLimitExceeded as exc:
        raise HTTPException(
            status_code=429,
            detail=str(exc),
            headers={
                "Retry-After": str(exc.retry_after),
                "Cache-Control": "no-store",
            },
        ) from exc

    try:
        settings = get_auth_settings()

        identity = authenticate_access_code(
            payload.access_code,
            settings,
        )

        token = issue_token(
            identity,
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
            detail="Invalid access code.",
        ) from exc

    response.headers["Cache-Control"] = "no-store"

    return LoginResponse(
        access_token=token,
        role=identity.role,
        session_id=identity.session_id,
        expires_in=settings.token_ttl_seconds,
    )


@router.get(
    "/me",
    response_model=SessionResponse,
)
def get_session(
    response: Response,
    identity: AuthIdentity | None = Depends(
        require_identity
    ),
):

    if identity is None:
        raise HTTPException(
            status_code=503,
            detail="Authentication is disabled.",
        )

    response.headers["Cache-Control"] = "no-store"

    return SessionResponse(
        session_id=identity.session_id,
        role=identity.role,
    )
