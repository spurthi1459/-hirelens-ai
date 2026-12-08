from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Response,
    status,
)

from sqlalchemy.orm import Session

from api.database import get_db

from api.schemas import (
    InterviewCreate,
    InterviewResponse,
    InterviewTokenResponse,
)

from api.services import (
    interview_service,
    livekit_service,
)


router = APIRouter(
    prefix="/interviews",
    tags=["Interviews"],
)


@router.post(
    "",
    response_model=InterviewResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_interview(
    payload: InterviewCreate,
    db: Session = Depends(get_db),
):

    try:
        return interview_service.create_interview(
            db,
            payload,
        )

    except (
        interview_service.JobNotFoundError,
        interview_service.ResumeNotFoundError,
    ) as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except (
        interview_service.InterviewValidationError
    ) as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc


@router.get(
    "/{interview_id}",
    response_model=InterviewResponse,
)
def get_interview(
    interview_id: UUID,
    db: Session = Depends(get_db),
):

    interview = interview_service.get_interview(
        db,
        interview_id,
    )

    if interview is None:
        raise HTTPException(
            status_code=404,
            detail="Interview not found.",
        )

    return interview


@router.post(
    "/{interview_id}/token",
    response_model=InterviewTokenResponse,
)
def create_interview_token(
    interview_id: UUID,
    response: Response,
    db: Session = Depends(get_db),
):

    interview = interview_service.get_interview(
        db,
        interview_id,
    )

    if interview is None:
        raise HTTPException(
            status_code=404,
            detail="Interview not found.",
        )

    if interview.status != "created":
        raise HTTPException(
            status_code=409,
            detail=(
                "Interview is not available "
                "for a new connection."
            ),
        )

    if not interview.room_name:
        raise HTTPException(
            status_code=409,
            detail="Interview room is unavailable.",
        )

    try:
        result = livekit_service.create_candidate_token(
            interview_id=interview.id,
            room_name=interview.room_name,
        )

    except livekit_service.LiveKitConfigurationError as exc:

        raise HTTPException(
            status_code=503,
            detail="LiveKit service is unavailable.",
        ) from exc

    except ValueError as exc:

        raise HTTPException(
            status_code=409,
            detail="Invalid interview room.",
        ) from exc

    response.headers["Cache-Control"] = "no-store"

    return result