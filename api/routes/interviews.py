from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Response,
    status,
)

from sqlalchemy.orm import Session

from api.database import get_db

from api.schemas import (
    InterviewCreate,
    InterviewResponse,
    InterviewTokenResponse,
    TranscriptResponse,
    ReportResponse,
    InterviewStatus,
    InterviewHistoryResponse,
)

from api.services import (
    interview_service,
    livekit_service,
    transcript_service,
    report_service,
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
    "",
    response_model=InterviewHistoryResponse,
)
def list_interviews(
    response: Response,
    offset: int = Query(
        default=0,
        ge=0,
    ),
    limit: int = Query(
        default=10,
        ge=1,
        le=100,
    ),
    interview_status: InterviewStatus | None = Query(
        default=None,
        alias="status",
    ),
    db: Session = Depends(get_db),
):

    result = interview_service.list_interviews(
        db=db,
        offset=offset,
        limit=limit,
        interview_status=interview_status,
    )

    response.headers["Cache-Control"] = "no-store"

    return result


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


@router.get(
    "/{interview_id}/transcript",
    response_model=TranscriptResponse,
)
def get_interview_transcript(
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

    if interview.status in (
        "created",
        "in_progress",
    ):
        raise HTTPException(
            status_code=409,
            detail="Interview has not finished.",
        )

    transcript = transcript_service.get_transcript(
        db,
        interview_id,
    )

    if transcript is None:
        raise HTTPException(
            status_code=404,
            detail="Transcript is not available.",
        )

    response.headers["Cache-Control"] = "no-store"

    return transcript


@router.post(
    "/{interview_id}/report",
    response_model=ReportResponse,
)
def generate_interview_report(
    interview_id: UUID,
    response: Response,
):

    try:

        report = report_service.generate_and_save_report(
            interview_id
        )

    except report_service.ReportInterviewNotFoundError as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except (
        report_service.ReportNotReadyError,
        report_service.ReportGenerationInProgressError,
    ) as exc:

        raise HTTPException(
            status_code=409,
            detail=str(exc),
        ) from exc

    except report_service.ReportGenerationError as exc:

        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc

    response.headers["Cache-Control"] = "no-store"

    return report


@router.get(
    "/{interview_id}/report",
    response_model=ReportResponse,
)
def get_interview_report(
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

    if interview.status in (
        "created",
        "in_progress",
    ):
        raise HTTPException(
            status_code=409,
            detail="Interview has not finished.",
        )

    report = report_service.get_report(
        db,
        interview_id,
    )

    if report is None:
        raise HTTPException(
            status_code=404,
            detail="Report has not been generated.",
        )

    response.headers["Cache-Control"] = "no-store"

    return report