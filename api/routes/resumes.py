from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    UploadFile,
    status,
)
from sqlalchemy.orm import Session

from api.auth import AuthIdentity
from api.auth_dependencies import (
    require_identity,
    ownership_kwargs,
)
from api.database import get_db
from api.schemas import ResumeResponse
from api.services import resume_service


router = APIRouter(
    prefix="/resumes",
    tags=["Resumes"],
)


@router.post(
    "/upload",
    response_model=ResumeResponse,
    status_code=status.HTTP_201_CREATED,
)
def upload_resume(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    identity: AuthIdentity | None = Depends(require_identity),
):

    try:
        if (
            file.size is not None
            and file.size > resume_service.MAX_UPLOAD_BYTES
        ):
            raise resume_service.ResumeTooLargeError(
                "Resume exceeds the 10 MB limit."
            )

        return resume_service.create_resume(
            db=db,
            filename=file.filename or "",
            file=file.file,
            **ownership_kwargs(identity),
        )

    except resume_service.ResumeTooLargeError as exc:

        raise HTTPException(
            status_code=413,
            detail=str(exc),
        ) from exc

    except resume_service.ResumeValidationError as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    finally:
        file.file.close()


@router.get(
    "/{resume_id}",
    response_model=ResumeResponse,
)
def get_resume(
    resume_id: UUID,
    db: Session = Depends(get_db),
    identity: AuthIdentity | None = Depends(require_identity),
):

    resume = resume_service.get_resume(
        db,
        resume_id,
        **ownership_kwargs(identity),
    )

    if resume is None:
        raise HTTPException(
            status_code=404,
            detail="Resume not found.",
        )

    return resume