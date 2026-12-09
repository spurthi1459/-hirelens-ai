from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO
from uuid import UUID

from sqlalchemy.orm import Session

from api.models import Resume
from ingest.chunk import to_records
from ingest.run_ingest import ingest_file


MAX_UPLOAD_BYTES = 10 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".txt",
    ".md",
}

READ_SIZE = 64 * 1024


class ResumeValidationError(ValueError):
    pass


class ResumeTooLargeError(ResumeValidationError):
    pass


def validate_filename(filename: str) -> str:

    filename = filename.replace("\\", "/")
    filename = filename.rsplit("/", 1)[-1].strip()

    if not filename or len(filename) > 255:
        raise ResumeValidationError(
            "Invalid resume filename."
        )

    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise ResumeValidationError(
            "Only PDF, TXT and MD files are supported."
        )

    return filename


def process_resume(
    filename: str,
    file: BinaryIO,
) -> tuple[str, list[dict]]:

    filename = validate_filename(filename)
    extension = Path(filename).suffix.lower()

    with TemporaryDirectory(
        prefix="hirelens_resume_"
    ) as directory:

        path = Path(directory) / f"resume{extension}"

        total_bytes = 0

        file.seek(0)

        with path.open("wb") as destination:

            while True:
                block = file.read(READ_SIZE)

                if not block:
                    break

                total_bytes += len(block)

                if total_bytes > MAX_UPLOAD_BYTES:
                    raise ResumeTooLargeError(
                        "Resume exceeds the 10 MB limit."
                    )

                destination.write(block)

        if total_bytes == 0:
            raise ResumeValidationError(
                "Uploaded resume is empty."
            )

        try:
            chunks = ingest_file(path)

        except ValueError as exc:
            raise ResumeValidationError(
                "Resume could not be processed. "
                "Use a readable resume with recognizable sections."
            ) from exc

        records = to_records(chunks)

        if not records:
            raise ResumeValidationError(
                "No usable resume content found."
            )

        return filename, records


def create_resume(
    db: Session,
    filename: str,
    file: BinaryIO,
    owner_id: UUID | None = None,
) -> Resume:

    filename, records = process_resume(
        filename,
        file,
    )

    resume = Resume(
        filename=filename,
        parsed_content="\n".join(
            record["text"]
            for record in records
        ),
        chunks=records,
        chunk_count=len(records),
    )

    if owner_id is not None:
        resume.owner_id = owner_id

    db.add(resume)
    db.commit()
    db.refresh(resume)

    return resume


def get_resume(
    db: Session,
    resume_id: UUID,
    owner_id: UUID | None = None,
) -> Resume | None:

    resume = db.get(Resume, resume_id)

    if (
        resume is not None
        and owner_id is not None
        and resume.owner_id != owner_id
    ):
        return None

    return resume