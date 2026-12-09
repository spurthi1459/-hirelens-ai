from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


SkillPriority = Literal["must", "should", "nice"]

InterviewStatus = Literal[
    "created",
    "in_progress",
    "completed",
    "cancelled",
    "failed",
]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str
    version: str


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    database: Literal["connected", "unavailable"]


class JobCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(
        min_length=1,
        max_length=200,
    )

    description: str = Field(
        default="",
        max_length=20000,
    )

    skills: dict[str, SkillPriority] = Field(
        min_length=1,
        max_length=12,
    )

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:

        value = value.strip()

        if not value:
            raise ValueError(
                "Job title cannot be empty."
            )

        return value

    @field_validator("skills")
    @classmethod
    def validate_skills(cls, value):

        cleaned = {}
        seen = set()

        for skill, priority in value.items():

            skill = skill.strip()

            if not skill or len(skill) > 100:
                raise ValueError("Invalid skill name.")

            key = skill.casefold()

            if key in seen:
                raise ValueError(
                    "Duplicate skill names are not allowed."
                )

            seen.add(key)
            cleaned[skill] = priority

        return cleaned


class JobResponse(JobCreate):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    created_at: datetime


class ResumeChunkResponse(BaseModel):
    id: str
    section: str
    text: str
    is_claim: bool


class ResumeResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    filename: str
    chunk_count: int
    chunks: list[ResumeChunkResponse]
    created_at: datetime


class InterviewCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: UUID
    resume_id: UUID


class InterviewResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    job_id: UUID
    resume_id: UUID
    status: InterviewStatus
    room_name: str | None
    end_reason: str | None
    duration_seconds: float | None
    created_at: datetime
    started_at: datetime | None
    ended_at: datetime | None


class InterviewTokenResponse(BaseModel):

    interview_id: UUID
    server_url: str
    room_name: str
    participant_identity: str
    token: str
    expires_in: int


class TranscriptResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    interview_id: UUID
    transcript_data: dict
    created_at: datetime
    updated_at: datetime


class ReportResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    interview_id: UUID
    report_data: dict
    created_at: datetime
    updated_at: datetime


class InterviewHistoryItem(BaseModel):

    id: UUID
    job_id: UUID
    resume_id: UUID
    job_title: str

    status: InterviewStatus

    duration_seconds: float | None
    end_reason: str | None

    created_at: datetime
    started_at: datetime | None
    ended_at: datetime | None

    has_transcript: bool
    has_report: bool


class InterviewHistoryResponse(BaseModel):

    items: list[InterviewHistoryItem]

    offset: int
    limit: int

    has_more: bool