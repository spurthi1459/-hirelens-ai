
"""Factory for database-backed interview agents."""

from __future__ import annotations

from agent.database_session import InterviewSessionData
from agent.interviewer import InterviewerAgent
from agent.state import InterviewState
from agent.tools import InterviewToolbox

from ingest.embeddings import Embedder
from ingest.interview_index import InterviewResumeIndex


def build_cloud_interviewer(
    data: InterviewSessionData,
    *,
    enable_semantic: bool = True,
    embedder: Embedder | None = None,
) -> tuple[InterviewerAgent, InterviewState]:
    """Initialize an interviewer using database records."""

    resume_index = InterviewResumeIndex.from_records(
        data.resume_chunks,
        enable_semantic=enable_semantic,
        embedder=embedder,
    )

    if resume_index.chunk_count == 0:
        raise ValueError(
            "Cannot interview without resume chunks."
        )

    state = InterviewState.from_job(
        data.interview_id,
        data.job_id,
        data.resume_id,
        data.skills,
        limits=data.limits,
    )

    toolbox = InterviewToolbox(
        state,
        resume_index,
    )

    interviewer = InterviewerAgent(
        state,
        toolbox,
        data.job_title,
    )

    return interviewer, state
