
"""Tests for database-backed interview initialization."""

from uuid import uuid4

import pytest

from agent.cloud_interviewer import build_cloud_interviewer
from agent.database_session import InterviewSessionData
from agent.limits import OWNER_LIMITS, DEMO_LIMITS
from agent import policy
from dataclasses import replace
from ingest.interview_index import (
    InterviewResumeIndex,
    validate_resume_records,
)


@pytest.fixture
def records():

    return [
        {
            "id": "c1",
            "section": "projects",
            "text": (
                "Implemented Python generators "
                "for streaming large files."
            ),
            "is_claim": True,
        },
        {
            "id": "c2",
            "section": "skills",
            "text": "Python FastAPI Docker",
            "is_claim": False,
        },
    ]


@pytest.fixture
def session_data(records):

    interview_id = uuid4()

    return InterviewSessionData(
        interview_id=str(interview_id),
        job_id=str(uuid4()),
        resume_id=str(uuid4()),
        room_name=f"hirelens-{interview_id.hex}",
        job_title="AI Engineer",
        skills={
            "Python": "must",
            "FastAPI": "should",
            "Docker": "nice",
        },
        resume_chunks=records,
        limits=OWNER_LIMITS,
    )


def test_records_index(records):

    index = InterviewResumeIndex.from_records(
        records,
        enable_semantic=False,
    )

    assert index.chunk_count == 2
    assert index.resume_path is None
    assert not index.semantic_available


def test_records_search(records):

    index = InterviewResumeIndex.from_records(
        records,
        enable_semantic=False,
    )

    results = index.search(
        "Python generators streaming"
    )

    assert results
    assert results[0]["chunk_id"] == "c1"


def test_claim_preserved(records):

    chunks = validate_resume_records(records)

    assert chunks[0].is_claim is True
    assert chunks[1].is_claim is False


def test_duplicate_chunk_ids(records):

    with pytest.raises(
        ValueError,
        match="Duplicate",
    ):
        validate_resume_records(
            [records[0], records[0]]
        )


@pytest.mark.parametrize(
    "invalid_records",
    [
        None,
        {},
        ["invalid"],
        [{"id": "c1"}],
        [
            {
                "id": "",
                "section": "projects",
                "text": "Python",
            }
        ],
        [
            {
                "id": "c1",
                "section": "projects",
                "text": "Python",
                "is_claim": "true",
            }
        ],
    ],
)
def test_invalid_records(invalid_records):

    with pytest.raises(ValueError):
        validate_resume_records(
            invalid_records
        )


def test_cloud_interviewer_ids(session_data):

    interviewer, state = build_cloud_interviewer(
        session_data,
        enable_semantic=False,
    )

    assert state.interview_id == session_data.interview_id
    assert state.job_id == session_data.job_id
    assert state.resume_id == session_data.resume_id

    assert interviewer.toolbox.state is state


def test_cloud_interviewer_skills(session_data):

    _, state = build_cloud_interviewer(
        session_data,
        enable_semantic=False,
    )

    assert set(state.skills) == {
        "Python",
        "FastAPI",
        "Docker",
    }

    assert state.skills["Python"].priority == "must"


def test_cloud_interviewer_retrieval(session_data):

    interviewer, _ = build_cloud_interviewer(
        session_data,
        enable_semantic=False,
    )

    results = interviewer.toolbox.index.search(
        "Python generators"
    )

    assert results
    assert results[0]["chunk_id"] == "c1"


def test_cloud_interviewer_empty_resume(session_data):

    from dataclasses import replace

    empty_data = replace(
        session_data,
        resume_chunks=[],
    )

    with pytest.raises(
        ValueError,
        match="without resume chunks",
    ):
        build_cloud_interviewer(
            empty_data,
            enable_semantic=False,
        )



# ==================================================
# CLOUD INTERVIEWER LIMITS
# ==================================================

@pytest.mark.parametrize(
    "limits",
    [OWNER_LIMITS, DEMO_LIMITS],
)
def test_cloud_interviewer_limits(
    session_data,
    limits,
):

    data = replace(
        session_data,
        limits=limits,
    )

    interviewer, state = build_cloud_interviewer(
        data,
        enable_semantic=False,
    )

    assert state.limits == limits

    assert state.max_minutes == limits.max_minutes
    assert state.max_questions == limits.max_questions
    assert state.warning_minutes == limits.warning_minutes

    assert interviewer.toolbox.state is state

    assert (
        policy.questions_remaining(state)
        == limits.max_questions
    )


def test_independent_cloud_sessions(session_data):

    owner_data = replace(
        session_data,
        limits=OWNER_LIMITS,
    )

    demo_data = replace(
        session_data,
        interview_id=str(uuid4()),
        limits=DEMO_LIMITS,
    )

    _, owner_state = build_cloud_interviewer(
        owner_data,
        enable_semantic=False,
    )

    _, demo_state = build_cloud_interviewer(
        demo_data,
        enable_semantic=False,
    )

    assert owner_state is not demo_state

    assert owner_state.max_minutes == 15
    assert owner_state.max_questions == 12

    assert demo_state.max_minutes == 5
    assert demo_state.max_questions == 6

    owner_state.started_at = 1000
    demo_state.started_at = 1000

    assert policy.cap_hit(
        demo_state, 1300
    ) == "time_cap"

    assert policy.cap_hit(
        owner_state, 1300
    ) is None


def test_cloud_limits_ignore_global_timer(
    session_data,
    monkeypatch,
):

    monkeypatch.setattr(
        policy, "MAX_MINUTES", 0.5
    )

    monkeypatch.setattr(
        policy, "MAX_QUESTIONS", 2
    )

    data = replace(
        session_data,
        limits=DEMO_LIMITS,
    )

    _, state = build_cloud_interviewer(
        data,
        enable_semantic=False,
    )

    assert state.max_minutes == 5
    assert state.max_questions == 6
