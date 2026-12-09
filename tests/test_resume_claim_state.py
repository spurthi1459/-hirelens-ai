
"""Tests for resume claim references in question records."""

import pytest

from agent.state import InterviewState


def make():
    return InterviewState.from_job(
        interview_id="claim-test",
        job_id="job-1",
        resume_id="resume-1",
        skills={
            "Python": "must",
            "FastAPI": "should",
        },
    )


def record_claim(state, claim_id="c27"):
    return state.record_question(
        skill="Python",
        difficulty=2,
        text="How did you implement your log processor?",
        mode="harder",
        dimension="resume_claim",
        resume_claim_id=claim_id,
    )


def test_resume_claim_id_is_recorded():
    state = make()

    question = record_claim(state)

    assert question.resume_claim_id == "c27"
    assert question.dimension == "resume_claim"
    assert question.skill == "Python"
    assert question.difficulty == 2


def test_normal_question_has_no_claim_id():
    state = make()

    question = state.record_question(
        skill="Python",
        difficulty=1,
        text="What is a Python generator?",
        dimension="foundational",
    )

    assert question.resume_claim_id is None


def test_existing_question_calls_remain_compatible():
    state = make()

    question = state.record_question(
        skill="Python",
        difficulty=1,
        text="What is a Python list?",
    )

    assert question.resume_claim_id is None
    assert question.dimension == "unspecified"


def test_claim_id_is_serialized():
    state = make()

    record_claim(state)

    transcript = state.to_dict()

    question = transcript["question_history"][0]

    assert question["resume_claim_id"] == "c27"
    assert question["dimension"] == "resume_claim"


def test_claim_id_whitespace_is_normalized():
    state = make()

    question = record_claim(state, "  c27  ")

    assert question.resume_claim_id == "c27"


@pytest.mark.parametrize(
    "claim_id",
    ["", "   ", 123, True, [], {}],
)
def test_invalid_claim_ids_are_rejected(claim_id):
    state = make()

    with pytest.raises(
        ValueError,
        match="Resume claim ID must be",
    ):
        record_claim(state, claim_id)

    assert state.question_count() == 0
    assert state.asked_questions == []


@pytest.mark.parametrize(
    "dimension",
    [
        "unspecified",
        "foundational",
        "practical",
        "technical_depth",
        "problem_solving",
    ],
)
def test_claim_id_requires_resume_claim_dimension(
    dimension,
):
    state = make()

    with pytest.raises(
        ValueError,
        match="Resume claim ID requires",
    ):
        state.record_question(
            skill="Python",
            difficulty=2,
            text="Explain your implementation.",
            dimension=dimension,
            resume_claim_id="c27",
        )

    assert state.question_count() == 0


def test_claim_question_without_id_remains_compatible():
    state = make()

    question = state.record_question(
        skill="Python",
        difficulty=2,
        text="Explain your project.",
        dimension="resume_claim",
    )

    assert question.resume_claim_id is None


def test_recording_claim_does_not_assess_candidate():
    state = make()

    record_claim(state)

    assert state.question_count() == 1
    assert state.answered_count() == 0

    skill = state.skills["Python"]

    assert skill.level is None
    assert skill.evidence == []
    assert skill.questions_asked == 0


def test_multiple_claim_references_are_preserved():
    state = make()

    record_claim(state, "c27")
    record_claim(state, "c28")

    assert [
        question.resume_claim_id
        for question in state.question_history
    ] == ["c27", "c28"]


def test_repeated_claim_reference_can_be_recorded():
    state = make()

    record_claim(state, "c27")
    record_claim(state, "c27")

    assert state.question_count() == 2

    assert all(
        question.resume_claim_id == "c27"
        for question in state.question_history
    )
