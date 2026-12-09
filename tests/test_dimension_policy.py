"""Tests for automatic assessment dimension selection."""

import pytest

from agent.dimension_policy import select_dimension
from agent.state import InterviewState


def make():
    return InterviewState.from_job(
        interview_id="dimension-policy-test",
        job_id="job-1",
        resume_id="resume-1",
        skills={
            "Python": "must",
            "LLM tool calling": "must",
            "FastAPI": "should",
            "RAG": "should",
            "Docker": "nice",
        },
    )


def record(
    state,
    skill,
    dimension,
    difficulty=2,
):
    return state.record_question(
        skill=skill,
        difficulty=difficulty,
        text=f"Explain {skill} in a technical example.",
        dimension=dimension,
    )


# ==================================================
# FOUNDATIONAL QUESTIONS
# ==================================================


@pytest.mark.parametrize(
    "skill",
    [
        "Python",
        "LLM tool calling",
        "FastAPI",
        "RAG",
        "Docker",
    ],
)
def test_easy_questions_are_foundational(skill):

    state = make()

    assert select_dimension(
        state,
        skill,
        difficulty=1,
    ) == "foundational"


def test_first_moderate_question_is_practical():

    state = make()

    record(
        state,
        "Python",
        "foundational",
        difficulty=1,
    )

    assert select_dimension(
        state,
        "Python",
        difficulty=2,
        mode="harder",
    ) == "practical"


# ==================================================
# DIMENSION BALANCING
# ==================================================


def test_moderate_dimensions_are_balanced():

    state = make()

    record(
        state,
        "Python",
        "practical",
    )

    assert select_dimension(
        state,
        "LLM tool calling",
        difficulty=2,
    ) == "problem_solving"

    record(
        state,
        "LLM tool calling",
        "problem_solving",
    )

    assert select_dimension(
        state,
        "FastAPI",
        difficulty=2,
    ) == "technical_depth"


def test_previously_used_dimension_is_avoided():

    state = make()

    record(
        state,
        "Python",
        "practical",
    )

    assert select_dimension(
        state,
        "Python",
        difficulty=2,
    ) == "problem_solving"


def test_selection_remains_available_after_all_dimensions():

    state = make()

    for dimension in (
        "practical",
        "problem_solving",
        "technical_depth",
    ):
        record(
            state,
            "Python",
            dimension,
        )

    assert select_dimension(
        state,
        "Python",
        difficulty=2,
    ) == "practical"


# ==================================================
# CLARIFICATION QUESTIONS
# ==================================================


@pytest.mark.parametrize(
    "dimension",
    [
        "foundational",
        "practical",
        "technical_depth",
        "problem_solving",
        "resume_claim",
    ],
)
def test_follow_up_preserves_previous_dimension(
    dimension,
):

    state = make()

    record(
        state,
        "Python",
        dimension,
    )

    assert select_dimension(
        state,
        "Python",
        difficulty=2,
        mode="follow_up",
    ) == dimension


def test_follow_up_uses_same_skill_history():

    state = make()

    record(
        state,
        "Python",
        "practical",
    )

    record(
        state,
        "FastAPI",
        "problem_solving",
    )

    assert select_dimension(
        state,
        "Python",
        difficulty=2,
        mode="follow_up",
    ) == "practical"


def test_legacy_question_uses_safe_dimension():

    state = make()

    record(
        state,
        "Python",
        "unspecified",
        difficulty=1,
    )

    assert select_dimension(
        state,
        "Python",
        difficulty=1,
        mode="follow_up",
    ) == "foundational"


def test_follow_up_without_history_is_safe():

    state = make()

    assert select_dimension(
        state,
        "Python",
        difficulty=1,
        mode="follow_up",
    ) == "foundational"


# ==================================================
# VALIDATION
# ==================================================


@pytest.mark.parametrize(
    "difficulty",
    [0, 3, 4, -1, True, None, "2"],
)
def test_invalid_difficulty_is_rejected(
    difficulty,
):

    state = make()

    with pytest.raises(
        ValueError,
        match="Interview difficulty must be",
    ):
        select_dimension(
            state,
            "Python",
            difficulty=difficulty,
        )


def test_unknown_skill_is_rejected():

    state = make()

    with pytest.raises(
        KeyError,
        match="Unknown skill",
    ):
        select_dimension(
            state,
            "Unknown skill",
            difficulty=1,
        )


def test_invalid_question_mode_is_rejected():

    state = make()

    with pytest.raises(
        ValueError,
        match="Invalid question mode",
    ):
        select_dimension(
            state,
            "Python",
            difficulty=1,
            mode="invalid",
        )


# ==================================================
# SAFETY
# ==================================================


def test_selection_does_not_modify_state():

    state = make()

    before = state.to_dict()

    select_dimension(
        state,
        "Python",
        difficulty=2,
    )

    after = state.to_dict()

    assert before == after


def test_selection_is_deterministic():

    state = make()

    results = [
        select_dimension(
            state,
            "Python",
            difficulty=2,
        )
        for _ in range(10)
    ]

    assert results == ["practical"] * 10


def test_resume_claim_is_not_selected_without_context():

    state = make()

    for skill in state.skills:
        dimension = select_dimension(
            state,
            skill,
            difficulty=2,
        )

        assert dimension != "resume_claim"

        record(
            state,
            skill,
            dimension,
        )