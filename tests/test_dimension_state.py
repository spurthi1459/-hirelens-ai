"""Tests for assessment dimension tracking in interview state."""

import json

import pytest

from agent.dimensions import ASSESSMENT_DIMENSIONS
from agent.state import InterviewState, QuestionRecord


def make():
    return InterviewState.from_job(
        interview_id="dimension-test",
        job_id="job-1",
        resume_id="resume-1",
        skills={
            "Python": "must",
            "FastAPI": "should",
        },
    )


# ==================================================
# QUESTION RECORDING
# ==================================================


@pytest.mark.parametrize(
    "dimension",
    ASSESSMENT_DIMENSIONS,
)
def test_question_records_assessment_dimension(dimension):

    state = make()

    question = state.record_question(
        skill="Python",
        difficulty=1,
        text="Explain a Python concept.",
        dimension=dimension,
    )

    assert question.dimension == dimension

    assert state.latest_question().dimension == dimension

    assert state.question_count() == 1


def test_default_dimension_is_unspecified():

    state = make()

    question = state.record_question(
        skill="Python",
        difficulty=1,
        text="What is Python?",
    )

    assert question.dimension == "unspecified"


@pytest.mark.parametrize(
    "difficulty",
    [1, 2],
)
@pytest.mark.parametrize(
    "dimension",
    ASSESSMENT_DIMENSIONS,
)
def test_dimension_is_independent_of_difficulty(
    difficulty,
    dimension,
):

    state = make()

    question = state.record_question(
        skill="Python",
        difficulty=difficulty,
        text="Explain this Python concept.",
        dimension=dimension,
    )

    assert question.difficulty == difficulty

    assert question.dimension == dimension


# ==================================================
# VALIDATION
# ==================================================


@pytest.mark.parametrize(
    "dimension",
    [
        "",
        "invalid",
        "advanced",
        None,
        1,
        [],
        {},
    ],
)
def test_invalid_dimension_does_not_record_question(
    dimension,
):

    state = make()

    with pytest.raises(
        ValueError,
        match="Invalid assessment dimension",
    ):

        state.record_question(
            skill="Python",
            difficulty=1,
            text="What is a generator?",
            dimension=dimension,
        )

    assert state.question_count() == 0

    assert state.asked_questions == []

    assert state.latest_question() is None


# ==================================================
# SERIALIZATION
# ==================================================


def test_dimension_is_serialized():

    state = make()

    state.record_question(
        skill="Python",
        difficulty=2,
        text="How would you process a large file?",
        dimension="practical",
    )

    result = state.to_dict()

    question = result["question_history"][0]

    assert question["dimension"] == "practical"

    assert question["difficulty"] == 2

    assert question["skill"] == "Python"


def test_serialized_state_is_json_compatible():

    state = make()

    state.record_question(
        skill="FastAPI",
        difficulty=2,
        text="How would you handle API errors?",
        dimension="problem_solving",
    )

    encoded = json.dumps(state.to_dict())

    decoded = json.loads(encoded)

    assert (
        decoded["question_history"][0]["dimension"]
        == "problem_solving"
    )


def test_multiple_questions_preserve_dimensions():

    state = make()

    state.record_question(
        skill="Python",
        difficulty=1,
        text="What is a generator?",
        dimension="foundational",
    )

    state.add_utterance(
        "candidate",
        "A generator yields values lazily.",
    )

    state.record_question(
        skill="Python",
        difficulty=2,
        text="How would you use a generator for a large file?",
        dimension="practical",
    )

    questions = state.to_dict()["question_history"]

    assert len(questions) == 2

    assert questions[0]["dimension"] == "foundational"

    assert questions[1]["dimension"] == "practical"


# ==================================================
# BACKWARD COMPATIBILITY
# ==================================================


def test_existing_question_record_constructor():

    question = QuestionRecord(
        number=1,
        skill="Python",
        difficulty=1,
        text="What is Python?",
        turn=0,
    )

    assert question.dimension == "unspecified"

    assert question.mode == "new"


def test_historical_difficulty_three_is_preserved():

    state = make()

    question = state.record_question(
        skill="Python",
        difficulty=3,
        text="Historical technical question.",
    )

    assert question.difficulty == 3

    assert question.dimension == "unspecified"


def test_existing_positional_arguments_are_preserved():

    state = make()

    question = state.record_question(
        "Python",
        2,
        "Explain Python generators.",
        "harder",
    )

    assert question.mode == "harder"

    assert question.dimension == "unspecified"


def test_dimension_does_not_change_question_mode():

    state = make()

    question = state.record_question(
        skill="Python",
        difficulty=2,
        text="Explain your implementation.",
        mode="follow_up",
        dimension="practical",
    )

    assert question.mode == "follow_up"

    assert question.dimension == "practical"


def test_dimension_does_not_change_question_counters():

    state = make()

    state.record_question(
        skill="Python",
        difficulty=1,
        text="What is a decorator?",
        dimension="foundational",
    )

    assert state.question_count() == 1

    assert state.answered_count() == 0

    assert state.skipped_count() == 0

    assert state.resolved_count() == 0

    assert state.pending_count() == 1