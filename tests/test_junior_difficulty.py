"""Regression tests for junior-level interview difficulty."""

import pytest

from agent import policy
from agent.state import InterviewState
from agent.dimensions import MAX_INTERVIEW_DIFFICULTY


def make():
    return InterviewState.from_job(
        interview_id="junior-test",
        job_id="job-1",
        resume_id="resume-1",
        skills={"Python": "must"},
    )


def assess(
    state,
    level="strong",
    demonstrated_depth=False,
):
    skill = state.skills["Python"]

    state.record_question(
        skill="Python",
        difficulty=skill.difficulty,
        text="Explain this Python concept.",
        mode=skill.pending_mode or "new",
    )

    state.add_utterance(
        "candidate",
        "This is my technical answer.",
    )

    result = policy.apply_update(
        state,
        "Python",
        level,
        False,
        quote="This is my technical answer.",
        turn=state.turn_count,
        demonstrated_depth=demonstrated_depth,
    )

    state.mark_judged(state.turn_count)

    return result


def test_policy_difficulty_matches_configuration():
    assert policy.MAX_DIFFICULTY == MAX_INTERVIEW_DIFFICULTY
    assert policy.MAX_DIFFICULTY == 2


def test_interview_starts_with_easy_question():
    state = make()

    question = policy.suggested_next(state)

    assert question["difficulty"] == 1
    assert question["difficulty_label"] == "easy"


@pytest.mark.parametrize("level", ["ok", "strong"])
def test_satisfactory_answer_earns_moderate_question(level):
    state = make()

    assess(state, level=level)

    question = policy.suggested_next(state)

    assert question["difficulty"] == 2
    assert question["difficulty_label"] == "moderate"


@pytest.mark.parametrize("depth", [True, False])
def test_strong_moderate_answer_never_escalates(depth):
    state = make()

    assess(state, level="strong")

    assess(
        state,
        level="strong",
        demonstrated_depth=depth,
    )

    skill = state.skills["Python"]

    assert skill.difficulty == 2
    assert skill.status == "covered"
    assert skill.pending_mode is None
    assert skill.level == "strong"

    assert policy.suggested_next(state)["action"] == "wrap_up"


def test_weak_answer_does_not_escalate():
    state = make()

    assess(state, level="weak")

    assert state.skills["Python"].difficulty == 1


def test_historical_difficulty_three_remains_supported():
    state = make()

    question = state.record_question(
        skill="Python",
        difficulty=3,
        text="Historical technical question.",
    )

    assert question.difficulty == 3

    assert state.to_dict()["question_history"][0]["difficulty"] == 3