"""Integration tests for assessment dimension decisions."""

from agent import policy
from agent.state import InterviewState
from agent.prompts import build_instructions


def make():
    return InterviewState.from_job(
        interview_id="dimension-integration",
        job_id="job-1",
        resume_id="resume-1",
        skills={
            "Python": "must",
            "FastAPI": "should",
        },
    )


def assess(state, level="strong", vague=False):
    action = policy.suggested_next(state)

    assert action["action"] == "ask"

    question = state.record_question(
        skill=action["skill"],
        difficulty=action["difficulty"],
        mode=action["mode"],
        dimension=action["dimension"],
        text=f"Explain {action['skill']} in an example.",
    )

    state.add_utterance(
        "candidate",
        "This is my technical answer.",
    )

    policy.apply_update(
        state,
        question.skill,
        level,
        vague,
        quote="This is my technical answer.",
        turn=state.turn_count,
    )

    state.mark_judged(state.turn_count)

    return question


def test_initial_policy_action_contains_dimension():
    state = make()

    action = policy.suggested_next(state)

    assert action["action"] == "ask"
    assert action["skill"] == "Python"
    assert action["difficulty"] == 1
    assert action["dimension"] == "foundational"


def test_foundational_coverage_precedes_moderate():
    state = make()

    first = assess(state)
    second = assess(state)

    assert first.skill == "Python"
    assert second.skill == "FastAPI"

    assert first.dimension == "foundational"
    assert second.dimension == "foundational"

    action = policy.suggested_next(state)

    assert action["skill"] == "Python"
    assert action["difficulty"] == 2
    assert action["dimension"] == "practical"


def test_moderate_dimensions_are_balanced():
    state = make()

    assess(state)
    assess(state)

    third = assess(state)

    assert third.skill == "Python"
    assert third.dimension == "practical"

    action = policy.suggested_next(state)

    assert action["skill"] == "FastAPI"
    assert action["difficulty"] == 2
    assert action["dimension"] == "problem_solving"


def test_clarification_preserves_dimension():
    state = make()

    first = assess(
        state,
        level="weak",
        vague=True,
    )

    action = policy.suggested_next(state)

    assert action["skill"] == first.skill
    assert action["mode"] == "follow_up"
    assert action["dimension"] == first.dimension


def test_complete_interview_never_exceeds_moderate():
    state = make()

    for _ in range(policy.MAX_QUESTIONS):
        action = policy.suggested_next(state)

        if action["action"] != "ask":
            break

        assert action["difficulty"] in (1, 2)

        assert action["dimension"] in (
            "foundational",
            "practical",
            "problem_solving",
            "technical_depth",
            "resume_claim",
        )

        assess(state)

    assert policy.suggested_next(state)["action"] == "wrap_up"

    assert state.question_count() == 5

    assert all(
        question.difficulty <= 2
        for question in state.question_history
    )


def test_dimensions_are_preserved_in_transcript():
    state = make()

    assess(state)
    assess(state)
    assess(state)
    assess(state)

    questions = state.to_dict()["question_history"]

    assert [
        question["dimension"]
        for question in questions
    ] == [
        "foundational",
        "foundational",
        "practical",
        "problem_solving",
    ]


def test_prompt_enforces_moderate_ceiling():
    prompt = build_instructions(
        "Junior AI Engineer",
        {"Python": "must"},
    )

    assert "Moderate is the maximum interview difficulty" in prompt

    assert "Never ask difficulty 3 questions" in prompt

    assert "DIFFICULTY 3: DIFFICULT" not in prompt


def test_prompt_contains_assessment_dimensions():
    prompt = build_instructions(
        "Junior AI Engineer",
        {"Python": "must"},
    )

    assert "ASSESSMENT DIMENSIONS" in prompt

    for dimension in (
        "foundational",
        "technical_depth",
        "practical",
        "problem_solving",
        "resume_claim",
    ):
        assert f"{dimension}:" in prompt


def test_prompt_prevents_resume_context_override():
    prompt = build_instructions(
        "Junior AI Engineer",
        {"Python": "must"},
    )

    assert (
        "must not override the selected assessment dimension"
        in prompt
    )