
"""Tests for policy-authorized resume assessment."""

import pytest

from agent import policy
from agent.state import InterviewState


def make(skills=None):
    return InterviewState.from_job(
        interview_id="resume-scheduling-test",
        job_id="job-1",
        resume_id="resume-1",
        skills=skills or {
            "Python": "must",
            "FastAPI": "should",
        },
    )


def assess(
    state,
    level="strong",
    vague=False,
    dimension_override=None,
):
    action = policy.suggested_next(state)

    assert action["action"] == "ask"

    dimension = (
        dimension_override
        or action["dimension"]
    )

    question = state.record_question(
        skill=action["skill"],
        difficulty=action["difficulty"],
        mode=action["mode"],
        dimension=dimension,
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


def test_foundations_precede_resume_assessment():
    state = make()

    first = assess(state)
    second = assess(state)

    assert first.dimension == "foundational"
    assert second.dimension == "foundational"

    assert first.skill == "Python"
    assert second.skill == "FastAPI"


def test_practical_assessment_precedes_resume():
    state = make({"Python": "must"})

    assess(state)

    action = policy.suggested_next(state)

    assert action["dimension"] == "practical"
    assert action["difficulty"] == 2


def test_must_skill_earns_resume_assessment():
    state = make({"Python": "must"})

    assess(state)
    assess(state)

    action = policy.suggested_next(state)

    assert action["action"] == "ask"
    assert action["skill"] == "Python"
    assert action["dimension"] == "resume_claim"
    assert action["difficulty"] == 2


def test_other_required_skill_gets_moderate_first():
    state = make()

    assess(state)
    assess(state)
    assess(state)

    action = policy.suggested_next(state)

    assert action["skill"] == "FastAPI"
    assert action["difficulty"] == 2
    assert action["dimension"] != "resume_claim"


def test_resume_question_does_not_escalate():
    state = make({"Python": "must"})

    assess(state)
    assess(state)

    question = assess(state)

    assert question.dimension == "resume_claim"
    assert question.difficulty == 2

    assert state.skills["Python"].difficulty == 2

    assert (
        policy.suggested_next(state)["action"]
        == "wrap_up"
    )


def test_missing_claim_fallback_completes_skill():
    state = make({"Python": "must"})

    assess(state)
    assess(state)

    assert (
        policy.suggested_next(state)["dimension"]
        == "resume_claim"
    )

    question = assess(
        state,
        dimension_override="technical_depth",
    )

    assert question.dimension == "technical_depth"

    assert (
        policy.suggested_next(state)["action"]
        == "wrap_up"
    )


@pytest.mark.parametrize(
    "priority",
    ["should", "nice"],
)
def test_non_must_skills_do_not_require_resume(
    priority,
):
    state = make({"Python": priority})

    assess(state)
    assess(state)

    assert (
        policy.suggested_next(state)["action"]
        == "wrap_up"
    )


def test_weak_moderate_answer_does_not_earn_resume():
    state = make({"Python": "must"})

    assess(state)
    assess(state, level="weak")

    assert (
        policy.suggested_next(state)["action"]
        == "wrap_up"
    )


def test_weak_foundational_answer_does_not_earn_resume():
    state = make({"Python": "must"})

    assess(state, level="weak")

    assert (
        policy.suggested_next(state)["action"]
        == "wrap_up"
    )


def test_vague_moderate_answer_earns_clarification():
    state = make({"Python": "must"})

    assess(state)
    assess(state, vague=True)

    action = policy.suggested_next(state)

    assert action["mode"] == "follow_up"
    assert action["dimension"] == "practical"
    assert action["difficulty"] == 2


def test_resume_followup_preserves_dimension():
    state = make({"Python": "must"})

    assess(state)
    assess(state)
    assess(state, vague=True)

    action = policy.suggested_next(state)

    assert action["mode"] == "follow_up"
    assert action["dimension"] == "resume_claim"
    assert action["difficulty"] == 2


def test_resume_assessment_respects_time_reserve():
    state = make({"Python": "must"})

    assess(state)

    state.started_at -= 14.1 * 60

    assess(state)

    assert (
        policy.suggested_next(state)["action"]
        == "wrap_up"
    )


def test_resume_assessment_respects_question_budget():
    state = make({
        "Python": "must",
        "Docker": "nice",
    })

    assess(state)

    while policy.questions_remaining(state) > 2:
        state.record_question(
            skill="Python",
            difficulty=1,
            dimension="foundational",
            text="Previous technical question.",
        )

    assess(state)

    action = policy.suggested_next(state)

    assert action["skill"] == "Docker"
    assert action["dimension"] == "foundational"


def test_per_skill_cap_is_enforced():
    state = make({"Python": "must"})

    skill = state.skills["Python"]

    skill.questions_asked = (
        policy.MAX_QUESTIONS_PER_SKILL - 1
    )

    skill.difficulty = 2
    skill.status = "probing"
    skill.pending_mode = "harder"

    assess(state)

    assert (
        skill.questions_asked
        == policy.MAX_QUESTIONS_PER_SKILL
    )

    assert skill.status == "covered"

    assert (
        policy.suggested_next(state)["action"]
        == "wrap_up"
    )


def test_complete_interview_respects_limits():
    state = make({
        "Python": "must",
        "LLM tool calling": "must",
        "FastAPI": "should",
        "RAG / retrieval": "should",
        "Docker": "nice",
    })

    for _ in range(policy.MAX_QUESTIONS):

        action = policy.suggested_next(state)

        if action["action"] != "ask":
            break

        question = assess(state)

        assert question.difficulty in (1, 2)

    assert (
        state.question_count()
        <= policy.MAX_QUESTIONS
    )

    assert (
        policy.suggested_next(state)["action"]
        == "wrap_up"
    )

    resume_questions = [
        question
        for question in state.question_history
        if question.dimension == "resume_claim"
    ]

    assert len(resume_questions) == 2

    assert {
        question.skill
        for question in resume_questions
    } == {
        "Python",
        "LLM tool calling",
    }
