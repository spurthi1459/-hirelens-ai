"""Regression tests for coverage-first question selection."""

from agent import policy
from agent.state import InterviewState


def make():
    return InterviewState.from_job(
        interview_id="coverage-test",
        job_id="job-1",
        resume_id="resume-1",
        skills={
            "Python": "must",
            "LLM tools": "must",
            "FastAPI": "should",
            "Docker": "nice",
        },
    )


def assess(
    state,
    skill,
    level="strong",
    vague=False,
    demonstrated_depth=False,
):
    sk = state.skills[skill]

    state.record_question(
        skill=skill,
        difficulty=sk.difficulty,
        text=f"Explain {skill}",
        mode=sk.pending_mode or "new",
    )

    state.add_utterance(
        "candidate",
        "This is my technical answer.",
    )

    policy.apply_update(
        state,
        skill,
        level,
        vague,
        quote="This is my technical answer.",
        turn=state.turn_count,
        demonstrated_depth=demonstrated_depth,
    )

    state.mark_judged(state.turn_count)


def test_required_foundations_before_escalation():
    state = make()

    assess(state, "Python")

    assert state.skills["Python"].difficulty == 2

    next_question = policy.suggested_next(state)

    assert next_question["skill"] == "LLM tools"
    assert next_question["difficulty"] == 1
    assert next_question["mode"] == "new"

    assess(state, "LLM tools")

    next_question = policy.suggested_next(state)

    assert next_question["skill"] == "FastAPI"
    assert next_question["difficulty"] == 1


def test_deferred_difficulty_is_preserved():
    state = make()

    assess(state, "Python")
    assess(state, "LLM tools")
    assess(state, "FastAPI")

    next_question = policy.suggested_next(state)

    assert next_question["skill"] == "Python"
    assert next_question["difficulty"] == 2
    assert next_question["mode"] == "harder"


def test_pending_required_skills_are_balanced():
    state = make()

    assess(state, "Python")
    assess(state, "LLM tools")
    assess(state, "FastAPI")

    assess(
        state,
        "Python",
        demonstrated_depth=True,
    )

    assert state.skills["Python"].difficulty == 2
    assert state.skills["Python"].status == "covered"
    assert state.skills["Python"].pending_mode is None

    next_action = policy.suggested_next(state)

    assert next_action["skill"] == "LLM tools"
    assert next_action["difficulty"] == 2
    assert next_action["mode"] == "harder"


def test_targeted_clarification_is_preserved():
    state = make()

    assess(
        state,
        "Python",
        level="weak",
        vague=True,
    )

    next_question = policy.suggested_next(state)

    assert next_question["skill"] == "Python"
    assert next_question["mode"] == "follow_up"
    assert next_question["difficulty"] == 1


def test_question_budget_protects_required_coverage():
    state = make()

    assess(
        state,
        "Python",
        level="weak",
        vague=True,
    )

    while policy.questions_remaining(state) > 2:
        state.record_question(
            skill="Python",
            difficulty=1,
            text="Previous assessment question",
        )

    next_question = policy.suggested_next(state)

    assert next_question["skill"] == "LLM tools"
    assert next_question["mode"] == "new"


def test_optional_skill_does_not_preempt_required_skills():
    state = make()

    assess(state, "Python")
    assess(state, "LLM tools")
    assess(state, "FastAPI")

    next_question = policy.suggested_next(state)

    assert next_question["skill"] != "Docker"
    assert next_question["mode"] == "harder"