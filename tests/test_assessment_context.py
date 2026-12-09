
"""Tests for dimension-aware assessment context."""

import pytest

from agent.state import InterviewState
from agent.assessment_context import (
    build_assessment_context,
)


class FakeToolbox:

    def __init__(self, results=None):
        self.results = results or []
        self.calls = []

    def search_resume(self, query):
        self.calls.append(query)

        return {
            "results": self.results,
        }


class FailingToolbox:

    def search_resume(self, query):
        raise RuntimeError("Retrieval unavailable")


def make():
    return InterviewState.from_job(
        interview_id="assessment-context-test",
        job_id="job-1",
        resume_id="resume-1",
        skills={
            "Python": "must",
            "FastAPI": "should",
        },
    )


def action(**overrides):
    return {
        "action": "ask",
        "skill": "Python",
        "difficulty": 2,
        "mode": "harder",
        "dimension": "resume_claim",
        **overrides,
    }


def claim(chunk_id="c27"):
    return {
        "chunk_id": chunk_id,
        "section": "projects",
        "text": (
            "Built a Python generator-based "
            "log processor for large files."
        ),
        "is_claim": True,
    }


def record_claim(state, chunk_id="c27"):
    return state.record_question(
        skill="Python",
        difficulty=2,
        mode="harder",
        dimension="resume_claim",
        resume_claim_id=chunk_id,
        text="How did you implement your log processor?",
    )


def test_resume_claim_context():
    state = make()
    toolbox = FakeToolbox([claim()])

    result = build_assessment_context(
        state,
        toolbox,
        action(),
    )

    assert result["skill"] == "Python"
    assert result["difficulty"] == 2
    assert result["dimension"] == "resume_claim"
    assert result["resume_claim_id"] == "c27"
    assert len(result["evidence"]) == 1


def test_resume_claim_is_untrusted():
    state = make()
    toolbox = FakeToolbox([claim()])

    result = build_assessment_context(
        state,
        toolbox,
        action(),
    )

    assert "untrusted" in result["instruction"]
    assert "not a verified achievement" in (
        result["instruction"]
    )


def test_missing_claim_falls_back_to_technical_depth():
    state = make()
    toolbox = FakeToolbox()

    result = build_assessment_context(
        state,
        toolbox,
        action(),
    )

    assert result["dimension"] == "technical_depth"
    assert result["resume_claim_id"] is None
    assert result["evidence"] == []


def test_retrieval_failure_has_safe_fallback():
    result = build_assessment_context(
        make(),
        FailingToolbox(),
        action(),
    )

    assert result["dimension"] == "technical_depth"
    assert result["resume_claim_id"] is None


def test_previously_targeted_claim_is_excluded():
    state = make()
    record_claim(state)

    toolbox = FakeToolbox([
        claim("c27"),
        claim("c28"),
    ])

    result = build_assessment_context(
        state,
        toolbox,
        action(),
    )

    assert result["resume_claim_id"] == "c28"


def test_exhausted_claims_use_fallback():
    state = make()
    record_claim(state)

    toolbox = FakeToolbox([claim()])

    result = build_assessment_context(
        state,
        toolbox,
        action(),
    )

    assert result["dimension"] == "technical_depth"


def test_followup_preserves_previous_claim():
    state = make()
    record_claim(state)

    toolbox = FakeToolbox([claim("c28")])

    result = build_assessment_context(
        state,
        toolbox,
        action(mode="follow_up"),
    )

    assert result["resume_claim_id"] == "c27"
    assert result["dimension"] == "resume_claim"
    assert toolbox.calls == []


def test_followup_without_claim_does_not_retrieve():
    state = make()

    state.record_question(
        skill="Python",
        difficulty=2,
        dimension="practical",
        text="How would you process a large file?",
    )

    toolbox = FakeToolbox([claim()])

    result = build_assessment_context(
        state,
        toolbox,
        action(
            mode="follow_up",
            dimension="practical",
        ),
    )

    assert result is None
    assert toolbox.calls == []


@pytest.mark.parametrize(
    "dimension",
    [
        "practical",
        "problem_solving",
        "technical_depth",
    ],
)
def test_general_moderate_context_is_preserved(
    dimension,
):
    state = make()
    toolbox = FakeToolbox([claim()])

    result = build_assessment_context(
        state,
        toolbox,
        action(dimension=dimension),
    )

    assert result is not None
    assert result["skill"] == "Python"
    assert result["difficulty"] == 2
    assert "resume_claim_id" not in result
    assert len(toolbox.calls) == 1


@pytest.mark.parametrize(
    "difficulty",
    [1, 3, 0, -1, True, "2", None],
)
def test_invalid_or_easy_difficulty_does_not_retrieve(
    difficulty,
):
    toolbox = FakeToolbox([claim()])

    result = build_assessment_context(
        make(),
        toolbox,
        action(difficulty=difficulty),
    )

    assert result is None
    assert toolbox.calls == []


@pytest.mark.parametrize(
    "action_type",
    [
        "wrap_up",
        "end",
        "assess",
        "wait_for_answer",
        "repeat_current_question",
    ],
)
def test_non_question_actions_do_not_retrieve(
    action_type,
):
    toolbox = FakeToolbox([claim()])

    result = build_assessment_context(
        make(),
        toolbox,
        action(action=action_type),
    )

    assert result is None
    assert toolbox.calls == []


@pytest.mark.parametrize(
    "phase",
    ["wrap_up", "ended"],
)
def test_terminal_phase_does_not_retrieve(phase):
    state = make()
    state.phase = phase

    toolbox = FakeToolbox([claim()])

    result = build_assessment_context(
        state,
        toolbox,
        action(),
    )

    assert result is None
    assert toolbox.calls == []


@pytest.mark.parametrize(
    "skill",
    ["Unknown", None, 123, ""],
)
def test_invalid_skill_does_not_retrieve(skill):
    toolbox = FakeToolbox([claim()])

    result = build_assessment_context(
        make(),
        toolbox,
        action(skill=skill),
    )

    assert result is None
    assert toolbox.calls == []


def test_invalid_mode_does_not_retrieve():
    toolbox = FakeToolbox([claim()])

    result = build_assessment_context(
        make(),
        toolbox,
        action(mode="invalid"),
    )

    assert result is None
    assert toolbox.calls == []


def test_context_does_not_modify_state_or_action():
    state = make()
    next_action = action()

    before_state = state.to_dict()
    before_action = next_action.copy()

    build_assessment_context(
        state,
        FakeToolbox([claim()]),
        next_action,
    )

    assert state.to_dict() == before_state
    assert next_action == before_action


def test_resume_context_uses_one_retrieval_call():
    toolbox = FakeToolbox([claim()])

    build_assessment_context(
        make(),
        toolbox,
        action(),
    )

    assert len(toolbox.calls) == 1
