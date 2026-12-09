
"""Tests for resume context through the coverage-state tool."""

import pytest

from pathlib import Path
from agent.interviewer import build_interviewer


ROOT = Path(__file__).resolve().parent.parent

JOB = ROOT / "data" / "jobs" / "ai_engineer.json"

RESUME = (
    ROOT / "data" / "resumes" / "sample_resume.json"
)


def make():
    agent, state = build_interviewer(
        JOB,
        RESUME,
    )

    return agent, state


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


def install_search(
    monkeypatch,
    agent,
    results,
):
    calls = []

    def search(query):
        calls.append(query)

        return {
            "results": results,
        }

    monkeypatch.setattr(
        agent.toolbox,
        "search_resume",
        search,
    )

    return calls


def prepare(agent, **overrides):
    next_action = action(**overrides)

    agent.prepare_next_action(next_action)

    return {
        "ok": True,
        "suggested_next": next_action,
    }


def install_coverage(monkeypatch, agent, next_action):
    def get_coverage():
        return {
            "suggested_next": next_action.copy(),
        }

    monkeypatch.setattr(
        agent.toolbox,
        "get_coverage_state",
        get_coverage,
    )


@pytest.mark.asyncio
async def test_coverage_state_attaches_resume_claim(
    monkeypatch,
):
    agent, state = make()

    install_coverage(
        monkeypatch,
        agent,
        action(),
    )

    calls = install_search(
        monkeypatch,
        agent,
        [claim()],
    )

    result = await agent.get_coverage_state()

    assert (
        result["resume_context"]["resume_claim_id"]
        == "c27"
    )

    assert (
        agent._pending_question["resume_claim_id"]
        == "c27"
    )

    assert len(calls) == 1
    assert state.question_count() == 0


@pytest.mark.asyncio
async def test_coverage_state_falls_back_without_claim(
    monkeypatch,
):
    agent, state = make()

    install_coverage(
        monkeypatch,
        agent,
        action(),
    )

    install_search(
        monkeypatch,
        agent,
        [],
    )

    result = await agent.get_coverage_state()

    assert (
        result["suggested_next"]["dimension"]
        == "technical_depth"
    )

    assert (
        agent._pending_question["dimension"]
        == "technical_depth"
    )

    assert (
        agent._pending_question["resume_claim_id"]
        is None
    )


@pytest.mark.asyncio
async def test_coverage_state_easy_question_no_search(
    monkeypatch,
):
    agent, state = make()

    install_coverage(
        monkeypatch,
        agent,
        action(
            difficulty=1,
            mode="new",
            dimension="foundational",
        ),
    )

    calls = install_search(
        monkeypatch,
        agent,
        [claim()],
    )

    result = await agent.get_coverage_state()

    assert calls == []
    assert "resume_context" not in result

    assert (
        agent._pending_question["dimension"]
        == "foundational"
    )


@pytest.mark.asyncio
async def test_coverage_state_does_not_replace_pending_answer(
    monkeypatch,
):
    agent, state = make()

    state.record_question(
        skill="Python",
        difficulty=1,
        dimension="foundational",
        text="What is a Python generator?",
    )

    assert state.current_question_pending()

    install_coverage(
        monkeypatch,
        agent,
        action(),
    )

    calls = install_search(
        monkeypatch,
        agent,
        [claim()],
    )

    result = await agent.get_coverage_state()

    assert calls == []
    assert "resume_context" not in result
    assert state.question_count() == 1
    assert agent._pending_question is None


@pytest.mark.asyncio
async def test_coverage_state_wrap_up_does_not_search(
    monkeypatch,
):
    agent, state = make()

    install_coverage(
        monkeypatch,
        agent,
        {"action": "wrap_up"},
    )

    calls = install_search(
        monkeypatch,
        agent,
        [claim()],
    )

    result = await agent.get_coverage_state()

    assert calls == []
    assert agent._pending_question is None

    assert (
        result["suggested_next"]["action"]
        == "wrap_up"
    )


@pytest.mark.asyncio
async def test_coverage_state_error_does_not_search(
    monkeypatch,
):
    agent, state = make()

    monkeypatch.setattr(
        agent.toolbox,
        "get_coverage_state",
        lambda: {"error": "Coverage unavailable"},
    )

    calls = install_search(
        monkeypatch,
        agent,
        [claim()],
    )

    result = await agent.get_coverage_state()

    assert "error" in result
    assert calls == []
    assert agent._pending_question is None
