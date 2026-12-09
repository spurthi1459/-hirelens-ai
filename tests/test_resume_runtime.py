
"""Offline runtime tests for resume-based assessment."""

import asyncio
from pathlib import Path

import pytest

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


@pytest.mark.asyncio
async def test_selected_claim_reaches_pending_question(
    monkeypatch,
):
    agent, state = make()

    calls = install_search(
        monkeypatch,
        agent,
        [claim()],
    )

    result = prepare(agent)

    await agent._attach_resume_context(result)

    assert result["resume_context"]["resume_claim_id"] == "c27"

    assert (
        agent._pending_question["resume_claim_id"]
        == "c27"
    )

    assert (
        agent._pending_question["dimension"]
        == "resume_claim"
    )

    assert len(calls) == 1
    assert state.question_count() == 0


@pytest.mark.asyncio
async def test_claim_is_persisted_in_question_record(
    monkeypatch,
):
    agent, state = make()

    install_search(
        monkeypatch,
        agent,
        [claim()],
    )

    result = prepare(agent)

    await agent._attach_resume_context(result)

    agent._record_pending_question(
        "How did you implement your Python log processor?"
    )

    question = state.latest_question()

    assert question.resume_claim_id == "c27"
    assert question.dimension == "resume_claim"
    assert question.difficulty == 2

    assert state.question_count() == 1
    assert state.answered_count() == 0

    assert agent._pending_question is None


@pytest.mark.asyncio
async def test_claim_is_serialized_in_transcript(
    monkeypatch,
):
    agent, state = make()

    install_search(
        monkeypatch,
        agent,
        [claim()],
    )

    result = prepare(agent)

    await agent._attach_resume_context(result)

    agent._record_pending_question(
        "Why did you use Python generators?"
    )

    record = state.to_dict()["question_history"][0]

    assert record["resume_claim_id"] == "c27"
    assert record["dimension"] == "resume_claim"


@pytest.mark.asyncio
async def test_missing_claim_updates_action_and_record(
    monkeypatch,
):
    agent, state = make()

    install_search(
        monkeypatch,
        agent,
        [],
    )

    result = prepare(agent)

    await agent._attach_resume_context(result)

    assert (
        result["suggested_next"]["dimension"]
        == "technical_depth"
    )

    assert (
        result["resume_context"]["dimension"]
        == "technical_depth"
    )

    agent._record_pending_question(
        "How does a Python generator work?"
    )

    question = state.latest_question()

    assert question.dimension == "technical_depth"
    assert question.resume_claim_id is None


@pytest.mark.asyncio
async def test_practical_dimension_is_preserved(
    monkeypatch,
):
    agent, state = make()

    install_search(
        monkeypatch,
        agent,
        [claim()],
    )

    result = prepare(
        agent,
        dimension="practical",
    )

    await agent._attach_resume_context(result)

    assert (
        result["suggested_next"]["dimension"]
        == "practical"
    )

    agent._record_pending_question(
        "How would you process a large file efficiently?"
    )

    question = state.latest_question()

    assert question.dimension == "practical"
    assert question.resume_claim_id is None


@pytest.mark.asyncio
async def test_followup_preserves_claim_id(
    monkeypatch,
):
    agent, state = make()

    state.record_question(
        skill="Python",
        difficulty=2,
        dimension="resume_claim",
        resume_claim_id="c27",
        text="How did you implement your log processor?",
    )

    calls = install_search(
        monkeypatch,
        agent,
        [claim("c28")],
    )

    result = prepare(
        agent,
        mode="follow_up",
    )

    await agent._attach_resume_context(result)

    assert calls == []

    agent._record_pending_question(
        "How did your generator return each record?"
    )

    question = state.latest_question()

    assert question.resume_claim_id == "c27"
    assert question.dimension == "resume_claim"
    assert question.mode == "follow_up"


@pytest.mark.asyncio
async def test_previously_targeted_claim_is_not_reused(
    monkeypatch,
):
    agent, state = make()

    state.record_question(
        skill="Python",
        difficulty=2,
        dimension="resume_claim",
        resume_claim_id="c27",
        text="How did you implement your first project?",
    )

    install_search(
        monkeypatch,
        agent,
        [
            claim("c27"),
            claim("c28"),
        ],
    )

    result = prepare(agent)

    await agent._attach_resume_context(result)

    assert (
        result["resume_context"]["resume_claim_id"]
        == "c28"
    )


@pytest.mark.asyncio
async def test_easy_question_does_not_retrieve(
    monkeypatch,
):
    agent, state = make()

    calls = install_search(
        monkeypatch,
        agent,
        [claim()],
    )

    result = prepare(
        agent,
        difficulty=1,
        mode="new",
        dimension="foundational",
    )

    await agent._attach_resume_context(result)

    assert calls == []
    assert "resume_context" not in result

    agent._record_pending_question(
        "What is a Python generator?"
    )

    question = state.latest_question()

    assert question.dimension == "foundational"
    assert question.resume_claim_id is None


@pytest.mark.asyncio
async def test_acknowledgement_does_not_record_claim(
    monkeypatch,
):
    agent, state = make()

    install_search(
        monkeypatch,
        agent,
        [claim()],
    )

    result = prepare(agent)

    await agent._attach_resume_context(result)

    agent._record_pending_question(
        "Thank you for your answer."
    )

    assert state.question_count() == 0

    assert (
        agent._pending_question["resume_claim_id"]
        == "c27"
    )


@pytest.mark.asyncio
async def test_pending_question_is_consumed_once(
    monkeypatch,
):
    agent, state = make()

    install_search(
        monkeypatch,
        agent,
        [claim()],
    )

    result = prepare(agent)

    await agent._attach_resume_context(result)

    agent._record_pending_question(
        "How did you implement your project?"
    )

    agent._record_pending_question(
        "How did you handle errors?"
    )

    assert state.question_count() == 1


@pytest.mark.asyncio
async def test_stale_retrieval_cannot_replace_new_question(
    monkeypatch,
):
    agent, state = make()

    started = asyncio.Event()
    release = asyncio.Event()

    async def delayed_retrieval(
        function,
        *args,
        **kwargs,
    ):
        started.set()

        await release.wait()

        return {
            "skill": "Python",
            "difficulty": 2,
            "dimension": "resume_claim",
            "resume_claim_id": "c27",
            "evidence": [claim()],
            "instruction": "Ask about implementation.",
        }

    monkeypatch.setattr(
        asyncio,
        "to_thread",
        delayed_retrieval,
    )

    result = prepare(agent)

    task = asyncio.create_task(
        agent._attach_resume_context(result)
    )

    try:
        await asyncio.wait_for(
            started.wait(),
            timeout=2,
        )

        agent.prepare_next_action(
            action(
                skill="FastAPI",
                difficulty=1,
                mode="new",
                dimension="foundational",
            )
        )

        release.set()

        await asyncio.wait_for(
            task,
            timeout=2,
        )

    finally:
        release.set()

        if not task.done():
            task.cancel()

            await asyncio.gather(
                task,
                return_exceptions=True,
            )

    assert (
        agent._pending_question["skill"]
        == "FastAPI"
    )

    assert (
        agent._pending_question["resume_claim_id"]
        is None
    )

    assert "resume_context" not in result


@pytest.mark.asyncio
async def test_time_expiry_during_retrieval(
    monkeypatch,
):
    agent, state = make()

    async def expired_retrieval(
        function,
        *args,
        **kwargs,
    ):
        state.started_at -= 16 * 60

        return {
            "skill": "Python",
            "difficulty": 2,
            "dimension": "resume_claim",
            "resume_claim_id": "c27",
            "evidence": [claim()],
        }

    monkeypatch.setattr(
        asyncio,
        "to_thread",
        expired_retrieval,
    )

    result = prepare(agent)

    await agent._attach_resume_context(result)

    assert agent._pending_question is None
    assert "resume_context" not in result

    assert (
        result["suggested_next"]["action"]
        == "wrap_up"
    )

    assert state.question_count() == 0
