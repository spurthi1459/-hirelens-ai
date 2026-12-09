import asyncio
import os
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import policy
from agent.interviewer import build_interviewer
from agent.state import normalize_text


ROOT = Path(__file__).resolve().parent.parent

JOB = ROOT / "data" / "jobs" / "ai_engineer.json"

RESUME = ROOT / "data" / "resumes" / "sample_resume.json"


# ==================================================
# TEST HELPERS
# ==================================================


class FakeSession:
    """Minimal stand-in for AgentSession's event emitter."""

    def __init__(self):

        self.handlers = {}

    def on(self, event, callback=None):

        def register(cb):

            self.handlers.setdefault(
                event,
                [],
            ).append(cb)

            return cb

        return register(callback) if callback else register

    def emit(self, event, ev):

        for cb in self.handlers.get(event, []):

            cb(ev)


def item(role, text):

    return SimpleNamespace(
        item=SimpleNamespace(
            role=role,
            text_content=text,
        )
    )


def make():

    agent, state = build_interviewer(
        JOB,
        RESUME,
    )

    session = FakeSession()

    agent.attach(session)

    return agent, state, session


def emit_assistant(session, text):

    session.emit(
        "conversation_item_added",
        item("assistant", text),
    )


def emit_candidate(session, text):

    session.emit(
        "conversation_item_added",
        item("user", text),
    )


def prepare_question(
    agent,
    skill="Python",
    difficulty=1,
    mode="new",
):

    agent.prepare_next_action({
        "action": "ask",
        "skill": skill,
        "difficulty": difficulty,
        "mode": mode,
    })


# ==================================================
# EXISTING OFFLINE TESTS
# ==================================================


def test_build_interviewer_loads_job_and_resume():

    agent, state = build_interviewer(
        JOB,
        RESUME,
    )

    assert list(state.skills) == [
        "Python",
        "LLM tool calling",
        "RAG / retrieval",
        "FastAPI",
        "Docker",
    ]

    assert agent.state is state

    assert (
        agent.toolbox.search_resume("latency")
        ["results"][0]["chunk_id"]
        == "c2"
    )

    assert not agent.ready.is_set()

    assert not agent.finished.is_set()

    assert not agent.closing_delivered.is_set()

    assert agent.end_reason is None

    assert state.question_count() == 0


def test_attach_records_both_speakers_in_order():

    agent, state, session = make()

    emit_assistant(
        session,
        "Hi, tell me about Python.",
    )

    emit_candidate(
        session,
        " I build APIs in Python ",
    )

    assert [
        (u.speaker, u.turn, u.text)
        for u in state.utterances
    ] == [
        (
            "interviewer",
            0,
            "Hi, tell me about Python.",
        ),
        (
            "candidate",
            1,
            "I build APIs in Python",
        ),
    ]


def test_attach_ignores_empty_and_roleless_items():

    agent, state, session = make()

    session.emit(
        "conversation_item_added",
        item("user", "   "),
    )

    session.emit(
        "conversation_item_added",
        item(None, "function call output"),
    )

    session.emit(
        "conversation_item_added",
        item("system", "internal"),
    )

    assert state.utterances == []

    assert state.question_count() == 0


# ==================================================
# QUESTION TRACKING TESTS
# ==================================================


def test_initial_policy_question_is_recorded():

    agent, state, session = make()

    coverage = agent.toolbox.get_coverage_state()

    agent.prepare_next_action(
        coverage["suggested_next"]
    )

    emit_assistant(
        session,
        "Hello. What is a Python decorator?",
    )

    assert state.question_count() == 1

    question = state.latest_question()

    assert question.number == 1

    assert question.skill == "Python"

    assert question.difficulty == 1

    assert question.mode == "new"

    assert question.turn == 0

    assert "Python decorator" in question.text

    assert state.answered_count() == 0


def test_pending_question_is_consumed_once():

    agent, state, session = make()

    prepare_question(agent)

    emit_assistant(
        session,
        "What is a Python generator?",
    )

    emit_assistant(
        session,
        "Take your time.",
    )

    assert state.question_count() == 1

    assert len(state.utterances) == 2


def test_unplanned_assistant_message_is_not_counted():

    agent, state, session = make()

    emit_assistant(
        session,
        "Thank you for joining.",
    )

    assert state.question_count() == 0

    assert len(state.utterances) == 1


def test_adaptive_question_records_new_difficulty():

    agent, state, session = make()

    # Isolate difficulty progression from skill ordering.
    for skill in list(state.skills):
        if skill != "Python":
            del state.skills[skill]

    prepare_question(agent)

    emit_assistant(
        session,
        "What is a Python decorator?",
    )

    emit_candidate(
        session,
        "Decorators wrap functions to extend behavior",
    )

    result = agent.toolbox.update_coverage(
        skill="Python",
        level="strong",
        vague=False,
        quote="Decorators wrap functions to extend behavior",
        demonstrated_depth=False,
    )

    assert result["ok"]

    agent.prepare_next_action(
        result["suggested_next"]
    )

    emit_assistant(
        session,
        "How do you preserve decorated function metadata?",
    )

    assert state.question_count() == 2

    assert state.answered_count() == 1

    question = state.latest_question()

    assert question.skill == "Python"

    assert question.difficulty == 2

    assert question.mode == "harder"

    assert question.number == 2


def test_followup_question_consumes_question_budget():

    agent, state, session = make()

    prepare_question(agent)

    emit_assistant(
        session,
        "What is the difference between a list and tuple?",
    )

    emit_candidate(
        session,
        "I use Python a lot",
    )

    result = agent.toolbox.update_coverage(
        skill="Python",
        level="weak",
        vague=True,
        quote="I use Python a lot",
    )

    assert result["ok"]

    agent.prepare_next_action(
        result["suggested_next"]
    )

    emit_assistant(
        session,
        "Can you explain which one is mutable?",
    )

    assert state.question_count() == 2

    assert state.answered_count() == 1

    question = state.latest_question()

    assert question.mode == "follow_up"

    assert question.difficulty == 1


def test_repeated_question_does_not_consume_budget():

    agent, state, session = make()

    prepare_question(agent)

    emit_assistant(
        session,
        "What is a Python decorator?",
    )

    emit_candidate(
        session,
        "Could you repeat the question?",
    )

    result = agent.toolbox.handle_non_answer(
        reason="repeat_request",
        quote="Could you repeat the question",
    )

    assert result["ok"]

    agent.prepare_next_action(
        result["suggested_next"]
    )

    emit_assistant(
        session,
        "Can you explain what a decorator does in Python?",
    )

    assert state.question_count() == 1

    assert state.answered_count() == 0

    assert state.turn_count == 1

    assert len(state.non_answer_turns) == 1


def test_wait_for_answer_does_not_schedule_question():

    agent, state, session = make()

    prepare_question(agent)

    agent.prepare_next_action({
        "action": "wait_for_answer",
        "reason": "final_question_pending",
    })

    emit_assistant(
        session,
        "Take your time.",
    )

    assert state.question_count() == 0


def test_wrap_up_does_not_schedule_question():

    agent, state, session = make()

    prepare_question(agent)

    agent.prepare_next_action({
        "action": "wrap_up",
        "reason": "all_required_covered",
    })

    emit_assistant(
        session,
        "Thank you for your answers.",
    )

    assert state.question_count() == 0


def test_question_limit_prevents_additional_record():

    agent, state, session = make()

    for i in range(policy.MAX_QUESTIONS):

        state.record_question(
            skill="Python",
            difficulty=1,
            text=f"Question {i + 1}",
        )

    prepare_question(agent)

    emit_assistant(
        session,
        "What is a Python generator?",
    )

    assert (
        state.question_count()
        == policy.MAX_QUESTIONS
    )


def test_expired_time_prevents_question_recording():

    agent, state, session = make()

    prepare_question(agent)

    # Time expires after the question is scheduled,
    # but before the assistant message is recorded.
    state.started_at -= (
        policy.MAX_MINUTES + 1
    ) * 60

    emit_assistant(
        session,
        "What is a Python generator?",
    )

    assert state.question_count() == 0


def test_invalid_question_skill_is_rejected():

    agent, state, session = make()

    with pytest.raises(
        ValueError,
        match="Unknown question skill",
    ):

        prepare_question(
            agent,
            skill="Unknown skill",
        )

    assert state.question_count() == 0


@pytest.mark.parametrize(
    "difficulty",
    [0, 3, 4, -1, True, "2"],
)
def test_invalid_question_difficulty_is_rejected(difficulty):

    agent, state, session = make()

    with pytest.raises(
        ValueError,
        match="Interview difficulty must be",
    ):

        prepare_question(
            agent,
            difficulty=difficulty,
        )

    assert state.question_count() == 0


def test_invalid_question_mode_is_rejected():

    agent, state, session = make()

    with pytest.raises(
        ValueError,
        match="Invalid question mode",
    ):

        prepare_question(
            agent,
            mode="invalid",
        )

    assert state.question_count() == 0


def test_attach_cannot_register_duplicate_handlers():

    agent, state, session = make()

    with pytest.raises(
        RuntimeError,
        match="already attached",
    ):

        agent.attach(session)

    emit_candidate(
        session,
        "I use Python",
    )

    assert state.turn_count == 1


# ==================================================
# TERMINATION TESTS
# ==================================================


def test_refused_termination_does_not_signal_finished():

    agent, state, session = make()

    result = agent.toolbox.end_interview(
        "Interview complete"
    )

    assert not result["ended"]

    agent._accept_termination(result)

    assert not agent.finished.is_set()

    assert agent.end_reason is None

    assert state.phase != "ended"


def test_successful_termination_signals_finished():

    agent, state, session = make()

    emit_candidate(
        session,
        "I want to end the interview",
    )

    result = agent.toolbox.end_interview(
        reason="Candidate requested withdrawal",
        candidate_requested=True,
        quote="I want to end the interview",
    )

    assert result["ended"]

    agent._accept_termination(result)

    assert agent.finished.is_set()

    assert agent.end_reason == "candidate_requested"

    assert state.phase == "ended"

    assert not agent.closing_delivered.is_set()


def test_closing_message_signals_delivery():

    agent, state, session = make()

    state.started_at -= (
        policy.MAX_MINUTES + 1
    ) * 60

    result = agent.terminate_on_time_limit()

    assert result["ended"]

    assert agent.finished.is_set()

    assert not agent.closing_delivered.is_set()

    emit_assistant(
        session,
        "Thank you for your time. This concludes the interview.",
    )

    assert agent.closing_delivered.is_set()

    assert state.question_count() == 0

    assert state.utterances[-1].speaker == "interviewer"


def test_time_termination_cannot_happen_early():

    agent, state, session = make()

    result = agent.terminate_on_time_limit()

    assert result["ended"] is False

    assert result["reason"] == "time_limit_not_reached"

    assert not agent.finished.is_set()

    assert state.phase != "ended"


def test_time_termination_works_without_candidate_answer():

    agent, state, session = make()

    prepare_question(agent)

    emit_assistant(
        session,
        "What is a Python decorator?",
    )

    state.started_at -= (
        policy.MAX_MINUTES + 1
    ) * 60

    result = agent.terminate_on_time_limit()

    assert result["ended"]

    assert result["reason"] == "time_cap"

    assert agent.finished.is_set()

    assert agent.end_reason == "time_cap"

    assert state.phase == "ended"

    assert state.question_count() == 1

    assert state.answered_count() == 0


def test_time_termination_overrides_pending_assessment():

    agent, state, session = make()

    prepare_question(agent)

    emit_assistant(
        session,
        "What is a Python decorator?",
    )

    emit_candidate(
        session,
        "Decorators wrap functions to extend behavior",
    )

    assert state.needs_judgment()

    state.started_at -= (
        policy.MAX_MINUTES + 1
    ) * 60

    result = agent.terminate_on_time_limit()

    assert result["ended"]

    assert agent.finished.is_set()

    assert state.last_judged_turn == 0

    assert state.answered_count() == 0


def test_termination_preserves_first_reason():

    agent, state, session = make()

    state.started_at -= (
        policy.MAX_MINUTES + 1
    ) * 60

    first = agent.terminate_on_time_limit()

    assert first["ended"]

    second = agent.terminate_on_time_limit()

    assert second["ended"]

    assert agent.end_reason == "time_cap"

    assert second["reason"] == "time_cap"


def test_candidate_messages_after_end_are_ignored():

    agent, state, session = make()

    state.started_at -= (
        policy.MAX_MINUTES + 1
    ) * 60

    agent.terminate_on_time_limit()

    emit_candidate(
        session,
        "Can you ask me another question?",
    )

    assert state.turn_count == 0

    assert state.answered_count() == 0


def test_pending_question_is_cleared_on_termination():

    agent, state, session = make()

    prepare_question(agent)

    state.started_at -= (
        policy.MAX_MINUTES + 1
    ) * 60

    agent.terminate_on_time_limit()

    emit_assistant(
        session,
        "Thank you for your time.",
    )

    assert state.question_count() == 0

    assert agent.closing_delivered.is_set()


# ==================================================
# LIVE GEMINI INTEGRATION TEST
# ==================================================


ANSWER = (
    "Python is a dynamically typed programming language. "
    "Lists are mutable while tuples are immutable. "
    "The Global Interpreter Lock allows only one thread "
    "to execute Python bytecode at a time in standard "
    "GIL-enabled CPython. Threading is still useful for "
    "IO-bound tasks."
)


@pytest.mark.skipif(
    os.getenv("RUN_LLM_TESTS") != "1",
    reason="set RUN_LLM_TESTS=1 to spend Gemini quota",
)
@pytest.mark.asyncio
async def test_live_one_turn_records_grounded_evidence():

    from livekit.agents import AgentSession
    from livekit.plugins import google

    agent, state = build_interviewer(
        JOB,
        RESUME,
    )

    print("\n===== LIVE TEST STARTED =====")

    print(
        "Gemini model:",
        os.environ["GEMINI_MODEL"],
    )

    async with (
        google.LLM(
            model=os.environ["GEMINI_MODEL"]
        ) as llm,

        AgentSession(llm=llm) as session,
    ):

        agent.attach(session)

        print("\n===== STARTING SESSION =====")

        await session.start(agent)

        await asyncio.wait_for(
            agent.ready.wait(),
            timeout=60.0,
        )

        print("\n===== AGENT READY =====")

        assert state.utterances, (
            "No initial interviewer message recorded"
        )

        assert (
            state.utterances[0].speaker
            == "interviewer"
        )

        assert state.turn_count == 0

        assert state.question_count() == 1, (
            "Initial assessment question was not recorded"
        )

        first_question = state.latest_question()

        assert first_question.skill == "Python"

        assert first_question.difficulty == 1

        print("\n===== INITIAL QUESTION =====")

        print(first_question.text)

        print("\n===== SENDING CANDIDATE ANSWER =====")

        print(ANSWER)

        result = await session.run(
            user_input=ANSWER
        )

        print("\n===== SESSION RESULT =====")

        print(result)

    print("\n===== TRANSCRIPT =====")

    for utterance in state.utterances:

        print(
            f"Turn {utterance.turn} | "
            f"{utterance.speaker}: "
            f"{utterance.text}"
        )

    print("\n===== QUESTION HISTORY =====")

    for question in state.question_history:

        print(
            f"Question {question.number} | "
            f"{question.skill} | "
            f"Difficulty {question.difficulty} | "
            f"Mode {question.mode}"
        )

        print(question.text)

    print("\n===== SKILL STATE =====")

    for name, skill in state.skills.items():

        print(
            f"Skill: {name} | "
            f"Status: {skill.status} | "
            f"Level: {skill.level} | "
            f"Difficulty: {skill.difficulty} | "
            f"Evidence count: {len(skill.evidence)}"
        )

    print("\n===== FULL STATE =====")

    print(
        json.dumps(
            state.to_dict(),
            indent=4,
        )
    )

    evidence = [
        e
        for skill in state.skills.values()
        for e in skill.evidence
    ]

    assert state.turn_count == 1

    assert state.answered_count() == 1, (
        "Exactly one candidate answer should be assessed"
    )

    assert state.last_judged_turn == 1

    assert evidence, (
        "Agent never made a validated update_coverage call"
    )

    assert len(evidence) == 1, (
        "The same candidate answer was assessed more than once"
    )

    assert state.skills["Python"].evidence, (
        "Answer was not assessed against the active skill"
    )

    for entry in evidence:

        assert entry.turn == 1

        assert (
            normalize_text(entry.quote)
            in normalize_text(ANSWER)
        ), (
            "Evidence was not grounded in the candidate answer"
        )

    assert (
        state.question_count()
        <= policy.MAX_QUESTIONS
    )

    assert state.question_count() == 2, (
        "The next assessment question was not recorded"
    )

    print("\n===== LIVE TEST SUCCESSFUL =====")


# ==================================================
# THINKING TIME AND SKIP INTEGRATION TESTS
# ==================================================


class FakeThinkingClock:
    """Deterministic clock for thinking-time tests."""

    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def emit_user_state(session, old_state, new_state):
    session.emit(
        "user_state_changed",
        SimpleNamespace(
            old_state=old_state,
            new_state=new_state,
        ),
    )


def emit_agent_state(session, old_state, new_state):
    session.emit(
        "agent_state_changed",
        SimpleNamespace(
            old_state=old_state,
            new_state=new_state,
        ),
    )


def make_thinking_interviewer():
    agent, state, session = make()

    clock = FakeThinkingClock()

    agent.toolbox.thinking_clock = clock

    agent.ready.set()

    return agent, state, session, clock


def speak_question(
    agent,
    session,
    text="What is a Python decorator?",
    skill="Python",
):
    prepare_question(agent, skill=skill)

    emit_agent_state(
        session,
        "listening",
        "speaking",
    )

    emit_assistant(session, text)

    emit_agent_state(
        session,
        "speaking",
        "listening",
    )


# ==================================================
# THINKING TIMER LIFECYCLE
# ==================================================


def test_thinking_timer_waits_for_question_playback():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    prepare_question(agent)

    emit_agent_state(
        session,
        "listening",
        "speaking",
    )

    emit_assistant(
        session,
        "What is a Python decorator?",
    )

    assert state.question_count() == 1

    assert agent.interviewer_speaking

    assert state.thinking.waiting_since is None

    clock.advance(25)

    assert agent.get_thinking_action() == "none"

    emit_agent_state(
        session,
        "speaking",
        "listening",
    )

    assert not agent.interviewer_speaking

    assert state.thinking.waiting_since == clock.now

    assert state.thinking.question_number == 1

    assert state.thinking.waiting_seconds(clock.now) == 0


def test_thinking_timer_starts_after_playback():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    assert state.question_count() == 1

    assert state.thinking.waiting_since == clock.now

    assert state.current_question_pending()

    assert agent.get_thinking_action() == "none"


def test_candidate_speech_stops_thinking_timer():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    clock.advance(10)

    emit_user_state(
        session,
        "listening",
        "speaking",
    )

    assert agent.candidate_speaking

    assert state.thinking.candidate_speaking

    assert state.thinking.waiting_since is None

    clock.advance(60)

    assert agent.get_thinking_action() == "none"

    assert state.question_count() == 1

    assert state.answered_count() == 0


def test_candidate_speech_stopped_does_not_restart_timer():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    emit_user_state(
        session,
        "listening",
        "speaking",
    )

    emit_user_state(
        session,
        "speaking",
        "listening",
    )

    assert not agent.candidate_speaking

    assert not state.thinking.candidate_speaking

    assert state.thinking.waiting_since is None

    clock.advance(60)

    assert agent.get_thinking_action() == "none"


def test_candidate_transcript_stops_thinking_timer():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    clock.advance(10)

    emit_candidate(
        session,
        "Decorators wrap functions to extend behavior",
    )

    assert state.thinking.waiting_since is None

    assert state.needs_judgment()

    clock.advance(60)

    assert agent.get_thinking_action() == "none"

    assert state.answered_count() == 0


def test_candidate_speaks_before_question_playback_finishes():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    prepare_question(agent)

    emit_agent_state(
        session,
        "listening",
        "speaking",
    )

    emit_assistant(
        session,
        "What is a Python decorator?",
    )

    emit_user_state(
        session,
        "listening",
        "speaking",
    )

    emit_agent_state(
        session,
        "speaking",
        "listening",
    )

    assert agent.candidate_speaking

    assert state.thinking.waiting_since is None

    clock.advance(60)

    assert agent.get_thinking_action() == "none"


# ==================================================
# THINKING REMINDER TESTS
# ==================================================


def test_no_reminder_before_twenty_seconds():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    clock.advance(19)

    assert agent.get_thinking_action() == "none"

    assert state.thinking.reminder_count == 0


def test_gentle_reminder_due_after_twenty_seconds():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    clock.advance(20)

    assert (
        agent.get_thinking_action()
        == "gentle_reminder"
    )

    # Checking an action must not mark it as delivered.
    assert state.thinking.reminder_count == 0

    agent.mark_thinking_action_sent(
        "gentle_reminder"
    )

    assert state.thinking.reminder_count == 1

    assert agent.get_thinking_action() == "none"

    assert state.question_count() == 1

    assert state.answered_count() == 0


def test_more_time_offer_due_after_forty_seconds():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    clock.advance(20)

    agent.mark_thinking_action_sent(
        "gentle_reminder"
    )

    clock.advance(20)

    assert (
        agent.get_thinking_action()
        == "offer_more_time"
    )

    agent.mark_thinking_action_sent(
        "offer_more_time"
    )

    assert state.thinking.offer_count == 1

    assert agent.get_thinking_action() == "none"

    assert state.question_count() == 1

    assert state.answered_count() == 0

    assert state.skipped_count() == 0


def test_late_monitor_prioritizes_more_time_offer():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    clock.advance(45)

    assert (
        agent.get_thinking_action()
        == "offer_more_time"
    )


def test_thinking_reminders_are_not_repeated():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    clock.advance(20)

    agent.mark_thinking_action_sent(
        "gentle_reminder"
    )

    agent.mark_thinking_action_sent(
        "gentle_reminder"
    )

    assert state.thinking.reminder_count == 1

    clock.advance(20)

    agent.mark_thinking_action_sent(
        "offer_more_time"
    )

    agent.mark_thinking_action_sent(
        "offer_more_time"
    )

    assert state.thinking.offer_count == 1

    clock.advance(100)

    assert agent.get_thinking_action() == "none"


def test_reminder_suppressed_during_interviewer_speech():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    clock.advance(20)

    emit_agent_state(
        session,
        "listening",
        "speaking",
    )

    assert agent.interviewer_speaking

    assert agent.get_thinking_action() == "none"

    emit_agent_state(
        session,
        "speaking",
        "listening",
    )

    assert (
        agent.get_thinking_action()
        == "gentle_reminder"
    )


def test_reminder_suppressed_before_agent_ready():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    agent.ready.clear()

    clock.advance(20)

    assert agent.get_thinking_action() == "none"

    agent.ready.set()

    assert (
        agent.get_thinking_action()
        == "gentle_reminder"
    )


def test_reminder_messages_do_not_create_questions():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    emit_assistant(
        session,
        "Take your time. There's no rush.",
    )

    emit_assistant(
        session,
        "Would you like more time, or would "
        "you prefer to skip this question?",
    )

    assert state.question_count() == 1

    assert state.answered_count() == 0

    assert state.skipped_count() == 0

    assert state.current_question_pending()


def test_extended_silence_does_not_resolve_question():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    clock.advance(120)

    assert (
        agent.get_thinking_action()
        == "offer_more_time"
    )

    agent.mark_thinking_action_sent(
        "offer_more_time"
    )

    clock.advance(120)

    assert agent.get_thinking_action() == "none"

    assert state.current_question_pending()

    assert state.answered_count() == 0

    assert state.skipped_count() == 0

    assert state.turn_count == 0

    assert not agent.finished.is_set()


# ==================================================
# EXPLICIT THINKING REQUEST TESTS
# ==================================================


@pytest.mark.asyncio
async def test_thinking_request_restarts_after_acknowledgement():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    clock.advance(15)

    emit_candidate(
        session,
        "Give me a moment",
    )

    result = await agent.handle_non_answer(
        reason="thinking_request",
        quote="Give me a moment",
    )

    assert result["ok"]

    assert (
        result["suggested_next"]["action"]
        == "wait_for_answer"
    )

    assert state.thinking.extra_time_requests == 1

    assert state.thinking.waiting_since is None

    assert state.question_count() == 1

    assert state.answered_count() == 0

    emit_agent_state(
        session,
        "listening",
        "speaking",
    )

    emit_assistant(
        session,
        "Of course, take your time.",
    )

    clock.advance(5)

    assert agent.get_thinking_action() == "none"

    emit_agent_state(
        session,
        "speaking",
        "listening",
    )

    assert state.thinking.waiting_since == clock.now

    assert state.thinking.extra_time_requests == 1

    assert state.question_count() == 1

    clock.advance(20)

    assert (
        agent.get_thinking_action()
        == "gentle_reminder"
    )


@pytest.mark.asyncio
async def test_multiple_thinking_requests_keep_same_question():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    for request_number in range(1, 3):

        clock.advance(10)

        emit_candidate(
            session,
            "Can I have more time?",
        )

        result = await agent.handle_non_answer(
            reason="thinking_request",
            quote="Can I have more time?",
        )

        assert result["ok"]

        emit_agent_state(
            session,
            "listening",
            "speaking",
        )

        emit_assistant(
            session,
            "Of course, take your time.",
        )

        emit_agent_state(
            session,
            "speaking",
            "listening",
        )

        assert (
            state.thinking.extra_time_requests
            == request_number
        )

        assert state.question_count() == 1

        assert state.answered_count() == 0

        assert state.thinking.question_number == 1

        assert (
            state.thinking.waiting_since
            == clock.now
        )


@pytest.mark.asyncio
async def test_answer_after_thinking_request_is_assessed():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    emit_candidate(
        session,
        "Give me a moment",
    )

    result = await agent.handle_non_answer(
        reason="thinking_request",
        quote="Give me a moment",
    )

    assert result["ok"]

    emit_agent_state(
        session,
        "listening",
        "speaking",
    )

    emit_assistant(
        session,
        "Of course, take your time.",
    )

    emit_agent_state(
        session,
        "speaking",
        "listening",
    )

    answer = "Decorators wrap functions to extend behavior"

    emit_candidate(session, answer)

    result = await agent.update_coverage(
        skill="Python",
        level="strong",
        vague=False,
        quote=answer,
        demonstrated_depth=False,
    )

    assert result["ok"]

    assert state.answered_count() == 1

    assert state.question_count() == 1

    assert state.last_judged_turn == 2

    assert state.thinking.waiting_since is None

    assert state.skills["Python"].evidence[-1].turn == 2

    assert agent.get_thinking_action() == "none"


@pytest.mark.asyncio
async def test_repeat_request_restarts_timer_without_new_question():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    clock.advance(10)

    emit_candidate(
        session,
        "Could you repeat the question?",
    )

    result = await agent.handle_non_answer(
        reason="repeat_request",
        quote="Could you repeat the question?",
    )

    assert result["ok"]

    assert (
        result["suggested_next"]["action"]
        == "repeat_current_question"
    )

    assert state.thinking.waiting_since is None

    emit_agent_state(
        session,
        "listening",
        "speaking",
    )

    emit_assistant(
        session,
        "Can you explain what a Python decorator does?",
    )

    emit_agent_state(
        session,
        "speaking",
        "listening",
    )

    assert state.question_count() == 1

    assert state.answered_count() == 0

    assert state.thinking.waiting_since == clock.now

    assert state.thinking.extra_time_requests == 0


# ==================================================
# SKIP REQUEST INTEGRATION TESTS
# ==================================================


@pytest.mark.asyncio
async def test_skip_request_schedules_next_question():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    emit_candidate(
        session,
        "Skip this question",
    )

    result = await agent.handle_non_answer(
        reason="skip_request",
        quote="Skip this question",
    )

    assert result["ok"]

    assert result["skipped"]

    assert state.skipped_count() == 1

    assert state.answered_count() == 0

    assert state.resolved_count() == 1

    assert state.question_count() == 1

    assert state.skills["Python"].level is None

    assert state.skills["Python"].status == "skipped"

    assert state.thinking.waiting_since is None

    assert (
        result["suggested_next"]["action"]
        == "ask"
    )

    next_skill = result["suggested_next"]["skill"]

    assert next_skill == "LLM tool calling"

    emit_agent_state(
        session,
        "listening",
        "speaking",
    )

    emit_assistant(
        session,
        "No problem. What is LLM tool calling?",
    )

    emit_agent_state(
        session,
        "speaking",
        "listening",
    )

    assert state.question_count() == 2

    assert state.latest_question().skill == next_skill

    assert state.answered_count() == 0

    assert state.skipped_count() == 1

    assert state.pending_count() == 1

    assert state.thinking.question_number == 2

    assert state.thinking.waiting_since == clock.now


@pytest.mark.asyncio
async def test_skip_acknowledgement_is_not_new_question():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    emit_candidate(
        session,
        "Skip this question",
    )

    result = await agent.handle_non_answer(
        reason="skip_request",
        quote="Skip this question",
    )

    assert result["ok"]

    emit_assistant(
        session,
        "No problem.",
    )

    assert state.question_count() == 1

    emit_assistant(
        session,
        "What is LLM tool calling?",
    )

    assert state.question_count() == 2

    assert (
        state.latest_question().skill
        == "LLM tool calling"
    )


@pytest.mark.asyncio
async def test_coverage_state_can_schedule_question_after_skip():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    emit_candidate(
        session,
        "Skip this question",
    )

    # Direct toolbox call isolates coverage-state
    # scheduling from the agent's skip wrapper.
    result = agent.toolbox.handle_non_answer(
        reason="skip_request",
        quote="Skip this question",
    )

    assert result["ok"]

    assert not state.current_question_pending()

    assert state.skipped_count() == 1

    assert state.answered_count() == 0

    coverage = await agent.get_coverage_state()

    assert (
        coverage["suggested_next"]["action"]
        == "ask"
    )

    emit_assistant(
        session,
        "What is LLM tool calling?",
    )

    assert state.question_count() == 2

    assert (
        state.latest_question().skill
        == "LLM tool calling"
    )


@pytest.mark.asyncio
async def test_skip_after_thinking_request_clears_timer():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    emit_candidate(
        session,
        "Give me a moment",
    )

    result = await agent.handle_non_answer(
        reason="thinking_request",
        quote="Give me a moment",
    )

    assert result["ok"]

    emit_agent_state(
        session,
        "listening",
        "speaking",
    )

    emit_assistant(
        session,
        "Of course, take your time.",
    )

    emit_agent_state(
        session,
        "speaking",
        "listening",
    )

    assert state.thinking.waiting_since is not None

    emit_candidate(
        session,
        "Can we skip this question?",
    )

    result = await agent.handle_non_answer(
        reason="skip_request",
        quote="Can we skip this question?",
    )

    assert result["ok"]

    assert state.skipped_count() == 1

    assert state.answered_count() == 0

    assert state.thinking.waiting_since is None

    assert state.thinking.question_number is None

    assert agent.get_thinking_action() == "none"


@pytest.mark.asyncio
async def test_rejected_skip_does_not_schedule_next_question():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    emit_candidate(
        session,
        "Decorators wrap functions to extend behavior",
    )

    result = await agent.handle_non_answer(
        reason="skip_request",
        quote="Skip this question",
    )

    assert not result.get("ok")

    assert state.skipped_count() == 0

    assert state.answered_count() == 0

    assert state.current_question_pending()

    emit_assistant(
        session,
        "Could you clarify your intention?",
    )

    assert state.question_count() == 1

    assert state.latest_question().skill == "Python"


# ==================================================
# QUESTION TRACKING SAFEGUARDS
# ==================================================


def test_standalone_acknowledgement_preserves_pending_question():
    agent, state, session = make()

    prepare_question(agent)

    emit_assistant(
        session,
        "Thank you for that answer.",
    )

    assert state.question_count() == 0

    emit_assistant(
        session,
        "What is a Python decorator?",
    )

    assert state.question_count() == 1

    assert state.latest_question().skill == "Python"


def test_technical_instruction_without_question_mark_is_recorded():
    agent, state, session = make()

    prepare_question(agent)

    emit_assistant(
        session,
        "Explain the difference between lists and tuples.",
    )

    assert state.question_count() == 1

    assert state.latest_question().skill == "Python"


def test_question_item_arriving_after_playback_starts_timer():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    prepare_question(agent)

    emit_agent_state(
        session,
        "listening",
        "speaking",
    )

    emit_agent_state(
        session,
        "speaking",
        "listening",
    )

    # Simulate a conversation event arriving after
    # the agent has returned to its listening state.
    session.agent_state = "listening"

    emit_assistant(
        session,
        "What is a Python decorator?",
    )

    assert state.question_count() == 1

    assert state.thinking.waiting_since == clock.now


# ==================================================
# TERMINATION AND THINKING TIME
# ==================================================


def test_hard_time_limit_suppresses_thinking_reminders():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    clock.advance(40)

    state.started_at -= (
        policy.MAX_MINUTES + 1
    ) * 60

    assert agent.get_thinking_action() == "none"

    result = agent.terminate_on_time_limit()

    assert result["ended"]

    assert result["reason"] == "time_cap"

    assert agent.finished.is_set()

    assert state.thinking.waiting_since is None

    assert state.thinking.question_number is None

    assert state.question_count() == 1

    assert state.answered_count() == 0

    assert state.skipped_count() == 0


@pytest.mark.asyncio
async def test_candidate_withdrawal_clears_thinking_timer():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    emit_candidate(
        session,
        "I want to end the interview",
    )

    result = await agent.end_interview(
        reason="Candidate requested withdrawal",
        candidate_requested=True,
        quote="I want to end the interview",
    )

    assert result["ended"]

    assert agent.finished.is_set()

    assert agent.end_reason == "candidate_requested"

    assert state.thinking.waiting_since is None

    assert state.thinking.question_number is None

    assert agent.get_thinking_action() == "none"


def test_playback_after_termination_cannot_restart_timer():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    prepare_question(agent)

    emit_agent_state(
        session,
        "listening",
        "speaking",
    )

    emit_assistant(
        session,
        "What is a Python decorator?",
    )

    state.started_at -= (
        policy.MAX_MINUTES + 1
    ) * 60

    result = agent.terminate_on_time_limit()

    assert result["ended"]

    emit_agent_state(
        session,
        "speaking",
        "listening",
    )

    clock.advance(60)

    assert state.thinking.waiting_since is None

    assert agent.get_thinking_action() == "none"

    assert agent.finished.is_set()


# ==================================================
# INCOMPLETE ANSWER INTEGRATION TESTS
# ==================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fragment",
    [
        "The the thing is...",
        "Umm...",
        "Basically...",
        "What I mean is...",
        "It is a...",
    ],
)
async def test_incomplete_answer_assessment_blocked(fragment):
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    emit_candidate(session, fragment)

    result = await agent.update_coverage(
        skill="Python",
        level="weak",
        vague=True,
        quote=fragment,
    )

    assert "error" in result

    action = result["suggested_next"]

    assert action["action"] == "classify_non_answer"
    assert action["reason"] == "incomplete_answer"

    assert state.question_count() == 1
    assert state.answered_count() == 0
    assert state.skipped_count() == 0
    assert state.current_question_pending()
    assert state.skills["Python"].level is None
    assert state.skills["Python"].evidence == []


@pytest.mark.asyncio
async def test_incomplete_answer_pauses_timer():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    clock.advance(10)

    emit_candidate(session, "Basically...")

    result = await agent.handle_non_answer(
        reason="incomplete_answer",
        quote="Basically...",
    )

    assert result["ok"]
    assert result["reason"] == "incomplete_answer"

    assert (
        result["suggested_next"]["action"]
        == "wait_for_answer"
    )

    assert state.thinking.waiting_since is None
    assert state.current_question_pending()
    assert state.thinking.extra_time_requests == 0

    clock.advance(30)

    assert agent.get_thinking_action() == "none"
    assert state.answered_count() == 0


@pytest.mark.asyncio
async def test_incomplete_answer_timer_restarts_after_playback():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    emit_candidate(session, "The thing is...")

    result = await agent.handle_non_answer(
        reason="incomplete_answer",
        quote="The thing is...",
    )

    assert result["ok"]

    emit_agent_state(
        session,
        "listening",
        "speaking",
    )

    emit_assistant(session, "Please continue.")

    clock.advance(5)

    assert agent.interviewer_speaking
    assert state.thinking.waiting_since is None
    assert agent.get_thinking_action() == "none"

    emit_agent_state(
        session,
        "speaking",
        "listening",
    )

    assert not agent.interviewer_speaking
    assert state.thinking.waiting_since == clock.now
    assert state.thinking.question_number == 1
    assert state.question_count() == 1
    assert state.answered_count() == 0
    assert state.thinking.extra_time_requests == 0


@pytest.mark.asyncio
async def test_incomplete_answer_reminder_timing():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    emit_candidate(session, "Umm...")

    result = await agent.handle_non_answer(
        reason="incomplete_answer",
        quote="Umm...",
    )

    assert result["ok"]

    emit_agent_state(
        session,
        "listening",
        "speaking",
    )

    emit_assistant(session, "Please continue.")

    emit_agent_state(
        session,
        "speaking",
        "listening",
    )

    clock.advance(19)

    assert agent.get_thinking_action() == "none"

    clock.advance(1)

    assert (
        agent.get_thinking_action()
        == "gentle_reminder"
    )

    agent.mark_thinking_action_sent(
        "gentle_reminder"
    )

    clock.advance(20)

    assert (
        agent.get_thinking_action()
        == "offer_more_time"
    )

    assert state.question_count() == 1
    assert state.answered_count() == 0
    assert state.skipped_count() == 0


@pytest.mark.asyncio
async def test_candidate_speech_interrupts_fragment_waiting():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    emit_candidate(session, "Basically...")

    result = await agent.handle_non_answer(
        reason="incomplete_answer",
        quote="Basically...",
    )

    assert result["ok"]

    emit_agent_state(
        session,
        "listening",
        "speaking",
    )

    emit_assistant(session, "Please continue.")

    emit_agent_state(
        session,
        "speaking",
        "listening",
    )

    assert state.thinking.waiting_since is not None

    clock.advance(10)

    emit_user_state(
        session,
        "listening",
        "speaking",
    )

    assert agent.candidate_speaking
    assert state.thinking.waiting_since is None

    clock.advance(60)

    assert agent.get_thinking_action() == "none"
    assert state.answered_count() == 0


@pytest.mark.asyncio
async def test_candidate_continues_during_acknowledgement():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    emit_candidate(session, "The thing is...")

    result = await agent.handle_non_answer(
        reason="incomplete_answer",
        quote="The thing is...",
    )

    assert result["ok"]

    emit_agent_state(
        session,
        "listening",
        "speaking",
    )

    emit_assistant(session, "Please continue.")

    emit_user_state(
        session,
        "listening",
        "speaking",
    )

    emit_agent_state(
        session,
        "speaking",
        "listening",
    )

    assert agent.candidate_speaking
    assert state.thinking.waiting_since is None

    clock.advance(40)

    assert agent.get_thinking_action() == "none"
    assert state.question_count() == 1
    assert state.answered_count() == 0


@pytest.mark.asyncio
async def test_multiple_incomplete_answers_preserve_question():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    original_question = state.latest_question()

    fragments = [
        "Umm...",
        "Basically...",
        "The thing is...",
    ]

    for fragment in fragments:
        emit_candidate(session, fragment)

        result = await agent.handle_non_answer(
            reason="incomplete_answer",
            quote=fragment,
        )

        assert result["ok"]

        emit_agent_state(
            session,
            "listening",
            "speaking",
        )

        emit_assistant(session, "Please continue.")

        clock.advance(2)

        emit_agent_state(
            session,
            "speaking",
            "listening",
        )

        assert state.question_count() == 1
        assert state.latest_question() == original_question
        assert state.current_question_pending()
        assert state.answered_count() == 0
        assert state.skipped_count() == 0

        assert (
            state.thinking.waiting_since
            == clock.now
        )

    assert len(state.non_answer_turns) == 3
    assert state.thinking.extra_time_requests == 0
    assert state.skills["Python"].evidence == []


@pytest.mark.asyncio
async def test_completed_answer_after_fragment_is_assessed():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    emit_candidate(session, "Basically...")

    result = await agent.handle_non_answer(
        reason="incomplete_answer",
        quote="Basically...",
    )

    assert result["ok"]

    emit_agent_state(
        session,
        "listening",
        "speaking",
    )

    emit_assistant(session, "Please continue.")

    emit_agent_state(
        session,
        "speaking",
        "listening",
    )

    answer = (
        "Decorators wrap functions to extend behavior"
    )

    emit_candidate(session, answer)

    result = await agent.update_coverage(
        skill="Python",
        level="strong",
        vague=False,
        quote=answer,
        demonstrated_depth=False,
    )

    assert result["ok"]

    assert state.question_count() == 1
    assert state.answered_count() == 1
    assert state.pending_count() == 0
    assert state.last_judged_turn == 2
    assert state.thinking.waiting_since is None

    evidence = state.skills["Python"].evidence

    assert len(evidence) == 1
    assert evidence[0].turn == 2
    assert evidence[0].quote == answer

    assert agent.get_thinking_action() == "none"


@pytest.mark.asyncio
async def test_incomplete_answer_acknowledgement_not_new_question():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    emit_candidate(session, "What I mean is...")

    result = await agent.handle_non_answer(
        reason="incomplete_answer",
        quote="What I mean is...",
    )

    assert result["ok"]

    emit_agent_state(
        session,
        "listening",
        "speaking",
    )

    emit_assistant(
        session,
        "Please continue with your answer.",
    )

    emit_agent_state(
        session,
        "speaking",
        "listening",
    )

    assert state.question_count() == 1
    assert state.latest_question().skill == "Python"
    assert state.current_question_pending()
    assert state.answered_count() == 0


@pytest.mark.asyncio
async def test_skip_after_incomplete_answer():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    emit_candidate(session, "Basically...")

    result = await agent.handle_non_answer(
        reason="incomplete_answer",
        quote="Basically...",
    )

    assert result["ok"]

    emit_agent_state(
        session,
        "listening",
        "speaking",
    )

    emit_assistant(session, "Please continue.")

    emit_agent_state(
        session,
        "speaking",
        "listening",
    )

    emit_candidate(
        session,
        "I want to skip the question.",
    )

    result = await agent.handle_non_answer(
        reason="skip_request",
        quote="I want to skip the question.",
    )

    assert result["ok"]
    assert result["skipped"]

    assert state.skipped_count() == 1
    assert state.answered_count() == 0
    assert state.resolved_count() == 1
    assert state.thinking.waiting_since is None

    assert (
        result["suggested_next"]["skill"]
        == "LLM tool calling"
    )

    emit_agent_state(
        session,
        "listening",
        "speaking",
    )

    emit_assistant(
        session,
        "No problem. What is LLM tool calling?",
    )

    emit_agent_state(
        session,
        "speaking",
        "listening",
    )

    assert state.question_count() == 2
    assert state.pending_count() == 1
    assert state.thinking.question_number == 2
    assert state.thinking.waiting_since == clock.now


@pytest.mark.asyncio
async def test_withdrawal_after_incomplete_answer():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    emit_candidate(session, "Umm...")

    result = await agent.handle_non_answer(
        reason="incomplete_answer",
        quote="Umm...",
    )

    assert result["ok"]

    emit_candidate(
        session,
        "I want to end the interview",
    )

    result = await agent.end_interview(
        reason="Candidate requested withdrawal",
        candidate_requested=True,
        quote="I want to end the interview",
    )

    assert result["ended"]
    assert agent.finished.is_set()
    assert agent.end_reason == "candidate_requested"

    assert state.phase == "ended"
    assert state.thinking.waiting_since is None
    assert state.thinking.question_number is None
    assert state.answered_count() == 0
    assert state.skipped_count() == 0
    assert agent.get_thinking_action() == "none"


@pytest.mark.asyncio
async def test_hard_time_limit_after_incomplete_answer():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    emit_candidate(session, "The thing is...")

    result = await agent.handle_non_answer(
        reason="incomplete_answer",
        quote="The thing is...",
    )

    assert result["ok"]

    emit_agent_state(
        session,
        "listening",
        "speaking",
    )

    emit_assistant(session, "Please continue.")

    emit_agent_state(
        session,
        "speaking",
        "listening",
    )

    state.started_at -= (
        policy.MAX_MINUTES + 1
    ) * 60

    assert agent.get_thinking_action() == "none"

    result = agent.terminate_on_time_limit()

    assert result["ended"]
    assert result["reason"] == "time_cap"
    assert agent.finished.is_set()

    assert state.thinking.waiting_since is None
    assert state.thinking.question_number is None
    assert state.question_count() == 1
    assert state.answered_count() == 0
    assert state.skipped_count() == 0


@pytest.mark.asyncio
async def test_fragment_playback_after_termination():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(agent, session)

    emit_candidate(session, "Basically...")

    result = await agent.handle_non_answer(
        reason="incomplete_answer",
        quote="Basically...",
    )

    assert result["ok"]

    emit_agent_state(
        session,
        "listening",
        "speaking",
    )

    emit_assistant(session, "Please continue.")

    state.started_at -= (
        policy.MAX_MINUTES + 1
    ) * 60

    result = agent.terminate_on_time_limit()

    assert result["ended"]

    emit_agent_state(
        session,
        "speaking",
        "listening",
    )

    clock.advance(60)

    assert agent.finished.is_set()
    assert state.thinking.waiting_since is None
    assert state.thinking.question_number is None
    assert agent.get_thinking_action() == "none"


@pytest.mark.asyncio
async def test_short_answer_after_incomplete_fragment():
    agent, state, session, clock = (
        make_thinking_interviewer()
    )

    speak_question(
        agent,
        session,
        text="Are Python tuples mutable or immutable?",
    )

    emit_candidate(session, "Umm...")

    result = await agent.handle_non_answer(
        reason="incomplete_answer",
        quote="Umm...",
    )

    assert result["ok"]

    emit_agent_state(
        session,
        "listening",
        "speaking",
    )

    emit_assistant(session, "Please continue.")

    emit_agent_state(
        session,
        "speaking",
        "listening",
    )

    emit_candidate(session, "Immutable.")

    result = await agent.update_coverage(
        skill="Python",
        level="strong",
        vague=False,
        quote="Immutable.",
    )

    assert result["ok"]
    assert state.answered_count() == 1
    assert state.skills["Python"].level == "strong"
    assert state.last_judged_turn == 2
    assert state.thinking.waiting_since is None





# ==================================================
# QUESTION DELIVERY RECOVERY TESTS
# ==================================================


@pytest.mark.parametrize(
    "text",
    [
        "Thank you. What is retrieval-augmented",
        "How would you handle a situation where",
        "Can you explain the purpose of",
    ],
)
def test_incomplete_question_preserves_pending_metadata(text):

    agent, state, session = make()

    prepare_question(
        agent,
        skill="RAG / retrieval",
    )

    pending = agent._pending_question.copy()

    emit_assistant(session, text)

    assert state.question_count() == 0
    assert agent._pending_question == pending
    assert agent._question_recovery_required is True


def test_interrupted_question_is_not_registered():

    agent, state, session = make()

    prepare_question(agent)

    event = item(
        "assistant",
        "What is a Python generator?",
    )

    event.item.interrupted = True

    session.emit(
        "conversation_item_added",
        event,
    )

    assert state.question_count() == 0
    assert agent._pending_question is not None
    assert agent._question_recovery_required is True


def test_completed_recovery_question_registered_once():

    agent, state, session = make()

    prepare_question(
        agent,
        skill="RAG / retrieval",
    )

    emit_assistant(
        session,
        "Thank you. What is retrieval-augmented",
    )

    assert state.question_count() == 0

    complete_question = (
        "What is retrieval-augmented generation?"
    )

    emit_assistant(
        session,
        complete_question,
    )

    assert state.question_count() == 1

    question = state.latest_question()

    assert question.text == complete_question
    assert question.skill == "RAG / retrieval"
    assert question.difficulty == 1

    assert agent._pending_question is None
    assert agent._question_recovery_required is False

    emit_assistant(
        session,
        complete_question,
    )

    assert state.question_count() == 1


def test_recovery_preserves_assessment_dimension():

    agent, state, session = make()

    agent.prepare_next_action({
        "action": "ask",
        "skill": "Python",
        "difficulty": 2,
        "mode": "harder",
        "dimension": "practical",
    })

    emit_assistant(
        session,
        "How would you process a",
    )

    assert state.question_count() == 0

    emit_assistant(
        session,
        "How would you process a large file?",
    )

    question = state.latest_question()

    assert question.dimension == "practical"
    assert question.difficulty == 2
    assert question.mode == "harder"


def test_new_policy_action_clears_recovery_flag():

    agent, state, session = make()

    prepare_question(agent)

    emit_assistant(
        session,
        "What is the purpose of",
    )

    assert agent._question_recovery_required

    agent.prepare_next_action({
        "action": "wrap_up",
        "reason": "time_cap",
    })

    assert agent._pending_question is None
    assert agent._question_recovery_required is False


def test_rejected_question_does_not_start_thinking_timer():

    agent, state, session = make()

    prepare_question(agent)

    emit_assistant(
        session,
        "What is a",
    )

    agent.on_interviewer_speech_finished()

    assert state.question_count() == 0
    assert agent._waiting_question_number is None


# ==================================================
# AUTOMATIC QUESTION RECOVERY TESTS
# ==================================================


def test_recovery_attempt_is_bounded():

    agent, state, session = make()

    prepare_question(agent)

    emit_assistant(session, "What is a")

    first = agent.prepare_recovery_question()
    second = agent.prepare_recovery_question()

    assert first is not None
    assert first.endswith("?")
    assert second is None
    assert state.question_count() == 0


def test_recovery_fallback_preserves_skill_and_difficulty():

    agent, state, session = make()

    agent.prepare_next_action({
        "action": "ask",
        "skill": "FastAPI",
        "difficulty": 2,
        "mode": "harder",
        "dimension": "technical_depth",
    })

    emit_assistant(session, "How would you handle")

    question = agent.prepare_recovery_question()

    assert question is not None
    assert "FastAPI" in question

    emit_assistant(session, question)

    record = state.latest_question()

    assert record.skill == "FastAPI"
    assert record.difficulty == 2
    assert record.dimension == "practical"
    assert record.mode == "harder"


def test_recovery_removes_unverified_resume_claim():

    agent, state, session = make()

    agent.prepare_next_action({
        "action": "ask",
        "skill": "Python",
        "difficulty": 2,
        "mode": "harder",
        "dimension": "resume_claim",
    })

    agent._pending_question["resume_claim_id"] = "c27"

    emit_assistant(session, "How did you implement")

    question = agent.prepare_recovery_question()

    assert question is not None

    emit_assistant(session, question)

    record = state.latest_question()

    assert record.resume_claim_id is None
    assert record.dimension == "practical"


def test_recovery_not_required_for_completed_question():

    agent, state, session = make()

    prepare_question(agent)

    emit_assistant(
        session,
        "What is a Python generator?",
    )

    assert not agent.question_recovery_required
    assert agent.prepare_recovery_question() is None


def test_recovery_respects_time_limit():

    agent, state, session = make()

    prepare_question(agent)

    emit_assistant(session, "What is a")

    state.started_at -= (
        policy.MAX_MINUTES + 1
    ) * 60

    assert agent.prepare_recovery_question() is None


def test_recovery_respects_withdrawal():

    agent, state, session = make()

    prepare_question(agent)

    emit_assistant(session, "What is a")

    emit_candidate(
        session,
        "I want to end the interview",
    )

    assert agent.finished.is_set()
    assert not agent.question_recovery_required
    assert agent.prepare_recovery_question() is None


def test_candidate_response_to_fragment_is_not_assessed():

    agent, state, session = make()

    prepare_question(agent)

    emit_assistant(session, "What is a")

    emit_candidate(session, "Could you repeat that?")

    assert state.question_count() == 0
    assert state.answered_count() == 0
    assert state.skipped_count() == 0
    assert not state.needs_judgment()
    assert agent.question_recovery_required


def test_recovery_question_registered_exactly_once():

    agent, state, session = make()

    prepare_question(agent)

    emit_assistant(session, "What is a")

    question = agent.prepare_recovery_question()

    emit_assistant(session, question)
    emit_assistant(session, question)

    assert state.question_count() == 1
    assert not agent.question_recovery_required


# ==================================================
# RECOVERY TOOL PROTECTION
# ==================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason, quote",
    [
        ("skip_request", "Skip this question"),
        ("repeat_request", "Could you repeat that?"),
        ("audio_issue", "I could not hear you"),
        ("thinking_request", "Give me some time"),
        ("conversation", "Thank you"),
        ("clarification_request", "What do you mean?"),
        ("incomplete_answer", "It is a"),
    ],
)
async def test_non_answer_tool_preserves_recovery(
    reason,
    quote,
):

    agent, state, session = make()

    prepare_question(agent)

    emit_assistant(
        session,
        "What is a",
    )

    pending = agent._pending_question.copy()

    emit_candidate(session, quote)

    result = await agent.handle_non_answer(
        reason=reason,
        quote=quote,
    )

    assert result["ok"] is False

    assert result["error"] == (
        "question_delivery_incomplete"
    )

    assert agent._pending_question == pending

    assert agent.question_recovery_required

    assert state.question_count() == 0
    assert state.answered_count() == 0
    assert state.skipped_count() == 0
    assert not state.needs_judgment()
