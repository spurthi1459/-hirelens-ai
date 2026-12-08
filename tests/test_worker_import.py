
"""Offline tests for the voice worker."""

import asyncio
import json
import time

import pytest

from agent import policy


# ==================================================
# TEST HELPERS
# ==================================================

class FakeSpeechHandle:

    def __init__(self):
        self.played = False
        self.interrupted = False

    async def wait_for_playout(self):
        self.played = True

    def interrupt(self):
        self.interrupted = True


class FakeSession:

    def __init__(self):
        self.messages = []
        self.handles = []
        self.interruptions = 0
        self.closed = False
        self.current_speech = None
        self.user_state = "listening"
        self.agent_state = "listening"

    def say(
        self,
        text,
        *,
        allow_interruptions=True,
        add_to_chat_ctx=True,
    ):
        self.messages.append({
            "text": text,
            "allow_interruptions": allow_interruptions,
            "add_to_chat_ctx": add_to_chat_ctx,
        })

        handle = FakeSpeechHandle()
        self.handles.append(handle)
        self.current_speech = handle

        return handle

    async def interrupt(self, *, force=False):
        self.interruptions += 1

    async def aclose(self):
        self.closed = True


class FakeContext:

    def __init__(self):
        self.shutdown_reason = None

    def shutdown(self, reason="user requested"):
        self.shutdown_reason = reason


class FakeThinkingClock:

    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def make_interviewer(ready=True):
    from agent.worker import JOB_PATH, RESUME_PATH
    from agent.interviewer import build_interviewer

    interviewer, state = build_interviewer(
        JOB_PATH,
        RESUME_PATH,
        "test-interview",
    )

    if ready:
        interviewer.ready.set()

    return interviewer, state


def make_thinking_interviewer():
    interviewer, state = make_interviewer()

    clock = FakeThinkingClock()
    interviewer.toolbox.thinking_clock = clock

    state.record_question(
        skill="Python",
        difficulty=1,
        text="What is a Python decorator?",
    )

    state.start_thinking_time(now=clock.now)

    session = FakeSession()

    return interviewer, state, session, clock


# ==================================================
# EXISTING WORKER TESTS
# ==================================================

def test_worker_module_imports():
    import agent.worker as worker

    assert worker.server is not None


def test_worker_default_files_exist():
    import agent.worker as worker

    assert worker.JOB_PATH.is_file()
    assert worker.RESUME_PATH.is_file()


def test_missing_api_keys_are_detected(monkeypatch):
    import agent.worker as worker

    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)

    with pytest.raises(
        RuntimeError,
        match="Missing environment variables",
    ):
        worker.validate_environment()


def test_valid_environment(monkeypatch):
    import agent.worker as worker

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-google-key")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "fake-deepgram-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")

    worker.validate_environment()


# ==================================================
# KEYTERM GENERATION TESTS
# ==================================================

def test_keyterms_include_job_skills():
    from agent.worker import keyterms_for

    skills = {
        "Python": "must",
        "FastAPI": "should",
        "Docker": "nice",
    }

    terms = keyterms_for(skills)

    assert "Python" in terms
    assert "FastAPI" in terms
    assert "Docker" in terms


def test_keyterms_include_related_technical_vocabulary():
    from agent.worker import keyterms_for

    terms = keyterms_for({"Python": "must"})

    assert "list" in terms
    assert "tuple" in terms
    assert "mutable" in terms
    assert "immutable" in terms
    assert "decorator" in terms
    assert "generator" in terms


def test_keyterms_split_combined_skill_names():
    from agent.worker import keyterms_for

    terms = keyterms_for({
        "RAG / retrieval": "should",
        "Python, SQL & Docker": "must",
    })

    assert "RAG" in terms
    assert "retrieval" in terms
    assert "Python" in terms
    assert "SQL" in terms
    assert "Docker" in terms


def test_keyterms_remove_case_insensitive_duplicates():
    from agent.worker import keyterms_for

    terms = keyterms_for({
        "Python": "must",
        "python": "should",
        "RAG / retrieval": "should",
    })

    normalized = [term.casefold() for term in terms]

    assert len(normalized) == len(set(normalized))
    assert normalized.count("python") == 1


def test_keyterms_respect_maximum_limit():
    from agent.worker import keyterms_for, MAX_KEYTERMS

    skills = {
        f"Skill {i}": "must"
        for i in range(50)
    }

    terms = keyterms_for(skills)

    assert len(terms) == MAX_KEYTERMS

    custom_terms = keyterms_for(skills, limit=5)

    assert len(custom_terms) == 5


def test_keyterms_handle_empty_skills_and_zero_limit():
    from agent.worker import keyterms_for

    assert keyterms_for({}) == []

    assert keyterms_for(
        {"Python": "must"},
        limit=0,
    ) == []


# ==================================================
# STT CONFIGURATION TESTS
# ==================================================

def test_stt_options_enable_keyterms_for_nova_3(monkeypatch):
    import agent.worker as worker

    def fake_stt(*, model, keyterm=None):
        pass

    monkeypatch.setattr(worker.deepgram, "STT", fake_stt)
    monkeypatch.setenv("DEEPGRAM_STT_MODEL", "nova-3")

    options = worker.build_stt_options({"Python": "must"})

    assert options["model"] == "nova-3"
    assert "keyterm" in options
    assert "Python" in options["keyterm"]
    assert "tuple" in options["keyterm"]


def test_stt_options_disable_keyterms_for_other_models(
    monkeypatch,
):
    import agent.worker as worker

    def fake_stt(*, model, keyterm=None):
        pass

    monkeypatch.setattr(worker.deepgram, "STT", fake_stt)
    monkeypatch.setenv("DEEPGRAM_STT_MODEL", "nova-2")

    options = worker.build_stt_options({"Python": "must"})

    assert options["model"] == "nova-2"
    assert "keyterm" not in options


def test_stt_options_fallback_when_keyterm_unsupported(
    monkeypatch,
):
    import agent.worker as worker

    def fake_stt(*, model):
        pass

    monkeypatch.setattr(worker.deepgram, "STT", fake_stt)
    monkeypatch.setenv("DEEPGRAM_STT_MODEL", "nova-3")

    options = worker.build_stt_options({"Python": "must"})

    assert options["model"] == "nova-3"
    assert "keyterm" not in options


# ==================================================
# TIMER CONFIGURATION TESTS
# ==================================================

def test_default_interview_limits(monkeypatch):
    from agent.worker import configure_interview_limits

    monkeypatch.setattr(policy, "MAX_MINUTES", 15.0)
    monkeypatch.setattr(policy, "WARNING_MINUTES", 14.0)

    monkeypatch.delenv(
        "HIRELENS_TIMER_TEST_SECONDS",
        raising=False,
    )

    monkeypatch.delenv(
        "HIRELENS_TIMER_WARNING_SECONDS",
        raising=False,
    )

    configure_interview_limits()

    assert policy.MAX_MINUTES == 15.0
    assert policy.WARNING_MINUTES == 14.0


def test_shortened_timer_configuration(monkeypatch):
    from agent.worker import configure_interview_limits

    monkeypatch.setattr(policy, "MAX_MINUTES", 15.0)
    monkeypatch.setattr(policy, "WARNING_MINUTES", 14.0)

    monkeypatch.setenv("HIRELENS_TIMER_TEST_SECONDS", "30")
    monkeypatch.setenv("HIRELENS_TIMER_WARNING_SECONDS", "20")

    configure_interview_limits()

    assert policy.MAX_MINUTES == 0.5
    assert policy.WARNING_MINUTES == pytest.approx(20 / 60)


@pytest.mark.parametrize(
    "duration,warning",
    [
        ("0", "0"),
        ("-30", "10"),
        ("30", "40"),
        ("30", "30"),
        ("30", "-5"),
        ("invalid", "20"),
        ("inf", "20"),
        ("nan", "20"),
    ],
)
def test_invalid_timer_configuration(
    monkeypatch,
    duration,
    warning,
):
    from agent.worker import configure_interview_limits

    monkeypatch.setenv(
        "HIRELENS_TIMER_TEST_SECONDS",
        duration,
    )

    monkeypatch.setenv(
        "HIRELENS_TIMER_WARNING_SECONDS",
        warning,
    )

    with pytest.raises(ValueError):
        configure_interview_limits()


def test_default_warning_message(monkeypatch):
    from agent.worker import build_warning_message

    monkeypatch.setattr(policy, "MAX_MINUTES", 15.0)
    monkeypatch.setattr(policy, "WARNING_MINUTES", 14.0)

    assert (
        build_warning_message()
        == "We have about one minute remaining."
    )


def test_shortened_warning_message(monkeypatch):
    from agent.worker import build_warning_message

    monkeypatch.setattr(policy, "MAX_MINUTES", 30 / 60)
    monkeypatch.setattr(policy, "WARNING_MINUTES", 20 / 60)

    assert (
        build_warning_message()
        == "We have about 10 seconds remaining."
    )


# ==================================================
# TRANSCRIPT PERSISTENCE TESTS
# ==================================================

def test_save_interview_state_creates_json(tmp_path):
    from agent.worker import save_interview_state

    interviewer, state = make_interviewer()

    state.add_utterance(
        "interviewer",
        "What is a Python decorator?",
    )

    state.record_question(
        skill="Python",
        difficulty=1,
        text="What is a Python decorator?",
    )

    state.add_utterance(
        "candidate",
        "Decorators wrap functions",
    )

    path = save_interview_state(
        state,
        "test-interview",
        directory=tmp_path,
    )

    assert path.is_file()

    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["question_count"] == 1
    assert data["answered_count"] == 0
    assert data["turn_count"] == 1
    assert len(data["utterances"]) == 2
    assert "saved_at" in data
    assert "elapsed_minutes" in data


def test_saved_transcript_includes_end_reason(tmp_path):
    from agent.worker import save_interview_state

    interviewer, state = make_interviewer()

    state.started_at -= (policy.MAX_MINUTES + 1) * 60

    result = interviewer.terminate_on_time_limit()

    assert result["ended"]

    path = save_interview_state(
        state,
        "test-interview",
        end_reason=interviewer.end_reason,
        directory=tmp_path,
    )

    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["phase"] == "ended"
    assert data["end_reason"] == "time_cap"


def test_transcript_save_leaves_no_temporary_file(tmp_path):
    from agent.worker import save_interview_state

    _, state = make_interviewer()

    save_interview_state(
        state,
        "test-interview",
        directory=tmp_path,
    )

    assert list(tmp_path.glob("*.tmp")) == []
    assert len(list(tmp_path.glob("*.json"))) == 1


# ==================================================
# SPEECH PLAYBACK TESTS
# ==================================================

@pytest.mark.asyncio
async def test_speak_message_waits_for_playback():
    from agent.worker import speak_message

    session = FakeSession()

    await speak_message(
        session,
        "Test closing message",
    )

    assert len(session.messages) == 1
    assert session.handles[0].played

    assert (
        session.messages[0]["allow_interruptions"]
        is False
    )

    assert (
        session.messages[0]["add_to_chat_ctx"]
        is False
    )


@pytest.mark.asyncio
async def test_interrupt_session_forces_interruption():
    from agent.worker import interrupt_session

    session = FakeSession()

    await interrupt_session(session)

    assert session.interruptions == 1


# ==================================================
# INDEPENDENT TIMER TESTS
# ==================================================

@pytest.mark.asyncio
async def test_timer_ends_interview_without_candidate_answer(
    monkeypatch,
):
    from agent.worker import monitor_interview

    monkeypatch.setattr(policy, "MAX_MINUTES", 0.12 / 60)
    monkeypatch.setattr(policy, "WARNING_MINUTES", 0.04 / 60)

    interviewer, state = make_interviewer()

    session = FakeSession()

    state.started_at = time.time()

    reason = await asyncio.wait_for(
        monitor_interview(
            session,
            interviewer,
            state,
            poll_seconds=0.005,
        ),
        timeout=2.0,
    )

    assert reason == "time_cap"
    assert interviewer.finished.is_set()
    assert state.phase == "ended"
    assert state.turn_count == 0
    assert state.answered_count() == 0


@pytest.mark.asyncio
async def test_timer_warning_is_delivered_only_once(
    monkeypatch,
):
    from agent.worker import monitor_interview

    monkeypatch.setattr(policy, "MAX_MINUTES", 0.5 / 60)
    monkeypatch.setattr(policy, "WARNING_MINUTES", 0.05 / 60)

    interviewer, state = make_interviewer()

    session = FakeSession()

    state.started_at = time.time()

    await asyncio.wait_for(
        monitor_interview(
            session,
            interviewer,
            state,
            poll_seconds=0.005,
        ),
        timeout=3.0,
    )

    assert len(session.messages) == 1
    assert "remaining" in session.messages[0]["text"]
    assert state.question_count() == 0


@pytest.mark.asyncio
async def test_timer_stops_when_interview_already_ended():
    from agent.worker import monitor_interview

    interviewer, state = make_interviewer()

    session = FakeSession()

    state.add_utterance(
        "candidate",
        "I want to end the interview",
    )

    result = interviewer.toolbox.end_interview(
        reason="Candidate requested withdrawal",
        candidate_requested=True,
        quote="I want to end the interview",
    )

    assert result["ended"]

    interviewer._accept_termination(result)

    reason = await asyncio.wait_for(
        monitor_interview(session, interviewer, state),
        timeout=1.0,
    )

    assert reason == "candidate_requested"
    assert session.messages == []


@pytest.mark.asyncio
async def test_slow_warning_does_not_block_time_limit(
    monkeypatch,
):
    from agent.worker import monitor_interview

    monkeypatch.setattr(policy, "MAX_MINUTES", 0.5 / 60)
    monkeypatch.setattr(policy, "WARNING_MINUTES", 0.05 / 60)

    class SlowSpeechHandle:

        async def wait_for_playout(self):
            await asyncio.sleep(10)

    class SlowSession(FakeSession):

        def say(self, text, **kwargs):
            self.messages.append(text)
            return SlowSpeechHandle()

    interviewer, state = make_interviewer()

    session = SlowSession()

    state.started_at = time.time()

    reason = await asyncio.wait_for(
        monitor_interview(
            session,
            interviewer,
            state,
            poll_seconds=0.005,
        ),
        timeout=3.0,
    )

    assert reason == "time_cap"
    assert interviewer.finished.is_set()
    assert len(session.messages) == 1


# ==================================================
# CLOSING MESSAGE TESTS
# ==================================================

@pytest.mark.asyncio
async def test_time_limit_closing_interrupts_current_speech():
    from agent.worker import (
        deliver_closing_message,
        TIME_LIMIT_MESSAGE,
    )

    interviewer, state = make_interviewer()

    session = FakeSession()

    state.started_at -= (policy.MAX_MINUTES + 1) * 60

    interviewer.terminate_on_time_limit()

    await deliver_closing_message(session, interviewer)

    assert session.interruptions == 1
    assert len(session.messages) == 1
    assert session.messages[0]["text"] == TIME_LIMIT_MESSAGE
    assert session.handles[0].played


@pytest.mark.asyncio
async def test_normal_closing_does_not_duplicate_goodbye():
    from agent.worker import deliver_closing_message

    interviewer, state = make_interviewer()

    session = FakeSession()

    state.add_utterance(
        "candidate",
        "I want to end the interview",
    )

    result = interviewer.toolbox.end_interview(
        reason="Candidate requested withdrawal",
        candidate_requested=True,
        quote="I want to end the interview",
    )

    interviewer._accept_termination(result)
    interviewer.closing_delivered.set()

    session.current_speech = FakeSpeechHandle()

    await deliver_closing_message(session, interviewer)

    assert session.messages == []
    assert session.current_speech.played


@pytest.mark.asyncio
async def test_missing_llm_goodbye_uses_fallback(monkeypatch):
    import agent.worker as worker

    monkeypatch.setattr(
        worker,
        "CLOSING_TIMEOUT_SECONDS",
        0.01,
    )

    interviewer, state = make_interviewer()

    session = FakeSession()

    state.add_utterance(
        "candidate",
        "I want to end the interview",
    )

    result = interviewer.toolbox.end_interview(
        reason="Candidate requested withdrawal",
        candidate_requested=True,
        quote="I want to end the interview",
    )

    interviewer._accept_termination(result)

    await worker.deliver_closing_message(
        session,
        interviewer,
    )

    assert len(session.messages) == 1
    assert session.messages[0]["text"] == worker.CLOSING_MESSAGE


# ==================================================
# COMPLETE LIFECYCLE TEST
# ==================================================

@pytest.mark.asyncio
async def test_lifecycle_closes_session_and_saves_transcript(
    monkeypatch,
    tmp_path,
):
    import agent.worker as worker

    monkeypatch.setattr(worker, "TRANSCRIPT_DIR", tmp_path)
    monkeypatch.setattr(policy, "MAX_MINUTES", 0.1 / 60)
    monkeypatch.setattr(policy, "WARNING_MINUTES", 0.03 / 60)

    interviewer, state = make_interviewer()

    session = FakeSession()
    ctx = FakeContext()

    state.started_at = time.time()

    await asyncio.wait_for(
        worker.run_interview_lifecycle(
            session,
            interviewer,
            state,
            ctx,
            "lifecycle-test",
        ),
        timeout=3.0,
    )

    assert interviewer.finished.is_set()
    assert session.closed
    assert ctx.shutdown_reason == "time_cap"

    path = tmp_path / "lifecycle-test.json"

    assert path.is_file()

    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["phase"] == "ended"
    assert data["end_reason"] == "time_cap"
    assert data["answered_count"] == 0

    assert any(
        message["text"] == worker.TIME_LIMIT_MESSAGE
        for message in session.messages
    )


# ==================================================
# NEW: TURN HANDLING TESTS
# ==================================================

def test_turn_handling_supports_natural_pauses():
    from agent.worker import build_turn_handling_options

    options = build_turn_handling_options()

    endpointing = options["endpointing"]

    assert endpointing["mode"] == "dynamic"
    assert endpointing["min_delay"] == 1.5
    assert endpointing["max_delay"] == 5.0


def test_turn_handling_supports_interruptions():
    from agent.worker import build_turn_handling_options

    options = build_turn_handling_options()

    interruption = options["interruption"]

    assert interruption["enabled"] is True
    assert interruption["mode"] == "vad"
    assert interruption["min_duration"] == 0.8
    assert interruption["min_words"] == 0

    assert (
        interruption["discard_audio_if_uninterruptible"]
        is False
    )

    assert interruption["resume_false_interruption"] is True


# ==================================================
# NEW: MESSAGE SAFETY TESTS
# ==================================================

def test_message_allowed_when_interviewer_is_ready():
    from agent.worker import can_deliver_message

    interviewer, state = make_interviewer()

    session = FakeSession()

    assert can_deliver_message(session, interviewer)


def test_message_blocked_before_interviewer_ready():
    from agent.worker import can_deliver_message

    interviewer, state = make_interviewer(ready=False)

    session = FakeSession()

    assert not can_deliver_message(session, interviewer)


def test_message_blocked_during_candidate_speech():
    from agent.worker import can_deliver_message

    interviewer, state = make_interviewer()

    session = FakeSession()

    interviewer.on_candidate_speech_started()

    assert not can_deliver_message(session, interviewer)


def test_message_blocked_during_interviewer_speech():
    from agent.worker import can_deliver_message

    interviewer, state = make_interviewer()

    session = FakeSession()

    interviewer.on_interviewer_speech_started()

    assert not can_deliver_message(session, interviewer)


def test_message_blocked_during_session_user_speech():
    from agent.worker import can_deliver_message

    interviewer, state = make_interviewer()

    session = FakeSession()
    session.user_state = "speaking"

    assert not can_deliver_message(session, interviewer)


def test_message_blocked_during_agent_thinking():
    from agent.worker import can_deliver_message

    interviewer, state = make_interviewer()

    session = FakeSession()
    session.agent_state = "thinking"

    assert not can_deliver_message(session, interviewer)


def test_message_blocked_during_pending_assessment():
    from agent.worker import can_deliver_message

    interviewer, state, session, clock = (
        make_thinking_interviewer()
    )

    state.add_utterance(
        "candidate",
        "Decorators wrap functions to extend behavior",
    )

    assert state.needs_judgment()

    assert not can_deliver_message(session, interviewer)


def test_message_blocked_after_time_limit():
    from agent.worker import can_deliver_message

    interviewer, state = make_interviewer()

    session = FakeSession()

    state.started_at -= (policy.MAX_MINUTES + 1) * 60

    assert not can_deliver_message(session, interviewer)


# ==================================================
# NEW: THINKING MESSAGE DELIVERY TESTS
# ==================================================

@pytest.mark.asyncio
async def test_worker_delivers_gentle_reminder():
    from agent.worker import (
        deliver_thinking_message,
        THINKING_MESSAGES,
    )

    interviewer, state, session, clock = (
        make_thinking_interviewer()
    )

    clock.advance(20)

    result = await deliver_thinking_message(
        session,
        interviewer,
        "gentle_reminder",
    )

    assert result is True
    assert len(session.messages) == 1

    assert (
        session.messages[0]["text"]
        == THINKING_MESSAGES["gentle_reminder"]
    )

    assert session.messages[0]["allow_interruptions"] is True
    assert session.messages[0]["add_to_chat_ctx"] is False
    assert state.thinking.reminder_count == 1
    assert state.question_count() == 1
    assert state.answered_count() == 0


@pytest.mark.asyncio
async def test_worker_delivers_more_time_offer():
    from agent.worker import (
        deliver_thinking_message,
        THINKING_MESSAGES,
    )

    interviewer, state, session, clock = (
        make_thinking_interviewer()
    )

    clock.advance(40)

    result = await deliver_thinking_message(
        session,
        interviewer,
        "offer_more_time",
    )

    assert result is True

    assert (
        session.messages[0]["text"]
        == THINKING_MESSAGES["offer_more_time"]
    )

    assert state.thinking.offer_count == 1
    assert state.question_count() == 1
    assert state.skipped_count() == 0
    assert state.answered_count() == 0


@pytest.mark.asyncio
async def test_worker_does_not_deliver_early_reminder():
    from agent.worker import deliver_thinking_message

    interviewer, state, session, clock = (
        make_thinking_interviewer()
    )

    clock.advance(19)

    result = await deliver_thinking_message(
        session,
        interviewer,
        "gentle_reminder",
    )

    assert result is False
    assert session.messages == []
    assert state.thinking.reminder_count == 0


@pytest.mark.asyncio
async def test_worker_does_not_duplicate_reminder():
    from agent.worker import deliver_thinking_message

    interviewer, state, session, clock = (
        make_thinking_interviewer()
    )

    clock.advance(20)

    first = await deliver_thinking_message(
        session,
        interviewer,
        "gentle_reminder",
    )

    second = await deliver_thinking_message(
        session,
        interviewer,
        "gentle_reminder",
    )

    assert first is True
    assert second is False
    assert len(session.messages) == 1
    assert state.thinking.reminder_count == 1


@pytest.mark.asyncio
async def test_worker_rejects_unknown_thinking_action():
    from agent.worker import deliver_thinking_message

    interviewer, state, session, clock = (
        make_thinking_interviewer()
    )

    result = await deliver_thinking_message(
        session,
        interviewer,
        "unknown_action",
    )

    assert result is False
    assert session.messages == []


@pytest.mark.asyncio
async def test_worker_suppresses_reminder_when_candidate_speaks():
    from agent.worker import deliver_thinking_message

    interviewer, state, session, clock = (
        make_thinking_interviewer()
    )

    clock.advance(20)

    interviewer.on_candidate_speech_started()

    result = await deliver_thinking_message(
        session,
        interviewer,
        "gentle_reminder",
    )

    assert result is False
    assert session.messages == []
    assert state.thinking.reminder_count == 0


@pytest.mark.asyncio
async def test_interrupted_reminder_is_not_marked_delivered(
    monkeypatch,
):
    import agent.worker as worker

    interviewer, state, session, clock = (
        make_thinking_interviewer()
    )

    clock.advance(20)

    async def interrupted_speech(*args, **kwargs):
        return False

    monkeypatch.setattr(
        worker,
        "speak_message",
        interrupted_speech,
    )

    result = await worker.deliver_thinking_message(
        session,
        interviewer,
        "gentle_reminder",
    )

    assert result is False
    assert state.thinking.reminder_count == 0


@pytest.mark.asyncio
async def test_failed_reminder_is_not_marked_delivered(
    monkeypatch,
):
    import agent.worker as worker

    interviewer, state, session, clock = (
        make_thinking_interviewer()
    )

    clock.advance(20)

    async def failed_speech(*args, **kwargs):
        raise RuntimeError("Simulated TTS failure")

    monkeypatch.setattr(
        worker,
        "speak_message",
        failed_speech,
    )

    result = await worker.deliver_thinking_message(
        session,
        interviewer,
        "gentle_reminder",
    )

    assert result is False
    assert state.thinking.reminder_count == 0


@pytest.mark.asyncio
async def test_stale_reminder_cannot_modify_next_question(
    monkeypatch,
):
    import agent.worker as worker

    interviewer, state, session, clock = (
        make_thinking_interviewer()
    )

    clock.advance(20)

    async def speech_with_question_change(*args, **kwargs):
        state.record_question(
            skill="LLM tool calling",
            difficulty=1,
            text="What is function calling?",
        )

        state.start_thinking_time(now=clock.now)

        return True

    monkeypatch.setattr(
        worker,
        "speak_message",
        speech_with_question_change,
    )

    result = await worker.deliver_thinking_message(
        session,
        interviewer,
        "gentle_reminder",
    )

    assert result is False
    assert state.question_count() == 2
    assert state.thinking.question_number == 2
    assert state.thinking.reminder_count == 0


@pytest.mark.asyncio
async def test_stale_reminder_cannot_modify_new_thinking_cycle(
    monkeypatch,
):
    import agent.worker as worker

    interviewer, state, session, clock = (
        make_thinking_interviewer()
    )

    clock.advance(20)

    async def speech_with_timer_restart(*args, **kwargs):
        clock.advance(1)

        state.request_more_thinking_time(now=clock.now)

        return True

    monkeypatch.setattr(
        worker,
        "speak_message",
        speech_with_timer_restart,
    )

    result = await worker.deliver_thinking_message(
        session,
        interviewer,
        "gentle_reminder",
    )

    assert result is False
    assert state.thinking.extra_time_requests == 1
    assert state.thinking.reminder_count == 0
    assert state.thinking.waiting_since == clock.now


@pytest.mark.asyncio
async def test_candidate_answer_invalidates_reminder(
    monkeypatch,
):
    import agent.worker as worker

    interviewer, state, session, clock = (
        make_thinking_interviewer()
    )

    clock.advance(20)

    async def speech_with_candidate_answer(*args, **kwargs):
        state.add_utterance(
            "candidate",
            "Decorators wrap functions",
        )

        return True

    monkeypatch.setattr(
        worker,
        "speak_message",
        speech_with_candidate_answer,
    )

    result = await worker.deliver_thinking_message(
        session,
        interviewer,
        "gentle_reminder",
    )

    assert result is False
    assert state.thinking.reminder_count == 0
    assert state.needs_judgment()


@pytest.mark.asyncio
async def test_termination_invalidates_reminder(
    monkeypatch,
):
    import agent.worker as worker

    interviewer, state, session, clock = (
        make_thinking_interviewer()
    )

    clock.advance(20)

    async def speech_with_termination(*args, **kwargs):
        state.started_at -= (policy.MAX_MINUTES + 1) * 60

        interviewer.terminate_on_time_limit()

        return True

    monkeypatch.setattr(
        worker,
        "speak_message",
        speech_with_termination,
    )

    result = await worker.deliver_thinking_message(
        session,
        interviewer,
        "gentle_reminder",
    )

    assert result is False
    assert interviewer.finished.is_set()
    assert state.thinking.reminder_count == 0


# ==================================================
# NEW: TIME WARNING SAFETY TESTS
# ==================================================

@pytest.mark.asyncio
async def test_time_warning_is_interruptible():
    from agent.worker import deliver_time_warning

    interviewer, state = make_interviewer()

    session = FakeSession()

    result = await deliver_time_warning(
        session,
        interviewer,
    )

    assert result is True
    assert len(session.messages) == 1
    assert session.messages[0]["allow_interruptions"] is True
    assert session.messages[0]["add_to_chat_ctx"] is False


@pytest.mark.asyncio
async def test_time_warning_suppressed_before_ready():
    from agent.worker import deliver_time_warning

    interviewer, state = make_interviewer(ready=False)

    session = FakeSession()

    result = await deliver_time_warning(
        session,
        interviewer,
    )

    assert result is False
    assert session.messages == []


@pytest.mark.asyncio
async def test_time_warning_suppressed_during_candidate_speech():
    from agent.worker import deliver_time_warning

    interviewer, state = make_interviewer()

    session = FakeSession()

    interviewer.on_candidate_speech_started()

    result = await deliver_time_warning(
        session,
        interviewer,
    )

    assert result is False
    assert session.messages == []


def test_warning_message_uses_actual_remaining_time():
    from agent.worker import build_warning_message

    assert (
        build_warning_message(25)
        == "We have about 25 seconds remaining."
    )


# ==================================================
# NEW: PLAYBACK CANCELLATION TESTS
# ==================================================

@pytest.mark.asyncio
async def test_speech_timeout_interrupts_specific_handle():
    from agent.worker import speak_message

    class SlowHandle(FakeSpeechHandle):

        async def wait_for_playout(self):
            await asyncio.sleep(10)

    class SlowSession(FakeSession):

        def say(self, text, **kwargs):
            handle = SlowHandle()
            self.handles.append(handle)
            return handle

    session = SlowSession()

    with pytest.raises(asyncio.TimeoutError):
        await speak_message(
            session,
            "Test reminder",
            timeout=0.01,
            allow_interruptions=True,
        )

    assert len(session.handles) == 1
    assert session.handles[0].interrupted
    assert session.interruptions == 0


@pytest.mark.asyncio
async def test_cancelled_speech_interrupts_specific_handle():
    from agent.worker import speak_message

    started = asyncio.Event()

    class SlowHandle(FakeSpeechHandle):

        async def wait_for_playout(self):
            started.set()
            await asyncio.sleep(10)

    class SlowSession(FakeSession):

        def say(self, text, **kwargs):
            handle = SlowHandle()
            self.handles.append(handle)
            return handle

    session = SlowSession()

    task = asyncio.create_task(
        speak_message(
            session,
            "Test reminder",
            allow_interruptions=True,
        )
    )

    await asyncio.wait_for(started.wait(), timeout=1.0)

    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert session.handles[0].interrupted
    assert session.interruptions == 0


@pytest.mark.asyncio
async def test_interrupted_speech_returns_false():
    from agent.worker import speak_message

    class InterruptedHandle(FakeSpeechHandle):

        async def wait_for_playout(self):
            self.interrupted = True

    class InterruptedSession(FakeSession):

        def say(self, text, **kwargs):
            return InterruptedHandle()

    session = InterruptedSession()

    result = await speak_message(
        session,
        "Test reminder",
        allow_interruptions=True,
    )

    assert result is False


@pytest.mark.asyncio
async def test_completed_speech_returns_true():
    from agent.worker import speak_message

    session = FakeSession()

    result = await speak_message(
        session,
        "Test reminder",
        allow_interruptions=True,
    )

    assert result is True
    assert session.handles[0].played


@pytest.mark.asyncio
async def test_cancel_background_task():
    from agent.worker import cancel_background_task

    started = asyncio.Event()

    async def background():
        started.set()
        await asyncio.sleep(10)

    task = asyncio.create_task(background())

    await asyncio.wait_for(started.wait(), timeout=1.0)

    await cancel_background_task(task)

    assert task.done()
    assert task.cancelled()


# ==================================================
# NEW: AUTOMATIC MONITOR TESTS
# ==================================================

@pytest.mark.asyncio
async def test_monitor_automatically_delivers_thinking_reminders(
    monkeypatch,
):
    import agent.worker as worker

    monkeypatch.setattr(policy, "MAX_MINUTES", 15.0)
    monkeypatch.setattr(policy, "WARNING_MINUTES", 14.0)

    interviewer, state, session, clock = (
        make_thinking_interviewer()
    )

    clock.advance(20)

    task = asyncio.create_task(
        worker.monitor_interview(
            session,
            interviewer,
            state,
            poll_seconds=0.005,
        )
    )

    async def wait_for_counter(counter, expected):
        while getattr(state.thinking, counter) < expected:
            await asyncio.sleep(0.005)

    try:
        await asyncio.wait_for(
            wait_for_counter("reminder_count", 1),
            timeout=2.0,
        )

        clock.advance(20)

        await asyncio.wait_for(
            wait_for_counter("offer_count", 1),
            timeout=2.0,
        )

        assert len(session.messages) == 2

        assert (
            session.messages[0]["text"]
            == worker.THINKING_MESSAGES["gentle_reminder"]
        )

        assert (
            session.messages[1]["text"]
            == worker.THINKING_MESSAGES["offer_more_time"]
        )

        assert state.question_count() == 1
        assert state.answered_count() == 0
        assert state.skipped_count() == 0

    finally:
        await worker.cancel_background_task(task)


@pytest.mark.asyncio
async def test_monitor_does_not_retry_failed_reminder(
    monkeypatch,
):
    import agent.worker as worker

    monkeypatch.setattr(policy, "MAX_MINUTES", 15.0)
    monkeypatch.setattr(policy, "WARNING_MINUTES", 14.0)

    interviewer, state, session, clock = (
        make_thinking_interviewer()
    )

    clock.advance(20)

    attempts = []

    async def failed_delivery(
        session,
        interviewer,
        action,
    ):
        attempts.append(action)
        return False

    monkeypatch.setattr(
        worker,
        "deliver_thinking_message",
        failed_delivery,
    )

    task = asyncio.create_task(
        worker.monitor_interview(
            session,
            interviewer,
            state,
            poll_seconds=0.005,
        )
    )

    try:
        async def wait_for_attempt():
            while not attempts:
                await asyncio.sleep(0.005)

        await asyncio.wait_for(
            wait_for_attempt(),
            timeout=2.0,
        )

        await asyncio.sleep(0.1)

        assert attempts == ["gentle_reminder"]
        assert state.thinking.reminder_count == 0

    finally:
        await worker.cancel_background_task(task)


@pytest.mark.asyncio
async def test_monitor_warning_has_priority_over_reminder(
    monkeypatch,
):
    import agent.worker as worker

    monkeypatch.setattr(policy, "MAX_MINUTES", 15.0)
    monkeypatch.setattr(policy, "WARNING_MINUTES", 14.0)

    interviewer, state, session, clock = (
        make_thinking_interviewer()
    )

    state.started_at -= 14 * 60 + 1

    clock.advance(20)

    task = asyncio.create_task(
        worker.monitor_interview(
            session,
            interviewer,
            state,
            poll_seconds=0.005,
        )
    )

    try:
        async def wait_for_messages():
            while len(session.messages) < 2:
                await asyncio.sleep(0.005)

        await asyncio.wait_for(
            wait_for_messages(),
            timeout=2.0,
        )

        assert "remaining" in session.messages[0]["text"]

        assert (
            session.messages[1]["text"]
            == worker.THINKING_MESSAGES["gentle_reminder"]
        )

    finally:
        await worker.cancel_background_task(task)


@pytest.mark.asyncio
async def test_monitor_hard_limit_overrides_due_reminder(
    monkeypatch,
):
    import agent.worker as worker

    interviewer, state, session, clock = (
        make_thinking_interviewer()
    )

    clock.advance(40)

    state.started_at -= (policy.MAX_MINUTES + 1) * 60

    reason = await asyncio.wait_for(
        worker.monitor_interview(
            session,
            interviewer,
            state,
            poll_seconds=0.005,
        ),
        timeout=2.0,
    )

    assert reason == "time_cap"
    assert interviewer.finished.is_set()
    assert session.messages == []
    assert state.thinking.reminder_count == 0
    assert state.thinking.offer_count == 0
    assert state.answered_count() == 0
    assert state.skipped_count() == 0


# ==================================================
# NEW: TRANSCRIPT STATISTICS TESTS
# ==================================================

def test_saved_transcript_contains_thinking_statistics(
    tmp_path,
):
    from agent.worker import save_interview_state

    interviewer, state, session, clock = (
        make_thinking_interviewer()
    )

    clock.advance(20)

    interviewer.mark_thinking_action_sent(
        "gentle_reminder"
    )

    clock.advance(20)

    interviewer.mark_thinking_action_sent(
        "offer_more_time"
    )

    state.request_more_thinking_time(now=clock.now)

    path = save_interview_state(
        state,
        "thinking-test",
        directory=tmp_path,
    )

    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["thinking"]["reminder_count"] == 1
    assert data["thinking"]["offer_count"] == 1
    assert data["thinking"]["extra_time_requests"] == 1
    assert "waiting_since" not in data["thinking"]


def test_saved_transcript_contains_skipped_questions(
    tmp_path,
):
    from agent.worker import save_interview_state

    interviewer, state, session, clock = (
        make_thinking_interviewer()
    )

    state.add_utterance(
        "candidate",
        "Skip this question",
    )

    result = interviewer.toolbox.handle_non_answer(
        reason="skip_request",
        quote="Skip this question",
    )

    assert result["ok"]

    path = save_interview_state(
        state,
        "skip-test",
        directory=tmp_path,
    )

    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["question_count"] == 1
    assert data["answered_count"] == 0
    assert data["skipped_count"] == 1
    assert data["resolved_count"] == 1
    assert data["pending_count"] == 0

    assert data["skills"]["Python"]["status"] == "skipped"
    assert data["skills"]["Python"]["level"] is None
    assert data["skills"]["Python"]["evidence"] == []

    assert len(data["skipped_questions"]) == 1


# ==================================================
# UNIFIED INTERVIEW CLOCK REGRESSION TESTS
# ==================================================


async def wait_for_unified_clock(interviewer, original_clock):
    """Wait until the monitor installs its runtime clock."""

    async def wait_for_clock():
        while interviewer.toolbox.clock is original_clock:
            await asyncio.sleep(0.005)

    await asyncio.wait_for(
        wait_for_clock(),
        timeout=2.0,
    )


@pytest.mark.asyncio
async def test_hard_time_limit_logged_exactly_once(
    monkeypatch,
    capsys,
):
    import agent.worker as worker

    monkeypatch.setattr(
        policy, "MAX_MINUTES", 0.2 / 60
    )

    monkeypatch.setattr(
        policy, "WARNING_MINUTES", 0.05 / 60
    )

    interviewer, state = make_interviewer()
    session = FakeSession()

    state.started_at = time.time()

    termination_attempts = []

    original_terminate = (
        interviewer.terminate_on_time_limit
    )

    def tracked_termination():
        termination_attempts.append(
            interviewer.toolbox.clock()
        )

        return original_terminate()

    monkeypatch.setattr(
        interviewer,
        "terminate_on_time_limit",
        tracked_termination,
    )

    reason = await asyncio.wait_for(
        worker.monitor_interview(
            session,
            interviewer,
            state,
            poll_seconds=0.005,
        ),
        timeout=3.0,
    )

    output = capsys.readouterr().out

    assert reason == "time_cap"
    assert interviewer.finished.is_set()
    assert state.phase == "ended"

    assert output.count(
        "===== HARD TIME LIMIT REACHED ====="
    ) == 1

    assert len(termination_attempts) == 1


@pytest.mark.asyncio
async def test_unified_clock_preserves_previous_elapsed_time(
    monkeypatch,
):
    import agent.worker as worker

    monkeypatch.setattr(policy, "MAX_MINUTES", 15.0)
    monkeypatch.setattr(policy, "WARNING_MINUTES", 14.0)

    interviewer, state = make_interviewer()
    session = FakeSession()

    original_clock = FakeThinkingClock()
    original_clock.now = 1_000_000.0

    interviewer.toolbox.clock = original_clock

    # Two minutes elapsed before monitoring starts.
    state.started_at = original_clock.now - 120

    assert state.elapsed_minutes(
        original_clock()
    ) == pytest.approx(2.0)

    task = asyncio.create_task(
        worker.monitor_interview(
            session,
            interviewer,
            state,
            poll_seconds=0.005,
        )
    )

    try:
        await wait_for_unified_clock(
            interviewer,
            original_clock,
        )

        elapsed = state.elapsed_minutes(
            interviewer.toolbox.clock()
        )

        assert elapsed == pytest.approx(
            2.0,
            abs=0.05,
        )

        assert interviewer.toolbox.clock is not original_clock

        first = interviewer.toolbox.clock()

        await asyncio.sleep(0.02)

        second = interviewer.toolbox.clock()

        assert second > first
        assert not interviewer.finished.is_set()

    finally:
        await worker.cancel_background_task(task)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "clock_adjustment",
    [
        3600,
        -3600,
    ],
)
async def test_unified_clock_ignores_wall_clock_adjustments(
    monkeypatch,
    clock_adjustment,
):
    import agent.worker as worker

    monkeypatch.setattr(
        policy, "MAX_MINUTES", 0.5 / 60
    )

    monkeypatch.setattr(
        policy, "WARNING_MINUTES", 0.1 / 60
    )

    interviewer, state = make_interviewer()
    session = FakeSession()

    original_clock = FakeThinkingClock()
    original_clock.now = 1_000_000.0

    interviewer.toolbox.clock = original_clock
    state.started_at = original_clock.now

    task = asyncio.create_task(
        worker.monitor_interview(
            session,
            interviewer,
            state,
            poll_seconds=0.005,
        )
    )

    try:
        await wait_for_unified_clock(
            interviewer,
            original_clock,
        )

        before = interviewer.toolbox.clock()

        # Simulate the original wall clock moving
        # forward or backward by one hour.
        original_clock.advance(clock_adjustment)

        after = interviewer.toolbox.clock()

        # The runtime clock must remain continuous.
        assert 0 <= after - before < 0.1

        assert not interviewer.finished.is_set()

        reason = await asyncio.wait_for(
            task,
            timeout=3.0,
        )

        assert reason == "time_cap"
        assert interviewer.finished.is_set()
        assert state.phase == "ended"

        elapsed = state.elapsed_minutes(
            interviewer.toolbox.clock()
        )

        assert elapsed >= policy.MAX_MINUTES

    finally:
        await worker.cancel_background_task(task)


@pytest.mark.asyncio
async def test_unified_clock_cancels_pending_warning_audio(
    monkeypatch,
    capsys,
):
    import agent.worker as worker

    monkeypatch.setattr(
        policy, "MAX_MINUTES", 1.0 / 60
    )

    monkeypatch.setattr(
        policy, "WARNING_MINUTES", 0.05 / 60
    )

    playback_started = asyncio.Event()

    class SlowHandle(FakeSpeechHandle):

        async def wait_for_playout(self):
            playback_started.set()

            await asyncio.sleep(10)

            self.played = True

    class SlowSession(FakeSession):

        def say(self, text, **kwargs):
            self.messages.append({
                "text": text,
                **kwargs,
            })

            handle = SlowHandle()

            self.handles.append(handle)
            self.current_speech = handle

            return handle

    interviewer, state = make_interviewer()
    session = SlowSession()

    state.started_at = time.time()

    task = asyncio.create_task(
        worker.monitor_interview(
            session,
            interviewer,
            state,
            poll_seconds=0.005,
        )
    )

    try:
        await asyncio.wait_for(
            playback_started.wait(),
            timeout=2.0,
        )

        reason = await asyncio.wait_for(
            task,
            timeout=3.0,
        )

        assert reason == "time_cap"
        assert interviewer.finished.is_set()

        assert len(session.handles) == 1

        assert session.handles[0].interrupted
        assert not session.handles[0].played

        output = capsys.readouterr().out

        assert output.count(
            "===== HARD TIME LIMIT REACHED ====="
        ) == 1

    finally:
        await worker.cancel_background_task(task)


@pytest.mark.asyncio
async def test_thinking_request_does_not_extend_unified_deadline(
    monkeypatch,
):
    import agent.worker as worker

    monkeypatch.setattr(
        policy, "MAX_MINUTES", 1.0 / 60
    )

    monkeypatch.setattr(
        policy, "WARNING_MINUTES", 0.8 / 60
    )

    interviewer, state, session, thinking_clock = (
        make_thinking_interviewer()
    )

    original_clock = FakeThinkingClock()
    original_clock.now = 1_000_000.0

    interviewer.toolbox.clock = original_clock

    state.started_at = original_clock.now

    original_started_at = state.started_at

    task = asyncio.create_task(
        worker.monitor_interview(
            session,
            interviewer,
            state,
            poll_seconds=0.005,
        )
    )

    try:
        await wait_for_unified_clock(
            interviewer,
            original_clock,
        )

        runtime_clock = interviewer.toolbox.clock

        thinking_clock.advance(10)

        state.add_utterance(
            "candidate",
            "Give me a moment",
        )

        result = await interviewer.handle_non_answer(
            reason="thinking_request",
            quote="Give me a moment",
        )

        assert result["ok"]

        assert state.thinking.extra_time_requests == 1

        assert state.started_at == original_started_at

        assert interviewer.toolbox.clock is runtime_clock

        assert state.question_count() == 1
        assert state.answered_count() == 0

        reason = await asyncio.wait_for(
            task,
            timeout=3.0,
        )

        assert reason == "time_cap"
        assert interviewer.finished.is_set()

        assert state.thinking.waiting_since is None

        assert state.thinking.extra_time_requests == 1

        assert state.answered_count() == 0
        assert state.skipped_count() == 0

    finally:
        await worker.cancel_background_task(task)


@pytest.mark.asyncio
async def test_unified_clock_handles_already_expired_interview(
    monkeypatch,
    capsys,
):
    import agent.worker as worker

    monkeypatch.setattr(policy, "MAX_MINUTES", 15.0)
    monkeypatch.setattr(policy, "WARNING_MINUTES", 14.0)

    interviewer, state = make_interviewer()
    session = FakeSession()

    original_clock = FakeThinkingClock()
    original_clock.now = 1_000_000.0

    interviewer.toolbox.clock = original_clock

    # Interview expired before monitoring started.
    state.started_at = original_clock.now - 901

    reason = await asyncio.wait_for(
        worker.monitor_interview(
            session,
            interviewer,
            state,
            poll_seconds=0.005,
        ),
        timeout=2.0,
    )

    assert reason == "time_cap"
    assert interviewer.finished.is_set()
    assert state.phase == "ended"

    # No warning should play after expiration.
    assert session.messages == []

    assert state.question_count() == 0
    assert state.answered_count() == 0

    output = capsys.readouterr().out

    assert output.count(
        "===== HARD TIME LIMIT REACHED ====="
    ) == 1

    # ==================================================
# TRANSCRIPT PERSISTENCE REGRESSION TESTS
# ==================================================


def test_persistence_first_save_creates_transcript(
    tmp_path,
):
    import agent.worker as worker

    _, state = make_interviewer()

    persistence = worker.TranscriptPersistence(
        "first-save-test"
    )

    assert persistence.saved is False
    assert persistence.saved_path is None

    path = persistence.save(
        state,
        end_reason="time_cap",
        directory=tmp_path,
    )

    assert path.is_file()
    assert persistence.saved is True
    assert persistence.saved_path == path
    assert persistence.end_reason == "time_cap"

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert data["end_reason"] == "time_cap"

    assert len(list(tmp_path.glob("*.json"))) == 1
    assert list(tmp_path.glob("*.tmp")) == []


def test_persistence_repeated_save_does_not_rewrite(
    monkeypatch,
    tmp_path,
    capsys,
):
    import agent.worker as worker

    _, state = make_interviewer()

    persistence = worker.TranscriptPersistence(
        "duplicate-save-test"
    )

    original_save = worker.save_interview_state

    save_calls = []

    def tracked_save(*args, **kwargs):
        save_calls.append(1)

        return original_save(*args, **kwargs)

    monkeypatch.setattr(
        worker,
        "save_interview_state",
        tracked_save,
    )

    first_path = persistence.save(
        state,
        end_reason="time_cap",
        directory=tmp_path,
    )

    original_content = first_path.read_bytes()

    second_path = persistence.save(
        state,
        end_reason="time_cap",
        directory=tmp_path,
    )

    assert first_path == second_path
    assert len(save_calls) == 1

    assert second_path.read_bytes() == original_content

    output = capsys.readouterr().out

    assert output.count(
        "===== INTERVIEW SAVED ====="
    ) == 1


def test_persistence_preserves_original_end_reason(
    tmp_path,
):
    import agent.worker as worker

    _, state = make_interviewer()

    persistence = worker.TranscriptPersistence(
        "end-reason-test"
    )

    path = persistence.save(
        state,
        end_reason="candidate_requested",
        directory=tmp_path,
    )

    persistence.save(
        state,
        end_reason="session_shutdown",
        directory=tmp_path,
    )

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert persistence.end_reason == "candidate_requested"

    assert data["end_reason"] == "candidate_requested"


def test_failed_persistence_remains_retryable(
    monkeypatch,
    tmp_path,
):
    import agent.worker as worker

    _, state = make_interviewer()

    persistence = worker.TranscriptPersistence(
        "retry-test"
    )

    original_save = worker.save_interview_state

    attempts = []

    def flaky_save(*args, **kwargs):
        attempts.append(1)

        if len(attempts) == 1:
            raise OSError("Simulated disk write failure")

        return original_save(*args, **kwargs)

    monkeypatch.setattr(
        worker,
        "save_interview_state",
        flaky_save,
    )

    with pytest.raises(
        OSError,
        match="Simulated disk write failure",
    ):
        persistence.save(
            state,
            end_reason="time_cap",
            directory=tmp_path,
        )

    assert persistence.saved is False
    assert persistence.saved_path is None

    assert list(tmp_path.glob("*.json")) == []

    path = persistence.save(
        state,
        end_reason="time_cap",
        directory=tmp_path,
    )

    assert path.is_file()
    assert persistence.saved is True

    assert len(attempts) == 2

    # A third request must not trigger another write.
    persistence.save(
        state,
        end_reason="time_cap",
        directory=tmp_path,
    )

    assert len(attempts) == 2


def test_persistence_retry_preserves_first_end_reason(
    monkeypatch,
    tmp_path,
):
    import agent.worker as worker

    _, state = make_interviewer()

    persistence = worker.TranscriptPersistence(
        "retry-reason-test"
    )

    original_save = worker.save_interview_state

    def failed_save(*args, **kwargs):
        raise OSError("Simulated failure")

    monkeypatch.setattr(
        worker,
        "save_interview_state",
        failed_save,
    )

    with pytest.raises(OSError):
        persistence.save(
            state,
            end_reason="candidate_requested",
            directory=tmp_path,
        )

    assert persistence.saved is False

    assert persistence.end_reason == "candidate_requested"

    monkeypatch.setattr(
        worker,
        "save_interview_state",
        original_save,
    )

    path = persistence.save(
        state,
        end_reason="session_shutdown",
        directory=tmp_path,
    )

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert persistence.saved is True

    assert data["end_reason"] == "candidate_requested"


def test_persistence_instances_are_independent(
    tmp_path,
):
    import agent.worker as worker

    _, first_state = make_interviewer()
    _, second_state = make_interviewer()

    first = worker.TranscriptPersistence(
        "interview-one"
    )

    second = worker.TranscriptPersistence(
        "interview-two"
    )

    first_path = first.save(
        first_state,
        end_reason="time_cap",
        directory=tmp_path,
    )

    assert first.saved is True
    assert second.saved is False

    second_path = second.save(
        second_state,
        end_reason="candidate_requested",
        directory=tmp_path,
    )

    assert second.saved is True
    assert first_path != second_path

    assert first_path.is_file()
    assert second_path.is_file()

    first_data = json.loads(
        first_path.read_text(encoding="utf-8")
    )

    second_data = json.loads(
        second_path.read_text(encoding="utf-8")
    )

    assert first_data["end_reason"] == "time_cap"

    assert second_data["end_reason"] == "candidate_requested"

    assert len(list(tmp_path.glob("*.json"))) == 2


def test_persistence_does_not_overwrite_saved_snapshot(
    tmp_path,
):
    import agent.worker as worker

    _, state = make_interviewer()

    persistence = worker.TranscriptPersistence(
        "snapshot-test"
    )

    state.add_utterance(
        "candidate",
        "Decorators wrap functions",
    )

    path = persistence.save(
        state,
        end_reason="session_shutdown",
        directory=tmp_path,
    )

    original_content = path.read_bytes()

    # Simulate a late mutation after persistence.
    state.add_utterance(
        "candidate",
        "This is a late message",
    )

    persistence.save(
        state,
        end_reason="session_shutdown",
        directory=tmp_path,
    )

    assert path.read_bytes() == original_content

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert data["turn_count"] == 1

    assert state.turn_count == 2


@pytest.mark.asyncio
async def test_lifecycle_and_fallback_share_single_save(
    monkeypatch,
    tmp_path,
    capsys,
):
    import agent.worker as worker

    monkeypatch.setattr(
        worker,
        "TRANSCRIPT_DIR",
        tmp_path,
    )

    interviewer, state = make_interviewer()

    session = FakeSession()
    ctx = FakeContext()

    persistence = worker.TranscriptPersistence(
        "shared-lifecycle-test"
    )

    # Expire immediately without waiting for a real timer.
    state.started_at -= (
        policy.MAX_MINUTES + 1
    ) * 60

    await asyncio.wait_for(
        worker.run_interview_lifecycle(
            session,
            interviewer,
            state,
            ctx,
            "shared-lifecycle-test",
            persistence=persistence,
        ),
        timeout=3.0,
    )

    assert persistence.saved is True
    assert session.closed is True
    assert ctx.shutdown_reason == "time_cap"

    original_content = (
        persistence.saved_path.read_bytes()
    )

    # Simulate the persistence request made by
    # the shutdown callback after lifecycle completion.
    fallback_path = persistence.save(
        state,
        interviewer.end_reason or "session_shutdown",
    )

    assert fallback_path == persistence.saved_path

    assert fallback_path.read_bytes() == original_content

    output = capsys.readouterr().out

    assert output.count(
        "===== INTERVIEW SAVED ====="
    ) == 1

    assert len(list(tmp_path.glob("*.json"))) == 1


@pytest.mark.asyncio
async def test_cancelled_lifecycle_preserves_transcript(
    monkeypatch,
    tmp_path,
):
    import agent.worker as worker

    monkeypatch.setattr(
        worker,
        "TRANSCRIPT_DIR",
        tmp_path,
    )

    interviewer, state, session, clock = (
        make_thinking_interviewer()
    )

    ctx = FakeContext()

    persistence = worker.TranscriptPersistence(
        "cancelled-lifecycle-test"
    )

    monitor_started = asyncio.Event()

    async def waiting_monitor(*args, **kwargs):
        monitor_started.set()

        await asyncio.Event().wait()

    monkeypatch.setattr(
        worker,
        "monitor_interview",
        waiting_monitor,
    )

    state.add_utterance(
        "candidate",
        "Decorators wrap functions",
    )

    task = asyncio.create_task(
        worker.run_interview_lifecycle(
            session,
            interviewer,
            state,
            ctx,
            "cancelled-lifecycle-test",
            persistence=persistence,
        )
    )

    try:
        await asyncio.wait_for(
            monitor_started.wait(),
            timeout=2.0,
        )

        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(
                task,
                timeout=3.0,
            )

        assert session.closed is True
        assert persistence.saved is True

        assert state.thinking.waiting_since is None

        assert (
            ctx.shutdown_reason
            == "interview_session_closed"
        )

        path = persistence.saved_path

        assert path.is_file()

        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        assert data["end_reason"] == "session_shutdown"
        assert data["turn_count"] == 1

        assert data["answered_count"] == 0

        # Unexpected shutdown must not fabricate
        # an assessment or a completed interview.
        assert data["phase"] != "ended"

    finally:
        await worker.cancel_background_task(task)


@pytest.mark.asyncio
async def test_lifecycle_failed_save_allows_fallback_retry(
    monkeypatch,
    tmp_path,
    capsys,
):
    import agent.worker as worker

    monkeypatch.setattr(
        worker,
        "TRANSCRIPT_DIR",
        tmp_path,
    )

    interviewer, state = make_interviewer()

    session = FakeSession()
    ctx = FakeContext()

    persistence = worker.TranscriptPersistence(
        "lifecycle-retry-test"
    )

    original_save = worker.save_interview_state

    attempts = []

    def flaky_save(*args, **kwargs):
        attempts.append(1)

        if len(attempts) == 1:
            raise OSError("Simulated disk failure")

        return original_save(*args, **kwargs)

    monkeypatch.setattr(
        worker,
        "save_interview_state",
        flaky_save,
    )

    state.started_at -= (
        policy.MAX_MINUTES + 1
    ) * 60

    await asyncio.wait_for(
        worker.run_interview_lifecycle(
            session,
            interviewer,
            state,
            ctx,
            "lifecycle-retry-test",
            persistence=persistence,
        ),
        timeout=3.0,
    )

    assert session.closed is True

    assert ctx.shutdown_reason == "time_cap"

    assert persistence.saved is True

    assert persistence.end_reason == "time_cap"

    assert persistence.saved_path is not None
    assert persistence.saved_path.is_file()


    assert len(attempts) == 2

    # Verify the shutdown fallback does not save again.
    path = persistence.save(
        state,
        interviewer.end_reason or "session_shutdown",
    )

    assert persistence.saved is True
    assert path.is_file()
    assert len(attempts) == 2

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert data["end_reason"] == "time_cap"
    assert data["phase"] == "ended"

    # Further requests must not write again.
    persistence.save(
        state,
        end_reason="session_shutdown",
    )

    assert len(attempts) == 2

    output = capsys.readouterr().out

    assert "Early transcript save failed" in output

    assert output.count(
        "===== INTERVIEW SAVED ====="
    ) == 1

    # ==================================================
# ELAPSED TIME REGRESSION TESTS
# ==================================================


def test_transcript_uses_explicit_elapsed_duration(
    tmp_path,
):
    import agent.worker as worker

    _, state = make_interviewer()

    state.started_at = time.time() - 600

    path = worker.save_interview_state(
        state,
        "explicit-duration-test",
        directory=tmp_path,
        elapsed_minutes=2.5,
    )

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    # Explicit duration must override wall-clock duration.
    assert data["elapsed_minutes"] == 2.5
    assert "saved_at" in data


def test_elapsed_duration_excludes_closing_delay(
    tmp_path,
):
    import agent.worker as worker

    interviewer, state = make_interviewer()

    clock = FakeThinkingClock()
    clock.now = 1_000_000.0

    interviewer.toolbox.clock = clock

    state.started_at = clock.now - 900

    persistence = worker.TranscriptPersistence(
        "closing-duration-test"
    )

    captured = persistence.capture_elapsed(
        state,
        interviewer.toolbox.clock,
    )

    assert captured == pytest.approx(15.0)

    # Simulate seven seconds of closing playback.
    clock.advance(7)

    assert state.elapsed_minutes(clock()) > 15.0

    path = persistence.save(
        state,
        end_reason="time_cap",
        directory=tmp_path,
    )

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert data["elapsed_minutes"] == 15.0
    assert persistence.elapsed_minutes == 15.0


@pytest.mark.asyncio
async def test_lifecycle_duration_excludes_cleanup(
    monkeypatch,
    tmp_path,
):
    import agent.worker as worker

    monkeypatch.setattr(
        worker,
        "TRANSCRIPT_DIR",
        tmp_path,
    )

    interviewer, state = make_interviewer()

    clock = FakeThinkingClock()
    clock.now = 1_000_000.0

    interviewer.toolbox.clock = clock

    state.started_at = clock.now - 900

    persistence = worker.TranscriptPersistence(
        "cleanup-duration-test"
    )

    class DelayedCleanupSession(FakeSession):

        async def aclose(self):
            # Simulate 12 seconds of session cleanup.
            clock.advance(12)

            self.closed = True

    session = DelayedCleanupSession()
    ctx = FakeContext()

    async def completed_monitor(*args, **kwargs):
        result = interviewer.terminate_on_time_limit()

        assert result["ended"]

        return interviewer.end_reason

    async def delayed_closing(*args, **kwargs):
        # Simulate eight seconds of closing playback.
        clock.advance(8)

    monkeypatch.setattr(
        worker,
        "monitor_interview",
        completed_monitor,
    )

    monkeypatch.setattr(
        worker,
        "deliver_closing_message",
        delayed_closing,
    )

    await asyncio.wait_for(
        worker.run_interview_lifecycle(
            session,
            interviewer,
            state,
            ctx,
            "cleanup-duration-test",
            persistence=persistence,
        ),
        timeout=3.0,
    )

    assert session.closed is True
    assert persistence.saved is True
    assert ctx.shutdown_reason == "time_cap"

    data = json.loads(
        persistence.saved_path.read_text(
            encoding="utf-8"
        )
    )

    # Total simulated time includes 20 seconds of cleanup.
    assert state.elapsed_minutes(clock()) == pytest.approx(
        920 / 60
    )

    # Saved duration must exclude those 20 seconds.
    assert data["elapsed_minutes"] == 15.0
    assert persistence.elapsed_minutes == 15.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "clock_adjustment",
    [
        3600,
        -3600,
    ],
)
async def test_saved_duration_ignores_wall_clock_changes(
    monkeypatch,
    tmp_path,
    clock_adjustment,
):
    import agent.worker as worker

    monkeypatch.setattr(
        policy,
        "MAX_MINUTES",
        15.0,
    )

    monkeypatch.setattr(
        policy,
        "WARNING_MINUTES",
        14.0,
    )

    interviewer, state = make_interviewer()

    session = FakeSession()

    original_clock = FakeThinkingClock()
    original_clock.now = 1_000_000.0

    interviewer.toolbox.clock = original_clock

    # Two minutes elapsed before monitoring starts.
    state.started_at = original_clock.now - 120

    persistence = worker.TranscriptPersistence(
        "wall-clock-duration-test"
    )

    task = asyncio.create_task(
        worker.monitor_interview(
            session,
            interviewer,
            state,
            poll_seconds=0.005,
        )
    )

    try:
        await wait_for_unified_clock(
            interviewer,
            original_clock,
        )

        # Simulate a one-hour system clock adjustment.
        original_clock.advance(clock_adjustment)

        captured = persistence.capture_elapsed(
            state,
            interviewer.toolbox.clock,
        )

        assert captured == pytest.approx(
            2.0,
            abs=0.05,
        )

        path = persistence.save(
            state,
            end_reason="session_shutdown",
            directory=tmp_path,
        )

        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        assert data["elapsed_minutes"] == round(
            captured,
            3,
        )

        assert data["elapsed_minutes"] == pytest.approx(
            2.0,
            abs=0.05,
        )

        assert not interviewer.finished.is_set()

    finally:
        await worker.cancel_background_task(task)


def test_elapsed_duration_preserved_after_failed_save(
    monkeypatch,
    tmp_path,
):
    import agent.worker as worker

    interviewer, state = make_interviewer()

    clock = FakeThinkingClock()
    clock.now = 1_000_000.0

    interviewer.toolbox.clock = clock

    state.started_at = clock.now - 300

    persistence = worker.TranscriptPersistence(
        "duration-retry-test"
    )

    persistence.capture_elapsed(
        state,
        interviewer.toolbox.clock,
    )

    assert persistence.elapsed_minutes == 5.0

    original_save = worker.save_interview_state

    attempts = []

    def flaky_save(*args, **kwargs):
        attempts.append(
            kwargs.get("elapsed_minutes")
        )

        if len(attempts) == 1:
            raise OSError("Simulated disk failure")

        return original_save(*args, **kwargs)

    monkeypatch.setattr(
        worker,
        "save_interview_state",
        flaky_save,
    )

    with pytest.raises(
        OSError,
        match="Simulated disk failure",
    ):
        persistence.save(
            state,
            end_reason="candidate_requested",
            directory=tmp_path,
        )

    assert persistence.saved is False

    # Simulate one minute passing before retry.
    clock.advance(60)

    captured_again = persistence.capture_elapsed(
        state,
        interviewer.toolbox.clock,
    )

    assert captured_again == 5.0

    path = persistence.save(
        state,
        end_reason="session_shutdown",
        directory=tmp_path,
    )

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert persistence.saved is True
    assert persistence.elapsed_minutes == 5.0

    assert data["elapsed_minutes"] == 5.0
    assert data["end_reason"] == "candidate_requested"

    assert attempts == [5.0, 5.0]


@pytest.mark.asyncio
async def test_unexpected_shutdown_preserves_elapsed_duration(
    monkeypatch,
    tmp_path,
):
    import agent.worker as worker

    monkeypatch.setattr(
        worker,
        "TRANSCRIPT_DIR",
        tmp_path,
    )

    interviewer, state = make_interviewer()

    clock = FakeThinkingClock()
    clock.now = 1_000_000.0

    interviewer.toolbox.clock = clock

    state.started_at = clock.now - 180

    persistence = worker.TranscriptPersistence(
        "unexpected-shutdown-duration-test"
    )

    ctx = FakeContext()

    monitor_started = asyncio.Event()

    class DelayedCleanupSession(FakeSession):

        async def aclose(self):
            clock.advance(30)

            self.closed = True

    session = DelayedCleanupSession()

    async def waiting_monitor(*args, **kwargs):
        monitor_started.set()

        await asyncio.Event().wait()

    monkeypatch.setattr(
        worker,
        "monitor_interview",
        waiting_monitor,
    )

    task = asyncio.create_task(
        worker.run_interview_lifecycle(
            session,
            interviewer,
            state,
            ctx,
            "unexpected-shutdown-duration-test",
            persistence=persistence,
        )
    )

    try:
        await asyncio.wait_for(
            monitor_started.wait(),
            timeout=2.0,
        )

        # Simulate another 60 seconds of assessment.
        clock.advance(60)

        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(
                task,
                timeout=3.0,
            )

        assert session.closed is True
        assert persistence.saved is True

        data = json.loads(
            persistence.saved_path.read_text(
                encoding="utf-8"
            )
        )

        # Four minutes of assessment.
        assert persistence.elapsed_minutes == 4.0
        assert data["elapsed_minutes"] == 4.0

        # Cleanup adds 30 seconds but must not be saved.
        assert state.elapsed_minutes(clock()) == 4.5

        assert data["end_reason"] == "session_shutdown"

        assert data["phase"] != "ended"

    finally:
        await worker.cancel_background_task(task)


def test_zero_elapsed_duration_is_preserved(
    tmp_path,
):
    import agent.worker as worker

    interviewer, state = make_interviewer()

    clock = FakeThinkingClock()
    clock.now = 1_000_000.0

    interviewer.toolbox.clock = clock

    state.started_at = clock.now

    persistence = worker.TranscriptPersistence(
        "zero-duration-test"
    )

    captured = persistence.capture_elapsed(
        state,
        interviewer.toolbox.clock,
    )

    assert captured == 0.0

    # Zero is a valid captured value.
    # It must not be treated as missing.
    clock.advance(60)

    captured_again = persistence.capture_elapsed(
        state,
        interviewer.toolbox.clock,
    )

    assert captured_again == 0.0

    path = persistence.save(
        state,
        end_reason="session_shutdown",
        directory=tmp_path,
    )

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert data["elapsed_minutes"] == 0.0
    assert persistence.elapsed_minutes == 0.0
    assert persistence.saved is True

    



