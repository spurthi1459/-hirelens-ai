
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from agent import worker
from agent.database_session import resolve_terminal_status


class FakeSession:

    def __init__(self):
        self.handlers = {}

    def on(self, name):

        def register(callback):
            self.handlers[name] = callback
            return callback

        return register

    def emit(self, name, event):
        self.handlers[name](event)


def make_interviewer():

    state = SimpleNamespace(
        max_minutes=15.0,
        max_questions=12,
        warning_minutes=14.0,
        phase="assessing",
        elapsed_minutes=Mock(return_value=1.0),
        stop_thinking_time=Mock(),
    )

    return SimpleNamespace(
        state=state,
        toolbox=SimpleNamespace(
            clock=Mock(return_value=100.0),
        ),
        finished=asyncio.Event(),
        end_reason=None,
        question_recovery_required=True,
        prepare_recovery_question=Mock(
            return_value="What is a Python generator?"
        ),
        _pending_question={
            "skill": "Python",
            "difficulty": 1,
        },
        _question_recovery_required=False,
    )


def error_event(
    error_type="llm_error",
    recoverable=False,
):
    return SimpleNamespace(
        error=SimpleNamespace(
            type=error_type,
            recoverable=recoverable,
        )
    )


@pytest.mark.asyncio
async def test_recovery_delivers_question(monkeypatch):

    interviewer = make_interviewer()
    session = FakeSession()

    async def speak(*args, **kwargs):
        interviewer.question_recovery_required = False
        return True

    playback = AsyncMock(side_effect=speak)

    monkeypatch.setattr(
        worker,
        "can_deliver_message",
        lambda *args: True,
    )

    monkeypatch.setattr(
        worker,
        "speak_message",
        playback,
    )

    result = await worker.deliver_recovery_question(
        session,
        interviewer,
    )

    assert result is True

    playback.assert_awaited_once()

    args, kwargs = playback.call_args

    assert args[1] == "What is a Python generator?"
    assert kwargs["add_to_chat_ctx"] is True
    assert kwargs["allow_interruptions"] is False


@pytest.mark.asyncio
async def test_recovery_does_not_overlap_speech(monkeypatch):

    interviewer = make_interviewer()

    monkeypatch.setattr(
        worker,
        "can_deliver_message",
        lambda *args: False,
    )

    playback = AsyncMock()

    monkeypatch.setattr(
        worker,
        "speak_message",
        playback,
    )

    result = await worker.deliver_recovery_question(
        FakeSession(),
        interviewer,
    )

    assert result is False

    playback.assert_not_awaited()

    interviewer.prepare_recovery_question.assert_not_called()


@pytest.mark.asyncio
async def test_recovery_exhausted(monkeypatch):

    interviewer = make_interviewer()

    interviewer.prepare_recovery_question.return_value = None

    monkeypatch.setattr(
        worker,
        "can_deliver_message",
        lambda *args: True,
    )

    playback = AsyncMock()

    monkeypatch.setattr(
        worker,
        "speak_message",
        playback,
    )

    assert not await worker.deliver_recovery_question(
        FakeSession(),
        interviewer,
    )

    playback.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "playback_result",
    [False, True],
)
async def test_unregistered_recovery_fails(
    monkeypatch,
    playback_result,
):

    interviewer = make_interviewer()

    monkeypatch.setattr(
        worker,
        "can_deliver_message",
        lambda *args: True,
    )

    monkeypatch.setattr(
        worker,
        "speak_message",
        AsyncMock(return_value=playback_result),
    )

    assert not await worker.deliver_recovery_question(
        FakeSession(),
        interviewer,
    )


@pytest.mark.asyncio
async def test_playback_exception_is_handled(monkeypatch):

    interviewer = make_interviewer()

    monkeypatch.setattr(
        worker,
        "can_deliver_message",
        lambda *args: True,
    )

    monkeypatch.setattr(
        worker,
        "speak_message",
        AsyncMock(
            side_effect=RuntimeError("TTS failure")
        ),
    )

    assert not await worker.deliver_recovery_question(
        FakeSession(),
        interviewer,
    )


@pytest.mark.asyncio
async def test_recovery_cancellation_propagates(monkeypatch):

    interviewer = make_interviewer()

    monkeypatch.setattr(
        worker,
        "can_deliver_message",
        lambda *args: True,
    )

    monkeypatch.setattr(
        worker,
        "speak_message",
        AsyncMock(
            side_effect=asyncio.CancelledError()
        ),
    )

    with pytest.raises(asyncio.CancelledError):

        await worker.deliver_recovery_question(
            FakeSession(),
            interviewer,
        )


def test_llm_failure_requests_recovery():

    interviewer = make_interviewer()
    session = FakeSession()

    worker.attach_delivery_events(
        session,
        interviewer,
    )

    session.emit("error", error_event())

    assert interviewer._question_recovery_required
    assert not interviewer.finished.is_set()


def test_recoverable_llm_error_is_left_to_sdk():

    interviewer = make_interviewer()
    session = FakeSession()

    worker.attach_delivery_events(
        session,
        interviewer,
    )

    session.emit(
        "error",
        error_event(recoverable=True),
    )

    assert not interviewer._question_recovery_required
    assert not interviewer.finished.is_set()


@pytest.mark.parametrize(
    "error_type",
    ["stt_error", "tts_error"],
)
def test_other_provider_errors_are_left_to_sdk(error_type):

    interviewer = make_interviewer()
    session = FakeSession()

    worker.attach_delivery_events(
        session,
        interviewer,
    )

    session.emit(
        "error",
        error_event(error_type=error_type),
    )

    assert not interviewer._question_recovery_required
    assert not interviewer.finished.is_set()


def test_llm_failure_without_pending_question():

    interviewer = make_interviewer()
    interviewer._pending_question = None

    session = FakeSession()

    worker.attach_delivery_events(
        session,
        interviewer,
    )

    session.emit("error", error_event())

    assert interviewer.finished.is_set()
    assert interviewer.end_reason == "llm_provider_failure"
    assert interviewer.state.phase == "ended"


def test_session_close_ends_assessment():

    interviewer = make_interviewer()
    session = FakeSession()

    worker.attach_delivery_events(
        session,
        interviewer,
    )

    session.emit("close", SimpleNamespace())

    assert interviewer.finished.is_set()
    assert interviewer.end_reason == "session_shutdown"


def test_session_close_preserves_candidate_withdrawal():

    interviewer = make_interviewer()

    interviewer.finished.set()
    interviewer.end_reason = "candidate_requested"

    session = FakeSession()

    worker.attach_delivery_events(
        session,
        interviewer,
    )

    session.emit("close", SimpleNamespace())

    assert interviewer.end_reason == "candidate_requested"


def test_failure_termination_is_idempotent():

    interviewer = make_interviewer()

    worker.finish_failed_delivery(
        interviewer,
        "question_delivery_failed",
    )

    worker.finish_failed_delivery(
        interviewer,
        "session_shutdown",
    )

    assert interviewer.finished.is_set()

    assert interviewer.end_reason == (
        "question_delivery_failed"
    )

    interviewer.state.stop_thinking_time.assert_called_once()


@pytest.mark.parametrize(
    "reason",
    [
        "question_delivery_failed",
        "llm_provider_failure",
        "session_shutdown",
        "worker_startup_failed",
    ],
)
def test_technical_failure_database_status(reason):

    assert resolve_terminal_status(
        reason,
        finished=True,
    ) == "failed"


@pytest.mark.parametrize(
    "reason, expected",
    [
        ("candidate_requested", "cancelled"),
        ("time_cap", "completed"),
        ("turn_cap", "completed"),
        ("all_required_covered", "completed"),
    ],
)
def test_existing_terminal_status_preserved(
    reason,
    expected,
):

    assert resolve_terminal_status(
        reason,
        finished=True,
    ) == expected


# ==================================================
# MONITOR RECOVERY INTEGRATION
# ==================================================


@pytest.mark.asyncio
async def test_monitor_schedules_recovery(monkeypatch):

    interviewer = make_interviewer()

    async def recover(*args):
        interviewer.question_recovery_required = False
        interviewer.end_reason = "candidate_requested"
        interviewer.finished.set()
        return True

    recovery = AsyncMock(side_effect=recover)

    monkeypatch.setattr(
        worker,
        "can_deliver_message",
        lambda *args: True,
    )

    monkeypatch.setattr(
        worker,
        "deliver_recovery_question",
        recovery,
    )

    result = await asyncio.wait_for(
        worker.monitor_interview(
            FakeSession(),
            interviewer,
            interviewer.state,
            poll_seconds=0.001,
        ),
        timeout=2.0,
    )

    recovery.assert_awaited_once()

    assert result == "candidate_requested"


@pytest.mark.asyncio
async def test_monitor_terminates_failed_recovery(monkeypatch):

    interviewer = make_interviewer()

    recovery = AsyncMock(return_value=False)

    monkeypatch.setattr(
        worker,
        "can_deliver_message",
        lambda *args: True,
    )

    monkeypatch.setattr(
        worker,
        "deliver_recovery_question",
        recovery,
    )

    result = await asyncio.wait_for(
        worker.monitor_interview(
            FakeSession(),
            interviewer,
            interviewer.state,
            poll_seconds=0.001,
        ),
        timeout=2.0,
    )

    recovery.assert_awaited_once()

    assert interviewer.finished.is_set()
    assert result == "question_delivery_failed"
    assert interviewer.state.phase == "ended"


@pytest.mark.asyncio
async def test_monitor_time_limit_overrides_recovery(monkeypatch):

    interviewer = make_interviewer()

    interviewer.state.elapsed_minutes.return_value = (
        worker.policy.MAX_MINUTES + 1
    )

    def terminate():
        interviewer.end_reason = "time_cap"
        interviewer.finished.set()
        return {"ended": True}

    interviewer.terminate_on_time_limit = Mock(
        side_effect=terminate
    )

    recovery = AsyncMock()

    monkeypatch.setattr(
        worker,
        "deliver_recovery_question",
        recovery,
    )

    result = await asyncio.wait_for(
        worker.monitor_interview(
            FakeSession(),
            interviewer,
            interviewer.state,
            poll_seconds=0.001,
        ),
        timeout=2.0,
    )

    recovery.assert_not_awaited()

    assert result == "time_cap"


@pytest.mark.asyncio
async def test_monitor_recovery_prioritised_over_warning(
    monkeypatch,
):

    interviewer = make_interviewer()

    interviewer.state.elapsed_minutes.return_value = (
        worker.policy.WARNING_MINUTES
    )

    async def recover(*args):
        interviewer.question_recovery_required = False
        interviewer.end_reason = "candidate_requested"
        interviewer.finished.set()
        return True

    recovery = AsyncMock(side_effect=recover)
    warning = AsyncMock()

    monkeypatch.setattr(
        worker,
        "can_deliver_message",
        lambda *args: True,
    )

    monkeypatch.setattr(
        worker,
        "deliver_recovery_question",
        recovery,
    )

    monkeypatch.setattr(
        worker,
        "deliver_time_warning",
        warning,
    )

    await asyncio.wait_for(
        worker.monitor_interview(
            FakeSession(),
            interviewer,
            interviewer.state,
            poll_seconds=0.001,
        ),
        timeout=2.0,
    )

    recovery.assert_awaited_once()
    warning.assert_not_awaited()
