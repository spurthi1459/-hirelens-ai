
"""HireLens real-time voice interview entrypoint.

Run from the repository root:
    uv run python agent/worker.py console
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
import sys
import time
from pathlib import Path
from uuid import uuid4


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from livekit.agents import (
    AgentServer,
    AgentSession,
    JobContext,
    cli,
)

from livekit.plugins import deepgram, google, silero

from agent import policy
from agent.interviewer import build_interviewer


# ==================================================
# CONFIGURATION
# ==================================================

JOB_PATH = Path(
    os.getenv(
        "JOB_PATH",
        str(ROOT / "data" / "jobs" / "ai_engineer.json"),
    )
)

RESUME_PATH = Path(
    os.getenv(
        "RESUME_PATH",
        str(ROOT / "data" / "resumes" / "sample_resume.json"),
    )
)

TRANSCRIPT_DIR = ROOT / "data" / "transcripts"

MAX_KEYTERMS = 20

CLOSING_TIMEOUT_SECONDS = 20.0
WARNING_TIMEOUT_SECONDS = 8.0
THINKING_MESSAGE_TIMEOUT_SECONDS = 10.0
TIMER_POLL_SECONDS = 0.25

CLOSING_MESSAGE = (
    "Thank you for your time today. "
    "This concludes the interview. "
    "Have a great day."
)

TIME_LIMIT_MESSAGE = (
    "We have reached the interview time limit. "
    "Thank you for your time today. "
    "This concludes the interview."
)

THINKING_MESSAGES = {
    "gentle_reminder": (
        "Take your time. There's no rush."
    ),
    "offer_more_time": (
        "Would you like more time, "
        "or would you prefer to skip this question?"
    ),
}

from agent.cloud_runtime import (
    CloudInterviewRuntime,
    parse_dispatch_metadata,
)

from api.services.livekit_service import AGENT_NAME


def worker_load(server: AgentServer) -> float:
    """Advertise full capacity while an interview job is active."""
    return 1.0 if server.active_jobs else 0.0


server = AgentServer(
    num_idle_processes=0,
    load_threshold=0.7,
    load_fnc=worker_load,
    initialize_process_timeout=60.0,
)


# ==================================================
# TECHNICAL VOCABULARY
# ==================================================

TECHNICAL_KEYTERMS = {
    "python": [
        "list",
        "tuple",
        "mutable",
        "immutable",
        "decorator",
        "generator",
    ],
    "llm": [
        "function calling",
        "tool calling",
        "JSON",
        "MCP",
    ],
    "rag": [
        "embeddings",
        "FAISS",
        "vector database",
        "reranking",
    ],
    "retrieval": [
        "embeddings",
        "FAISS",
        "vector database",
        "reranking",
    ],
    "fastapi": [
        "REST API",
        "Pydantic",
        "asynchronous",
    ],
    "docker": [
        "container",
        "Dockerfile",
        "image",
    ],
    "machine learning": [
        "overfitting",
        "regularization",
        "precision",
        "recall",
    ],
    "sql": [
        "PostgreSQL",
        "MySQL",
        "joins",
        "indexing",
    ],
}


# ==================================================
# ENVIRONMENT VALIDATION
# ==================================================

def validate_environment():
    """Check required API configuration."""

    required = (
        "GOOGLE_API_KEY",
        "GEMINI_MODEL",
        "DEEPGRAM_API_KEY",
    )

    missing = [
        name for name in required
        if not os.getenv(name)
    ]

    if missing:
        raise RuntimeError(
            "Missing environment variables: "
            + ", ".join(missing)
        )


# ==================================================
# TIMER CONFIGURATION
# ==================================================

def configure_interview_limits():
    """Configure normal or shortened development limits.

    Production:
        Warning: 14 minutes
        Hard limit: 15 minutes

    Development:
        HIRELENS_TIMER_TEST_SECONDS
        HIRELENS_TIMER_WARNING_SECONDS
    """

    test_duration = os.getenv(
        "HIRELENS_TIMER_TEST_SECONDS"
    )

    if not test_duration:
        policy.MAX_MINUTES = 15.0
        policy.WARNING_MINUTES = 14.0
        return

    try:
        duration = float(test_duration)

        warning = float(
            os.getenv(
                "HIRELENS_TIMER_WARNING_SECONDS",
                str(duration * 0.8),
            )
        )

    except ValueError as exc:
        raise ValueError(
            "Timer test values must be numeric."
        ) from exc

    if not (
        0 < warning < duration < float("inf")
    ):
        raise ValueError(
            "Timer values must satisfy "
            "0 < warning < duration."
        )

    policy.MAX_MINUTES = duration / 60
    policy.WARNING_MINUTES = warning / 60

    print("\n===== DEVELOPMENT TIMER ENABLED =====")
    print("Warning after:", warning, "seconds")
    print("Hard limit:", duration, "seconds")


# ==================================================
# TURN HANDLING CONFIGURATION
# ==================================================

def build_turn_handling_options() -> dict:
    """Allow natural pauses and interruptible speech.

    Compatible with the installed LiveKit Agents
    turn-handling configuration.
    """

    return {
        "endpointing": {
            "mode": "fixed",
            "min_delay": 1.5,
            "max_delay": 3.0,
        },
        "interruption": {
            "enabled": True,
            "mode": "vad",
            "min_duration": 1.0,
            "min_words": 2,
            "discard_audio_if_uninterruptible": False,
            "resume_false_interruption": True,
        },
    }


# ==================================================
# KEYTERM GENERATION
# ==================================================

def keyterms_for(
    skills,
    limit: int = MAX_KEYTERMS,
) -> list[str]:
    """Generate speech recognition hints from job skills."""

    if limit <= 0:
        return []

    skills = list(skills)
    terms = []
    seen = set()

    def add(term: str):
        term = term.strip()

        if not term:
            return

        normalized = term.casefold()

        if normalized in seen:
            return

        if len(terms) >= limit:
            return

        seen.add(normalized)
        terms.append(term)

    for skill in skills:
        add(skill)

        parts = re.split(r"[/,&]", skill)

        for part in parts:
            add(part)

    for skill in skills:
        normalized_skill = skill.casefold()

        for topic, vocabulary in TECHNICAL_KEYTERMS.items():

            if re.search(
                rf"\b{re.escape(topic)}\b",
                normalized_skill,
            ):
                for term in vocabulary:
                    add(term)

    return terms


# ==================================================
# STT CONFIGURATION
# ==================================================

def build_stt_options(skills) -> dict:
    """Build compatible Deepgram STT configuration."""

    model = os.getenv(
        "DEEPGRAM_STT_MODEL",
        "nova-3",
    )

    options = {
        "model": model,
    }

    if not model.lower().startswith("nova-3"):
        print(
            "Keyterm boosting disabled for STT model:",
            model,
        )
        return options

    parameters = inspect.signature(
        deepgram.STT
    ).parameters

    if "keyterm" not in parameters:
        print(
            "Keyterm boosting unavailable: "
            "the installed Deepgram plugin "
            "does not expose the keyterm parameter."
        )
        return options

    terms = keyterms_for(skills)

    if terms:
        options["keyterm"] = terms

    return options


# ==================================================
# TRANSCRIPT PERSISTENCE
# ==================================================

def save_interview_state(
    state,
    interview_id: str,
    end_reason: str | None = None,
    directory: Path | None = None,
    elapsed_minutes: float | None = None,
) -> Path:
    """Save transcript and assessment state as JSON."""

    directory = (
        Path(directory)
        if directory is not None
        else TRANSCRIPT_DIR
    )

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = directory / f"{interview_id}.json"

    temporary_path = (
        directory / f"{interview_id}.json.tmp"
    )

    payload = state.to_dict()

    payload["end_reason"] = end_reason
    payload["saved_at"] = time.time()

    if elapsed_minutes is None:
        elapsed_minutes = state.elapsed_minutes()

    payload["elapsed_minutes"] = round(
        max(0.0, elapsed_minutes),
        3,
    )

    temporary_path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    temporary_path.replace(path)

    print("\n===== INTERVIEW SAVED =====")
    print("Transcript:", path)
    print("Candidate turns:", state.turn_count)
    print("Questions recorded:", state.question_count())
    print("Answers assessed:", state.answered_count())
    print("Questions skipped:", state.skipped_count())
    print("Questions resolved:", state.resolved_count())
    print("Questions pending:", state.pending_count())
    print("Non-answer messages:", len(state.non_answer_turns))
    print("Last judged turn:", state.last_judged_turn)
    print("Interview phase:", state.phase)
    print("End reason:", end_reason)

    print(
        "Additional thinking requests:",
        state.thinking.extra_time_requests,
    )

    print(
        "Gentle reminders:",
        state.thinking.reminder_count,
    )

    print(
        "More-time offers:",
        state.thinking.offer_count,
    )

    return path


from agent.checkpoints import (
    InterviewCheckpoint,
    run_checkpoint_loop,
)


class TranscriptPersistence:
    """Save the final transcript once per interview."""

    def __init__(self, interview_id: str):
        self.interview_id = interview_id
        self.saved_path: Path | None = None
        self.end_reason: str | None = None
        self.elapsed_minutes: float | None = None

    def capture_elapsed(
        self,
        state,
        clock,
    ) -> float:
        """Freeze the assessment duration once."""

        if self.elapsed_minutes is None:
            self.elapsed_minutes = max(
                0.0,
                state.elapsed_minutes(clock()),
            )

        return self.elapsed_minutes

    @property
    def saved(self) -> bool:
        return self.saved_path is not None

    def save(
        self,
        state,
        end_reason: str | None = None,
        directory: Path | None = None,
    ) -> Path:

        if self.saved_path is not None:
            return self.saved_path

        # Preserve the first known termination reason,
        # including when a previous save attempt failed.
        if self.end_reason is None:
            self.end_reason = end_reason

        if self.elapsed_minutes is None:
            self.capture_elapsed(
                state,
                time.time,
            )

        path = save_interview_state(
            state,
            self.interview_id,
            end_reason=self.end_reason,
            directory=directory,
            elapsed_minutes=self.elapsed_minutes,
        )

        # Mark as saved only after successful persistence.
        self.saved_path = path

        return path


# ==================================================
# AUDIO PLAYBACK
# ==================================================

async def wait_for_speech(handle):
    """Wait for speech playback when supported."""

    wait_method = getattr(
        handle,
        "wait_for_playout",
        None,
    )

    if callable(wait_method):
        await wait_method()
        return

    if inspect.isawaitable(handle):
        await handle
        return

    raise RuntimeError(
        "Cannot determine speech playback completion "
        "for the installed LiveKit SpeechHandle."
    )


async def speak_message(
    session,
    text: str,
    timeout: float = CLOSING_TIMEOUT_SECONDS,
    allow_interruptions: bool = False,
    add_to_chat_ctx: bool = False,
):
    """Speak a fixed message without another LLM call."""

    handle = session.say(
        text,
        allow_interruptions=allow_interruptions,
        add_to_chat_ctx=add_to_chat_ctx,
    )

    try:
        await asyncio.wait_for(
            wait_for_speech(handle),
            timeout=timeout,
        )

    except (asyncio.CancelledError, asyncio.TimeoutError):

        # Stop this specific speech handle when possible.
        # Do not interrupt unrelated candidate responses.
        interrupt = getattr(
            handle,
            "interrupt",
            None,
        )

        if callable(interrupt):
            try:
                result = interrupt()

                if inspect.isawaitable(result):
                    await asyncio.wait_for(
                        result,
                        timeout=2.0,
                    )

            except Exception as exc:
                print(
                    "Speech handle interruption failed:",
                    exc,
                )

        raise

    # Playback completion does not necessarily mean
    # that the entire message was spoken.
    return not bool(
        getattr(handle, "interrupted", False)
    )


async def interrupt_session(session):
    """Interrupt ongoing interviewer speech."""

    result = session.interrupt(
        force=True,
    )

    if inspect.isawaitable(result):
        await asyncio.wait_for(
            result,
            timeout=5.0,
        )


def can_deliver_message(
    session,
    interviewer,
) -> bool:
    """Check whether an application message can be spoken."""

    if interviewer.finished.is_set():
        return False

    if not interviewer.ready.is_set():
        return False

    if interviewer.candidate_speaking:
        return False

    if interviewer.interviewer_speaking:
        return False

    if getattr(session, "user_state", None) == "speaking":
        return False

    if getattr(session, "agent_state", None) in (
        "speaking",
        "thinking",
        "initializing",
    ):
        return False

    state = interviewer.state

    if state.phase in ("wrap_up", "ended"):
        return False

    if state.needs_judgment():
        return False

    if (
        state.elapsed_minutes(interviewer.toolbox.clock())
        >= state.max_minutes
    ):
        return False

    return True


# ==================================================
# QUESTION RECOVERY
# ==================================================

async def deliver_recovery_question(
    session,
    interviewer,
) -> bool:
    """Attempt deterministic question recovery once."""

    if not interviewer.question_recovery_required:
        return False

    if not can_deliver_message(session, interviewer):
        return False

    question = interviewer.prepare_recovery_question()

    if question is None:
        return False

    remaining_seconds = (
        interviewer.state.max_minutes
        - interviewer.state.elapsed_minutes(
            interviewer.toolbox.clock()
        )
    ) * 60

    if remaining_seconds <= 0:
        return False

    try:
        completed = await speak_message(
            session,
            question,
            timeout=min(15.0, remaining_seconds),
            allow_interruptions=False,
            add_to_chat_ctx=True,
        )

    except asyncio.CancelledError:
        raise

    except Exception as exc:
        print(
            "Question recovery playback failed:",
            type(exc).__name__,
        )
        return False

    if not completed:
        return False

    if interviewer.finished.is_set():
        return False

    return not interviewer.question_recovery_required


def finish_failed_delivery(interviewer, reason):
    """Stop assessment without inventing candidate evidence."""

    if interviewer.finished.is_set():
        return

    interviewer.end_reason = reason
    interviewer.state.phase = "ended"
    interviewer.state.stop_thinking_time()
    interviewer.finished.set()


def attach_delivery_events(session, interviewer):
    """Observe provider failures and session closure."""

    @session.on("error")
    def on_delivery_error(event):

        error = event.error

        if getattr(error, "type", None) != "llm_error":
            return

        if getattr(error, "recoverable", False):
            return

        if interviewer.finished.is_set():
            return

        if interviewer._pending_question is not None:
            interviewer._question_recovery_required = True

        else:
            finish_failed_delivery(
                interviewer,
                "llm_provider_failure",
            )

    @session.on("close")
    def on_delivery_close(event):

        finish_failed_delivery(
            interviewer,
            "session_shutdown",
        )


# ==================================================
# THINKING REMINDERS
# ==================================================

async def deliver_thinking_message(
    session,
    interviewer,
    action: str,
) -> bool:
    """Deliver a thinking reminder without an LLM call."""

    if action not in THINKING_MESSAGES:
        return False

    if not can_deliver_message(
        session,
        interviewer,
    ):
        return False

    if interviewer.get_thinking_action() != action:
        return False

    state = interviewer.state

    question = state.latest_question()

    if question is None:
        return False

    # Capture the current question and waiting cycle.
    # These prevent stale playback from modifying
    # a newer question or thinking request.
    question_number = question.number

    waiting_since = state.thinking.waiting_since

    candidate_turn = state.turn_count

    message = THINKING_MESSAGES[action]

    print("\n===== THINKING REMINDER =====")
    print("Action:", action)
    print("Question:", question_number)
    print("Message:", message)

    try:
        completed = await speak_message(
            session,
            message,
            timeout=THINKING_MESSAGE_TIMEOUT_SECONDS,
            allow_interruptions=True,
            add_to_chat_ctx=False,
        )

    except asyncio.CancelledError:
        raise

    except Exception as exc:
        print(
            "Thinking reminder playback failed:",
            exc,
        )
        return False

    if not completed:
        return False

    if interviewer.finished.is_set():
        return False

    latest = state.latest_question()

    if latest is None:
        return False

    if latest.number != question_number:
        return False

    if state.turn_count != candidate_turn:
        return False

    if state.thinking.waiting_since != waiting_since:
        return False

    if not state.current_question_pending():
        return False

    if (
        state.elapsed_minutes(interviewer.toolbox.clock())
        >= state.max_minutes
    ):
        return False

    # Mark the reminder only after successful playback.
    interviewer.mark_thinking_action_sent(action)

    return True


# ==================================================
# TIME WARNING
# ==================================================

def build_warning_message(
    remaining_seconds: float | None = None,
) -> str:
    """Generate a warning for the remaining duration."""

    if remaining_seconds is None:
        remaining_seconds = (
            policy.MAX_MINUTES
            - policy.WARNING_MINUTES
        ) * 60

    remaining_seconds = max(
        1,
        round(remaining_seconds),
    )

    if remaining_seconds == 60:
        return "We have about one minute remaining."

    return (
        f"We have about {remaining_seconds} "
        "seconds remaining."
    )


async def deliver_time_warning(
    session,
    interviewer,
):
    """Deliver an interruptible warning without an LLM call."""

    if not can_deliver_message(
        session,
        interviewer,
    ):
        return False

    elapsed = interviewer.state.elapsed_minutes(
        interviewer.toolbox.clock()
    )

    remaining_seconds = (
        interviewer.state.max_minutes - elapsed
    ) * 60

    if remaining_seconds <= 0:
        return False

    message = build_warning_message(
        remaining_seconds
    )

    print("\n===== INTERVIEW TIME WARNING =====")
    print(message)

    try:
        return await speak_message(
            session,
            message,
            timeout=WARNING_TIMEOUT_SECONDS,
            allow_interruptions=True,
            add_to_chat_ctx=False,
        )

    except asyncio.CancelledError:
        raise

    except Exception as exc:
        print(
            "Time warning playback failed:",
            exc,
        )
        return False


# ==================================================
# CLOSING MESSAGE
# ==================================================

async def deliver_closing_message(
    session,
    interviewer,
):
    """Coordinate normal or forced interview closing."""

    if interviewer.end_reason == "session_shutdown":
        return

    if interviewer.end_reason in (
        "question_delivery_failed",
        "llm_provider_failure",
    ):

        await interrupt_session(session)

        await speak_message(
            session,
            "A technical issue has interrupted the interview. "
            "Your completed responses will be preserved.",
        )

        return

    if interviewer.end_reason == "time_cap":

        try:
            await interrupt_session(session)

        except Exception as exc:
            print(
                "Could not interrupt current speech:",
                exc,
            )

        await speak_message(
            session,
            TIME_LIMIT_MESSAGE,
        )

        return

    try:
        await asyncio.wait_for(
            interviewer.closing_delivered.wait(),
            timeout=CLOSING_TIMEOUT_SECONDS,
        )

    except asyncio.TimeoutError:

        print(
            "LLM closing message not recorded. "
            "Using fallback closing."
        )

        try:
            await interrupt_session(session)

        except Exception as exc:
            print(
                "Closing interruption failed:",
                exc,
            )

        await speak_message(
            session,
            CLOSING_MESSAGE,
        )

        return

    current_speech = getattr(
        session,
        "current_speech",
        None,
    )

    if current_speech is not None:
        await asyncio.wait_for(
            wait_for_speech(current_speech),
            timeout=CLOSING_TIMEOUT_SECONDS,
        )


# ==================================================
# TASK CLEANUP
# ==================================================

async def cancel_background_task(task):
    """Cancel and collect an application speech task."""

    if task is None:
        return

    if not task.done():
        task.cancel()

    await asyncio.gather(
        task,
        return_exceptions=True,
    )


# ==================================================
# INDEPENDENT INTERVIEW MONITOR
# ==================================================

async def monitor_interview(
    session,
    interviewer,
    state,
    poll_seconds: float = TIMER_POLL_SECONDS,
):
    """Monitor time limits and candidate thinking time.

    Only one application-controlled speech task
    may be active at a time.

    The hard time limit always has priority.
    """

    warning_sent = False

    speech_task = None
    recovery_task = False

    # Prevent immediate repeated attempts when a
    # reminder fails or is interrupted.
    attempted_thinking_actions = set()

    loop = asyncio.get_running_loop()

    # Preserve elapsed interview time while switching
    # to a monotonic-backed clock for runtime decisions.
    clock_origin = interviewer.toolbox.clock()
    monotonic_origin = loop.time()

    def interview_clock() -> float:
        return clock_origin + (
            loop.time() - monotonic_origin
        )

    # All policy and toolbox time checks now use
    # the same clock as the independent monitor.
    interviewer.toolbox.clock = interview_clock

    print("\n===== INDEPENDENT TIMER STARTED =====")

    print(
        "Maximum assessment duration:",
        interviewer.state.max_minutes * 60,
        "seconds",
    )

    try:
        while not interviewer.finished.is_set():

            elapsed = state.elapsed_minutes(
                interviewer.toolbox.clock()
            )

            # ------------------------------------------
            # PRIORITY 1: HARD TIME LIMIT
            # ------------------------------------------

            if elapsed >= interviewer.state.max_minutes:

                # Accept termination before waiting for
                # any speech-task cleanup.
                result = interviewer.terminate_on_time_limit()

                if result.get("ended"):

                    print(
                        "\n===== HARD TIME LIMIT REACHED ====="
                    )

                    await cancel_background_task(
                        speech_task
                    )

                    speech_task = None

                    break

            else:

                # Collect completed application speech.
                if (
                    speech_task is not None
                    and speech_task.done()
                ):
                    results = await asyncio.gather(
                        speech_task,
                        return_exceptions=True,
                    )

                    speech_task = None

                    if recovery_task:
                        recovery_task = False

                        if results[0] is not True:
                            if interviewer.question_recovery_required:
                                finish_failed_delivery(
                                    interviewer,
                                    "question_delivery_failed",
                                )
                                break

                # Never overlap application messages.
                if speech_task is None:

                    warning_due = (
                        not warning_sent
                        and elapsed >= interviewer.state.warning_minutes
                    )

                    # ----------------------------------
                    # PRIORITY 2: TIME WARNING
                    # ----------------------------------

                    if getattr(
                        interviewer,
                        "question_recovery_required",
                        False,
                    ):

                        if can_deliver_message(
                            session,
                            interviewer,
                        ):
                            recovery_task = True

                            speech_task = asyncio.create_task(
                                deliver_recovery_question(
                                    session,
                                    interviewer,
                                )
                            )

                    elif warning_due:

                        if can_deliver_message(
                            session,
                            interviewer,
                        ):
                            # Attempt the warning once.
                            # Do not repeatedly interrupt
                            # the candidate if playback fails.
                            warning_sent = True

                            speech_task = asyncio.create_task(
                                deliver_time_warning(
                                    session,
                                    interviewer,
                                )
                            )

                    # ----------------------------------
                    # PRIORITY 3: THINKING REMINDERS
                    # ----------------------------------

                    elif can_deliver_message(
                        session,
                        interviewer,
                    ):
                        action = (
                            interviewer.get_thinking_action()
                        )

                        if action in THINKING_MESSAGES:

                            question = state.latest_question()

                            if question is not None:

                                action_key = (
                                    question.number,
                                    state.thinking.waiting_since,
                                    action,
                                )

                                if (
                                    action_key
                                    not in attempted_thinking_actions
                                ):
                                    attempted_thinking_actions.add(
                                        action_key
                                    )

                                    speech_task = (
                                        asyncio.create_task(
                                            deliver_thinking_message(
                                                session,
                                                interviewer,
                                                action,
                                            )
                                        )
                                    )

            try:
                await asyncio.wait_for(
                    interviewer.finished.wait(),
                    timeout=poll_seconds,
                )

            except asyncio.TimeoutError:
                pass

    finally:
        await cancel_background_task(
            speech_task
        )

    print("\n===== TIMER MONITOR FINISHED =====")
    print("End reason:", interviewer.end_reason)

    return interviewer.end_reason


# ==================================================
# INTERVIEW LIFECYCLE
# ==================================================

async def run_interview_lifecycle(
    session,
    interviewer,
    state,
    ctx,
    interview_id: str,
    persistence: TranscriptPersistence | None = None,
):
    """Monitor, close, save and shut down one interview."""

    if persistence is None:
        persistence = TranscriptPersistence(interview_id)

    checkpoint = InterviewCheckpoint(
        interview_id,
        TRANSCRIPT_DIR / "checkpoints",
    )

    checkpoint_task = asyncio.create_task(
        run_checkpoint_loop(
            checkpoint,
            state,
        )
    )

    try:
        await monitor_interview(
            session,
            interviewer,
            state,
        )

        persistence.capture_elapsed(
            state,
            interviewer.toolbox.clock,
        )

        print(
            "\n===== INTERVIEW ASSESSMENT COMPLETE ====="
        )

        print(
            "Assessment duration:",
            round(persistence.elapsed_minutes * 60, 2),
            "seconds",
        )

        print("Reason:", interviewer.end_reason)
        print("Questions:", state.question_count())
        print("Answers:", state.answered_count())
        print("Skipped:", state.skipped_count())
        print("Resolved:", state.resolved_count())

        try:
            await deliver_closing_message(
                session,
                interviewer,
            )

        except Exception as exc:
            print(
                "Closing message playback failed:",
                exc,
            )

    except asyncio.CancelledError:
        raise

    except Exception as exc:
        print(
            "Interview lifecycle error:",
            exc,
        )

    finally:

        persistence.capture_elapsed(
            state,
            interviewer.toolbox.clock,
        )

        state.stop_thinking_time()

        checkpoint_task.cancel()

        try:
            await checkpoint_task

        except asyncio.CancelledError:
            pass

        # Preserve the assessment before potentially
        # slow audio and session cleanup.
        try:
            persistence.save(
                state,
                interviewer.end_reason or "session_shutdown",
            )

            checkpoint.remove()

        except Exception as exc:
            print(
                "Early transcript save failed:",
                exc,
            )

        try:
            await asyncio.wait_for(
                session.aclose(),
                timeout=15.0,
            )

        except Exception as exc:
            print(
                "Voice session close error:",
                exc,
            )

        try:
            persistence.save(
                state,
                interviewer.end_reason or "session_shutdown",
            )

            checkpoint.remove()

        except Exception as exc:
            print(
                "Transcript save failed; "
                "shutdown callback may retry:",
                exc,
            )

        finally:
            print(
                "\n===== REQUESTING JOB SHUTDOWN ====="
            )

            ctx.shutdown(
                reason=(
                    interviewer.end_reason
                    or "interview_session_closed"
                )
            )


# ==================================================
# VOICE INTERVIEW ENTRYPOINT
# ==================================================

@server.rtc_session(agent_name=AGENT_NAME)
async def entrypoint(ctx: JobContext):
    """Initialize a console or cloud interview."""

    validate_environment()
    configure_interview_limits()

    cloud_runtime = None

    try:

        if ctx.is_fake_job():

            interview_id = f"interview-{uuid4().hex}"

            interviewer, state = await asyncio.to_thread(
                build_interviewer,
                JOB_PATH,
                RESUME_PATH,
                interview_id,
                enable_semantic=True,
            )

        else:

            interview_uuid = parse_dispatch_metadata(
                ctx.job.metadata,
                ctx.job.room.name,
            )

            interview_id = str(interview_uuid)

            cloud_runtime = CloudInterviewRuntime(
                interview_uuid,
                ctx.job.room.name,
            )

            interviewer, state = (
                await cloud_runtime.initialize()
            )

        print("\n===== VOICE INTERVIEW STARTING =====")
        print("Interview ID:", interview_id)
        print(
            "Mode:",
            "cloud" if cloud_runtime else "console",
        )

        await start_voice_interview(
            ctx,
            interview_id,
            interviewer,
            state,
            cloud_runtime=cloud_runtime,
        )

    except BaseException:

        if cloud_runtime is not None:

            try:
                await cloud_runtime.finalize(
                    end_reason="worker_startup_failed",
                    force_failed=True,
                )

            except Exception as exc:
                print(
                    "Database finalization failed:",
                    type(exc).__name__,
                )

        raise


async def start_voice_interview(
    ctx: JobContext,
    interview_id: str,
    interviewer,
    state,
    *,
    cloud_runtime=None,
):
    """Start the existing voice interview engine."""

    resume_index = interviewer.toolbox.index

    print("\n===== RESUME INDEX READY =====")
    print("Resume chunks:", resume_index.chunk_count)
    print("Semantic available:", resume_index.semantic_available)
    print("Embedding dimensions:", resume_index.embedding_dimensions)

    if not resume_index.semantic_available:
        print("Using keyword retrieval fallback.")

    stt_options = build_stt_options(
        state.skills
    )

    turn_handling = build_turn_handling_options()

    print("\n===== STT CONFIGURATION =====")

    print(
        "STT model:",
        stt_options["model"],
    )

    print(
        "Keyterm boosting:",
        "enabled"
        if stt_options.get("keyterm")
        else "disabled",
    )

    print(
        "Keyterms:",
        stt_options.get("keyterm", []),
    )

    print("\n===== TURN HANDLING CONFIGURATION =====")

    print(
        json.dumps(
            turn_handling,
            indent=2,
        )
    )

    session = AgentSession(
        vad=silero.VAD.load(),

        stt=deepgram.STT(
            **stt_options
        ),

        llm=google.LLM(
            model=os.environ["GEMINI_MODEL"]
        ),

        tts=deepgram.TTS(
            model=os.getenv(
                "DEEPGRAM_TTS_MODEL",
                "aura-2-thalia-en",
            )
        ),

        turn_handling=turn_handling,
    )

    interviewer.attach(session)
    attach_delivery_events(session, interviewer)

    lifecycle_task = None

    persistence = TranscriptPersistence(interview_id)

    async def shutdown_callback():

        if (
            lifecycle_task is not None
            and lifecycle_task is not asyncio.current_task()
            and not lifecycle_task.done()
        ):
            if not interviewer.finished.is_set():
                lifecycle_task.cancel()

            await asyncio.gather(
                lifecycle_task,
                return_exceptions=True,
            )

        persistence.capture_elapsed(
            state,
            interviewer.toolbox.clock,
        )

        state.stop_thinking_time()

        try:
            transcript_path = persistence.save(
                state,
                interviewer.end_reason or "session_shutdown",
            )

            if cloud_runtime is not None:

                try:
                    from agent.cloud_persistence import (
                        persist_cloud_transcript,
                    )

                    await persist_cloud_transcript(
                        cloud_runtime.interview_id,
                        transcript_path,
                    )

                except Exception as exc:
                    print(
                        "Database transcript persistence failed:",
                        type(exc).__name__,
                    )
                    print(
                        "Local transcript retained:",
                        transcript_path,
                    )

        finally:

            if cloud_runtime is not None:

                try:
                    await cloud_runtime.finalize(
                        end_reason=(
                            interviewer.end_reason
                            or "session_shutdown"
                        ),
                        duration_seconds=(
                            persistence.elapsed_minutes * 60
                        ),
                    )

                except Exception as exc:
                    print(
                        "Database finalization failed:",
                        type(exc).__name__,
                    )

    ctx.add_shutdown_callback(
        shutdown_callback
    )

    # Preserve the existing overall interview timer.
    # Thinking time does not extend this deadline.
    state.started_at = time.time()

    if cloud_runtime is not None:
        cloud_runtime.mark_started()

    await session.start(
        agent=interviewer,
        room=ctx.room,
        record=False,
    )

    await ctx.connect()

    print("\n===== VOICE SESSION STARTED =====")

    lifecycle_task = asyncio.create_task(
        run_interview_lifecycle(
            session,
            interviewer,
            state,
            ctx,
            interview_id,
            persistence=persistence,
        )
    )


if __name__ == "__main__":
    cli.run_app(server)
