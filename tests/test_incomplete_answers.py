
"""Regression tests for incomplete candidate answers."""

import pytest

from agent.state import InterviewState
from agent.tools import (
    InterviewToolbox,
    KeywordResumeIndex,
    is_incomplete_answer,
)


def make():
    state = InterviewState.from_job(
        "test-interview",
        "test-job",
        "test-resume",
        {
            "Python": "must",
            "LLM tools": "must",
            "Docker": "should",
        },
    )

    toolbox = InterviewToolbox(
        state,
        KeywordResumeIndex([]),
    )

    state.record_question(
        skill="Python",
        difficulty=1,
        text="What is a Python decorator?",
    )

    return state, toolbox


# ==================================================
# FRAGMENT RECOGNITION
# ==================================================

@pytest.mark.parametrize(
    "phrase",
    [
        "Um",
        "Umm...",
        "Uh",
        "Hmm",
        "Basically...",
        "Actually...",
        "So...",
        "The thing is...",
        "The the thing is...",
        "What I mean is...",
        "What I'm trying to say is...",
        "It is a...",
        "It's an...",
        "I think that...",
        "Because...",
        "For example...",
        "Um, the thing is...",
        "Uh, uh, basically...",
        "UMM...",
        "  Basically  ",
    ],
)
def test_incomplete_answer_recognition(phrase):
    assert is_incomplete_answer(phrase) is True


# ==================================================
# FALSE POSITIVE PROTECTION
# ==================================================

@pytest.mark.parametrize(
    "answer",
    [
        "Immutable",
        "Mutable",
        "FIFO",
        "LIFO",
        "O(n)",
        "True",
        "False",
        "None",
        "Python",
        "I don't know",
        "No idea",
        "I'm not sure",
        "I do not know",
        "Can I have more time?",
        "Skip this question",
        "I want to end the interview",
        "Basically, decorators wrap functions.",
        "Um, decorators modify function behaviour.",
        "The thing is that tuples are immutable.",
        "It is a function.",
        "Because Python supports dynamic typing.",
        "For example, we can use a decorator for logging.",
        "In Python, lists are mutable.",
        "Decorators delete functions.",
    ],
)
def test_complete_answers_are_not_fragments(answer):
    assert is_incomplete_answer(answer) is False


# ==================================================
# ASSESSMENT PROTECTION
# ==================================================

@pytest.mark.parametrize(
    "phrase",
    [
        "The the thing is...",
        "Umm...",
        "Basically...",
        "What I mean is...",
        "It is a...",
    ],
)
def test_fragment_cannot_receive_score(phrase):
    state, toolbox = make()

    state.add_utterance("candidate", phrase)

    result = toolbox.update_coverage(
        skill="Python",
        level="weak",
        vague=True,
        quote=phrase,
    )

    assert "error" in result

    action = result["suggested_next"]

    assert action["action"] == "classify_non_answer"
    assert action["reason"] == "incomplete_answer"

    assert state.answered_count() == 0
    assert state.skipped_count() == 0
    assert state.skills["Python"].level is None
    assert state.skills["Python"].evidence == []


# ==================================================
# NON-ANSWER HANDLING
# ==================================================

@pytest.mark.parametrize(
    "phrase",
    [
        "The the thing is...",
        "Umm...",
        "Basically...",
        "What I mean is...",
        "It is a...",
    ],
)
def test_fragment_keeps_question_pending(phrase):
    state, toolbox = make()

    state.add_utterance("candidate", phrase)

    result = toolbox.handle_non_answer(
        reason="incomplete_answer",
        quote=phrase,
    )

    assert result["ok"]
    assert result["reason"] == "incomplete_answer"

    assert (
        result["suggested_next"]["action"]
        == "wait_for_answer"
    )

    assert state.question_count() == 1
    assert state.answered_count() == 0
    assert state.skipped_count() == 0
    assert state.pending_count() == 1

    assert state.current_question_pending()
    assert state.non_answer_turns[1] == "incomplete_answer"
    assert not state.needs_judgment()


def test_fragment_restarts_thinking_timer():
    state, toolbox = make()

    toolbox.thinking_clock = lambda: 100.0

    state.add_utterance(
        "candidate",
        "The thing is...",
    )

    result = toolbox.handle_non_answer(
        reason="incomplete_answer",
        quote="The thing is...",
    )

    assert result["ok"]
    assert state.thinking.question_number == 1
    assert state.thinking.waiting_since == 100.0

    assert state.thinking_action(now=119.0) == "none"

    assert (
        state.thinking_action(now=120.0)
        == "gentle_reminder"
    )

    assert (
        state.thinking_action(now=140.0)
        == "offer_more_time"
    )


def test_fragment_does_not_count_as_extra_time_request():
    state, toolbox = make()

    state.add_utterance("candidate", "Basically...")

    result = toolbox.handle_non_answer(
        reason="incomplete_answer",
        quote="Basically...",
    )

    assert result["ok"]
    assert state.thinking.extra_time_requests == 0


def test_complete_answer_after_fragment_is_assessed():
    state, toolbox = make()

    state.add_utterance("candidate", "Basically...")

    result = toolbox.handle_non_answer(
        reason="incomplete_answer",
        quote="Basically...",
    )

    assert result["ok"]

    answer = "Decorators modify the behaviour of functions."

    state.add_utterance("candidate", answer)

    assessment = toolbox.update_coverage(
        skill="Python",
        level="strong",
        vague=False,
        quote=answer,
    )

    assert assessment["ok"]
    assert state.question_count() == 1
    assert state.answered_count() == 1
    assert state.pending_count() == 0
    assert state.skills["Python"].level == "strong"


def test_complete_answer_cannot_be_marked_incomplete():
    state, toolbox = make()

    answer = "Decorators wrap functions."

    state.add_utterance("candidate", answer)

    result = toolbox.handle_non_answer(
        reason="incomplete_answer",
        quote=answer,
    )

    assert "error" in result
    assert state.non_answer_turns == {}
    assert state.needs_judgment()


def test_unknown_answer_remains_assessable():
    state, toolbox = make()

    state.add_utterance("candidate", "I don't know.")

    result = toolbox.update_coverage(
        skill="Python",
        level="weak",
        vague=False,
        quote="I don't know.",
    )

    assert result["ok"]
    assert state.answered_count() == 1
    assert state.skills["Python"].level == "weak"


def test_short_technical_answer_remains_assessable():
    state, toolbox = make()

    state.question_history[-1].text = (
        "Are Python tuples mutable or immutable?"
    )

    state.add_utterance("candidate", "Immutable.")

    result = toolbox.update_coverage(
        skill="Python",
        level="strong",
        vague=False,
        quote="Immutable.",
    )

    assert result["ok"]
    assert state.answered_count() == 1
    assert state.skills["Python"].level == "strong"


def test_multiple_fragments_keep_same_question():
    state, toolbox = make()

    for phrase in ["Umm...", "Basically...", "The thing is..."]:
        state.add_utterance("candidate", phrase)

        result = toolbox.handle_non_answer(
            reason="incomplete_answer",
            quote=phrase,
        )

        assert result["ok"]

    assert state.question_count() == 1
    assert state.answered_count() == 0
    assert state.pending_count() == 1
    assert len(state.non_answer_turns) == 3


def test_candidate_can_skip_after_fragment():
    state, toolbox = make()

    state.add_utterance("candidate", "Basically...")

    result = toolbox.handle_non_answer(
        reason="incomplete_answer",
        quote="Basically...",
    )

    assert result["ok"]

    state.add_utterance(
        "candidate",
        "I want to skip the question.",
    )

    result = toolbox.handle_non_answer(
        reason="skip_request",
        quote="I want to skip the question.",
    )

    assert result["ok"]
    assert state.skipped_count() == 1
    assert state.answered_count() == 0
    assert state.pending_count() == 0


def test_fragment_does_not_override_time_limit():
    state, toolbox = make()

    state.add_utterance("candidate", "Basically...")

    toolbox.clock = lambda: state.started_at + 901

    result = toolbox.handle_non_answer(
        reason="incomplete_answer",
        quote="Basically...",
    )

    assert "error" in result
    assert result["suggested_next"]["action"] == "wrap_up"
    assert result["suggested_next"]["reason"] == "time_cap"

    assert state.answered_count() == 0
    assert state.skipped_count() == 0

