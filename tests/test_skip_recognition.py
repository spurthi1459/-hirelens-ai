
"""Regression tests for natural skip-request recognition."""

import pytest

from agent.state import InterviewState
from agent.tools import (
    InterviewToolbox,
    KeywordResumeIndex,
    is_skip_request,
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
# NATURAL SKIP REQUESTS
# ==================================================

@pytest.mark.parametrize(
    "phrase",
    [
        "I want to skip the question.",
        "I want to skip this.",
        "I want to skip it.",
        "I want to skip this one.",
        "I would like to skip the question.",
        "I would like to skip this one.",
        "I'd like to skip the question.",
        "I prefer to skip the question.",
        "Can I skip the question?",
        "Can we skip the question?",
        "Could I skip the question?",
        "Could we skip the question?",
        "Could you skip this question?",
        "Could you skip the question?",
        "Can you skip this question?",
        "Can you skip the question?",
        "Let's skip the question.",
        "Let's skip this one.",
        "I don't know, can we skip the question?",
        "I don't know, let's skip the question.",
        "I don't know, skip this question.",
        "I don't know, skip the question.",
        "I am not sure, can we skip this question?",
        "I'm not sure, can we skip this question?",
        "Can we go to the next question?",
        "Can we go to next question?",
        "Could you ask the next question?",
        "Please move on.",
        "Move on.",
        "Ask me the next question.",
    ],
)
def test_natural_skip_request_recognition(phrase):
    assert is_skip_request(phrase) is True


# ==================================================
# NORMALIZATION TESTS
# ==================================================

@pytest.mark.parametrize(
    "phrase",
    [
        "I WANT TO SKIP THE QUESTION",
        "  I want to skip the question.  ",
        "Please, I want to skip the question.",
        "Can we skip the question, please?",
        "I   want   to   skip   the   question",
        "I'd like to skip the question!",
    ],
)
def test_skip_request_normalization(phrase):
    assert is_skip_request(phrase) is True


# ==================================================
# FALSE POSITIVE PROTECTION
# ==================================================

@pytest.mark.parametrize(
    "answer",
    [
        "We can skip invalid records using continue in Python.",
        "Continue skips the current iteration.",
        "I skip missing values during preprocessing.",
        "We can skip unnecessary API calls using caching.",
        "The skip connection helps train deep neural networks.",
        "I don't want to skip this question.",
        "I don't know.",
        "No idea.",
        "I'm not sure.",
        "Can I have more time?",
        "Could you repeat the question?",
        "I want to end the interview.",
        "Python decorators wrap functions.",
        "I can skip duplicate rows using pandas.",
        "The program should move on to the next iteration.",
    ],
)
def test_non_skip_phrases_are_not_classified(answer):
    assert is_skip_request(answer) is False


# ==================================================
# TOOLBOX INTEGRATION TESTS
# ==================================================

@pytest.mark.parametrize(
    "phrase",
    [
        "I want to skip the question.",
        "Could we skip the question?",
        "I'd like to skip the question.",
        "Can we go to the next question?",
        "I don't know, can we skip the question?",
    ],
)
def test_natural_skip_request_resolves_question(phrase):
    state, toolbox = make()

    state.add_utterance("candidate", phrase)

    result = toolbox.handle_non_answer(
        reason="skip_request",
        quote=phrase,
    )

    assert result["ok"]
    assert result["skipped"]
    assert result["reason"] == "skip_request"

    assert state.question_count() == 1
    assert state.skipped_count() == 1
    assert state.answered_count() == 0
    assert state.resolved_count() == 1
    assert state.pending_count() == 0

    assert state.skills["Python"].status == "skipped"
    assert state.skills["Python"].level is None
    assert state.skills["Python"].evidence == []

    assert result["suggested_next"]["action"] == "ask"
    assert result["suggested_next"]["skill"] == "LLM tools"


def test_live_interview_skip_phrase_cannot_receive_score():
    state, toolbox = make()

    phrase = "I want to skip the question."

    state.add_utterance("candidate", phrase)

    result = toolbox.update_coverage(
        skill="Python",
        level="weak",
        vague=False,
        quote=phrase,
    )

    assert "error" in result

    assert (
        result["suggested_next"]["action"]
        == "classify_non_answer"
    )

    assert (
        result["suggested_next"]["tool"]
        == "handle_non_answer"
    )

    assert (
        result["suggested_next"]["reason"]
        == "skip_request"
    )

    assert state.answered_count() == 0
    assert state.skills["Python"].level is None
    assert state.skills["Python"].evidence == []


def test_natural_skip_detected_from_conversation():
    state, toolbox = make()

    phrase = "I want to skip the question."

    state.add_utterance("candidate", phrase)

    result = toolbox.handle_non_answer(
        reason="conversation",
        quote=phrase,
    )

    assert result["ok"]
    assert result["reason"] == "skip_request"
    assert state.skipped_count() == 1
    assert state.non_answer_turns[1] == "skip_request"


def test_technical_answer_containing_skip_remains_assessable():
    state, toolbox = make()

    answer = (
        "We can skip invalid records "
        "using continue in Python."
    )

    state.add_utterance("candidate", answer)

    rejected = toolbox.handle_non_answer(
        reason="skip_request",
        quote=answer,
    )

    assert "error" in rejected
    assert state.skipped_count() == 0
    assert state.non_answer_turns == {}
    assert state.needs_judgment()

    assessment = toolbox.update_coverage(
        skill="Python",
        level="strong",
        vague=False,
        quote=answer,
    )

    assert assessment["ok"]
    assert state.answered_count() == 1
    assert state.skipped_count() == 0
    assert state.skills["Python"].level == "strong"


def test_quoted_skip_phrase_inside_technical_answer_rejected():
    state, toolbox = make()

    answer = (
        "The chatbot detects phrases such as "
        "I want to skip the question"
    )

    state.add_utterance("candidate", answer)

    result = toolbox.handle_non_answer(
        reason="skip_request",
        quote="I want to skip the question",
    )

    assert "error" in result
    assert state.skipped_count() == 0
    assert state.answered_count() == 0
    assert state.non_answer_turns == {}
    assert state.needs_judgment()
