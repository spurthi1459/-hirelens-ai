import pytest

from agent.state import InterviewState
from agent.tools import (
    InterviewToolbox,
    KeywordResumeIndex,
    is_contextual_withdrawal,
    is_withdrawal_request,
)


def make_state():
    state = InterviewState.from_job(
        "test-interview",
        "test-job",
        "test-resume",
        {"Python": "must"},
    )

    state.phase = "assessing"

    state.record_question(
        skill="Python",
        difficulty=1,
        text="What is a Python decorator?",
        mode="new",
    )

    return state


@pytest.mark.parametrize(
    "phrase",
    [
        "I want to exit the interview.",
        "I would like to exit the interview.",
        "I want to leave the interview.",
        "I want to quit the interview.",
        "Please end the interview.",
        "I want to withdraw from the interview.",
        "I want to exit the session.",
        "Finish the interview.",
    ],
)
def test_explicit_withdrawal(phrase):
    assert is_withdrawal_request(phrase)


@pytest.mark.parametrize(
    "phrase",
    [
        "Python uses exit to terminate a program.",
        "StopIteration ends iteration.",
        "Yes.",
        "No.",
        "I want to skip this question.",
        "I don't know.",
        "Give me more time.",
        "Stop here.",
    ],
)
def test_not_explicit_withdrawal(phrase):
    assert not is_withdrawal_request(phrase)


@pytest.mark.parametrize(
    "confirmation",
    [
        "Do you want to end the interview?",
        "Could you please confirm if you would like to end the interview?",
        "Could you confirm if you would like to end the interview?",
    ],
)
def test_confirmed_withdrawal(confirmation):
    state = make_state()

    state.add_utterance(
        "interviewer",
        confirmation,
    )

    state.add_utterance("candidate", "Yes.")

    assert is_contextual_withdrawal(state)


def test_actual_failed_conversation():
    state = make_state()

    state.add_utterance(
        "interviewer",
        "Would you like to continue with our last "
        "question about how the model chooses a tool "
        "and passes arguments, or would you prefer "
        "to stop here?",
    )

    state.add_utterance(
        "candidate",
        "Want to stop here.",
    )

    assert is_contextual_withdrawal(state)


def test_ordinary_technical_yes():
    state = make_state()

    state.add_utterance(
        "interviewer",
        "Are Python lists mutable?",
    )

    state.add_utterance("candidate", "Yes.")

    assert not is_contextual_withdrawal(state)


def test_declined_withdrawal():
    state = make_state()

    state.add_utterance(
        "interviewer",
        "Do you want to end the interview?",
    )

    state.add_utterance("candidate", "No.")

    assert not is_contextual_withdrawal(state)


def test_verified_withdrawal_ends_pending_question():
    state = make_state()

    toolbox = InterviewToolbox(
        state,
        KeywordResumeIndex([]),
    )

    phrase = "I want to exit the interview."

    state.add_utterance("candidate", phrase)

    result = toolbox.end_interview(
        reason="Candidate requested withdrawal",
        candidate_requested=True,
        quote=phrase,
    )

    assert result["ended"] is True
    assert result["reason"] == "candidate_requested"
    assert state.phase == "ended"

    assert state.answered_count() == 0
    assert state.skipped_count() == 0
    assert state.pending_count() == 1


def test_withdrawal_cannot_be_scored():
    state = make_state()

    toolbox = InterviewToolbox(
        state,
        KeywordResumeIndex([]),
    )

    phrase = "I want to exit the interview."

    state.add_utterance("candidate", phrase)

    result = toolbox.update_coverage(
        skill="Python",
        level="weak",
        vague=True,
        quote=phrase,
        demonstrated_depth=False,
    )

    assert not result.get("ok")
    assert state.answered_count() == 0
    assert not state.skills["Python"].evidence