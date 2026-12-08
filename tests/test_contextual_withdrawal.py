from types import SimpleNamespace

import pytest

from agent.tools import is_contextual_withdrawal


class FakeState:

    def __init__(self, messages):

        self.utterances = [
            SimpleNamespace(
                speaker=speaker,
                text=text,
            )
            for speaker, text in messages
        ]

    def latest_candidate_utterance(self):

        for utterance in reversed(self.utterances):

            if utterance.speaker == "candidate":
                return utterance

        return None


@pytest.mark.parametrize(
    "response",
    [
        "Yes.",
        "Yes please.",
        "Stop here.",
        "Please stop.",
        "Stop.",
        "End it.",
    ],
)
def test_confirmed_withdrawal(response):

    state = FakeState([
        (
            "interviewer",
            "Do you want to end the interview?",
        ),
        ("candidate", response),
    ])

    assert is_contextual_withdrawal(state)


def test_original_live_interview_failure():

    state = FakeState([
        (
            "candidate",
            "Finish the interview.",
        ),
        (
            "interviewer",
            "Could you please clarify whether you "
            "would like to continue with the interview, "
            "or if you would prefer to stop here?",
        ),
        (
            "candidate",
            "Stop here.",
        ),
    ])

    assert is_contextual_withdrawal(state)


def test_explicit_withdrawal_without_context():

    state = FakeState([
        ("candidate", "Finish the interview."),
    ])

    assert is_contextual_withdrawal(state)


@pytest.mark.parametrize(
    "response",
    [
        "Yes.",
        "Stop here.",
        "Please stop.",
        "No.",
        "I don't want to end the interview.",
    ],
)
def test_technical_context_does_not_terminate(response):

    state = FakeState([
        (
            "interviewer",
            "Does Python support generators?",
        ),
        ("candidate", response),
    ])

    assert not is_contextual_withdrawal(state)


def test_ambiguous_yes_to_multiple_options():

    state = FakeState([
        (
            "interviewer",
            "Would you like to continue the interview "
            "or stop here?",
        ),
        ("candidate", "Yes."),
    ])

    assert not is_contextual_withdrawal(state)


def test_old_confirmation_cannot_be_reused():

    state = FakeState([
        (
            "interviewer",
            "Do you want to end the interview?",
        ),
        ("candidate", "No."),
        (
            "interviewer",
            "Does Python support decorators?",
        ),
        ("candidate", "Yes."),
    ])

    assert not is_contextual_withdrawal(state)


def test_empty_transcript():

    assert not is_contextual_withdrawal(
        FakeState([])
    )


def test_no_candidate_message():

    state = FakeState([
        (
            "interviewer",
            "Do you want to end the interview?",
        ),
    ])

    assert not is_contextual_withdrawal(state)


def test_candidate_cannot_supply_confirmation_prompt():

    state = FakeState([
        (
            "candidate",
            "Do you want to end the interview?",
        ),
        ("candidate", "Yes."),
    ])

    assert not is_contextual_withdrawal(state)
    