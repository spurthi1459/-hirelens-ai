import pytest

from agent.tools import is_withdrawal_request


@pytest.mark.parametrize(
    "phrase",
    [
        "Finish the interview.",
        "Please finish the interview.",
        "End the interview.",
        "Stop the interview.",
        "I want to finish the interview.",
        "I would like to stop the interview.",
        "Can we finish the interview?",
        "I want to end the session.",
        "Please end the session.",
        "I want to stop the session.",
        "End the session.",
        "Stop the session.",
        "I want to end the interview.",
    ],
)
def test_explicit_withdrawal(phrase):
    assert is_withdrawal_request(phrase)


@pytest.mark.parametrize(
    "phrase",
    [
        "A decorator wraps another function.",
        "How do I stop a Python thread?",
        "I don't want to end the interview.",
        "The application should end the session.",
        "Stop iteration is an exception.",
        "Please skip the question.",
    ],
)
def test_technical_or_nonwithdrawal_message(phrase):
    assert not is_withdrawal_request(phrase)