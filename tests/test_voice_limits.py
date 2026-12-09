"""Voice interview configuration tests."""

from agent.opening import build_opening_message
from agent.prompts import build_instructions


def test_demo_opening():

    message = build_opening_message(
        "Python",
        max_minutes=5,
    )

    assert "five minutes" in message
    assert "fifteen minutes" not in message
    assert message.count("?") == 1


def test_owner_opening():

    message = build_opening_message(
        "Python",
        max_minutes=15,
    )

    assert "fifteen minutes" in message
    assert message.count("?") == 1


def test_reduced_duration_opening():

    message = build_opening_message(
        "Python",
        max_minutes=3,
    )

    assert "three minutes" in message


def test_demo_instructions():

    instructions = build_instructions(
        "AI Engineer",
        {"Python": "must"},
        max_minutes=5,
        max_questions=6,
    )

    assert "Maximum 6 assessment questions." in instructions
    assert "Maximum 5 minutes of assessment." in instructions

    assert "Maximum 12 assessment questions." not in instructions
    assert "Maximum 15 minutes of assessment." not in instructions

    assert "Never introduce assessment question 7." in instructions
    assert "Allow the candidate to answer question 6" in instructions
    assert "explicitly skip question 6" in instructions
    assert "lasting up to 5 minutes." in instructions


def test_owner_instructions():

    instructions = build_instructions(
        "AI Engineer",
        {"Python": "must"},
    )

    assert "Maximum 12 assessment questions." in instructions
    assert "Maximum 15 minutes of assessment." in instructions
    assert "Never introduce a thirteenth" in instructions
    assert "Allow the candidate to answer question 12" in instructions


def test_reduced_budget_instructions():

    instructions = build_instructions(
        "AI Engineer",
        {"Python": "must"},
        max_minutes=3,
        max_questions=4,
    )

    assert "Maximum 4 assessment questions." in instructions
    assert "Maximum 3 minutes of assessment." in instructions
    assert "Never introduce assessment question 5." in instructions
    assert "Allow the candidate to answer question 4" in instructions
