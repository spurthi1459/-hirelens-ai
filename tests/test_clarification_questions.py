import pytest

from agent.interviewer import InterviewerAgent


@pytest.mark.parametrize(
    "text",
    [
        "Do you want to end the interview?",
        "Would you like to end the interview?",
        "Do you want to stop the interview?",
        "Would you like to stop the interview?",
        "Are you sure you want to end the interview?",
        "Would you prefer to stop here?",
        (
            "Could you please clarify whether you "
            "would like to continue with the interview, "
            "or if you would prefer to stop here?"
        ),
        "Would you like to continue the interview or stop here?",
    ],
)
def test_withdrawal_clarification_is_not_assessment(text):

    assert not InterviewerAgent._looks_like_question(text)


@pytest.mark.parametrize(
    "text",
    [
        "What is a Python generator?",
        "How does function calling work?",
        "Explain the difference between a list and a tuple.",
        "Describe how FAISS retrieves documents.",
        "Can you explain asynchronous programming?",
        "What happens when a generator stops?",
        "How would you stop a running Docker container?",
        "How would you end a database session?",
    ],
)
def test_technical_questions_remain_assessable(text):

    assert InterviewerAgent._looks_like_question(text)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Thank you.",
        "That is correct.",
        "Take your time.",
    ],
)
def test_acknowledgements_are_not_questions(text):

    assert not InterviewerAgent._looks_like_question(text)