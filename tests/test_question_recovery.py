import pytest

from agent.question_recovery import (
    is_complete_question,
    build_recovery_question,
    normalize_question,
)


@pytest.mark.parametrize(
    "text",
    [
        "What is Python?",
        "What is FastAPI?",
        "What is retrieval-augmented generation?",
        "Explain the purpose of a Python generator.",
        "How would you handle a failed tool call?",
        "Thank you. What is Docker?",
        "Can you explain how FAISS works?",
    ],
)
def test_complete_questions(text):

    assert is_complete_question(text)


@pytest.mark.parametrize(
    "text",
    [
        "",
        " ",
        "What",
        "What is",
        "Thank you. What is retrieval-augmented",
        "How would you handle a situation where",
        "What happens when the",
        "Can you explain how...",
        "What is the purpose of",
        "How would you handle a failed tool call,",
        "How would you handle a failed tool call—",
        "Can you explain the?",
    ],
)
def test_incomplete_questions(text):

    assert not is_complete_question(text)


def test_interrupted_complete_question():

    assert not is_complete_question(
        "What is a Python generator?",
        interrupted=True,
    )


@pytest.mark.parametrize(
    "skill",
    [
        "Python",
        "LLM tool calling",
        "RAG / retrieval",
        "FastAPI",
        "Docker",
        "SQL",
        "Machine Learning",
        "React",
    ],
)
@pytest.mark.parametrize(
    "difficulty",
    [1, 2],
)
def test_fallback_questions(skill, difficulty):

    question = build_recovery_question(
        skill,
        difficulty,
    )

    assert question.endswith("?")

    assert is_complete_question(question)


def test_fallback_avoids_previous_question():

    first = build_recovery_question(
        "Python",
        1,
    )

    second = build_recovery_question(
        "Python",
        1,
        previous_questions=[first],
    )

    assert first != second


def test_fallback_avoids_case_and_punctuation_duplicate():

    first = build_recovery_question(
        "Python",
        1,
    )

    second = build_recovery_question(
        "Python",
        1,
        previous_questions=[
            first.upper().rstrip("?")
        ],
    )

    assert normalize_question(first) != (
        normalize_question(second)
    )


@pytest.mark.parametrize(
    "difficulty",
    [0, 3, -1, True, "2", None],
)
def test_invalid_difficulty(difficulty):

    with pytest.raises(ValueError):

        build_recovery_question(
            "Python",
            difficulty,
        )


@pytest.mark.parametrize(
    "skill",
    ["", " ", None, 123],
)
def test_invalid_skill(skill):

    with pytest.raises(ValueError):

        build_recovery_question(
            skill,
            1,
        )

@pytest.mark.parametrize(
    "text",
    [
        "What is FastAPI used for?",
        "Which database have you worked with?",
        "Where does the data come from?",
        "What does the API connect to?",
        "What is this container made of?",
        "Which format is the data converted into?",
    ],
)
def test_valid_questions_ending_with_prepositions(text):

    assert is_complete_question(text)
