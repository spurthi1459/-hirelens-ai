"""Tests for deterministic interview openings."""

import pytest

from agent.opening import (
    build_opening_question,
    build_opening_message,
)


@pytest.mark.parametrize(
    "skill",
    [
        "LLM tool calling",
        "Python",
        "FastAPI",
        "RAG / retrieval",
        "RAG",
        "Docker",
        "SQL",
        "Machine Learning",
        "REST API",
        "MCP",
    ],
)
def test_known_skill_question(skill):

    question = build_opening_question(skill)

    assert isinstance(question, str)
    assert question.endswith("?")
    assert question.count("?") == 1
    assert len(question) > 10


def test_llm_tool_calling_question():

    assert build_opening_question(
        "LLM tool calling"
    ) == (
        "What is tool calling in a large language model?"
    )


def test_case_insensitive_skill():

    assert (
        build_opening_question("PYTHON")
        == build_opening_question("python")
    )


def test_skill_whitespace():

    assert (
        build_opening_question("  Python  ")
        == build_opening_question("Python")
    )


def test_multiple_spaces():

    assert (
        build_opening_question("LLM   tool calling")
        == build_opening_question("LLM tool calling")
    )


def test_unknown_skill_fallback():

    question = build_opening_question(
        "Kubernetes"
    )

    assert question == (
        "Can you explain the fundamentals "
        "of Kubernetes?"
    )


@pytest.mark.parametrize(
    "skill",
    ["", " ", "\t"],
)
def test_empty_skill_rejected(skill):

    with pytest.raises(
        ValueError,
        match="Opening skill cannot be empty",
    ):

        build_opening_question(skill)


def test_opening_contains_greeting():

    message = build_opening_message("Python")

    assert message.startswith("Hello")
    assert "practice interview" in message


def test_opening_contains_duration():

    message = build_opening_message("Python")

    assert "fifteen minutes" in message


def test_opening_contains_selected_question():

    message = build_opening_message("Python")

    question = build_opening_question("Python")

    assert message.endswith(question)


def test_opening_contains_exactly_one_question():

    message = build_opening_message(
        "LLM tool calling"
    )

    assert message.count("?") == 1


def test_opening_is_deterministic():

    first = build_opening_message("FastAPI")
    second = build_opening_message("FastAPI")

    assert first == second