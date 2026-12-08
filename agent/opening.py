"""Deterministic opening questions for voice interviews."""

from __future__ import annotations


FOUNDATIONAL_QUESTIONS = {
    "llm tool calling": (
        "What is tool calling in a large language model?"
    ),
    "python": (
        "What is the difference between a list "
        "and a tuple in Python?"
    ),
    "fastapi": (
        "What is FastAPI, and what is it used for?"
    ),
    "rag / retrieval": (
        "What is retrieval augmented generation?"
    ),
    "rag": (
        "What is retrieval augmented generation?"
    ),
    "docker": (
        "What is Docker, and why do developers use it?"
    ),
    "sql": (
        "What is the difference between an inner join "
        "and a left join in SQL?"
    ),
    "machine learning": (
        "What is the difference between supervised "
        "and unsupervised learning?"
    ),
    "rest api": (
        "What is a REST API?"
    ),
    "mcp": (
        "What is the Model Context Protocol?"
    ),
}


def build_opening_question(skill: str) -> str:
    """Return a foundational question for the selected skill."""

    skill = skill.strip()

    if not skill:
        raise ValueError("Opening skill cannot be empty.")

    normalized = " ".join(
        skill.casefold().split()
    )

    return FOUNDATIONAL_QUESTIONS.get(
        normalized,
        f"Can you explain the fundamentals of {skill}?",
    )


def build_opening_message(skill: str) -> str:
    """Build a greeting containing exactly one question."""

    question = build_opening_question(skill)

    return (
        "Hello, welcome to your practice interview. "
        "We will spend up to fifteen minutes "
        "assessing your technical skills. "
        "Take your time when answering. "
        "Let's begin. "
        f"{question}"
    )