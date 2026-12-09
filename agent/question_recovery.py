"""Question delivery validation and deterministic recovery."""

from __future__ import annotations

import re


MAX_RECOVERY_ATTEMPTS = 1


FOUNDATIONAL_QUESTIONS = {
    "python": (
        "What is the difference between a list and a tuple in Python?"
    ),
    "llm tool calling": (
        "What is tool calling in a large language model?"
    ),
    "rag / retrieval": (
        "What is retrieval-augmented generation?"
    ),
    "fastapi": (
        "What is FastAPI used for?"
    ),
    "docker": (
        "What is the purpose of a Docker container?"
    ),
}


MODERATE_QUESTIONS = {
    "python": (
        "How would you process a large file in Python "
        "without loading the entire file into memory?"
    ),
    "llm tool calling": (
        "How would you handle a failed tool call in an AI agent?"
    ),
    "rag / retrieval": (
        "How would you troubleshoot a RAG system "
        "that retrieves irrelevant documents?"
    ),
    "fastapi": (
        "How would you handle invalid request data "
        "in a FastAPI endpoint?"
    ),
    "docker": (
        "How would you troubleshoot a Docker container "
        "that fails to start?"
    ),
}


INCOMPLETE_ENDINGS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "of",
    "to",
    "for",
    "with",
    "from",
    "into",
    "when",
    "where",
    "which",
    "because",
    "that",
    "your",
    "how",
    "what",
    "is",
    "are",
    "would",
    "could",
    "should",
}


def is_complete_question(
    text: str,
    interrupted: bool = False,
) -> bool:
    """Conservatively reject obvious question fragments."""

    if interrupted:
        return False

    if not isinstance(text, str):
        return False

    text = text.strip()

    if not text:
        return False

    if text.endswith(("...", "…", "-", "—", ",")):
        return False

    words = re.findall(
        r"\b[\w-]+\b",
        text.casefold(),
    )

    if len(words) < 3:
        return False

    allowed_question_endings = {
        "for",
        "with",
        "from",
        "to",
        "into",
        "of",
    }

    if words[-1] in INCOMPLETE_ENDINGS:
        if not (
            text.endswith("?")
            and words[-1] in allowed_question_endings
        ):
            return False

    # Require a completed interrogative or imperative.
    if not text.endswith(("?", ".")):
        return False

    return True


def normalize_question(text: str) -> str:

    return " ".join(
        re.findall(
            r"\w+",
            text.casefold(),
        )
    )


def build_recovery_question(
    skill: str,
    difficulty: int,
    previous_questions=(),
) -> str:
    """Generate a complete question for the selected skill."""

    if not isinstance(skill, str) or not skill.strip():
        raise ValueError("A valid skill is required.")

    if type(difficulty) is not int or difficulty not in (1, 2):
        raise ValueError("Difficulty must be 1 or 2.")

    skill = " ".join(skill.split())

    normalized_skill = skill.casefold()

    if difficulty == 1:

        candidates = [
            FOUNDATIONAL_QUESTIONS.get(
                normalized_skill
            ),
            f"What is the main purpose of {skill}?",
            (
                f"Can you explain one fundamental "
                f"concept in {skill}?"
            ),
        ]

    else:

        candidates = [
            MODERATE_QUESTIONS.get(
                normalized_skill
            ),
            (
                f"Can you describe a practical situation "
                f"where you would use {skill}?"
            ),
            (
                f"How would you troubleshoot a common "
                f"problem involving {skill}?"
            ),
        ]

    previous = {
        normalize_question(text)
        for text in previous_questions
        if isinstance(text, str)
    }

    for question in candidates:

        if not question:
            continue

        if normalize_question(question) not in previous:
            return question

    return (
        f"Can you explain another example of "
        f"using {skill}?"
    )