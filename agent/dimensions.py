"""Assessment dimensions independent of question difficulty."""

from typing import Literal


AssessmentDimension = Literal[
    "unspecified",
    "foundational",
    "technical_depth",
    "practical",
    "problem_solving",
    "resume_claim",
]


ASSESSMENT_DIMENSIONS = (
    "foundational",
    "technical_depth",
    "practical",
    "problem_solving",
    "resume_claim",
)


DIMENSION_LABELS = {
    "unspecified": "Unspecified",
    "foundational": "Foundational knowledge",
    "technical_depth": "Technical depth",
    "practical": "Practical application",
    "problem_solving": "Problem-solving",
    "resume_claim": "Resume claim examination",
}


# Difficulty 3 remains supported in historical records,
# but new interviews should use only difficulty 1 and 2.

ALLOWED_INTERVIEW_DIFFICULTIES = (1, 2)

MAX_INTERVIEW_DIFFICULTY = 2


GENERAL_QUESTION_INSTRUCTIONS = (
    "Ask easy to moderate questions suitable for "
    "freshers and junior engineers. "
    "Use simple, clear language. "
    "Avoid advanced algorithms, senior-level system design, "
    "obscure technical details and trick questions. "
    "Ask exactly one question at a time. "
    "Assess understanding rather than memorization."
)


DIMENSION_INSTRUCTIONS = {
    "unspecified": (
        "Ask a relevant easy or moderate technical question."
    ),

    "foundational": (
        "Assess basic concepts, purpose and understanding. "
        "Ask simple definitions, differences or use cases."
    ),

    "technical_depth": (
        "Assess how a familiar concept works and why it is used. "
        "Ask about basic mechanisms, advantages or limitations. "
        "Do not require advanced internal implementation details."
    ),

    "practical": (
        "Ask how the candidate would implement a simple "
        "and realistic technical solution. "
        "Focus on commonly used tools, libraries and workflows."
    ),

    "problem_solving": (
        "Present a realistic beginner or intermediate "
        "technical problem. "
        "Assess the candidate's basic troubleshooting approach. "
        "Avoid complex or unnecessarily ambiguous scenarios."
    ),

    "resume_claim": (
        "Examine a relevant resume claim using supplied "
        "resume context. "
        "Ask about the candidate's contribution, implementation "
        "approach, tools used or challenges faced. "
        "Keep the question appropriate for a junior engineer. "
        "Do not assume the claim is true "
        "or invent project details."
    ),
}


def validate_dimension(
    dimension: str,
) -> AssessmentDimension:
    """Reject unknown assessment dimensions."""

    if (
        not isinstance(dimension, str)
        or dimension not in DIMENSION_LABELS
    ):
        raise ValueError(
            f"Invalid assessment dimension: {dimension!r}"
        )

    return dimension


def validate_interview_difficulty(
    difficulty: int,
) -> int:
    """Allow only easy and moderate new questions."""

    if (
        type(difficulty) is not int
        or difficulty not in ALLOWED_INTERVIEW_DIFFICULTIES
    ):
        raise ValueError(
            "Interview difficulty must be 1 (easy) "
            "or 2 (moderate)."
        )

    return difficulty


def get_dimension_instructions(
    dimension: str,
) -> str:
    """Return general and dimension-specific instructions."""

    validated = validate_dimension(dimension)

    return (
        f"{GENERAL_QUESTION_INSTRUCTIONS}\n\n"
        f"{DIMENSION_INSTRUCTIONS[validated]}"
    )