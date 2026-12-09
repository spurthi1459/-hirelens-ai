"""Deterministic assessment dimension selection."""

from agent.dimensions import AssessmentDimension
from agent.dimensions import validate_interview_difficulty
from agent.state import InterviewState


MODERATE_DIMENSIONS = (
    "practical",
    "problem_solving",
    "technical_depth",
)


def select_dimension(
    state: InterviewState,
    skill: str,
    difficulty: int,
    mode: str = "new",
) -> AssessmentDimension:
    """Select a suitable assessment dimension."""

    if skill not in state.skills:
        raise KeyError(f"Unknown skill: {skill!r}")

    validate_interview_difficulty(difficulty)

    if mode not in ("new", "follow_up", "harder"):
        raise ValueError(
            f"Invalid question mode: {mode!r}"
        )

    previous_questions = [
        question
        for question in state.question_history
        if question.skill == skill
    ]

    # Clarification should stay focused on the
    # dimension of the previous question.
    if mode == "follow_up" and previous_questions:
        previous = previous_questions[-1]

        if previous.dimension != "unspecified":
            return previous.dimension

    # Easy questions assess basic understanding.
    if difficulty == 1:
        return "foundational"

    # Avoid repeating dimensions already attempted
    # for this skill.
    used_dimensions = {
        question.dimension
        for question in previous_questions
    }

    # Balance moderate assessment dimensions
    # across the entire interview.
    dimension_counts = {
        dimension: sum(
            question.dimension == dimension
            for question in state.question_history
        )
        for dimension in MODERATE_DIMENSIONS
    }

    available_dimensions = [
        dimension
        for dimension in MODERATE_DIMENSIONS
        if dimension not in used_dimensions
    ]

    if not available_dimensions:
        available_dimensions = list(
            MODERATE_DIMENSIONS
        )

    selected = min(
        available_dimensions,
        key=lambda dimension: (
            dimension_counts[dimension],
            MODERATE_DIMENSIONS.index(dimension),
        ),
    )

    return selected