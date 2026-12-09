"""Tests for assessment dimensions and difficulty limits."""

import pytest

from agent.dimensions import (
    ASSESSMENT_DIMENSIONS,
    DIMENSION_LABELS,
    DIMENSION_INSTRUCTIONS,
    ALLOWED_INTERVIEW_DIFFICULTIES,
    MAX_INTERVIEW_DIFFICULTY,
    GENERAL_QUESTION_INSTRUCTIONS,
    validate_dimension,
    validate_interview_difficulty,
    get_dimension_instructions,
)


# ==================================================
# ASSESSMENT DIMENSIONS
# ==================================================


@pytest.mark.parametrize(
    "dimension",
    ASSESSMENT_DIMENSIONS,
)
def test_valid_dimensions(dimension):

    assert validate_dimension(dimension) == dimension


def test_unspecified_dimension_is_supported():

    assert validate_dimension(
        "unspecified"
    ) == "unspecified"


@pytest.mark.parametrize(
    "dimension",
    [
        "",
        "unknown",
        "advanced",
        "easy",
        "moderate",
        "difficult",
        None,
        1,
        [],
        {},
    ],
)
def test_invalid_dimensions_are_rejected(dimension):

    with pytest.raises(
        ValueError,
        match="Invalid assessment dimension",
    ):

        validate_dimension(dimension)


def test_dimensions_have_unique_identifiers():

    assert len(ASSESSMENT_DIMENSIONS) == len(
        set(ASSESSMENT_DIMENSIONS)
    )


def test_all_dimensions_have_labels():

    assert set(DIMENSION_LABELS) == {
        *ASSESSMENT_DIMENSIONS,
        "unspecified",
    }


def test_all_dimensions_have_instructions():

    assert set(DIMENSION_INSTRUCTIONS) == set(
        DIMENSION_LABELS
    )

    assert all(
        instruction.strip()
        for instruction in DIMENSION_INSTRUCTIONS.values()
    )


def test_resume_claim_instructions_prevent_fabrication():

    instructions = DIMENSION_INSTRUCTIONS[
        "resume_claim"
    ].lower()

    assert "do not assume" in instructions
    assert "invent project details" in instructions


def test_difficulty_is_not_an_assessment_dimension():

    assert not {
        "easy",
        "moderate",
        "difficult",
    }.intersection(ASSESSMENT_DIMENSIONS)


# ==================================================
# DIFFICULTY VALIDATION
# ==================================================


def test_maximum_interview_difficulty_is_moderate():

    assert MAX_INTERVIEW_DIFFICULTY == 2

    assert ALLOWED_INTERVIEW_DIFFICULTIES == (1, 2)


@pytest.mark.parametrize(
    "difficulty",
    [1, 2],
)
def test_valid_interview_difficulties(difficulty):

    assert validate_interview_difficulty(
        difficulty
    ) == difficulty


@pytest.mark.parametrize(
    "difficulty",
    [
        0,
        3,
        4,
        -1,
        None,
        "1",
        "2",
        "easy",
        "moderate",
        True,
        False,
        1.0,
        2.0,
        [],
        {},
    ],
)
def test_invalid_interview_difficulties(difficulty):

    with pytest.raises(
        ValueError,
        match="Interview difficulty must be",
    ):

        validate_interview_difficulty(difficulty)


# ==================================================
# QUESTION INSTRUCTIONS
# ==================================================


def test_general_instructions_target_junior_engineers():

    instructions = GENERAL_QUESTION_INSTRUCTIONS.lower()

    assert "easy to moderate" in instructions

    assert "freshers and junior engineers" in instructions

    assert "simple, clear language" in instructions


def test_general_instructions_avoid_trick_questions():

    instructions = GENERAL_QUESTION_INSTRUCTIONS.lower()

    assert "trick questions" in instructions

    assert "senior-level system design" in instructions


@pytest.mark.parametrize(
    "dimension",
    [*ASSESSMENT_DIMENSIONS, "unspecified"],
)
def test_combined_dimension_instructions(dimension):

    instructions = get_dimension_instructions(
        dimension
    )

    assert GENERAL_QUESTION_INSTRUCTIONS in instructions

    assert DIMENSION_INSTRUCTIONS[
        dimension
    ] in instructions


def test_combined_instructions_reject_invalid_dimension():

    with pytest.raises(
        ValueError,
        match="Invalid assessment dimension",
    ):

        get_dimension_instructions("invalid")


def test_technical_depth_avoids_advanced_details():

    instructions = DIMENSION_INSTRUCTIONS[
        "technical_depth"
    ].lower()

    assert "basic mechanisms" in instructions

    assert "do not require advanced" in instructions


def test_practical_questions_are_realistic():

    instructions = DIMENSION_INSTRUCTIONS[
        "practical"
    ].lower()

    assert "simple" in instructions

    assert "realistic" in instructions


def test_resume_questions_target_candidate_contribution():

    instructions = DIMENSION_INSTRUCTIONS[
        "resume_claim"
    ].lower()

    assert "candidate's contribution" in instructions

    assert "junior engineer" in instructions