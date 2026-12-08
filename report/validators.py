"""Validate LLM-generated assessments against interview evidence."""

from __future__ import annotations

from report.models import CriterionResult

from report.rubric import (
    CRITERIA,
    is_valid_score,
)

from report.transcript import (
    Transcript,
)


def invalid_result(
    skill: str,
    criterion: str,
    error: str,
) -> CriterionResult:
    """Return an invalid assessment without retaining its score."""

    return CriterionResult(
        skill=skill,
        criterion=criterion,
        status="unscored",
        error=error,
    )


def validate_criterion(
    raw: object,
    skill: str,
    criterion: str,
    transcript: Transcript,
) -> CriterionResult:
    """Validate one criterion independently."""

    def reject(error: str) -> CriterionResult:
        return invalid_result(
            skill,
            criterion,
            error,
        )

    if skill not in transcript.skills:
        return reject("Unknown skill.")

    if criterion not in CRITERIA:
        return reject("Unknown criterion.")

    if not isinstance(raw, dict):
        return reject(
            "Assessment must be a JSON object."
        )

    status = raw.get("status")

    justification = raw.get("justification")

    if (
        not isinstance(justification, str)
        or not justification.strip()
    ):
        return reject(
            "A non-empty justification is required."
        )

    justification = justification.strip()

    if len(justification) > 1500:
        return reject(
            "Justification is too long."
        )

    if status == "not_assessed":

        if any(
            raw.get(field) is not None
            for field in (
                "score",
                "quote",
                "turn",
                "question_number",
                "difficulty",
            )
        ):
            return reject(
                "Not-assessed criteria must not "
                "contain scores or evidence references."
            )

        return CriterionResult(
            skill=skill,
            criterion=criterion,
            status="not_assessed",
            justification=justification,
        )

    if status != "scored":
        return reject(
            "Status must be scored or not_assessed."
        )

    score = raw.get("score")

    if not is_valid_score(score):
        return reject(
            "Score must be an integer from 0 to 4."
        )

    quote = raw.get("quote")

    if (
        not isinstance(quote, str)
        or not quote.strip()
    ):
        return reject(
            "A non-empty candidate quote is required."
        )

    quote = quote.strip()

    turn = raw.get("turn")

    if type(turn) is not int or turn < 1:
        return reject(
            "Candidate turn must be a positive integer."
        )

    question_number = raw.get(
        "question_number"
    )

    if (
        type(question_number) is not int
        or question_number < 1
    ):
        return reject(
            "Question number must be a positive integer."
        )

    evidence = transcript.evidence_for_skill(
        skill
    )

    matches = [
        item
        for item in evidence
        if (
            item.turn == turn
            and item.question_number == question_number
        )
    ]

    if not matches:
        return reject(
            "No eligible candidate evidence exists "
            "for this skill, question and turn."
        )

    # Require an exact substring rather than
    # allowing the model to paraphrase a quote.
    matches = [
        item
        for item in matches
        if quote in item.text
    ]

    if not matches:
        return reject(
            "Quote is not an exact substring of "
            "the referenced candidate answer."
        )

    evidence_item = matches[0]

    if not any(
        character.isalnum()
        for character in quote
    ):
        return reject(
            "Quote must contain meaningful text."
        )

    if "difficulty" in raw:

        difficulty = raw["difficulty"]

        if (
            type(difficulty) is not int
            or difficulty != evidence_item.difficulty
        ):
            return reject(
                "Question difficulty does not match "
                "the transcript."
            )

    return CriterionResult(
        skill=skill,
        criterion=criterion,
        status="scored",
        score=score,
        justification=justification,
        quote=quote,
        turn=turn,
        question_number=question_number,
        difficulty=evidence_item.difficulty,
    )