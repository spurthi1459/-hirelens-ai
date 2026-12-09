import pytest

from report.completeness import build_completeness
from report.generator import build_report
from report.evaluator import build_prompt

from report.models import (
    CriterionResult,
    Evaluation,
)

from report.rubric import CRITERIA
from report.transcript import parse_transcript


def make_case(
    foundational=True,
    moderate=False,
    practical_scored=False,
    dimension="practical",
    include_should=False,
    include_nice=False,
    no_scores=False,
    claim_id=None,
    evaluation_failure=False,
):

    raw = {
        "interview_id": "completeness-test",
        "skills": {
            "Python": {
                "priority": "must",
                "evidence": [],
            }
        },
        "question_history": [],
        "utterances": [],
    }

    if include_should:
        raw["skills"]["FastAPI"] = {
            "priority": "should",
            "evidence": [],
        }

    if include_nice:
        raw["skills"]["Docker"] = {
            "priority": "nice",
            "evidence": [],
        }

    def add_question(difficulty, assessment_dimension):

        number = len(raw["question_history"]) + 1

        answer = (
            f"Technical answer for question {number}."
        )

        raw["question_history"].append({
            "number": number,
            "skill": "Python",
            "difficulty": difficulty,
            "dimension": assessment_dimension,
            "resume_claim_id": (
                claim_id
                if assessment_dimension == "resume_claim"
                else None
            ),
            "text": f"Technical question {number}?",
            "turn": number - 1,
        })

        raw["utterances"].append({
            "turn": number,
            "speaker": "candidate",
            "text": answer,
        })

        raw["skills"]["Python"]["evidence"].append({
            "turn": number,
            "quote": answer,
        })

        return number

    foundational_number = (
        add_question(1, "foundational")
        if foundational
        else None
    )

    moderate_number = (
        add_question(2, dimension)
        if moderate
        else None
    )

    transcript = parse_transcript(raw)

    results = {}

    for skill in raw["skills"]:

        results[skill] = {
            criterion: CriterionResult(
                skill=skill,
                criterion=criterion,
                status="not_assessed",
                justification="Not assessed.",
            )
            for criterion in CRITERIA
        }

    def add_score(criterion, question_number):

        if question_number is None:
            return

        evidence = next(
            item
            for item in transcript.evidence
            if item.question_number == question_number
        )

        results["Python"][criterion] = CriterionResult(
            skill="Python",
            criterion=criterion,
            status="scored",
            score=4,
            justification="Demonstrated understanding.",
            quote=evidence.text,
            turn=evidence.turn,
            question_number=evidence.question_number,
            difficulty=evidence.difficulty,
        )

    if not no_scores:

        add_score(
            "correctness",
            foundational_number or moderate_number,
        )

        add_score(
            "depth",
            moderate_number,
        )

        if practical_scored:

            add_score(
                "practical_application",
                moderate_number or foundational_number,
            )

    if evaluation_failure:

        results["Python"]["relevance"] = CriterionResult(
            skill="Python",
            criterion="relevance",
            status="unscored",
            error="Validation failed.",
        )

    evaluation = Evaluation(
        interview_id=transcript.interview_id,
        results=results,
    )

    return transcript, evaluation


def completeness(**kwargs):

    transcript, evaluation = make_case(**kwargs)

    return build_completeness(
        transcript,
        evaluation,
    )


def test_no_scores():

    result = completeness(no_scores=True)

    assert result["status"] == "insufficient_evidence"


def test_foundational_only():

    result = completeness()

    assert result["status"] == "limited"
    assert result["missing_moderate_skills"] == ["Python"]


def test_moderate_without_practical():

    result = completeness(moderate=True)

    assert result["status"] == "partial"
    assert result["missing_applied_skills"] == ["Python"]


@pytest.mark.parametrize(
    "dimension",
    [
        "practical",
        "problem_solving",
        "resume_claim",
    ],
)
def test_broader_coverage(dimension):

    result = completeness(
        moderate=True,
        practical_scored=True,
        dimension=dimension,
    )

    assert result["status"] == "broader_coverage"
    assert result["broader_required_skills"] == 1
    assert result["overall_proficiency_established"] is False


def test_required_should_skill_missing():

    result = completeness(
        moderate=True,
        practical_scored=True,
        include_should=True,
    )

    assert result["status"] == "partial"
    assert result["required_skills"] == 2
    assert result["missing_required_skills"] == ["FastAPI"]


def test_optional_skill_does_not_block():

    result = completeness(
        moderate=True,
        practical_scored=True,
        include_nice=True,
    )

    assert result["status"] == "broader_coverage"
    assert result["required_skills"] == 1


def test_foundational_practical_score_not_enough():

    result = completeness(
        practical_scored=True,
    )

    assert result["status"] == "limited"

    assert (
        result["skills"]["Python"]["applied_evidence"]
        is False
    )


def test_technical_depth_not_automatically_applied():

    result = completeness(
        moderate=True,
        practical_scored=True,
        dimension="technical_depth",
    )

    assert result["status"] == "partial"

    assert (
        result["skills"]["Python"]["applied_evidence"]
        is False
    )


def test_moderate_without_foundational():

    result = completeness(
        foundational=False,
        moderate=True,
        practical_scored=True,
    )

    assert result["status"] == "partial"
    assert result["missing_foundational_skills"] == ["Python"]


def test_resume_claim_discussion():

    result = completeness(
        moderate=True,
        practical_scored=True,
        dimension="resume_claim",
        claim_id="c27",
    )

    assert (
        result["skills"]["Python"]["resume_claims_discussed"]
        == ["c27"]
    )


def test_validation_failure_blocks_broader_coverage():

    result = completeness(
        moderate=True,
        practical_scored=True,
        evaluation_failure=True,
    )

    assert result["status"] == "partial"


def test_legacy_dimension_is_conservative():

    result = completeness(
        moderate=True,
        practical_scored=True,
        dimension="unspecified",
    )

    assert result["status"] == "partial"


def test_report_preserves_observed_score():

    transcript, evaluation = make_case(
        include_should=True,
    )

    report = build_report(
        transcript,
        evaluation,
    )

    assert report["summary"]["overall_score"] == 4.0

    assert report["completeness"]["status"] == "limited"

    assert report["coverage"]["required_skills"] == 2

    assert report["technical_gaps"] == []


def test_report_contains_skill_coverage():

    transcript, evaluation = make_case(
        moderate=True,
        practical_scored=True,
    )

    report = build_report(
        transcript,
        evaluation,
    )

    coverage = report["skills"]["Python"][
        "assessment_coverage"
    ]

    assert coverage["foundational_evidence"]
    assert coverage["moderate_evidence"]
    assert coverage["applied_evidence"]


def test_evaluator_transcription_safeguards():

    transcript, _ = make_case()

    prompt = build_prompt(
        transcript,
        [("Python", "correctness")],
    )

    assert "speech recognition" in prompt
    assert "Never silently rewrite" in prompt
    assert "transcription uncertainty" in prompt
    assert "unverified candidate-provided" in prompt