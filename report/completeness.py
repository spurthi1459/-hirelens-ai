"""Deterministic assessment completeness calculations."""

from __future__ import annotations

from report.models import Evaluation
from report.transcript import Transcript


COMPLETENESS_VERSION = "1.0.0"

REQUIRED_PRIORITIES = ("must", "should")

APPLIED_DIMENSIONS = (
    "practical",
    "problem_solving",
    "resume_claim",
)


def build_completeness(
    transcript: Transcript,
    evaluation: Evaluation,
) -> dict:
    """Describe assessment breadth independently of scores."""

    required_skills = [
        skill
        for skill, info in transcript.skills.items()
        if info.get("priority") in REQUIRED_PRIORITIES
    ]

    skill_details = {}

    for skill in transcript.skills:

        evidence = transcript.evidence_for_skill(skill)

        answered_numbers = {
            item.question_number
            for item in evidence
        }

        answered_questions = [
            question
            for question in transcript.questions
            if (
                question.skill == skill
                and question.number in answered_numbers
            )
        ]

        criteria = evaluation.results.get(skill, {})

        scored_results = [
            result
            for result in criteria.values()
            if result.scored
        ]

        scored_question_numbers = {
            result.question_number
            for result in scored_results
        }

        scored_questions = [
            question
            for question in answered_questions
            if question.number in scored_question_numbers
        ]

        foundational = any(
            question.difficulty == 1
            for question in scored_questions
        )

        moderate = any(
            question.difficulty == 2
            for question in scored_questions
        )

        dimensions = sorted({
            question.dimension
            for question in answered_questions
            if question.dimension != "unspecified"
        })

        practical_result = criteria.get(
            "practical_application"
        )

        practical_scored = bool(
            practical_result
            and practical_result.scored
        )

        applied_evidence = bool(
            practical_scored
            and any(
                question.number
                == practical_result.question_number
                and question.dimension in APPLIED_DIMENSIONS
                and question.difficulty == 2
                for question in scored_questions
            )
        )

        resume_claim_ids = sorted({
            question.resume_claim_id
            for question in answered_questions
            if (
                question.dimension == "resume_claim"
                and question.resume_claim_id
            )
        })

        broader_coverage = (
            foundational
            and moderate
            and applied_evidence
        )

        skill_details[skill] = {
            "answered_questions": len(answered_questions),
            "scored_criteria": len(scored_results),
            "foundational_evidence": foundational,
            "moderate_evidence": moderate,
            "practical_application_scored": practical_scored,
            "applied_evidence": applied_evidence,
            "dimensions_assessed": dimensions,
            "resume_claims_discussed": resume_claim_ids,
            "broader_coverage": broader_coverage,
        }

    missing_required = [
        skill
        for skill in required_skills
        if not skill_details[skill]["scored_criteria"]
    ]

    missing_foundational = [
        skill
        for skill in required_skills
        if not skill_details[skill]["foundational_evidence"]
    ]

    missing_moderate = [
        skill
        for skill in required_skills
        if not skill_details[skill]["moderate_evidence"]
    ]

    missing_applied = [
        skill
        for skill in required_skills
        if not skill_details[skill]["applied_evidence"]
    ]

    broader_required = [
        skill
        for skill in required_skills
        if skill_details[skill]["broader_coverage"]
    ]

    target_skills = required_skills or list(
        transcript.skills
    )

    any_moderate = any(
        skill_details[skill]["moderate_evidence"]
        for skill in target_skills
    )

    all_broader = bool(target_skills) and all(
        skill_details[skill]["broader_coverage"]
        for skill in target_skills
    )

    if evaluation.scored_count == 0:

        status = "insufficient_evidence"

        description = (
            "No validated numerical assessment "
            "scores are available."
        )

    elif not any_moderate:

        status = "limited"

        description = (
            "Scored evidence is available, but moderate "
            "assessment evidence is insufficient."
        )

    elif (
        all_broader
        and evaluation.unscored_count == 0
    ):

        status = "broader_coverage"

        description = (
            "Target skills have foundational, moderate "
            "and applied assessment evidence. This does "
            "not establish complete candidate proficiency."
        )

    else:

        status = "partial"

        description = (
            "Some moderate assessment evidence is "
            "available, but assessment coverage or "
            "evaluation completeness remains limited."
        )

    return {
        "version": COMPLETENESS_VERSION,
        "status": status,
        "description": description,
        "overall_proficiency_established": False,
        "required_skills": len(required_skills),
        "broader_required_skills": len(broader_required),
        "missing_required_skills": missing_required,
        "missing_foundational_skills": missing_foundational,
        "missing_moderate_skills": missing_moderate,
        "missing_applied_skills": missing_applied,
        "skills": skill_details,
    }