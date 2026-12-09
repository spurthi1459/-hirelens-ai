"""Generate structured reports from validated interview assessments."""

from __future__ import annotations

import json
import re

from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from report.models import (
    Evaluation,
    REPORT_SCHEMA_VERSION,
)

from report.rubric import (
    CRITERIA,
    RUBRIC_VERSION,
    band_for,
)

from report.transcript import Transcript

from report.completeness import (
    REQUIRED_PRIORITIES,
    build_completeness,
)


DISCLAIMER = (
    "AI-assisted decision support based on a limited "
    "technical interview. Scores reflect assessed topics "
    "only. Unassessed skills must not be interpreted as "
    "weaknesses. Human review is required."
)


def average(values: list) -> float | None:
    """Calculate an average without treating missing scores as zero."""

    if not values:
        return None

    return round(mean(values), 2)


def percentage(
    numerator: int,
    denominator: int,
) -> float | None:

    if denominator == 0:
        return None

    return round(
        numerator / denominator * 100,
        2,
    )


def skill_status(criteria: dict) -> str:

    statuses = {
        result.status
        for result in criteria.values()
    }

    if "scored" in statuses:

        if "unscored" in statuses:
            return "partial"

        return "scored"

    if "unscored" in statuses:
        return "unscored"

    if statuses == {"skipped"}:
        return "skipped"

    return "not_assessed"


def build_report(
    transcript: Transcript,
    evaluation: Evaluation,
    *,
    job_title: str | None = None,
) -> dict:
    """Build a report without making additional LLM calls."""

    if (
        transcript.interview_id
        != evaluation.interview_id
    ):
        raise ValueError(
            "Transcript and evaluation IDs do not match."
        )

    if set(transcript.skills) != set(evaluation.results):
        raise ValueError(
            "Evaluation skills do not match transcript skills."
        )

    skills_out = {}

    strengths = []
    technical_gaps = []

    required_skills = [
        skill
        for skill, info in transcript.skills.items()
        if info.get("priority") in REQUIRED_PRIORITIES
    ]

    for skill, info in transcript.skills.items():

        criteria = evaluation.results[skill]

        if set(criteria) != set(CRITERIA):
            raise ValueError(
                f"Missing or unknown criteria for {skill}."
            )

        scores = [
            result.score
            for result in criteria.values()
            if result.scored
        ]

        skill_mean = average(scores)

        questions = [
            question
            for question in transcript.questions
            if question.skill == skill
        ]

        answered = [
            question
            for question in questions
            if transcript.question_status(
                question.number
            ) == "answered"
        ]

        skipped = [
            question
            for question in questions
            if transcript.question_status(
                question.number
            ) == "skipped"
        ]

        unanswered = [
            question
            for question in questions
            if transcript.question_status(
                question.number
            ) == "unanswered"
        ]

        status = skill_status(criteria)

        skills_out[skill] = {
            "priority": info.get(
                "priority",
                "unknown",
            ),
            "status": status,
            "score": skill_mean,
            "band": (
                band_for(skill_mean)
                if skill_mean is not None
                else status.replace("_", " ").title()
            ),
            "questions_asked": len(questions),
            "questions_answered": len(answered),
            "questions_skipped": len(skipped),
            "questions_unanswered": len(unanswered),
            "criteria_scored": len(scores),
            "criteria_total": len(CRITERIA),
            "criteria": {
                name: result.to_dict()
                for name, result in criteria.items()
            },
        }

        for criterion, result in criteria.items():

            if not result.scored:
                continue

            finding = {
                "skill": skill,
                "criterion": criterion,
                "score": result.score,
                "description": result.justification,
                "quote": result.quote,
                "turn": result.turn,
                "question_number": result.question_number,
            }

            if result.score >= 3:
                strengths.append(finding)

            elif result.score <= 2:
                technical_gaps.append(finding)

    assessed_skills = transcript.assessed_skills()

    scored_skills = [
        skill
        for skill, info in skills_out.items()
        if info["score"] is not None
    ]

    assessed_required = [
        skill
        for skill in required_skills
        if skill in assessed_skills
    ]

    scored_required = [
        skill
        for skill in required_skills
        if skill in scored_skills
    ]

    skill_scores = [
        info["score"]
        for info in skills_out.values()
        if info["score"] is not None
    ]

    overall = average(skill_scores)

    completeness = build_completeness(
        transcript,
        evaluation,
    )

    for skill, details in completeness["skills"].items():
        skills_out[skill]["assessment_coverage"] = details

    criterion_summary = {}

    for criterion in CRITERIA:

        values = [
            criteria[criterion].score
            for criteria in evaluation.results.values()
            if criteria[criterion].scored
        ]

        criterion_summary[criterion] = {
            "score": average(values),
            "skills_scored": len(values),
            "skills_total": len(transcript.skills),
        }

    limitations = [
        "Scores apply only to demonstrated interview evidence.",
        completeness["description"],
        (
            "Voice transcription may contain recognition "
            "errors. Ambiguous transcript evidence should "
            "not be treated as a confirmed technical weakness."
        ),
        (
            "Resume claim discussions assess demonstrated "
            "understanding, not independent verification "
            "of employment, achievements or experience."
        ),
        (
            "Evidence validation confirms quote attribution, "
            "not the correctness of every AI judgment."
        ),
        (
            "Evaluation is limited to answers with verified "
            "Phase 1 assessment evidence."
        ),
    ]

    if len(assessed_skills) < len(transcript.skills):

        limitations.append(
            "Not all job skills were assessed."
        )

    if transcript.skipped_count:

        limitations.append(
            "Skipped questions were excluded from scoring."
        )

    if transcript.unanswered_count:

        limitations.append(
            "Unanswered questions were excluded from scoring."
        )

    if evaluation.unscored_count:

        limitations.append(
            "Some assessments failed validation or "
            "could not be completed."
        )

    if overall is None:

        limitations.append(
            "Insufficient validated evidence for an overall score."
        )

    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "rubric_version": RUBRIC_VERSION,
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "interview": {
            "interview_id": transcript.interview_id,
            "job_id": transcript.job_id,
            "resume_id": transcript.resume_id,
            "job_title": job_title,
            "elapsed_minutes": transcript.elapsed_minutes,
            "end_reason": transcript.end_reason,
            "questions_asked": transcript.question_count,
            "questions_answered": transcript.answered_count,
            "questions_skipped": transcript.skipped_count,
            "questions_unanswered": transcript.unanswered_count,
        },

        "evaluation": {
            "model": evaluation.model,
            "status": evaluation.status,
            "attempts": evaluation.attempts,
            "errors": evaluation.errors,
        },

        "summary": {
            "overall_score": overall,
            "maximum_score": 4,
            "overall_band": (
                band_for(overall)
                if overall is not None
                else "Insufficient evidence"
            ),
            "aggregation": (
                "Equal-weight mean of scored skill averages. "
                "Each skill average uses scored criteria only."
            ),
            "criterion_summary": criterion_summary,
        },

        "coverage": {
            "total_skills": len(transcript.skills),
            "assessed_skills": len(assessed_skills),
            "scored_skills": len(scored_skills),
            "skill_assessment_percent": percentage(
                len(assessed_skills),
                len(transcript.skills),
            ),
            "skill_scoring_percent": percentage(
                len(scored_skills),
                len(transcript.skills),
            ),
            "required_skills": len(required_skills),
            "assessed_required_skills": len(
                assessed_required
            ),
            "scored_required_skills": len(
                scored_required
            ),
            "required_skill_coverage_percent": percentage(
                len(assessed_required),
                len(required_skills),
            ),
            "criteria_scored": evaluation.scored_count,
            "criteria_unscored": evaluation.unscored_count,
            "criteria_total": (
                len(transcript.skills)
                * len(CRITERIA)
            ),
            "criterion_scoring_percent": percentage(
                evaluation.scored_count,
                len(transcript.skills) * len(CRITERIA),
            ),
        },

        "skills": skills_out,

        "completeness": completeness,

        "strengths": strengths,
        "technical_gaps": technical_gaps,
        "follow_up_topics": [],

        "limitations": limitations,
        "disclaimer": DISCLAIMER,
    }


    from report.evaluator import (
        identify_gaps,
        fallback_followup,
        FOLLOWUP_VERSION,
    )

    gaps = identify_gaps(transcript, report)

    report["follow_up_topics"] = [
        fallback_followup(gap)
        for gap in gaps
    ]

    report["followup_generation"] = {
        "version": FOLLOWUP_VERSION,
        "status": "deterministic",
        "attempts": 0,
        "llm_generated": 0,
        "fallback_generated": len(gaps),
        "warnings": [],
    }

    return report


def report_filename(interview_id: str) -> str:
    """Create a safe filename from an interview identifier."""

    safe_id = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        interview_id,
    )

    if not safe_id:
        raise ValueError(
            "Invalid interview identifier."
        )

    return f"{safe_id}-report"


def save_report(
    report: dict,
    directory: str | Path = "data/reports",
) -> Path:
    """Save a structured JSON report atomically."""

    directory = Path(directory)

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    filename = report_filename(
        report["interview"]["interview_id"]
    )

    path = directory / f"{filename}.json"

    temporary = path.with_suffix(
        ".json.tmp"
    )

    temporary.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)

    return path