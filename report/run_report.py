"""Command-line entry point for HireLens report generation."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

from pathlib import Path

from dotenv import load_dotenv

from report.evaluator import (
    evaluate_transcript,
    gemini_json_call,
    generate_followups,
)

from report.generator import (
    build_report,
    save_report,
)

from report.html_report import save_html_report
from report.transcript import load_transcript


def build_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(
        description=(
            "Generate an evidence-based HireLens "
            "candidate evaluation report."
        )
    )

    parser.add_argument(
        "transcript",
        type=Path,
        help="Path to a saved interview JSON file.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/reports"),
        help="Directory for generated reports.",
    )

    parser.add_argument(
        "--model",
        default=None,
        help="Override the Gemini evaluation model.",
    )

    parser.add_argument(
        "--job-title",
        default=None,
        help="Optional job title for the report.",
    )

    parser.add_argument(
        "--no-html",
        action="store_true",
        help="Generate JSON only.",
    )

    parser.add_argument(
        "--no-ai-followups",
        action="store_true",
        help=(
            "Use deterministic follow-up questions "
            "without an additional Gemini request."
        ),
    )

    return parser


async def generate_reports(args) -> dict:

    load_dotenv()

    transcript = load_transcript(
        args.transcript
    )

    model = (
        args.model
        or os.getenv("GEMINI_MODEL")
        or "gemini-2.5-flash"
    )

    print("\n===== HIRELENS EVALUATION =====")

    print("Interview:", transcript.interview_id)

    print("Questions:", transcript.question_count)

    print("Eligible answers:", transcript.answered_count)

    print(
        "Assessed skills:",
        ", ".join(
            transcript.assessed_skills()
        ) or "None",
    )

    print("Model:", model)

    # Lazy initialization prevents unnecessary API
    # requests for empty interviews.

    caller = None

    async def llm_call(prompt: str) -> str:

        nonlocal caller

        if caller is None:

            caller = gemini_json_call(
                model=model
            )

        print("Requesting response from Gemini...")

        return await caller(prompt)

    # Step 1: Evaluate candidate answers.

    evaluation = await evaluate_transcript(
        transcript,
        llm_call,
        model=model,
    )

    # Step 2: Build the structured report.

    report = build_report(
        transcript,
        evaluation,
        job_title=args.job_title,
    )

    # Step 3: Generate adaptive follow-up questions.

    if (
        not getattr(args, "no_ai_followups", False)
        and evaluation.status in (
            "completed",
            "partial",
        )
    ):

        print(
            "\nGenerating adaptive follow-up questions..."
        )

        followups = await generate_followups(
            transcript,
            report,
            llm_call,
        )

        report["follow_up_topics"] = (
            followups.pop("items")
        )

        report["followup_generation"] = followups

    # Step 4: Save reports.

    json_path = save_report(
        report,
        directory=args.output_dir,
    )

    html_path = None

    if not args.no_html:

        html_path = save_html_report(
            report,
            directory=args.output_dir,
        )

    # Step 5: Display results.

    print("\n===== EVALUATION RESULT =====")

    print("Status:", evaluation.status)

    print("Attempts:", evaluation.attempts)

    print(
        "Scored criteria:",
        evaluation.scored_count,
    )

    print(
        "Unscored criteria:",
        evaluation.unscored_count,
    )

    print(
        "Overall assessed-topic score:",
        report["summary"]["overall_score"],
        "/ 4",
    )

    print(
        "Skill coverage:",
        report["coverage"][
            "skill_assessment_percent"
        ],
        "%",
    )

    print("\n===== FOLLOW-UP GENERATION =====")

    metadata = report["followup_generation"]

    print("Status:", metadata["status"])

    print(
        "Questions:",
        len(report["follow_up_topics"]),
    )

    print(
        "AI-generated:",
        metadata["llm_generated"],
    )

    print(
        "Fallback-generated:",
        metadata["fallback_generated"],
    )

    if metadata["warnings"]:

        print("\nFollow-up warnings:")

        for warning in metadata["warnings"]:

            print("-", warning)

    print("\nJSON report:", json_path.resolve())

    if html_path is not None:

        print("HTML report:", html_path.resolve())

    if evaluation.errors:

        print("\nEvaluation warnings:")

        for error in evaluation.errors:

            print("-", error)

    return report


def main() -> int:

    parser = build_parser()

    args = parser.parse_args()

    try:

        report = asyncio.run(
            generate_reports(args)
        )

    except KeyboardInterrupt:

        print(
            "\nReport generation cancelled.",
            file=sys.stderr,
        )

        return 130

    except Exception as exc:

        print(
            f"Report generation failed: {exc}",
            file=sys.stderr,
        )

        return 1

    status = report["evaluation"]["status"]

    if status == "failed":
        return 2

    if status == "partial":
        return 3

    return 0


if __name__ == "__main__":

    raise SystemExit(main())