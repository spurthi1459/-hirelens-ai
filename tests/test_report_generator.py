import json

from argparse import Namespace

import pytest

from report.evaluator import evaluate_transcript

from report.generator import (
    average,
    build_report,
    percentage,
    report_filename,
    save_report,
)

from report.html_report import (
    render_html,
    save_html_report,
)

from report.models import Evaluation

from report.run_report import (
    build_parser,
    generate_reports,
)

from report.transcript import parse_transcript

from tests.test_evaluator import (
    FakeLLM,
    make_transcript,
    valid_response,
)


@pytest.fixture
def transcript():

    return make_transcript()


@pytest.fixture
def evaluation(transcript):

    import asyncio

    return asyncio.run(
        evaluate_transcript(
            transcript,
            FakeLLM([
                valid_response()
            ]),
            model="test-model",
        )
    )


@pytest.fixture
def report(transcript, evaluation):

    return build_report(
        transcript,
        evaluation,
        job_title="AI Engineer",
    )


def test_average():

    assert average([2, 4]) == 3.0


def test_empty_average():

    assert average([]) is None


def test_zero_average():

    assert average([0, 0]) == 0


def test_percentage():

    assert percentage(2, 5) == 40.0


def test_empty_percentage():

    assert percentage(0, 0) is None


def test_report_metadata(report):

    assert report["schema_version"]
    assert report["rubric_version"]
    assert report["generated_at"]

    assert (
        report["interview"]["job_title"]
        == "AI Engineer"
    )

    assert (
        report["evaluation"]["model"]
        == "test-model"
    )


def test_overall_score(report):

    assert (
        report["summary"]["overall_score"]
        == 3.0
    )


def test_skill_scores(report):

    assert (
        report["skills"]["Python"]["score"]
        == 3.0
    )

    assert (
        report["skills"]["FastAPI"]["score"]
        == 3.0
    )

    assert (
        report["skills"]["Docker"]["score"]
        is None
    )


def test_skill_coverage(report):

    coverage = report["coverage"]

    assert coverage["total_skills"] == 3
    assert coverage["assessed_skills"] == 2
    assert coverage["scored_skills"] == 2

    assert (
        coverage["skill_assessment_percent"]
        == 66.67
    )


def test_required_skill_coverage(report):

    coverage = report["coverage"]

    assert coverage["required_skills"] == 1

    assert (
        coverage["assessed_required_skills"]
        == 1
    )

    assert (
        coverage["required_skill_coverage_percent"]
        == 100
    )


def test_criterion_coverage(report):

    coverage = report["coverage"]

    assert coverage["criteria_scored"] == 6
    assert coverage["criteria_total"] == 12

    assert (
        coverage["criterion_scoring_percent"]
        == 50.0
    )


def test_not_assessed_excluded_from_average(report):

    python = report["skills"]["Python"]

    practical = python["criteria"][
        "practical_application"
    ]

    assert practical["score"] is None
    assert practical["status"] == "not_assessed"
    assert python["score"] == 3.0


def test_criterion_summary(report):

    summary = report["summary"][
        "criterion_summary"
    ]

    assert (
        summary["correctness"]["score"]
        == 3.0
    )

    assert (
        summary["practical_application"]["score"]
        is None
    )


def test_strengths_have_evidence(report):

    assert len(report["strengths"]) == 6

    for item in report["strengths"]:

        assert item["quote"]
        assert item["turn"] > 0
        assert item["question_number"] > 0


def test_unassessed_not_a_weakness(report):

    assert report["technical_gaps"] == []


def test_follow_up_for_untested_skill(report):

    assert any(
        item["skill"] == "Docker"
        for item in report["follow_up_topics"]
    )


def test_practical_follow_up(report):

    assert any(
        item["skill"] == "Python"
        and item["assessment_type"] == "practical_application"
        for item in report["follow_up_topics"]
    )


def test_limitations_present(report):

    assert report["limitations"]
    assert "Human review" in report["disclaimer"]


def test_interview_id_mismatch(
    transcript,
    evaluation,
):

    evaluation.interview_id = "different-id"

    with pytest.raises(ValueError):

        build_report(
            transcript,
            evaluation,
        )


def test_missing_evaluation_skills(
    transcript,
    evaluation,
):

    evaluation.results.pop("Docker")

    with pytest.raises(ValueError):

        build_report(
            transcript,
            evaluation,
        )


@pytest.mark.asyncio
async def test_technical_gap_generation():

    transcript = make_transcript()

    response = valid_response()

    response["skills"]["Python"][
        "criteria"
    ]["correctness"]["score"] = 1

    evaluation = await evaluate_transcript(
        transcript,
        FakeLLM([response]),
    )

    report = build_report(
        transcript,
        evaluation,
    )

    assert len(report["technical_gaps"]) == 1

    gap = report["technical_gaps"][0]

    assert gap["skill"] == "Python"
    assert gap["score"] == 1
    assert gap["quote"]


@pytest.mark.asyncio
async def test_zero_score_preserved():

    transcript = make_transcript()

    response = valid_response()

    for skill in response["skills"].values():

        for result in skill["criteria"].values():

            if result["status"] == "scored":
                result["score"] = 0

    evaluation = await evaluate_transcript(
        transcript,
        FakeLLM([response]),
    )

    report = build_report(
        transcript,
        evaluation,
    )

    assert (
        report["summary"]["overall_score"]
        == 0
    )


@pytest.mark.asyncio
async def test_empty_interview_report():

    transcript = parse_transcript({
        "interview_id": "empty",
        "skills": {
            "Python": {
                "priority": "must",
                "evidence": [],
            }
        },
    })

    llm = FakeLLM([])

    evaluation = await evaluate_transcript(
        transcript,
        llm,
    )

    report = build_report(
        transcript,
        evaluation,
    )

    assert (
        report["summary"]["overall_score"]
        is None
    )

    assert (
        report["evaluation"]["status"]
        == "insufficient_evidence"
    )

    assert llm.prompts == []


@pytest.mark.asyncio
async def test_failed_evaluation_report():

    transcript = make_transcript()

    evaluation = await evaluate_transcript(
        transcript,
        FakeLLM([
            RuntimeError("Provider unavailable")
        ]),
    )

    report = build_report(
        transcript,
        evaluation,
    )

    assert (
        report["evaluation"]["status"]
        == "failed"
    )

    assert (
        report["summary"]["overall_score"]
        is None
    )

    assert report["evaluation"]["errors"]


def test_json_persistence(
    report,
    tmp_path,
):

    path = save_report(
        report,
        tmp_path,
    )

    assert path.exists()
    assert path.suffix == ".json"

    saved = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    assert saved == report


def test_json_no_temporary_file(
    report,
    tmp_path,
):

    save_report(
        report,
        tmp_path,
    )

    assert not list(
        tmp_path.glob("*.tmp")
    )


def test_safe_report_filename():

    name = report_filename(
        "../../private"
    )

    assert "/" not in name
    assert "\\" not in name
    assert ".." not in name


def test_html_contains_sections(report):

    html = render_html(report)

    assert "Candidate Evaluation Report" in html
    assert "Skill-by-skill assessment" in html
    assert "Demonstrated strengths" in html
    assert "Identified technical gaps" in html
    assert "Assessment limitations" in html


def test_html_contains_evidence(report):

    html = render_html(report)

    assert (
        "It wraps another function."
        in html
    )


def test_html_escapes_untrusted_content(report):

    report["interview"]["job_title"] = (
        "<script>alert(1)</script>"
    )

    html = render_html(report)

    assert "<script>alert(1)</script>" not in html

    assert (
        "&lt;script&gt;alert(1)&lt;/script&gt;"
        in html
    )


def test_html_persistence(
    report,
    tmp_path,
):

    path = save_html_report(
        report,
        tmp_path,
    )

    assert path.exists()
    assert path.suffix == ".html"

    assert (
        "<!DOCTYPE html>"
        in path.read_text(
            encoding="utf-8"
        )
    )


def test_cli_arguments():

    args = build_parser().parse_args([
        "transcript.json",
        "--job-title",
        "AI Engineer",
        "--no-html",
    ])

    assert args.transcript.name == "transcript.json"
    assert args.job_title == "AI Engineer"
    assert args.no_html


@pytest.mark.asyncio
async def test_cli_empty_interview(
    tmp_path,
    monkeypatch,
):

    path = tmp_path / "transcript.json"

    path.write_text(
        json.dumps({
            "interview_id": "empty",
            "skills": {
                "Python": {
                    "priority": "must",
                    "evidence": [],
                }
            },
        }),
        encoding="utf-8",
    )

    def forbidden_provider(*args, **kwargs):

        pytest.fail(
            "Gemini must not be initialized."
        )

    monkeypatch.setattr(
        "report.run_report.gemini_json_call",
        forbidden_provider,
    )

    args = Namespace(
        transcript=path,
        output_dir=tmp_path / "reports",
        model="test-model",
        job_title="AI Engineer",
        no_html=False,
    )

    report = await generate_reports(args)

    assert (
        report["evaluation"]["status"]
        == "insufficient_evidence"
    )

    assert len(
        list(args.output_dir.glob("*.json"))
    ) == 1

    assert len(
        list(args.output_dir.glob("*.html"))
    ) == 1


@pytest.mark.asyncio
async def test_cli_with_fake_provider(
    tmp_path,
    monkeypatch,
):

    path = tmp_path / "transcript.json"

    path.write_text(
        json.dumps({
            "interview_id": "test-cli",
            "skills": {
                "Python": {
                    "priority": "must",
                    "evidence": [{
                        "turn": 1,
                        "quote": "It wraps another function.",
                    }],
                }
            },
            "question_history": [{
                "number": 1,
                "skill": "Python",
                "difficulty": 1,
                "text": "What is a decorator?",
                "turn": 0,
            }],
            "utterances": [{
                "turn": 1,
                "speaker": "candidate",
                "text": "It wraps another function.",
            }],
        }),
        encoding="utf-8",
    )

    llm = FakeLLM([
        valid_response(),
        {
            "followups": [
                {
                    "skill": "Python",
                    "question": (
                        "How would you implement a Python "
                        "decorator that logs function calls?"
                    ),
                    "assessment_objectives": [
                        "Wrapper functions",
                        "Argument forwarding",
                    ],
                }
            ]
        },
    ])

    monkeypatch.setattr(
        "report.run_report.gemini_json_call",
        lambda **kwargs: llm,
    )

    args = Namespace(
        transcript=path,
        output_dir=tmp_path / "reports",
        model="test-model",
        job_title="AI Engineer",
        no_html=False,
    )

    report = await generate_reports(args)

    assert len(llm.prompts) == 2

    assert (
        report["evaluation"]["status"]
        == "completed"
    )

    assert (
        report["summary"]["overall_score"]
        == 3.0
    )

    assert len(
        list(args.output_dir.glob("*.json"))
    ) == 1

    assert len(
        list(args.output_dir.glob("*.html"))
    ) == 1