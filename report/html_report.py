"""Render a standalone recruiter-facing HTML report."""

from __future__ import annotations

from html import escape
from pathlib import Path

from report.generator import report_filename


def e(value) -> str:
    """Escape untrusted content before inserting it into HTML."""

    if value is None:
        return "N/A"

    return escape(
        str(value),
        quote=True,
    )


def score_text(value) -> str:

    if value is None:
        return "N/A"

    return f"{value:.2f} / 4"


def percent_text(value) -> str:

    if value is None:
        return "N/A"

    return f"{value:.1f}%"


def readable(value: str) -> str:

    return value.replace(
        "_",
        " ",
    ).title()


def metric(
    label: str,
    value,
    detail: str = "",
) -> str:

    return f"""
    <div class="metric">
        <div class="label">{e(label)}</div>
        <div class="metric-value">{e(value)}</div>
        <div class="muted">{e(detail)}</div>
    </div>
    """


def render_skill(
    name: str,
    info: dict,
) -> str:

    score = info["score"]

    width = (
        max(0, min(100, score / 4 * 100))
        if score is not None
        else 0
    )

    rows = []

    for criterion, result in info["criteria"].items():

        evidence = ""

        if result["quote"] is not None:

            evidence = f"""
            <blockquote>
                {e(result["quote"])}
                <small>
                    Candidate turn {e(result["turn"])}
                    · Question {e(result["question_number"])}
                    · Difficulty {e(result["difficulty"])}
                </small>
            </blockquote>
            """

        error = ""

        if result.get("error"):

            error = (
                '<p class="muted">'
                + e(result["error"])
                + "</p>"
            )

        rows.append(f"""
        <div class="criterion">
            <div class="criterion-heading">
                <strong>
                    {e(readable(criterion))}
                </strong>
                <span>
                    {e(score_text(result["score"]))}
                </span>
            </div>

            <div class="muted">
                {e(readable(result["status"]))}
            </div>

            <p>{e(result["justification"])}</p>

            {evidence}
            {error}
        </div>
        """)

    return f"""
    <details class="skill" open>
        <summary>
            <div>
                <strong>{e(name)}</strong>
                <span class="muted">
                    · {e(info["priority"].upper())}
                </span>
            </div>
            <span>{e(score_text(score))}</span>
        </summary>

        <div class="skill-content">

            <div class="muted">
                {e(info["band"])}
                · {e(info["questions_answered"])}
                of {e(info["questions_asked"])}
                questions answered
                · {e(info["criteria_scored"])}
                criteria scored
            </div>

            <div class="bar">
                <div style="width:{width:.2f}%"></div>
            </div>

            {"".join(rows)}

        </div>
    </details>
    """


def render_findings(
    findings: list,
    empty_message: str,
) -> str:

    if not findings:

        return (
            '<p class="muted">'
            + e(empty_message)
            + "</p>"
        )

    items = []

    for item in findings:

        items.append(f"""
        <div class="finding">
            <strong>
                {e(item["skill"])}
                · {e(readable(item["criterion"]))}
            </strong>

            <p>{e(item["description"])}</p>

            <blockquote>
                {e(item["quote"])}
                <small>
                    Candidate turn {e(item["turn"])}
                </small>
            </blockquote>
        </div>
        """)

    return "".join(items)



def render_followups(report: dict) -> str:
    """Render prioritized recruiter follow-up questions."""

    items = report.get("follow_up_topics", [])

    if not items:
        return (
            '<p class="muted">'
            'No additional assessment gaps were identified.'
            '</p>'
        )

    cards = []

    for index, item in enumerate(items, start=1):

        priority = item.get("priority", "low")

        if priority not in ("high", "medium", "low"):
            priority = "low"

        requirement = item.get(
            "job_requirement", "unknown"
        )

        requirement_label = {
            "must": "Required skill",
            "should": "Preferred skill",
            "nice": "Optional skill",
        }.get(requirement, "Unspecified requirement")

        difficulty = item.get("difficulty", 1)

        difficulty_label = {
            1: "Foundational",
            2: "Intermediate",
            3: "Advanced",
        }.get(difficulty, f"Level {difficulty}")

        objectives = "".join(
            f"<li>{e(objective)}</li>"
            for objective in item.get(
                "assessment_objectives", []
            )
        )

        references = ", ".join(
            str(number)
            for number in item.get(
                "source_question_numbers", []
            )
        )

        source_text = (
            f"Interview questions: {references}"
            if references
            else "New assessment topic"
        )

        source_label = (
            "AI-generated question"
            if item.get("generation_source") == "llm"
            else "Template-based question"
        )

        cards.append(f"""
        <article class="followup-card">

            <div class="followup-heading">
                <div>
                    <span class="followup-number">
                        {index:02d}
                    </span>
                    <strong>{e(item["skill"])}</strong>
                </div>

                <span class="priority priority-{priority}">
                    {e(priority.title())} priority
                </span>
            </div>

            <div class="followup-meta">
                {e(requirement_label)}
                &middot;
                {e(item.get("assessment_type", "assessment").replace("_", " ").title())}
                &middot;
                {e(difficulty_label)}
            </div>

            <div class="followup-question">
                <div class="followup-label">Question</div>
                <p>{e(item["question"])}</p>
            </div>

            <div class="followup-reason">
                <div class="followup-label">Why ask this?</div>
                <p>{e(item["reason"])}</p>
            </div>

            <div class="followup-objectives">
                <div class="followup-label">What to assess</div>
                <ul>{objectives}</ul>
            </div>

            <div class="followup-footer">
                {e(source_text)}
                &middot;
                {e(source_label)}
            </div>

        </article>
        """)

    return "".join(cards)


def render_html(report: dict) -> str:

    interview = report["interview"]
    summary = report["summary"]
    coverage = report["coverage"]
    evaluation = report["evaluation"]

    metrics = "".join([
        metric(
            "Assessed-topic score",
            score_text(
                summary["overall_score"]
            ),
            summary["overall_band"],
        ),
        metric(
            "Skill assessment coverage",
            percent_text(
                coverage["skill_assessment_percent"]
            ),
            (
                f'{coverage["assessed_skills"]} of '
                f'{coverage["total_skills"]} skills'
            ),
        ),
        metric(
            "Required skill coverage",
            percent_text(
                coverage[
                    "required_skill_coverage_percent"
                ]
            ),
            (
                f'{coverage["assessed_required_skills"]} of '
                f'{coverage["required_skills"]} required skills'
            ),
        ),
        metric(
            "Interview duration",
            f'{interview["elapsed_minutes"]:.2f} min',
            readable(interview["end_reason"]),
        ),
    ])

    outcomes = "".join([
        metric(
            "Asked",
            interview["questions_asked"],
        ),
        metric(
            "Answered",
            interview["questions_answered"],
        ),
        metric(
            "Skipped",
            interview["questions_skipped"],
        ),
        metric(
            "Unanswered",
            interview["questions_unanswered"],
        ),
    ])

    skills = "".join(
        render_skill(name, info)
        for name, info in report["skills"].items()
    )

    strengths = render_findings(
        report["strengths"],
        "No validated strengths identified.",
    )

    gaps = render_findings(
        report["technical_gaps"],
        "No validated technical gaps identified. "
        "This does not establish complete proficiency.",
    )

    follow_ups = render_followups(report)

    limitations = "".join(
        f"<li>{e(item)}</li>"
        for item in report["limitations"]
    )

    errors = "".join(
        f"<li>{e(item)}</li>"
        for item in evaluation["errors"]
    )

    title = (
        interview.get("job_title")
        or interview.get("job_id")
        or "Technical interview"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport"
      content="width=device-width, initial-scale=1.0">

<title>HireLens AI - Candidate Report</title>

<style>
    * {{
        box-sizing: border-box;
    }}

    body {{
        margin: 0;
        background: #f4f6f9;
        color: #172033;
        font-family: Inter, Arial, sans-serif;
        line-height: 1.6;
    }}

    main {{
        max-width: 1100px;
        margin: auto;
        padding: 40px 24px;
    }}

    header {{
        padding: 30px 0;
        border-bottom: 2px solid #dce2eb;
    }}

    h1 {{
        font-size: 36px;
        line-height: 1.2;
        margin: 12px 0;
    }}

    h2 {{
        font-size: 21px;
        margin: 0 0 20px;
    }}

    h3 {{
        font-size: 17px;
    }}

    p {{
        margin: 8px 0;
    }}

    .brand {{
        color: #315f9c;
        font-weight: 800;
        letter-spacing: 2px;
        font-size: 13px;
    }}

    .muted, small {{
        color: #627086;
        font-size: 13px;
    }}

    section {{
        background: white;
        border: 1px solid #dce2eb;
        border-radius: 12px;
        padding: 24px;
        margin: 24px 0;
    }}

    .grid {{
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 14px;
    }}

    .metric {{
        border: 1px solid #e0e5ec;
        border-radius: 10px;
        padding: 18px;
        background: #fafbfd;
    }}

    .label {{
        font-size: 13px;
        color: #627086;
    }}

    .metric-value {{
        font-size: 25px;
        font-weight: 700;
        margin: 6px 0;
    }}

    .skill {{
        border: 1px solid #dce2eb;
        border-radius: 8px;
        margin: 14px 0;
        overflow: hidden;
    }}

    summary {{
        cursor: pointer;
        padding: 16px;
        display: flex;
        justify-content: space-between;
        gap: 12px;
        background: #f8fafc;
    }}

    .skill-content {{
        padding: 18px;
    }}

    .bar {{
        height: 8px;
        background: #e7ebf1;
        border-radius: 8px;
        overflow: hidden;
        margin: 12px 0;
    }}

    .bar div {{
        height: 100%;
        background: #527ba8;
        border-radius: 8px;
    }}

    .criterion {{
        padding: 14px 0;
        border-top: 1px solid #e7ebf1;
    }}

    .criterion-heading {{
        display: flex;
        justify-content: space-between;
        gap: 12px;
    }}

    blockquote {{
        margin: 12px 0;
        padding: 12px 16px;
        background: #f5f7fa;
        border-left: 3px solid #527ba8;
        overflow-wrap: anywhere;
    }}

    blockquote small {{
        display: block;
        margin-top: 8px;
    }}

    .finding {{
        padding: 12px 0;
        border-bottom: 1px solid #e7ebf1;
    }}

    li {{
        margin: 10px 0;
    }}

    footer {{
        padding: 20px 0;
        font-size: 13px;
        color: #627086;
    }}

    @media (max-width: 800px) {{
        .grid {{
            grid-template-columns: repeat(2, 1fr);
        }}
    }}

    @media (max-width: 480px) {{
        main {{
            padding: 20px 12px;
        }}

        section {{
            padding: 16px;
        }}

        .grid {{
            grid-template-columns: 1fr;
        }}

        h1 {{
            font-size: 28px;
        }}
    }}

    @media print {{
        body {{
            background: white;
        }}

        section {{
            break-inside: avoid;
        }}
    }}

    .followup-card {{
        border: 1px solid #dce2eb;
        border-radius: 10px;
        padding: 22px;
        margin: 20px 0;
        background: #ffffff;
    }}

    .followup-heading {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 10px;
        font-size: 18px;
    }}

    .followup-number {{
        font-size: 13px;
        color: #627086;
        margin-right: 10px;
        font-weight: 600;
    }}

    .priority {{
        font-size: 12px;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 20px;
    }}

    .priority-high {{
        background: #fff1e5;
        color: #92400e;
    }}

    .priority-medium {{
        background: #eaf0f8;
        color: #315f9c;
    }}

    .priority-low {{
        background: #f1f3f5;
        color: #627086;
    }}

    .followup-meta {{
        color: #627086;
        font-size: 13px;
        margin: 10px 0 18px;
    }}

    .followup-label {{
        font-size: 12px;
        font-weight: 700;
        color: #627086;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }}

    .followup-question {{
        background: #f5f7fa;
        border-left: 3px solid #527ba8;
        border-radius: 4px;
        padding: 14px 16px;
        margin-bottom: 18px;
    }}

    .followup-question p {{
        font-weight: 600;
        font-size: 16px;
    }}

    .followup-reason {{
        margin: 16px 0;
    }}

    .followup-objectives {{
        margin: 16px 0;
    }}

    .followup-objectives ul {{
        padding-left: 22px;
        margin: 8px 0;
    }}

    .followup-objectives li {{
        margin: 5px 0;
    }}

    .followup-footer {{
        border-top: 1px solid #e7ebf1;
        padding-top: 12px;
        margin-top: 18px;
        font-size: 12px;
        color: #627086;
    }}

</style>
</head>

<body>
<main>

<header>
    <div class="brand">HIRELENS AI</div>
    <h1>Candidate Evaluation Report</h1>
    <p>{e(title)}</p>
    <div class="muted">
        Interview: {e(interview["interview_id"])}
    </div>
    <div class="muted">
        Evaluation status:
        {e(readable(evaluation["status"]))}
    </div>
</header>

<section>
    <h2>Assessment overview</h2>

    <div class="grid">
        {metrics}
    </div>

    <p class="muted">
        Overall scores reflect assessed topics only.
        Required skill coverage does not establish mastery.
    </p>
</section>

<section>
    <h2>Question outcomes</h2>

    <div class="grid">
        {outcomes}
    </div>
</section>

<section>
    <h2>Skill-by-skill assessment</h2>
    {skills}
</section>

<section>
    <h2>Demonstrated strengths</h2>
    {strengths}
</section>

<section>
    <h2>Identified technical gaps</h2>
    {gaps}
</section>

<section>
    <h2>Recommended follow-up assessment</h2>

    <p class="muted">
        Prioritized by job requirements and remaining
        assessment gaps. Questions are suggestions
        for human review.
    </p>

    {follow_ups}
</section>

<section>
    <h2>Assessment limitations</h2>
    <ul>{limitations}</ul>
</section>

<section>
    <h2>Evaluation metadata</h2>

    <p>Model: {e(evaluation["model"])}</p>

    <p>
        Evaluation attempts:
        {e(evaluation["attempts"])}
    </p>

    <p>
        Rubric version:
        {e(report["rubric_version"])}
    </p>

    <p>
        Report schema:
        {e(report["schema_version"])}
    </p>

    <p>
        Generated:
        {e(report["generated_at"])}
    </p>

    <details>
        <summary>Validation and provider errors</summary>
        <ul>{errors or "<li>No errors recorded.</li>"}</ul>
    </details>
</section>

<footer>
    {e(report["disclaimer"])}
</footer>

</main>
</body>
</html>
"""


def save_html_report(
    report: dict,
    directory: str | Path = "data/reports",
) -> Path:

    directory = Path(directory)

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    filename = report_filename(
        report["interview"]["interview_id"]
    )

    path = directory / f"{filename}.html"

    temporary = path.with_suffix(
        ".html.tmp"
    )

    temporary.write_text(
        render_html(report),
        encoding="utf-8",
    )

    temporary.replace(path)

    return path