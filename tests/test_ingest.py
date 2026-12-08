"""Tests for the HireLens resume ingestion pipeline."""

import json

import pytest

from ingest.parse_resume import (
    clean_text,
    extract_text,
)

from ingest.claims import is_claim

from ingest.chunk import (
    chunk_resume,
    heading_for,
    scrub_contact,
    split_long,
    to_records,
)

from ingest.run_ingest import (
    ingest_file,
    write_json,
    main,
)


SAMPLE_RESUME = """ASHA RAO
asha@example.com | +91 98765 43210
linkedin.com/in/asha

SUMMARY
AI engineering graduate interested in applied ML.

EXPERIENCE
ML Intern, Example Labs (2025 - 2026)
- Built a RAG chatbot over 2,000 PDF documents.
- Reduced inference latency by 40%.
- Led a team of three interns.

PROJECTS
Document Assistant
- Developed a RAG pipeline using FAISS.
- Deployed the API to production.

Object Detection
Built an object detection application using YOLOv8.

TECHNICAL SKILLS
Python, SQL, FastAPI
Docker, Git, FAISS

EDUCATION
B.E. Electronics (2022 - 2026)

CERTIFICATIONS
Machine Learning Certification

PERSONAL DETAILS
Address: Example Street
"""


# ==============================================
# Text extraction and cleaning
# ==============================================


def test_clean_text_normalizes_bullets():

    raw = "Skills\r\n● Python\r\n• SQL"

    result = clean_text(raw)

    assert result == "Skills\n- Python\n- SQL"


def test_clean_text_removes_zero_width():

    assert clean_text(
        "Py\u200bthon"
    ) == "Python"


def test_clean_text_collapses_spaces():

    assert clean_text(
        "Python     SQL"
    ) == "Python SQL"


def test_clean_text_collapses_blank_lines():

    result = clean_text(
        "Python\n\n\n\nSQL"
    )

    assert result == "Python\n\nSQL"


def test_clean_text_invalid_type():

    with pytest.raises(TypeError):

        clean_text(None)


@pytest.mark.parametrize(
    "extension",
    [".txt", ".md"],
)
def test_text_extraction(
    tmp_path,
    extension,
):

    path = tmp_path / f"resume{extension}"

    path.write_text(
        SAMPLE_RESUME,
        encoding="utf-8",
    )

    result = extract_text(path)

    assert "EXPERIENCE" in result

    assert "Reduced inference latency" in result


def test_missing_file(tmp_path):

    with pytest.raises(FileNotFoundError):

        extract_text(
            tmp_path / "missing.pdf"
        )


def test_unsupported_format(tmp_path):

    path = tmp_path / "resume.docx"

    path.write_text("Example")

    with pytest.raises(
        ValueError,
        match="Unsupported",
    ):

        extract_text(path)


def test_empty_resume(tmp_path):

    path = tmp_path / "resume.txt"

    path.write_text("   ")

    with pytest.raises(
        ValueError,
        match="no usable text",
    ):

        extract_text(path)


def test_invalid_utf8(tmp_path):

    path = tmp_path / "resume.txt"

    path.write_bytes(b"\xff\xfe\xff")

    with pytest.raises(
        ValueError,
        match="UTF-8",
    ):

        extract_text(path)


def test_oversized_resume(tmp_path):

    path = tmp_path / "resume.txt"

    path.write_bytes(
        b"a" * (10 * 1024 * 1024 + 1)
    )

    with pytest.raises(
        ValueError,
        match="10 MB",
    ):

        extract_text(path)


# ==============================================
# Contact filtering
# ==============================================


def test_remove_email():

    assert scrub_contact(
        "asha@example.com"
    ) == ""


def test_remove_phone():

    assert scrub_contact(
        "+91 98765 43210"
    ) == ""


def test_remove_url():

    assert scrub_contact(
        "https://github.com/example"
    ) == ""


def test_keep_year_range():

    result = scrub_contact(
        "Education (2022 - 2026)"
    )

    assert "2022 - 2026" in result


def test_keep_numeric_metrics():

    result = scrub_contact(
        "Processed 100,000 records"
    )

    assert "100,000" in result


def test_remove_header_and_contacts():

    chunks = chunk_resume(SAMPLE_RESUME)

    text = " ".join(
        chunk.text
        for chunk in chunks
    )

    assert "ASHA RAO" not in text

    assert "asha@example.com" not in text

    assert "98765" not in text

    assert "linkedin.com" not in text


def test_remove_personal_section():

    chunks = chunk_resume(SAMPLE_RESUME)

    assert all(
        chunk.section != "personal"
        for chunk in chunks
    )

    assert not any(
        "Example Street" in chunk.text
        for chunk in chunks
    )


# ==============================================
# Heading detection
# ==============================================


@pytest.mark.parametrize(
    "heading, expected",
    [

        ("SUMMARY", "summary"),

        ("Work Experience", "experience"),

        ("Academic Projects", "projects"),

        ("Technical Skills:", "skills"),

        ("## Education", "education"),

        ("Certifications", "certifications"),

        ("Awards & Achievements", "achievements"),

        ("ASHA RAO", None),

        ("- Built an application", None),

        ("ML Intern, Example Labs", None),

        ("", None),

    ],
)
def test_heading_detection(
    heading,
    expected,
):

    assert heading_for(heading) == expected


# ==============================================
# Claim detection
# ==============================================


@pytest.mark.parametrize(
    "text, section, expected",
    [

        (
            "Reduced latency by 40%",
            "experience",
            True,
        ),

        (
            "Processed 100,000 records",
            "projects",
            True,
        ),

        (
            "Built a chatbot over 2,000 PDFs",
            "projects",
            True,
        ),

        (
            "Led a team of three interns",
            "experience",
            True,
        ),

        (
            "Deployed an API to production",
            "projects",
            True,
        ),

        (
            "Won first place in a hackathon",
            "achievements",
            True,
        ),

        (
            "Served 10k users",
            "experience",
            True,
        ),

        (
            "Developed using Python 3",
            "projects",
            False,
        ),

        (
            "Built object detection using YOLOv8",
            "projects",
            False,
        ),

        (
            "Implemented GPT-4 integration",
            "projects",
            False,
        ),

        (
            "Python, SQL, 3 years",
            "skills",
            False,
        ),

        (
            "Achieved 95% in college",
            "education",
            False,
        ),

        (
            "Worked during 2025",
            "experience",
            False,
        ),

        (
            "",
            "projects",
            False,
        ),

    ],
)
def test_claim_detection(
    text,
    section,
    expected,
):

    assert is_claim(
        text,
        section,
    ) is expected


# ==============================================
# Chunking
# ==============================================


def test_resume_sections():

    chunks = chunk_resume(SAMPLE_RESUME)

    sections = {
        chunk.section
        for chunk in chunks
    }

    assert sections == {

        "summary",
        "experience",
        "projects",
        "skills",
        "education",
        "certifications",

    }


def test_chunk_ids():

    chunks = chunk_resume(SAMPLE_RESUME)

    assert [

        chunk.id
        for chunk in chunks

    ] == [

        f"c{i}"
        for i in range(1, len(chunks) + 1)

    ]


def test_project_title_preserved():

    chunks = chunk_resume(SAMPLE_RESUME)

    assert any(

        chunk.text.startswith(
            "Document Assistant: Developed"
        )

        for chunk in chunks

    )


def test_non_bullet_project_description():

    chunks = chunk_resume(SAMPLE_RESUME)

    assert any(

        "Object Detection" in chunk.text

        and "YOLOv8" in chunk.text

        for chunk in chunks

    )


def test_title_only_project_preserved():

    chunks = chunk_resume(
        "PROJECTS\nDocument Assistant"
    )

    assert len(chunks) == 1

    assert chunks[0].text == "Document Assistant"


def test_wrapped_bullet():

    text = (

        "PROJECTS\n"
        "Document Assistant\n"
        "- Developed a RAG pipeline using\n"
        "Python and FAISS."

    )

    chunks = chunk_resume(text)

    assert len(chunks) == 1

    assert (
        "using Python and FAISS"
        in chunks[0].text
    )


def test_duplicate_chunks_removed():

    text = (

        "SKILLS\n"
        "Python\n"
        "Python\n"
        "SQL"

    )

    chunks = chunk_resume(text)

    assert len(chunks) == 2


def test_no_recognized_sections():

    with pytest.raises(
        ValueError,
        match="No recognizable",
    ):

        chunk_resume(
            "Asha Rao\nRandom content"
        )


def test_unknown_heading_content_retained():

    chunks = chunk_resume(

        "PROJECTS\n"
        "CUSTOM PROJECT\n"
        "- Developed an AI assistant."

    )

    assert any(

        "CUSTOM PROJECT" in chunk.text

        for chunk in chunks

    )


def test_long_sentence_respects_limit():

    text = "Python " * 300

    parts = split_long(text)

    assert len(parts) > 1

    assert all(
        len(part) <= 500
        for part in parts
    )

    assert " ".join(parts) == text.strip()


def test_long_word_respects_limit():

    text = "a" * 1200

    parts = split_long(text)

    assert all(
        len(part) <= 500
        for part in parts
    )

    assert "".join(parts) == text


def test_invalid_chunk_limit():

    with pytest.raises(ValueError):

        split_long("Python", limit=0)


def test_empty_chunk():

    assert split_long("   ") == []


def test_chunk_limit_enforced():

    text = "SKILLS\n" + "\n".join(

        f"Skill {i}"
        for i in range(301)

    )

    with pytest.raises(
        ValueError,
        match="number of chunks",
    ):

        chunk_resume(text)


# ==============================================
# JSON output and CLI
# ==============================================


def test_record_schema():

    records = to_records(
        chunk_resume(SAMPLE_RESUME)
    )

    assert all(

        set(record) == {
            "id",
            "section",
            "text",
            "is_claim",
        }

        for record in records

    )


def test_claim_type():

    records = to_records(
        chunk_resume(SAMPLE_RESUME)
    )

    assert all(

        type(record["is_claim"]) is bool

        for record in records

    )


def test_ingestion_pipeline(tmp_path):

    source = tmp_path / "resume.txt"

    source.write_text(
        SAMPLE_RESUME,
        encoding="utf-8",
    )

    chunks = ingest_file(source)

    assert len(chunks) > 0

    assert any(
        chunk.is_claim
        for chunk in chunks
    )


def test_write_json(tmp_path):

    chunks = chunk_resume(SAMPLE_RESUME)

    output = write_json(
        chunks,
        tmp_path / "output" / "resume.json",
    )

    assert output.exists()

    records = json.loads(
        output.read_text(
            encoding="utf-8"
        )
    )

    assert records == to_records(chunks)


def test_no_temporary_files(tmp_path):

    write_json(
        chunk_resume(SAMPLE_RESUME),
        tmp_path / "resume.json",
    )

    assert not list(
        tmp_path.glob("*.tmp")
    )


def test_invalid_output_extension(tmp_path):

    with pytest.raises(ValueError):

        write_json(
            chunk_resume(SAMPLE_RESUME),
            tmp_path / "resume.txt",
        )


def test_cli_success(
    tmp_path,
    capsys,
):

    source = tmp_path / "resume.txt"

    source.write_text(
        SAMPLE_RESUME,
        encoding="utf-8",
    )

    output = tmp_path / "resume.json"

    result = main([

        str(source),

        "--out",

        str(output),

    ])

    assert result == 0

    assert output.exists()

    assert (
        "Status: completed"
        in capsys.readouterr().out
    )


def test_cli_failure(
    tmp_path,
    capsys,
):

    result = main([

        str(tmp_path / "missing.pdf"),

    ])

    assert result == 1

    assert (
        "Resume ingestion failed"
        in capsys.readouterr().err
    )


# ==============================================
# PDF extraction
# ==============================================


def test_pdf_ingestion(tmp_path):

    from reportlab.pdfgen import canvas

    path = tmp_path / "resume.pdf"

    pdf = canvas.Canvas(str(path))

    y = 800

    for line in SAMPLE_RESUME.split("\n"):

        pdf.drawString(40, y, line)

        y -= 18

    pdf.save()

    chunks = ingest_file(path)

    assert any(

        "40%" in chunk.text

        and chunk.is_claim

        for chunk in chunks

    )


def test_blank_pdf_rejected(tmp_path):

    from reportlab.pdfgen import canvas

    path = tmp_path / "blank.pdf"

    pdf = canvas.Canvas(str(path))

    pdf.rect(50, 50, 100, 100)

    pdf.save()

    with pytest.raises(
        ValueError,
        match="No usable text",
    ):

        extract_text(path)


def test_corrupted_pdf_rejected(tmp_path):

    path = tmp_path / "corrupted.pdf"

    path.write_bytes(
        b"not a valid PDF"
    )

    with pytest.raises(ValueError):

        extract_text(path)


def test_encrypted_pdf_rejected(tmp_path):

    from pypdf import PdfWriter

    path = tmp_path / "encrypted.pdf"

    writer = PdfWriter()

    writer.add_blank_page(
        width=300,
        height=400,
    )

    writer.encrypt("test-password")

    with path.open("wb") as file:

        writer.write(file)

    with pytest.raises(
        ValueError,
        match="Password-protected",
    ):

        extract_text(path)

        # ==============================================
# Batch 1.1 — Technical claim regression tests
# ==============================================


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "Built an MCP server exposing 5 tools",
            True,
        ),
        (
            "Designed a 15-question, 45-run evaluation harness",
            True,
        ),
        (
            "Achieved 45/45 correct with zero fabricated hashes",
            True,
        ),
        (
            "Fixed a truncation bug improving results from 0/3 to 3/3",
            True,
        ),
        (
            "Engineered Python log processor for 50GB files",
            True,
        ),
        (
            "Reduced space complexity from O(N) to O(1)",
            True,
        ),
        (
            "Evaluated 100,000 sensor readings",
            True,
        ),
        (
            "Completed 45 evaluation runs with zero failures",
            True,
        ),
        (
            "Developed using Python 3.11",
            False,
        ),
        (
            "Implemented GPT-4 integration",
            False,
        ),
        (
            "Built an application using YOLOv8",
            False,
        ),
        (
            "Tech Stack: Python, FastAPI, Docker",
            False,
        ),
        (
            "Worked on a project during 2026",
            False,
        ),
        (
            "Developed a RAG chatbot using FAISS",
            False,
        ),
        (
            "Optimized an algorithm",
            False,
        ),
    ],
)
def test_technical_claim_regression(text, expected):

    assert is_claim(
        text,
        "projects",
    ) is expected

    # ==============================================
# Batch 1.1 — Resume extraction quality tests
# ==============================================


from ingest.chunk import (
    remove_candidate_header,
    classify_combined_section,
    is_experience_title,
)


def test_candidate_name_after_summary_heading():

    resume = """
PROFESSIONAL SUMMARY
Asha Rao
9876543210 | asha@example.com | LinkedIn | GitHub

AI Engineer experienced in building RAG systems.

SKILLS
Python, FastAPI
"""

    chunks = chunk_resume(resume)

    combined = " ".join(
        chunk.text
        for chunk in chunks
    )

    assert "Asha Rao" not in combined
    assert "9876543210" not in combined
    assert "asha@example.com" not in combined
    assert "LinkedIn" not in combined

    assert "AI Engineer experienced" in combined


def test_candidate_header_preserves_summary():

    resume = """
PROFESSIONAL SUMMARY
AI Engineer experienced in machine learning.

SKILLS
Python
"""

    result = remove_candidate_header(
        resume
    )

    assert (
        "AI Engineer experienced in machine learning."
        in result
    )


@pytest.mark.parametrize(
    "heading",
    [
        "EDUCATION & SKILLS",
        "Education and Skills",
        "Education / Skills",
        "Skills & Education",
        "Education & Technical Skills",
    ],
)
def test_combined_section_heading(heading):

    assert (
        heading_for(heading)
        == "education_skills"
    )


def test_combined_section_classification():

    resume = """
EDUCATION & SKILLS
B.E. Electronics Engineering
Example University | 2025
AI Engineering Certification
Languages: Python, SQL
Agentic Systems: MCP, Gemini API
RAG & Retrieval: FAISS, Embeddings
Frameworks: FastAPI, LangChain
"""

    chunks = chunk_resume(resume)

    sections = {
        chunk.section
        for chunk in chunks
    }

    assert "education" in sections
    assert "certifications" in sections
    assert "skills" in sections

    assert "education_skills" not in sections

    assert any(
        chunk.section == "education"
        and "Example University" in chunk.text
        for chunk in chunks
    )

    assert any(
        chunk.section == "certifications"
        and "AI Engineering Certification"
        in chunk.text
        for chunk in chunks
    )

    assert any(
        chunk.section == "skills"
        and "FAISS" in chunk.text
        for chunk in chunks
    )


def test_combined_section_does_not_pollute_summary():

    resume = """
SUMMARY
AI Engineer experienced in RAG.

EDUCATION & SKILLS
Example University
Languages: Python, SQL
"""

    chunks = chunk_resume(resume)

    summary = " ".join(
        chunk.text
        for chunk in chunks
        if chunk.section == "summary"
    )

    assert "Example University" not in summary
    assert "Languages:" not in summary


def test_combined_section_helper():

    sections = classify_combined_section(
        [
            "Example University",
            "AI Engineering Certification",
            "Languages: Python, SQL",
        ]
    )

    assert [
        section
        for section, _ in sections
    ] == [
        "education",
        "certifications",
        "skills",
    ]


def test_long_experience_title():

    title = (
        "AI / IoT Developer Intern — "
        "Example Technologies Pvt Ltd "
        "Feb 2025 – May 2025"
    )

    assert is_experience_title(title)


def test_technology_stack_is_not_experience_title():

    assert not is_experience_title(
        "Tech Stack: Python, FastAPI, Docker"
    )


def test_experience_context_after_technology_stack():

    resume = """
EXPERIENCE

Data Science Consultant — Company A July 2025 – Feb 2026
- Developed churn prediction models.
Tech Stack: Python, CatBoost, SMOTE, SQL
AI / IoT Developer Intern — Company B Feb 2025 – May 2025
- Developed a Flutter application connecting ESP32 devices.
- Integrated Gemini API into IoT workflows.
Tech Stack: Flutter, Dart, ESP32
"""

    chunks = chunk_resume(resume)

    flutter_chunks = [
        chunk
        for chunk in chunks
        if "Developed a Flutter application"
        in chunk.text
    ]

    assert len(flutter_chunks) == 1

    text = flutter_chunks[0].text

    assert "Company B" in text
    assert "Company A" not in text
    assert "CatBoost" not in text
    assert "SMOTE" not in text


def test_technology_stack_retains_company_context():

    resume = """
EXPERIENCE
AI Engineer — Company A 2025
- Built a chatbot using RAG.
Tech Stack: Python, FAISS, Gemini API
"""

    chunks = chunk_resume(resume)

    stack_chunks = [
        chunk
        for chunk in chunks
        if "Tech Stack:" in chunk.text
    ]

    assert len(stack_chunks) == 1

    assert "Company A" in stack_chunks[0].text

    assert stack_chunks[0].is_claim is False


def test_project_context_after_technology_stack():

    resume = """
PROJECTS
Document Assistant
- Developed a RAG chatbot using FAISS.
Tech Stack: Python, FAISS
Object Detection
- Built a detection system using YOLOv8.
Tech Stack: Python, OpenCV
"""

    chunks = chunk_resume(resume)

    detection = [
        chunk.text
        for chunk in chunks
        if "Built a detection system" in chunk.text
    ]

    assert len(detection) == 1

    assert "Object Detection" in detection[0]

    assert "Document Assistant" not in detection[0]

    assert "FAISS" not in detection[0]


def test_remove_standalone_social_labels():

    assert scrub_contact(
        "LinkedIn | GitHub"
    ) == ""


def test_remove_project_social_link_suffix():

    result = scrub_contact(
        "Document Assistant GitHub ↗"
    )

    assert result == "Document Assistant"


def test_preserve_meaningful_github_reference():

    text = (
        "Built an application using GitHub API"
    )

    assert scrub_contact(text) == text


@pytest.mark.parametrize(
    "raw, expected",
    [
        (
            "hand-\nbuilt MCP server",
            "hand-built MCP server",
        ),
        (
            "imbalanced-\nlearn library",
            "imbalanced-learn library",
        ),
        (
            "end-to-end application",
            "end-to-end application",
        ),
        (
            "cross-platform development",
            "cross-platform development",
        ),
    ],
)
def test_hyphenated_pdf_line_repair(
    raw,
    expected,
):

    assert clean_text(raw) == expected


def test_preserve_short_skills():

    resume = """
SKILLS
C
R
Go
AI
ML
C#
"""

    chunks = chunk_resume(resume)

    actual = {
        chunk.text
        for chunk in chunks
    }

    assert actual == {
        "C",
        "R",
        "Go",
        "AI",
        "ML",
        "C#",
    }


def test_wrapped_bullet_with_uppercase_acronym():

    resume = """
PROJECTS
Machine Learning Pipeline
- Built a predictive maintenance system covering the full cycle from
EDA to model evaluation.
"""

    chunks = chunk_resume(resume)

    assert any(
        "from EDA to model evaluation."
        in chunk.text
        for chunk in chunks
    )


def test_project_claim_preserved_after_chunking():

    resume = """
PROJECTS
Repository Analysis Agent GitHub ↗
- Built an MCP server exposing 5 tools.
- Achieved 45/45 correct evaluation results.
- Reduced space complexity from O(N) to O(1).
"""

    chunks = chunk_resume(resume)

    claims = [
        chunk
        for chunk in chunks
        if chunk.is_claim
    ]

    assert len(claims) == 3

    assert all(
        "Repository Analysis Agent"
        in chunk.text
        for chunk in claims
    )

    assert all(
        "GitHub ↗" not in chunk.text
        for chunk in claims
    )


def test_improved_chunking_schema_compatibility():

    from agent.tools import ResumeChunk

    resume = """
SUMMARY
Asha Rao
asha@example.com | LinkedIn | GitHub

AI Engineer experienced in machine learning.

EDUCATION & SKILLS
Example University
Languages: Python, SQL

PROJECTS
Document Assistant GitHub ↗
- Built a RAG system processing 2000 PDFs.
"""

    records = to_records(
        chunk_resume(resume)
    )

    converted = [
        ResumeChunk(**record)
        for record in records
    ]

    assert len(converted) == len(records)

    assert all(
        set(record) == {
            "id",
            "section",
            "text",
            "is_claim",
        }
        for record in records
    )