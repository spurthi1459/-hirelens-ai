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