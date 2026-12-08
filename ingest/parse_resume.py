"""Resume text extraction and normalization."""

from __future__ import annotations

import re
from pathlib import Path

from pypdf import PdfReader


SUPPORTED_FORMATS = {".pdf", ".txt", ".md"}

MAX_FILE_BYTES = 10 * 1024 * 1024

MAX_PDF_PAGES = 30

MAX_TEXT_CHARS = 200_000

BULLET_CHARS = "\u2022\u25aa\u25cf\u25e6\u2023\u2219\u00b7"

ZERO_WIDTH = dict.fromkeys(
    map(ord, "\u200b\u200c\u200d\ufeff"),
    None,
)


def repair_hyphenated_lines(text: str) -> str:
    """Join wrapped hyphenated words while preserving the hyphen."""

    return re.sub(
        r"(?<=[A-Za-z])-[ \t]*\n[ \t]*(?=[a-z])",
        "-",
        text,
    )


def clean_text(raw: str) -> str:

    if not isinstance(raw, str):
        raise TypeError("Resume text must be a string.")

    text = (
        raw.replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\u00a0", " ")
        .translate(ZERO_WIDTH)
    )

    lines = []

    for line in text.split("\n"):

        line = line.strip()

        line = re.sub(
            r"^[" + re.escape(BULLET_CHARS) + r"]\s*",
            "- ",
            line,
        )

        line = re.sub(
            r"^[*\u2013\u2014]\s+",
            "- ",
            line,
        )

        line = re.sub(
            r"[ \t]+",
            " ",
            line,
        )

        lines.append(line)

    text = "\n".join(lines)

    text = repair_hyphenated_lines(text)

    return re.sub(
        r"\n{3,}",
        "\n\n",
        text,
    ).strip()


def extract_pdf(path: Path) -> str:

    try:

        reader = PdfReader(str(path))

        if reader.is_encrypted:

            raise ValueError(
                "Password-protected PDFs are not supported."
            )

        if len(reader.pages) > MAX_PDF_PAGES:

            raise ValueError(
                f"PDF exceeds {MAX_PDF_PAGES} pages."
            )

        pages = []

        total_chars = 0

        for page in reader.pages:

            text = page.extract_text() or ""

            total_chars += len(text)

            if total_chars > MAX_TEXT_CHARS:

                raise ValueError(
                    "Extracted resume text is too large."
                )

            pages.append(text)

        raw = "\n\n".join(pages)

    except ValueError:
        raise

    except Exception as exc:

        raise ValueError(
            "Unable to read PDF resume."
        ) from exc

    if len(raw.strip()) < 20:

        raise ValueError(
            "No usable text found in PDF. "
            "Scanned resumes require OCR, "
            "which is currently unsupported."
        )

    return raw


def extract_text(path: str | Path) -> str:

    path = Path(path)

    if not path.is_file():

        raise FileNotFoundError(
            f"Resume file not found: {path}"
        )

    suffix = path.suffix.lower()

    if suffix not in SUPPORTED_FORMATS:

        raise ValueError(
            f"Unsupported resume format: {suffix}. "
            "Use PDF, TXT or MD."
        )

    if path.stat().st_size > MAX_FILE_BYTES:

        raise ValueError(
            "Resume exceeds the 10 MB file limit."
        )

    if suffix == ".pdf":

        raw = extract_pdf(path)

    else:

        try:

            raw = path.read_text(
                encoding="utf-8-sig"
            )

        except UnicodeDecodeError as exc:

            raise ValueError(
                "Text resumes must use UTF-8 encoding."
            ) from exc

    if len(raw) > MAX_TEXT_CHARS:

        raise ValueError(
            "Resume text exceeds the supported size."
        )

    cleaned = clean_text(raw)

    if not cleaned:

        raise ValueError(
            "Resume contains no usable text."
        )

    return cleaned