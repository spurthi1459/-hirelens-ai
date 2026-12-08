"""Section-aware resume chunking and contact filtering."""

from __future__ import annotations

import re

from dataclasses import dataclass

from ingest.claims import is_claim
from ingest.parse_resume import clean_text


MAX_CHUNK_CHARS = 500

MAX_CHUNKS = 300


SECTION_ALIASES = {

    "summary": {
        "summary",
        "profile",
        "objective",
        "career objective",
        "professional summary",
        "about me",
        "professional profile",
    },

    "experience": {
        "experience",
        "work experience",
        "professional experience",
        "employment",
        "employment history",
        "internships",
        "internship experience",
        "work history",
        "relevant experience",
    },

    "projects": {
        "projects",
        "personal projects",
        "academic projects",
        "technical projects",
        "key projects",
        "selected projects",
        "project experience",
    },

    "skills": {
        "skills",
        "technical skills",
        "tech stack",
        "technologies",
        "core competencies",
        "key skills",
        "programming skills",
        "technical expertise",
    },

    "education": {
        "education",
        "academic background",
        "academics",
        "qualifications",
        "educational qualifications",
    },

    "certifications": {
        "certifications",
        "certificates",
        "courses",
        "training",
        "certifications and training",
    },

    "achievements": {
        "achievements",
        "awards",
        "accomplishments",
        "honors",
        "honours",
        "awards and achievements",
    },

    "personal": {
        "personal details",
        "personal information",
        "contact",
        "contact details",
        "contact information",
    },

    "references": {
        "references",
        "professional references",
    },

    "other": {
        "publications",
        "volunteering",
        "leadership",
        "activities",
        "extracurricular activities",
        "interests",
        "languages",
    },
}


EXCLUDED_SECTIONS = {
    "personal",
    "references",
}


CONNECTORS = {
    "and", "or", "by", "with",
    "using", "of", "to", "for",
    "in", "on", "the", "a", "an",
    "via", "from", "into", "over",
    "across", "through",
}


EMAIL_RE = re.compile(
    r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}",
    re.IGNORECASE,
)


URL_RE = re.compile(
    r"(?:"
    r"https?://\S+|"
    r"www\.\S+|"
    r"\b(?:linkedin|github|gitlab)\.com/\S+"
    r")",
    re.IGNORECASE,
)


PHONE_RE = re.compile(
    r"(?<![\w.,])"
    r"\+?\d[\d ().-]{7,}\d"
    r"(?![\w.,])"
)


BULLET_RE = re.compile(
    r"^(?:-\s+|\d+[.)]\s+)"
)


DESCRIPTION_RE = re.compile(
    r"^(?:"
    r"built|developed|implemented|"
    r"designed|created|worked|"
    r"trained|deployed|optimized|"
    r"reduced|improved|used|"
    r"managed|led|automated|"
    r"responsible|integrated|"
    r"processed|evaluated|"
    r"achieved|performed|"
    r"analyzed|analysed|wrote"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Chunk:

    id: str
    section: str
    text: str
    is_claim: bool


def scrub_contact(line: str) -> str:

    line = EMAIL_RE.sub(" ", line)

    line = URL_RE.sub(" ", line)

    def remove_phone(match: re.Match) -> str:

        value = match.group()

        digits = sum(
            char.isdigit()
            for char in value
        )

        if 10 <= digits <= 15:
            return " "

        return value

    line = PHONE_RE.sub(
        remove_phone,
        line,
    )

    line = re.sub(
        r"\s{2,}",
        " ",
        line,
    )

    return line.strip(" |,;")


def heading_for(line: str) -> str | None:

    line = line.strip()

    if not line:
        return None

    if BULLET_RE.match(line):
        return None

    line = line.strip("#* _: ")

    key = re.sub(
        r"\s+",
        " ",
        line.lower(),
    )

    key = key.replace("&", "and")

    for section, aliases in SECTION_ALIASES.items():

        if key in aliases:
            return section

    return None


def split_sections(
    text: str,
) -> list[tuple[str, list[str]]]:

    sections = []

    current = "header"

    buffer = []

    for line in text.split("\n"):

        heading = heading_for(line)

        if heading is not None:

            if any(x.strip() for x in buffer):

                sections.append(
                    (current, buffer)
                )

            current = heading

            buffer = []

        else:

            buffer.append(line)

    if any(x.strip() for x in buffer):

        sections.append(
            (current, buffer)
        )

    return sections


def continues_previous(
    previous: str,
    current: str,
) -> bool:

    if not previous or not current:
        return False

    if current[0].islower():
        return True

    if previous.rstrip().endswith(","):
        return True

    last_word = (
        previous.split()[-1]
        .lower()
        .strip(",;:")
    )

    return last_word in CONNECTORS


def looks_like_title(line: str) -> bool:

    if len(line) > 120:
        return False

    if len(line.split()) > 12:
        return False

    if line.endswith((".", "?", "!")):
        return False

    if DESCRIPTION_RE.match(line):
        return False

    return True


def chunk_section(
    section: str,
    lines: list[str],
) -> list[str]:

    if section == "skills":

        return [
            BULLET_RE.sub("", line.strip())
            for line in lines
            if line.strip()
        ]

    if section in {
        "education",
        "certifications",
        "achievements",
    }:

        return [
            BULLET_RE.sub("", line.strip())
            for line in lines
            if line.strip()
        ]

    chunks = []

    title = ""

    title_used = False

    paragraph = []

    last_was_bullet = False

    def flush_paragraph() -> None:

        nonlocal paragraph
        nonlocal title_used

        if not paragraph:
            return

        body = " ".join(paragraph)

        if title:

            chunks.append(
                f"{title}: {body}"
            )

            title_used = True

        else:

            chunks.append(body)

        paragraph = []

    def flush_unused_title() -> None:

        nonlocal title_used

        if title and not title_used:

            chunks.append(title)

            title_used = True

    for raw in lines:

        line = raw.strip()

        if not line:

            flush_paragraph()

            last_was_bullet = False

            continue

        if BULLET_RE.match(line):

            flush_paragraph()

            body = BULLET_RE.sub(
                "",
                line,
                count=1,
            ).strip()

            if not body:
                continue

            if title:

                chunks.append(
                    f"{title}: {body}"
                )

                title_used = True

            else:

                chunks.append(body)

            last_was_bullet = True

            continue

        if (
            last_was_bullet
            and chunks
            and continues_previous(
                chunks[-1],
                line,
            )
        ):

            chunks[-1] += f" {line}"

            continue

        last_was_bullet = False

        if (
            section in {"experience", "projects"}
            and looks_like_title(line)
        ):

            flush_paragraph()

            flush_unused_title()

            title = line

            title_used = False

        else:

            paragraph.append(line)

    flush_paragraph()

    flush_unused_title()

    return chunks


def split_long(
    text: str,
    limit: int = MAX_CHUNK_CHARS,
) -> list[str]:

    if type(limit) is not int or limit < 1:

        raise ValueError(
            "Chunk limit must be a positive integer."
        )

    text = " ".join(text.split())

    if not text:
        return []

    parts = []

    while len(text) > limit:

        window = text[:limit]

        sentence_break = max(
            window.rfind(". "),
            window.rfind("? "),
            window.rfind("! "),
        )

        if sentence_break >= limit // 2:

            cut = sentence_break + 1

        else:

            space_break = window.rfind(" ")

            if space_break >= limit // 2:

                cut = space_break

            else:

                cut = limit

        part = text[:cut].strip()

        if part:
            parts.append(part)

        text = text[cut:].strip()

    if text:
        parts.append(text)

    return parts


def chunk_resume(
    text: str,
) -> list[Chunk]:

    text = clean_text(text)

    scrubbed = "\n".join(
        scrub_contact(line)
        for line in text.split("\n")
    )

    sections = split_sections(scrubbed)

    chunks = []

    seen = set()

    has_known_section = any(
        section != "header"
        for section, _ in sections
    )

    if not has_known_section:

        raise ValueError(
            "No recognizable resume sections found. "
            "Use headings such as Experience, "
            "Projects, Skills or Education."
        )

    for section, lines in sections:

        if section == "header":
            continue

        if section in EXCLUDED_SECTIONS:
            continue

        for piece in chunk_section(
            section,
            lines,
        ):

            for part in split_long(piece):

                if len(part) < 3:
                    continue

                key = (
                    section,
                    part.casefold(),
                )

                if key in seen:
                    continue

                seen.add(key)

                if len(chunks) >= MAX_CHUNKS:

                    raise ValueError(
                        "Resume exceeds the supported "
                        "number of chunks."
                    )

                chunks.append(
                    Chunk(
                        id=f"c{len(chunks) + 1}",
                        section=section,
                        text=part,
                        is_claim=is_claim(
                            part,
                            section,
                        ),
                    )
                )

    return chunks


def to_records(
    chunks: list[Chunk],
) -> list[dict]:

    return [

        {
            "id": chunk.id,
            "section": chunk.section,
            "text": chunk.text,
            "is_claim": chunk.is_claim,
        }

        for chunk in chunks
    ]