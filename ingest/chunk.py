"""Section-aware resume chunking and contact filtering."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ingest.claims import is_claim
from ingest.parse_resume import clean_text


MAX_CHUNK_CHARS = 500

MAX_CHUNKS = 300


# ==============================================
# SECTION DEFINITIONS
# ==============================================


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
    "education_skills": {
        "education and skills",
        "education and technical skills",
        "skills and education",
        "technical skills and education",
        "education skills",
        "education and certifications and skills",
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


# ==============================================
# CONTACT AND SOCIAL LINK PATTERNS
# ==============================================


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


SOCIAL_ONLY_RE = re.compile(
    r"^(?:(?:linkedin|github|gitlab|"
    r"portfolio|website|email|phone)"
    r"\s*[\u2197|,;:/\-\s]*)+$",
    re.IGNORECASE,
)


SOCIAL_SUFFIX_RE = re.compile(
    r"\s+(?:github|gitlab|linkedin|"
    r"portfolio|website)\s*\u2197\s*$",
    re.IGNORECASE,
)


NAME_RE = re.compile(
    r"^[^\W\d_]+(?:[.'-][^\W\d_]+)*"
    r"(?:\s+[^\W\d_]+"
    r"(?:[.'-][^\W\d_]+)*){1,4}$",
    re.UNICODE,
)


# ==============================================
# CONTENT CLASSIFICATION PATTERNS
# ==============================================


BULLET_RE = re.compile(
    r"^(?:-\s+|\d+[.)]\s+)"
)


DESCRIPTION_RE = re.compile(
    r"^(?:"
    r"built|developed|implemented|"
    r"designed|created|worked|"
    r"trained|deployed|optimized|"
    r"optimised|reduced|improved|"
    r"used|managed|led|automated|"
    r"responsible|integrated|"
    r"processed|evaluated|achieved|"
    r"performed|analyzed|analysed|"
    r"wrote|engineered|diagnosed|"
    r"fixed|delivered|supported|"
    r"handled|maintained|tested|"
    r"validated|generated|"
    r"collaborated|assisted|"
    r"contributed|conducted|"
    r"researched|developing"
    r")\b",
    re.IGNORECASE,
)


TECH_STACK_RE = re.compile(
    r"^(?:"
    r"tech(?:nology)? stack|"
    r"technologies(?: used)?|"
    r"tools(?: used)?|"
    r"technical stack|"
    r"stack"
    r")\s*:",
    re.IGNORECASE,
)


SKILL_LABEL_RE = re.compile(
    r"^(?:"
    r"languages|programming languages|"
    r"technical skills|skills|"
    r"agentic systems|agentic ai|"
    r"genai|generative ai|"
    r"rag\s*(?:&|and)\s*retrieval|"
    r"frameworks|libraries|"
    r"frameworks\s*(?:&|and)\s*libraries|"
    r"databases|backend|frontend|"
    r"cloud|devops|"
    r"devops\s*(?:&|and)\s*tools|"
    r"tools|technologies|"
    r"machine learning|deep learning|"
    r"data science|computer vision|"
    r"nlp|ai\s*(?:&|and)\s*ml|"
    r"platforms|operating systems"
    r")\s*:",
    re.IGNORECASE,
)


CERTIFICATION_RE = re.compile(
    r"\b(?:"
    r"certification|certificate|"
    r"certified|credential"
    r")\b",
    re.IGNORECASE,
)


EDUCATION_RE = re.compile(
    r"\b(?:"
    r"university|college|school|"
    r"institute|bachelor|master|"
    r"degree|diploma|cgpa|gpa|"
    r"b\.?\s?tech|m\.?\s?tech|"
    r"b\.?\s?e|m\.?\s?e|"
    r"b\.?\s?sc|m\.?\s?sc|"
    r"ph\.?\s?d|bca|mca|mba"
    r")\b",
    re.IGNORECASE,
)


ROLE_RE = re.compile(
    r"\b(?:"
    r"engineer|developer|intern|"
    r"consultant|analyst|scientist|"
    r"researcher|architect|manager|"
    r"specialist|trainee|associate|"
    r"designer|administrator|"
    r"lead|assistant"
    r")\b",
    re.IGNORECASE,
)


YEAR_RE = re.compile(
    r"\b(?:19|20)\d{2}\b"
)


MONTH_RE = re.compile(
    r"\b(?:"
    r"jan(?:uary)?|feb(?:ruary)?|"
    r"mar(?:ch)?|apr(?:il)?|may|"
    r"jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|"
    r"oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?|present|current"
    r")\b",
    re.IGNORECASE,
)


TITLE_SEPARATOR_RE = re.compile(
    r"\s(?:[-\u2013\u2014|])\s"
)


# ==============================================
# CHUNK SCHEMA
# ==============================================


@dataclass(frozen=True)
class Chunk:

    id: str
    section: str
    text: str
    is_claim: bool


# ==============================================
# CONTACT FILTERING
# ==============================================


def has_contact_details(line: str) -> bool:

    if EMAIL_RE.search(line):
        return True

    if URL_RE.search(line):
        return True

    for match in PHONE_RE.finditer(line):

        digits = sum(
            char.isdigit()
            for char in match.group()
        )

        if 10 <= digits <= 15:
            return True

    return False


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

    line = line.strip(" |,;")

    if SOCIAL_ONLY_RE.fullmatch(line):
        return ""

    line = SOCIAL_SUFFIX_RE.sub(
        "",
        line,
    )

    return line.strip(" |,;")


def looks_like_name(line: str) -> bool:

    line = line.strip()

    if len(line) > 70:
        return False

    if heading_for(line) is not None:
        return False

    if ROLE_RE.search(line):
        return False

    if DESCRIPTION_RE.match(line):
        return False

    if not NAME_RE.fullmatch(line):
        return False

    words = line.split()

    return all(
        word[0].isupper()
        for word in words
    )


def remove_candidate_header(
    text: str,
) -> str:
    """
    Remove probable candidate-name lines next to
    contact details near the beginning of a resume.

    Avoid removing arbitrary capitalized text.
    """

    lines = text.split("\n")

    remove_indices = set()

    scan_limit = min(
        len(lines),
        15,
    )

    for index in range(scan_limit):

        line = lines[index].strip()

        if not has_contact_details(line):
            continue

        # Inspect up to two preceding lines.
        for previous_index in range(
            index - 1,
            max(-1, index - 3),
            -1,
        ):

            previous = lines[
                previous_index
            ].strip()

            if not previous:
                continue

            if looks_like_name(previous):

                remove_indices.add(
                    previous_index
                )

            break

        # Handle names and contact information
        # appearing on the same line.
        cleaned = scrub_contact(line)

        if looks_like_name(cleaned):

            remove_indices.add(index)

        elif not cleaned:

            remove_indices.add(index)

    return "\n".join(
        line
        for index, line in enumerate(lines)
        if index not in remove_indices
    )


# ==============================================
# SECTION DETECTION
# ==============================================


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

    key = re.sub(
        r"\s*[&/]\s*",
        " and ",
        key,
    )

    key = " ".join(key.split())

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

            if any(
                item.strip()
                for item in buffer
            ):

                sections.append(
                    (current, buffer)
                )

            current = heading

            buffer = []

        else:

            buffer.append(line)

    if any(
        item.strip()
        for item in buffer
    ):

        sections.append(
            (current, buffer)
        )

    return sections


def classify_combined_section(
    lines: list[str],
) -> list[tuple[str, list[str]]]:
    """
    Separate education, certifications and skills
    inside a combined resume section.
    """

    result = []

    current = "education"

    buffer = []

    for raw in lines:

        line = raw.strip()

        if not line:
            continue

        body = BULLET_RE.sub(
            "",
            line,
            count=1,
        ).strip()

        if SKILL_LABEL_RE.match(body):

            section = "skills"

        elif TECH_STACK_RE.match(body):

            section = "skills"

        elif CERTIFICATION_RE.search(body):

            section = "certifications"

        elif EDUCATION_RE.search(body):

            section = "education"

        elif current == "certifications":

            section = "certifications"

        else:

            section = current

        if section != current:

            if buffer:

                result.append(
                    (current, buffer)
                )

            buffer = []

            current = section

        buffer.append(body)

    if buffer:

        result.append(
            (current, buffer)
        )

    return result


# ==============================================
# TITLE AND CONTINUATION DETECTION
# ==============================================


def continues_previous(
    previous: str,
    current: str,
) -> bool:

    if not previous or not current:
        return False

    if TECH_STACK_RE.match(current):
        return False

    if is_experience_title(current):
        return False

    if current[0].islower():
        return True

    if previous.rstrip().endswith(
        (",", "-", ";")
    ):
        return True

    last_word = (
        previous.split()[-1]
        .lower()
        .strip(",;:")
    )

    if last_word in CONNECTORS:
        return True

    # PDF extraction can wrap a sentence
    # before an uppercase acronym.
    if not previous.rstrip().endswith(
        (".", "?", "!")
    ):

        if not looks_like_title(current):
            return True

        if current.endswith(
            (".", "?", "!")
        ):
            return True

    return False


def is_experience_title(
    line: str,
) -> bool:

    if len(line) > 250:
        return False

    if BULLET_RE.match(line):
        return False

    if TECH_STACK_RE.match(line):
        return False

    if DESCRIPTION_RE.match(line):
        return False

    if not ROLE_RE.search(line):
        return False

    if line.endswith(
        (".", "?", "!")
    ):
        return False

    has_year = bool(
        YEAR_RE.search(line)
    )

    has_month = bool(
        MONTH_RE.search(line)
    )

    has_separator = bool(
        TITLE_SEPARATOR_RE.search(line)
    )

    return (
        has_year
        or has_month
        or has_separator
    )


def looks_like_title(line: str) -> bool:

    if not line:
        return False

    if BULLET_RE.match(line):
        return False

    if TECH_STACK_RE.match(line):
        return False

    if DESCRIPTION_RE.match(line):
        return False

    if is_experience_title(line):
        return True

    if len(line) > 160:
        return False

    if len(line.split()) > 16:
        return False

    if line.endswith(
        (".", "?", "!", ";", ",")
    ):
        return False

    if line[0].islower():
        return False

    return True


# ==============================================
# SECTION-AWARE CHUNKING
# ==============================================


def chunk_section(
    section: str,
    lines: list[str],
) -> list[str]:

    if section in {
        "skills",
        "education",
        "certifications",
        "achievements",
    }:

        return [
            BULLET_RE.sub(
                "",
                line.strip(),
                count=1,
            )
            for line in lines
            if line.strip()
        ]

    chunks = []

    title = ""

    title_used = False

    paragraph = []

    last_was_bullet = False

    def add_content(body: str) -> None:

        nonlocal title_used

        body = body.strip()

        if not body:
            return

        if title:

            chunks.append(
                f"{title}: {body}"
            )

            title_used = True

        else:

            chunks.append(body)

    def flush_paragraph() -> None:

        nonlocal paragraph

        if not paragraph:
            return

        add_content(
            " ".join(paragraph)
        )

        paragraph = []

    def flush_unused_title() -> None:

        nonlocal title_used

        if title and not title_used:

            chunks.append(title)

            title_used = True

    for index, raw in enumerate(lines):

        line = raw.strip()

        if not line:

            flush_paragraph()

            last_was_bullet = False

            continue

        # Technology stacks belong to the current
        # company or project, not a new title.
        if TECH_STACK_RE.match(line):

            flush_paragraph()

            add_content(line)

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

            add_content(body)

            last_was_bullet = True

            continue

        # Explicit experience boundaries take
        # precedence over continuation heuristics.
        if (
            section == "experience"
            and is_experience_title(line)
        ):

            flush_paragraph()

            flush_unused_title()

            title = line

            title_used = False

            last_was_bullet = False

            continue

        # A project title immediately followed
        # by a bullet starts a new project.
        next_line = ""

        for upcoming in lines[index + 1:]:

            if upcoming.strip():

                next_line = upcoming.strip()

                break

        if (
            section == "projects"
            and looks_like_title(line)
            and BULLET_RE.match(next_line)
            and (
                not last_was_bullet
                or not chunks
                or chunks[-1].rstrip().endswith(
                    (".", "?", "!")
                )
            )
        ):

            flush_paragraph()

            flush_unused_title()

            title = line

            title_used = False

            last_was_bullet = False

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
            section in {
                "experience",
                "projects",
            }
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


# ==============================================
# CHUNK SIZE MANAGEMENT
# ==============================================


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


# ==============================================
# MAIN RESUME CHUNKING PIPELINE
# ==============================================


def chunk_resume(
    text: str,
) -> list[Chunk]:

    text = clean_text(text)

    text = remove_candidate_header(text)

    scrubbed = "\n".join(
        scrub_contact(line)
        for line in text.split("\n")
    )

    raw_sections = split_sections(
        scrubbed
    )

    sections = []

    for section, lines in raw_sections:

        if section == "education_skills":

            sections.extend(
                classify_combined_section(
                    lines
                )
            )

        else:

            sections.append(
                (section, lines)
            )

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

                minimum_length = (
                    1
                    if section == "skills"
                    else 3
                )

                if len(part) < minimum_length:
                    continue

                if not any(
                    char.isalnum()
                    for char in part
                ):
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

                # Technology stack listings are
                # context, not achievements.
                is_stack = bool(
                    TECH_STACK_RE.match(part)
                    or re.search(
                        r":\s*(?:tech stack|"
                        r"technology stack|"
                        r"technologies|tools used)\s*:",
                        part,
                        re.IGNORECASE,
                    )
                )

                chunks.append(
                    Chunk(
                        id=f"c{len(chunks) + 1}",
                        section=section,
                        text=part,
                        is_claim=(
                            False
                            if is_stack
                            else is_claim(
                                part,
                                section,
                            )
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