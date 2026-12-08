"""Deterministic detection of probe-worthy resume claims."""

from __future__ import annotations

import re


NON_CLAIM_SECTIONS = {
    "header",
    "skills",
    "education",
    "certifications",
    "personal",
    "references",
}


NUMBER = r"\d[\d,]*(?:\.\d+)?"


ACTION_RE = re.compile(
    r"\b(?:"
    r"built|developed|implemented|"
    r"reduced|improved|increased|"
    r"decreased|optimized|optimised|"
    r"achieved|processed|handled|"
    r"trained|deployed|launched|"
    r"automated|designed|created|"
    r"scaled|saved|accelerated|"
    r"managed|led|served|"
    r"evaluated|classified|"
    r"boosted|cut|maintained|"
    r"engineered|exposed|exposing|"
    r"diagnosed|fixed|resolved|"
    r"measured|benchmarked|tested|"
    r"validated|ran|executed|"
    r"integrated|delivered|"
    r"generated|supported|"
    r"reducing|improving|"
    r"eliminated|completed"
    r")\b",
    re.IGNORECASE,
)


METRIC_RE = re.compile(
    rf"(?<![\w.]){NUMBER}\s*"
    r"(?:"
    r"%|x\b|ms\b|"
    r"seconds?\b|minutes?\b|"
    r"hours?\b|days?\b|"
    r"gb\b|mb\b|tb\b|"
    r"users?\b|customers?\b|"
    r"requests?\b|records?\b|"
    r"rows?\b|documents?\b|"
    r"pdfs?\b|images?\b|"
    r"samples?\b|datasets?\b|"
    r"endpoints?\b|models?\b|"
    r"members?\b|engineers?\b|"
    r"interns?\b|tools?\b|"
    r"functions?\b|queries\b|"
    r"questions?\b|runs?\b|"
    r"tests?\b|cases?\b|"
    r"failures?\b|errors?\b|"
    r"(?:sensor\s+)?readings?\b|features?\b|"
    r"tokens?\b|commits?\b|"
    r"files?\b|services?\b"
    r")",
    re.IGNORECASE,
)


SCALED_NUMBER_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*"
    r"(?:k|million|billion|thousand)\s+"
    r"(?:users?|records?|requests?|"
    r"documents?|rows?|images?|"
    r"customers?|tokens?|files?)\b",
    re.IGNORECASE,
)


BENCHMARK_RE = re.compile(
    r"\b\d+\s*/\s*\d+\b"
    r"|"
    r"\b\d+[-\s](?:question|run|test|case)s?\b",
    re.IGNORECASE,
)


COMPLEXITY_RE = re.compile(
    r"\bO\s*\([^)]{1,30}\)",
    re.IGNORECASE,
)


ZERO_RESULT_RE = re.compile(
    r"\b(?:zero|0)\s+"
    r"(?:fabricated|hallucinated|"
    r"incorrect|failed|step-cap|"
    r"failures?|errors?|timeouts?)\b",
    re.IGNORECASE,
)


LEADERSHIP_RE = re.compile(
    r"\b(?:"
    r"led|managed|mentored|"
    r"supervised|coordinated|headed"
    r")\b.{0,100}\b(?:"
    r"team|group|members?|"
    r"interns?|engineers?|developers?"
    r")\b",
    re.IGNORECASE,
)


DEPLOYMENT_RE = re.compile(
    r"\b(?:"
    r"deployed|launched|shipped|released"
    r")\b.{0,120}\b(?:"
    r"production|live|public|"
    r"customers?|users?"
    r")\b",
    re.IGNORECASE,
)


AWARD_RE = re.compile(
    r"\b(?:"
    r"won|winner|awarded|finalist|"
    r"first place|second place|"
    r"third place|runner[- ]up|"
    r"ranked|top\s+\d+"
    r")\b",
    re.IGNORECASE,
)


def is_claim(
    text: str,
    section: str = "",
) -> bool:

    if not isinstance(text, str):
        return False

    section = section.strip().lower()

    if section in NON_CLAIM_SECTIONS:
        return False

    text = " ".join(text.split())

    if not text:
        return False

    if re.match(
        r"^(?:tech stack|technologies|tools used)\s*:",
        text,
        re.IGNORECASE,
    ):
        return False

    if LEADERSHIP_RE.search(text):
        return True

    if DEPLOYMENT_RE.search(text):
        return True

    if AWARD_RE.search(text):
        return True

    has_action = bool(
        ACTION_RE.search(text)
    )

    if not has_action:
        return False

    has_metric = bool(
        METRIC_RE.search(text)
        or SCALED_NUMBER_RE.search(text)
        or BENCHMARK_RE.search(text)
        or ZERO_RESULT_RE.search(text)
    )

    has_complexity_comparison = (
        len(COMPLEXITY_RE.findall(text)) >= 2
    )

    return (
        has_metric
        or has_complexity_comparison
    )