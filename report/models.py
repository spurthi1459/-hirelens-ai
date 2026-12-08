"""Typed models for evidence-based interview evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal


AssessmentStatus = Literal[
    "scored",
    "not_assessed",
    "skipped",
    "unscored",
]

REPORT_SCHEMA_VERSION = "1.0.0"


@dataclass(frozen=True)
class CriterionResult:
    skill: str
    criterion: str

    status: AssessmentStatus = "unscored"

    score: int | None = None
    justification: str = ""

    quote: str | None = None
    turn: int | None = None
    question_number: int | None = None
    difficulty: int | None = None

    error: str | None = None

    @property
    def valid(self) -> bool:
        return self.status in (
            "scored",
            "not_assessed",
            "skipped",
        )

    @property
    def scored(self) -> bool:
        return (
            self.status == "scored"
            and self.score is not None
        )

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Evaluation:
    interview_id: str

    results: dict[
        str,
        dict[str, CriterionResult]
    ]

    attempts: int = 0
    model: str = "unknown"

    errors: list[str] = field(
        default_factory=list
    )

    @property
    def scored_count(self) -> int:
        return sum(
            result.scored
            for criteria in self.results.values()
            for result in criteria.values()
        )

    @property
    def unscored_count(self) -> int:
        return sum(
            result.status == "unscored"
            for criteria in self.results.values()
            for result in criteria.values()
        )

    @property
    def status(self) -> str:

        if self.unscored_count:
            if self.scored_count:
                return "partial"

            return "failed"

        if not self.scored_count:
            return "insufficient_evidence"

        return "completed"

    def to_dict(self) -> dict:
        return {
            "schema_version": REPORT_SCHEMA_VERSION,
            "interview_id": self.interview_id,
            "model": self.model,
            "attempts": self.attempts,
            "status": self.status,
            "scored_count": self.scored_count,
            "unscored_count": self.unscored_count,
            "errors": self.errors,
            "results": {
                skill: {
                    criterion: result.to_dict()
                    for criterion, result
                    in criteria.items()
                }
                for skill, criteria
                in self.results.items()
            },
        }