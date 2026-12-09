"""Load interview transcripts and identify eligible assessment evidence."""

from __future__ import annotations

import json
import re

from dataclasses import dataclass
from pathlib import Path
from typing import Any


def normalize_text(text: str) -> str:
    """Normalize text for evidence matching."""

    text = text.casefold()
    text = re.sub(r"[^\w\s%]", " ", text)

    return " ".join(text.split())


@dataclass(frozen=True)
class Utterance:
    turn: int
    speaker: str
    text: str


@dataclass(frozen=True)
class Question:
    number: int
    skill: str
    difficulty: int
    text: str
    turn: int
    mode: str
    dimension: str = "unspecified"
    resume_claim_id: str | None = None


@dataclass(frozen=True)
class AnswerEvidence:
    skill: str
    question_number: int
    question: str
    difficulty: int
    turn: int
    text: str
    original_quote: str
    dimension: str = "unspecified"
    resume_claim_id: str | None = None


@dataclass
class Transcript:
    interview_id: str
    job_id: str
    resume_id: str

    skills: dict[str, dict[str, Any]]

    utterances: list[Utterance]
    questions: list[Question]

    non_answer_turns: dict[int, str]
    skipped_questions: dict[int, dict[str, Any]]

    evidence: list[AnswerEvidence]

    elapsed_minutes: float
    end_reason: str

    @property
    def question_count(self) -> int:
        return len(self.questions)

    @property
    def answered_count(self) -> int:
        return len({
            item.question_number
            for item in self.evidence
        })

    @property
    def skipped_count(self) -> int:
        return len(self.skipped_questions)

    @property
    def unanswered_count(self) -> int:
        return max(
            0,
            self.question_count
            - self.answered_count
            - self.skipped_count,
        )

    def assessed_skills(self) -> list[str]:
        """Return skills with verified assessment evidence."""

        eligible = {
            item.skill
            for item in self.evidence
        }

        return [
            name
            for name in self.skills
            if name in eligible
        ]

    def evidence_for_skill(
        self,
        skill: str,
    ) -> list[AnswerEvidence]:
        return [
            item
            for item in self.evidence
            if item.skill == skill
        ]

    def candidate_utterances(self) -> list[Utterance]:
        """Return candidate utterances, including non-answers."""

        return [
            item
            for item in self.utterances
            if item.speaker == "candidate"
        ]

    def question_status(self, number: int) -> str:
        if number in self.skipped_questions:
            return "skipped"

        if any(
            item.question_number == number
            for item in self.evidence
        ):
            return "answered"

        return "unanswered"

    def text_for_prompt(
        self,
        skills: list[str] | None = None,
    ) -> str:
        """Return only eligible question-and-answer evidence."""

        selected = (
            set(skills)
            if skills is not None
            else set(self.assessed_skills())
        )

        records = []

        for item in self.evidence:
            if item.skill not in selected:
                continue

            records.append({
                "skill": item.skill,
                "question_number": item.question_number,
                "difficulty": item.difficulty,
                "dimension": item.dimension,
                "resume_claim_id": item.resume_claim_id,
                "question": item.question,
                "candidate_turn": item.turn,
                "candidate_answer": item.text,
            })

        return json.dumps(
            records,
            ensure_ascii=False,
            indent=2,
        )


def _parse_utterances(
    raw: list[dict],
) -> list[Utterance]:

    return [
        Utterance(
            turn=int(item["turn"]),
            speaker=str(item["speaker"]),
            text=str(item["text"]),
        )
        for item in raw
    ]


VALID_DIMENSIONS = {
    "unspecified",
    "foundational",
    "technical_depth",
    "practical",
    "problem_solving",
    "resume_claim",
}


def _parse_dimension(item: dict) -> str:

    dimension = item.get("dimension")

    if (
        isinstance(dimension, str)
        and dimension in VALID_DIMENSIONS
    ):
        return dimension

    return "unspecified"


def _parse_claim_id(item: dict) -> str | None:

    if _parse_dimension(item) != "resume_claim":
        return None

    claim_id = item.get("resume_claim_id")

    if isinstance(claim_id, str) and claim_id.strip():
        return claim_id.strip()

    return None


def _parse_questions(
    raw: list[dict],
) -> list[Question]:

    questions = [
        Question(
            number=int(item["number"]),
            skill=str(item["skill"]),
            difficulty=int(item["difficulty"]),
            text=str(item["text"]),
            turn=int(item["turn"]),
            mode=str(item.get("mode", "new")),
            dimension=_parse_dimension(item),
            resume_claim_id=_parse_claim_id(item),
        )
        for item in raw
    ]

    questions.sort(key=lambda item: item.number)

    numbers = [item.number for item in questions]

    if len(numbers) != len(set(numbers)):
        raise ValueError("Duplicate question numbers.")

    if any(
        current.turn > following.turn
        for current, following in zip(
            questions,
            questions[1:],
        )
    ):
        raise ValueError("Question turns are out of order.")

    return questions


def _question_for_turn(
    questions: list[Question],
    turn: int,
) -> Question | None:
    """
    Identify the question active when a candidate answered.

    A question recorded at candidate turn 1 was asked
    after the candidate's turn 1 response.
    """

    eligible = [
        question
        for question in questions
        if question.turn < turn
    ]

    return eligible[-1] if eligible else None


def _extract_evidence(
    skills: dict,
    utterances: list[Utterance],
    questions: list[Question],
    non_answer_turns: dict[int, str],
    skipped_questions: dict[int, dict],
) -> list[AnswerEvidence]:

    candidate_by_turn = {}

    for utterance in utterances:
        if utterance.speaker == "candidate":
            candidate_by_turn.setdefault(
                utterance.turn,
                [],
            ).append(utterance)

    results = []
    seen = set()

    for skill, info in skills.items():

        for item in info.get("evidence", []):

            turn = int(item["turn"])
            quote = str(item["quote"]).strip()

            if turn in non_answer_turns:
                continue

            normalized_quote = normalize_text(quote)

            if not normalized_quote:
                continue

            question = _question_for_turn(
                questions,
                turn,
            )

            if question is None:
                continue

            if question.skill != skill:
                continue

            if question.number in skipped_questions:
                continue

            matches = [
                utterance
                for utterance in candidate_by_turn.get(
                    turn, []
                )
                if (
                    f" {normalized_quote} "
                    in f" {normalize_text(utterance.text)} "
                )
            ]

            if len(matches) != 1:
                continue

            key = (
                skill,
                question.number,
                turn,
                normalized_quote,
            )

            if key in seen:
                continue

            seen.add(key)

            results.append(
                AnswerEvidence(
                    skill=skill,
                    question_number=question.number,
                    question=question.text,
                    difficulty=question.difficulty,
                    turn=turn,
                    text=matches[0].text,
                    original_quote=quote,
                    dimension=question.dimension,
                    resume_claim_id=question.resume_claim_id,
                )
            )

    return sorted(
        results,
        key=lambda item: (
            item.question_number,
            item.turn,
        ),
    )


def parse_transcript(raw: dict) -> Transcript:
    """Convert a Phase 1 transcript into evaluation input."""

    if not isinstance(raw, dict):
        raise ValueError(
            "Transcript must be a JSON object."
        )

    interview_id = str(
        raw.get("interview_id", "")
    ).strip()

    if not interview_id:
        raise ValueError("Missing interview_id.")

    skills = raw.get("skills", {})

    if not isinstance(skills, dict):
        raise ValueError("Invalid skills object.")

    utterances = _parse_utterances(
        raw.get("utterances", [])
    )

    questions = _parse_questions(
        raw.get("question_history", [])
    )

    non_answer_turns = {
        int(turn): str(reason)
        for turn, reason in raw.get(
            "non_answer_turns", {}
        ).items()
    }

    skipped_questions = {
        int(number): item
        for number, item in raw.get(
            "skipped_questions", {}
        ).items()
    }

    evidence = _extract_evidence(
        skills=skills,
        utterances=utterances,
        questions=questions,
        non_answer_turns=non_answer_turns,
        skipped_questions=skipped_questions,
    )

    return Transcript(
        interview_id=interview_id,
        job_id=str(raw.get("job_id", "")),
        resume_id=str(raw.get("resume_id", "")),
        skills=skills,
        utterances=utterances,
        questions=questions,
        non_answer_turns=non_answer_turns,
        skipped_questions=skipped_questions,
        evidence=evidence,
        elapsed_minutes=float(
            raw.get("elapsed_minutes", 0)
        ),
        end_reason=str(
            raw.get("end_reason", "unknown")
        ),
    )


def load_transcript(
    path: str | Path,
) -> Transcript:
    """Read a saved interview JSON file."""

    path = Path(path)

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as file:
        raw = json.load(file)

    return parse_transcript(raw)