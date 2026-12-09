
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from typing import Literal, Optional

from agent.limits import InterviewLimits

from agent.dimensions import (
    AssessmentDimension,
    validate_dimension,
)


Phase = Literal["intro", "assessing", "wrap_up", "ended"]

Priority = Literal["must", "should", "nice"]

Status = Literal["untested", "probing", "covered", "skipped"]

Level = Literal["weak", "ok", "strong"]

Speaker = Literal["candidate", "interviewer"]

PendingMode = Literal["follow_up", "harder"]

ThinkingAction = Literal[
    "none",
    "gentle_reminder",
    "offer_more_time",
]


PRIORITY_ORDER = {
    "must": 0,
    "should": 1,
    "nice": 2,
}


DIFFICULTY_LABELS = {
    1: "easy",
    2: "moderate",
    3: "difficult",
}


THINKING_REMINDER_SECONDS = 20.0

THINKING_OFFER_SECONDS = 40.0


def normalize_text(s: str) -> str:
    """Normalize text for evidence matching."""

    s = re.sub(r"[^\w\s%]", " ", s.lower())

    return re.sub(r"\s+", " ", s).strip()


# ==================================================
# THINKING TIME STATE
# ==================================================

@dataclass
class ThinkingState:
    """Track candidate thinking time independently."""

    question_number: Optional[int] = None

    waiting_since: Optional[float] = None

    candidate_speaking: bool = False

    reminder_sent: bool = False

    offer_sent: bool = False

    extra_time_requests: int = 0

    reminder_count: int = 0

    offer_count: int = 0

    reminder_seconds: float = THINKING_REMINDER_SECONDS

    offer_seconds: float = THINKING_OFFER_SECONDS

    def __post_init__(self):

        if not (
            0 < self.reminder_seconds
            < self.offer_seconds
            < float("inf")
        ):

            raise ValueError(
                "Thinking time limits must satisfy "
                "0 < reminder < offer"
            )

    def start_waiting(
        self,
        question_number: int,
        now: Optional[float] = None,
    ) -> None:
        """Start waiting after question playback."""

        if question_number <= 0:

            raise ValueError(
                "Question number must be positive"
            )

        self.question_number = question_number

        self.waiting_since = (
            time.monotonic()
            if now is None
            else now
        )

        self.candidate_speaking = False

        self.reminder_sent = False

        self.offer_sent = False

    def stop_waiting(self) -> None:
        """Stop silence monitoring."""

        self.waiting_since = None

    def on_speech_started(self) -> None:

        self.candidate_speaking = True

        self.stop_waiting()

    def on_speech_stopped(self) -> None:
        """Speech stopping does not mean an answer is complete."""

        self.candidate_speaking = False

    def on_answer_received(self) -> None:

        self.candidate_speaking = False

        self.stop_waiting()

    def request_more_time(
        self,
        now: Optional[float] = None,
    ) -> None:

        if self.question_number is None:

            raise ValueError(
                "No active question"
            )

        self.extra_time_requests += 1

        self.start_waiting(
            question_number=self.question_number,
            now=now,
        )

    def waiting_seconds(
        self,
        now: Optional[float] = None,
    ) -> float:

        if self.waiting_since is None:

            return 0.0

        current_time = (
            time.monotonic()
            if now is None
            else now
        )

        return max(
            0.0,
            current_time - self.waiting_since,
        )

    def next_action(
        self,
        now: Optional[float] = None,
    ) -> ThinkingAction:

        if self.waiting_since is None:

            return "none"

        if self.candidate_speaking:

            return "none"

        elapsed = self.waiting_seconds(now)

        if elapsed >= self.offer_seconds:

            if not self.offer_sent:

                return "offer_more_time"

            return "none"

        if (
            elapsed >= self.reminder_seconds
            and not self.reminder_sent
        ):

            return "gentle_reminder"

        return "none"

    def mark_action_sent(
        self,
        action: ThinkingAction,
    ) -> None:

        if action == "gentle_reminder":

            if not self.reminder_sent:

                self.reminder_sent = True

                self.reminder_count += 1

        elif action == "offer_more_time":

            if not self.offer_sent:

                self.offer_sent = True

                self.reminder_sent = True

                self.offer_count += 1

        elif action != "none":

            raise ValueError(
                f"Invalid thinking action: {action!r}"
            )

    def finish(self) -> None:

        self.question_number = None

        self.waiting_since = None

        self.candidate_speaking = False

        self.reminder_sent = False

        self.offer_sent = False


# ==================================================
# EVIDENCE
# ==================================================

@dataclass
class Evidence:

    turn: int

    quote: str

    note: str = ""


# ==================================================
# SKILL STATE
# ==================================================

@dataclass
class SkillState:

    priority: Priority

    status: Status = "untested"

    level: Optional[Level] = None

    difficulty: int = 1

    followups_used: int = 0

    # Successfully assessed answers only.
    questions_asked: int = 0

    pending_mode: Optional[PendingMode] = None

    evidence: list[Evidence] = field(
        default_factory=list
    )


# ==================================================
# TRANSCRIPT
# ==================================================

@dataclass
class Utterance:

    turn: int

    speaker: Speaker

    text: str


# ==================================================
# QUESTION RECORD
# ==================================================

@dataclass
class QuestionRecord:
    """Record an actual interview question."""

    number: int

    skill: str

    difficulty: int

    text: str

    turn: int

    mode: Literal[
        "new",
        "follow_up",
        "harder",
    ] = "new"

    dimension: AssessmentDimension = "unspecified"

    resume_claim_id: Optional[str] = None


# ==================================================
# SKIPPED QUESTION RECORD
# ==================================================

@dataclass
class SkippedQuestion:
    """Record a skipped question without assigning a score."""

    question_number: int

    skill: str

    difficulty: int

    question: str

    turn: int

    quote: str

    reason: str = "candidate_requested_skip"


# ==================================================
# INTERVIEW STATE
# ==================================================

@dataclass
class InterviewState:

    interview_id: str

    job_id: str

    resume_id: str

    skills: dict[str, SkillState]

    phase: Phase = "intro"

    # Includes clarification and non-answer messages.
    turn_count: int = 0

    started_at: float = field(
        default_factory=time.time
    )

    asked_questions: list[str] = field(
        default_factory=list
    )

    utterances: list[Utterance] = field(
        default_factory=list
    )

    last_judged_turn: int = 0

    question_history: list[QuestionRecord] = field(
        default_factory=list
    )

    non_answer_turns: dict[int, str] = field(
        default_factory=dict
    )

    thinking: ThinkingState = field(
        default_factory=ThinkingState
    )

    # Key: question number.
    # Value: explicit candidate skip record.
    skipped_questions: dict[int, SkippedQuestion] = field(
        default_factory=dict
    )

    limits: Optional[InterviewLimits] = None

    @property
    def max_minutes(self) -> float:

        if self.limits is not None:
            return self.limits.max_minutes

        from agent import policy
        return policy.MAX_MINUTES

    @property
    def max_questions(self) -> int:

        if self.limits is not None:
            return self.limits.max_questions

        from agent import policy
        return policy.MAX_QUESTIONS

    @property
    def warning_minutes(self) -> float:

        if self.limits is not None:
            return self.limits.warning_minutes

        from agent import policy
        return policy.WARNING_MINUTES

    @classmethod
    def from_job(
        cls,
        interview_id: str,
        job_id: str,
        resume_id: str,
        skills: dict[str, str],
        limits: Optional[InterviewLimits] = None,
    ) -> "InterviewState":

        for name, priority in skills.items():

            if priority not in PRIORITY_ORDER:

                raise ValueError(
                    f"bad priority {priority!r} "
                    f"for skill {name!r}"
                )

        return cls(
            interview_id=interview_id,
            job_id=job_id,
            resume_id=resume_id,
            limits=limits,
            skills={
                name: SkillState(priority=priority)
                for name, priority in skills.items()
            },
        )

    # ----------------------------------------------
    # Transcript management
    # ----------------------------------------------

    def add_utterance(
        self,
        speaker: Speaker,
        text: str,
    ) -> Utterance:

        if speaker == "candidate":

            self.turn_count += 1

            self.thinking.on_answer_received()

        utterance = Utterance(
            turn=self.turn_count,
            speaker=speaker,
            text=text.strip(),
        )

        self.utterances.append(utterance)

        return utterance

    def recent_candidate_utterances(
        self,
        n: int = 3,
    ) -> list[Utterance]:

        if n <= 0:

            return []

        return [
            utterance
            for utterance in self.utterances
            if utterance.speaker == "candidate"
        ][-n:]

    def latest_candidate_utterance(
        self,
    ) -> Optional[Utterance]:

        for utterance in reversed(self.utterances):

            if utterance.speaker == "candidate":

                return utterance

        return None

    # ----------------------------------------------
    # Question and answer counters
    # ----------------------------------------------

    def answered_count(self) -> int:
        """Return successfully assessed answers."""

        return sum(
            skill.questions_asked
            for skill in self.skills.values()
        )

    def question_count(self) -> int:
        """Return actual interview questions."""

        return len(self.question_history)

    def skipped_count(self) -> int:
        """Return explicitly skipped questions."""

        return len(self.skipped_questions)

    def resolved_count(self) -> int:
        """Return assessed and explicitly skipped questions."""

        return (
            self.answered_count()
            + self.skipped_count()
        )

    def pending_count(self) -> int:
        """Return the number of unresolved recorded questions."""

        return max(
            0,
            self.question_count() - self.resolved_count(),
        )

    def record_question(
        self,
        skill: str,
        difficulty: int,
        text: str,
        mode: str = "new",
        dimension: str = "unspecified",
        resume_claim_id: Optional[str] = None,
    ) -> QuestionRecord:

        if self.phase in ("wrap_up", "ended"):

            raise ValueError(
                "Cannot record a question after wrap-up"
            )

        if skill not in self.skills:

            raise ValueError(
                f"Unknown skill: {skill!r}"
            )

        if difficulty not in DIFFICULTY_LABELS:

            raise ValueError(
                "Difficulty must be 1, 2 or 3"
            )

        if mode not in (
            "new",
            "follow_up",
            "harder",
        ):

            raise ValueError(
                f"Invalid question mode: {mode!r}"
            )

        text = text.strip()

        if not text:

            raise ValueError(
                "Question cannot be empty"
            )

        validated_dimension = validate_dimension(
            dimension
        )

        if resume_claim_id is not None:

            if (
                not isinstance(resume_claim_id, str)
                or not resume_claim_id.strip()
            ):
                raise ValueError(
                    "Resume claim ID must be a non-empty string"
                )

            resume_claim_id = resume_claim_id.strip()

            if validated_dimension != "resume_claim":
                raise ValueError(
                    "Resume claim ID requires resume_claim dimension"
                )

        question = QuestionRecord(
            number=self.question_count() + 1,
            skill=skill,
            difficulty=difficulty,
            text=text,
            turn=self.turn_count,
            mode=mode,
            dimension=validated_dimension,
            resume_claim_id=resume_claim_id,
        )

        self.question_history.append(question)

        self.asked_questions.append(text)

        self.thinking.finish()

        return question

    def latest_question(
        self,
    ) -> Optional[QuestionRecord]:

        if not self.question_history:

            return None

        return self.question_history[-1]

    def current_question_pending(self) -> bool:
        """Check whether the latest question is unresolved."""

        if self.phase in ("wrap_up", "ended"):

            return False

        question = self.latest_question()

        if question is None:

            return False

        if question.number in self.skipped_questions:

            return False

        return self.last_judged_turn <= question.turn

    # ----------------------------------------------
    # Skipped-question management
    # ----------------------------------------------

    def skip_current_question(
        self,
        turn: int,
        quote: str,
    ) -> SkippedQuestion:
        """Record a verified candidate skip request.

        The toolbox must verify that the candidate
        explicitly requested to skip before calling
        this method.

        This method does not create assessment
        evidence or assign a score.
        """

        if self.phase in ("wrap_up", "ended"):

            raise ValueError(
                "Cannot skip a question after wrap-up"
            )

        question = self.latest_question()

        if question is None:

            raise ValueError(
                "No active question to skip"
            )

        if question.number in self.skipped_questions:

            raise ValueError(
                "Current question is already skipped"
            )

        if self.last_judged_turn > question.turn:

            raise ValueError(
                "Current question is already assessed"
            )

        latest = self.latest_candidate_utterance()

        if latest is None:

            raise ValueError(
                "No candidate skip request available"
            )

        if turn != latest.turn:

            raise ValueError(
                "Skip request must belong to the "
                "latest candidate message"
            )

        if turn <= question.turn:

            raise ValueError(
                "Skip request must belong to the "
                "current question"
            )

        if turn <= self.last_judged_turn:

            raise ValueError(
                "Candidate answer is already assessed"
            )

        if turn in self.non_answer_turns:

            raise ValueError(
                "Candidate message is already "
                "marked as a non-answer"
            )

        if not isinstance(quote, str):

            raise ValueError(
                "Skip quote must be a string"
            )

        normalized_quote = normalize_text(quote)

        if not normalized_quote:

            raise ValueError(
                "Skip quote cannot be empty"
            )

        normalized_message = normalize_text(
            latest.text
        )

        if (
            f" {normalized_quote} "
            not in f" {normalized_message} "
        ):

            raise ValueError(
                "Skip quote not found in the "
                "latest candidate message"
            )

        record = SkippedQuestion(
            question_number=question.number,
            skill=question.skill,
            difficulty=question.difficulty,
            question=question.text,
            turn=turn,
            quote=quote.strip(),
        )

        self.mark_non_answer(
            turn,
            "skip_request",
        )

        self.skipped_questions[question.number] = record

        skill = self.skills[question.skill]

        # Preserve previously assessed skill levels.
        # An unassessed skill is explicitly marked
        # skipped rather than weak or covered.
        if skill.level is None:

            skill.status = "skipped"

        else:

            skill.status = "covered"

        skill.pending_mode = None

        if self.phase == "intro":

            self.phase = "assessing"

        self.stop_thinking_time()

        return record

    # ----------------------------------------------
    # Thinking-time management
    # ----------------------------------------------

    def start_thinking_time(
        self,
        now: Optional[float] = None,
    ) -> None:

        if self.phase in ("wrap_up", "ended"):

            raise ValueError(
                "Cannot start thinking time after wrap-up"
            )

        question = self.latest_question()

        if question is None:

            raise ValueError(
                "No active question"
            )

        if not self.current_question_pending():

            raise ValueError(
                "Current question is already resolved"
            )

        self.thinking.start_waiting(
            question_number=question.number,
            now=now,
        )

    def candidate_started_speaking(self) -> None:

        self.thinking.on_speech_started()

    def candidate_stopped_speaking(self) -> None:

        self.thinking.on_speech_stopped()

    def request_more_thinking_time(
        self,
        now: Optional[float] = None,
    ) -> None:

        if self.phase in ("wrap_up", "ended"):

            raise ValueError(
                "Cannot request thinking time after wrap-up"
            )

        question = self.latest_question()

        if question is None:

            raise ValueError(
                "No active question"
            )

        if not self.current_question_pending():

            raise ValueError(
                "Current question is already resolved"
            )

        if self.thinking.question_number != question.number:

            raise ValueError(
                "Thinking time has not started "
                "for the current question"
            )

        self.thinking.request_more_time(now)

    def thinking_action(
        self,
        now: Optional[float] = None,
    ) -> ThinkingAction:

        if self.phase in ("wrap_up", "ended"):

            return "none"

        if self.needs_judgment():

            return "none"

        if not self.current_question_pending():

            return "none"

        return self.thinking.next_action(now)

    def stop_thinking_time(self) -> None:

        self.thinking.finish()

    # ----------------------------------------------
    # Non-answer classification
    # ----------------------------------------------

    def mark_non_answer(
        self,
        turn: int,
        reason: str,
    ) -> None:

        latest = self.latest_candidate_utterance()

        if latest is None:

            raise ValueError(
                "No candidate message available"
            )

        if turn != latest.turn:

            raise ValueError(
                "Only the latest candidate message "
                "can be marked as a non-answer"
            )

        if turn <= self.last_judged_turn:

            raise ValueError(
                "Candidate answer is already assessed"
            )

        if turn in self.non_answer_turns:

            raise ValueError(
                "Candidate message is already "
                "marked as a non-answer"
            )

        reason = reason.strip()

        if not reason:

            raise ValueError(
                "Non-answer reason cannot be empty"
            )

        self.non_answer_turns[turn] = reason

    # ----------------------------------------------
    # Assessment tracking
    # ----------------------------------------------

    def needs_judgment(
        self,
        min_words: int = 3,
    ) -> bool:

        latest = self.latest_candidate_utterance()

        if latest is None:

            return False

        if latest.turn <= self.last_judged_turn:

            return False

        if latest.turn in self.non_answer_turns:

            return False

        word_count = len(
            normalize_text(latest.text).split()
        )

        question = self.latest_question()

        if question is not None:

            if question.number in self.skipped_questions:

                return False

            if latest.turn > question.turn:

                return word_count > 0

        # Preserve existing workflows without
        # recorded questions.

        return word_count >= min_words

    def mark_judged(self, turn: int) -> None:

        latest = self.latest_candidate_utterance()

        if latest is None:

            raise ValueError(
                "No candidate answer to assess"
            )

        if turn != latest.turn:

            raise ValueError(
                "Only the latest candidate answer "
                "can be marked as assessed"
            )

        if turn <= self.last_judged_turn:

            raise ValueError(
                "Candidate answer is already assessed"
            )

        if turn in self.non_answer_turns:

            raise ValueError(
                "Cannot assess a message marked "
                "as a non-answer"
            )

        question = self.latest_question()

        if (
            question is not None
            and question.number in self.skipped_questions
        ):

            raise ValueError(
                "Cannot assess a skipped question"
            )

        self.last_judged_turn = turn

        self.stop_thinking_time()

    # ----------------------------------------------
    # Interview duration
    # ----------------------------------------------

    def elapsed_minutes(
        self,
        now: Optional[float] = None,
    ) -> float:

        current_time = (
            now if now is not None else time.time()
        )

        return (
            current_time - self.started_at
        ) / 60.0

    # ----------------------------------------------
    # Serialization
    # ----------------------------------------------

    def to_dict(self) -> dict:

        result = asdict(self)

        result["question_count"] = (
            self.question_count()
        )

        result["answered_count"] = (
            self.answered_count()
        )

        result["skipped_count"] = (
            self.skipped_count()
        )

        result["resolved_count"] = (
            self.resolved_count()
        )

        result["pending_count"] = (
            self.pending_count()
        )

        result["non_answer_count"] = (
            len(self.non_answer_turns)
        )

        # Monotonic timestamps are runtime-only.

        result["thinking"].pop(
            "waiting_since",
            None,
        )

        result["thinking"]["is_waiting"] = (
            self.thinking.waiting_since is not None
        )

        return result
