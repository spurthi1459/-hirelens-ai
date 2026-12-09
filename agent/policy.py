
"""Interview policy: coverage rules, question limits,
difficulty progression, question skipping,
and interview termination.

The LLM decides wording and judges answers.
The policy engine controls interview progression.
"""

from __future__ import annotations

from typing import Optional

from agent.state import (
    PRIORITY_ORDER,
    DIFFICULTY_LABELS,
    Evidence,
    InterviewState,
)

from agent.dimension_policy import select_dimension
from agent.dimensions import MAX_INTERVIEW_DIFFICULTY


# ==================================================
# INTERVIEW CONFIGURATION
# ==================================================

MAX_FOLLOWUPS = 2

MAX_QUESTIONS = 12

MAX_MINUTES = 15.0

WARNING_MINUTES = 14.0

END_REQUIRES = ("must", "should")

# New interviews are limited to easy and moderate questions.
# Historical difficulty-3 records remain supported.
MAX_DIFFICULTY = MAX_INTERVIEW_DIFFICULTY

MAX_QUESTIONS_PER_SKILL = 5

VALID_LEVELS = ("weak", "ok", "strong")

LEVEL_ORDER = {
    "weak": 0,
    "ok": 1,
    "strong": 2,
}

# These skills do not require additional questions.
# Skipped does not mean successfully assessed.
RESOLVED_STATUSES = ("covered", "skipped")


# ==================================================
# SKILL COVERAGE
# ==================================================

def _required(state: InterviewState) -> list[str]:

    return [
        name
        for name, skill in state.skills.items()
        if skill.priority in END_REQUIRES
    ]


def uncovered_required(
    state: InterviewState,
) -> list[str]:

    return [
        name
        for name in _required(state)
        if state.skills[name].status != "covered"
    ]


def uncovered_optional(
    state: InterviewState,
) -> list[str]:

    return [
        name
        for name, skill in state.skills.items()
        if (
            skill.priority not in END_REQUIRES
            and skill.status != "covered"
        )
    ]


def unresolved_required(
    state: InterviewState,
) -> list[str]:
    """Required skills still needing questions."""

    return [
        name
        for name in _required(state)
        if state.skills[name].status
        not in RESOLVED_STATUSES
    ]


def unresolved_optional(
    state: InterviewState,
) -> list[str]:
    """Optional skills still needing questions."""

    return [
        name
        for name, skill in state.skills.items()
        if (
            skill.priority not in END_REQUIRES
            and skill.status not in RESOLVED_STATUSES
        )
    ]


def skipped_skills(
    state: InterviewState,
) -> list[str]:
    """Return skills skipped without an assessment."""

    return [
        name
        for name, skill in state.skills.items()
        if skill.status == "skipped"
    ]


# ==================================================
# QUESTION AND TIME BUDGET
# ==================================================

def questions_used(state: InterviewState) -> int:
    """Count actual questions, including skipped ones.

    Resolved questions provide a compatibility fallback
    for workflows without complete question history.
    """

    return max(
        state.question_count(),
        state.resolved_count(),
    )


def questions_remaining(
    state: InterviewState,
) -> int:

    return max(
        0,
        state.max_questions - questions_used(state),
    )


def minutes_remaining(
    state: InterviewState,
    now: Optional[float] = None,
) -> float:

    return max(
        0.0,
        state.max_minutes - state.elapsed_minutes(now),
    )


def warning_due(
    state: InterviewState,
    now: Optional[float] = None,
) -> bool:
    """Check whether the one-minute warning is due."""

    if state.phase in ("wrap_up", "ended"):
        return False

    elapsed = state.elapsed_minutes(now)

    return state.warning_minutes <= elapsed < state.max_minutes


def cap_hit(
    state: InterviewState,
    now: Optional[float] = None,
) -> Optional[str]:
    """Check hard interview limits."""

    # Time limit takes precedence.
    if state.elapsed_minutes(now) >= state.max_minutes:
        return "time_cap"

    if questions_used(state) >= state.max_questions:
        return "turn_cap"

    return None


# ==================================================
# INTERVIEW TERMINATION
# ==================================================

def can_end(
    state: InterviewState,
    now: Optional[float] = None,
    *,
    candidate_requested: bool = False,
) -> tuple[bool, str]:
    """Decide whether interview termination is allowed."""

    if state.phase == "ended":
        return True, "already_ended"

    # Hard limits take precedence over coverage.
    cap = cap_hit(state, now)

    if cap:
        return True, cap

    # Candidates must be allowed to withdraw.
    if candidate_requested:
        return True, "candidate_requested"

    required = unresolved_required(state)

    if required:

        return False, (
            f"required skills not yet covered: "
            f"{required}"
        )

    # Assess optional skills when budget permits.
    optional = unresolved_optional(state)

    if optional:

        return False, (
            f"optional skills available: "
            f"{optional}"
        )

    # Do not claim complete coverage when a skill
    # was skipped without assessment.
    if skipped_skills(state):

        return True, "all_skills_resolved_with_skips"

    return True, "all_required_covered"


def refresh_phase(
    state: InterviewState,
    now: Optional[float] = None,
) -> None:

    if state.phase in ("ended", "wrap_up"):
        return

    allowed, reason = can_end(state, now)

    if not allowed:
        return

    # A final question may already have been asked
    # but not answered or explicitly skipped.
    if (
        reason == "turn_cap"
        and state.question_count() > state.resolved_count()
    ):
        return

    state.phase = "wrap_up"

    state.stop_thinking_time()


def mark_ended(state: InterviewState) -> None:

    state.phase = "ended"

    state.stop_thinking_time()


# ==================================================
# ADAPTIVE DIFFICULTY
# ==================================================

def _should_escalate(
    difficulty: int,
    level: str,
    demonstrated_depth: bool = False,
) -> bool:
    """Decide whether to increase question difficulty.

    Easy -> Moderate:
        A correct or reasonably good answer.

    Moderate -> Difficult:
        A strong answer demonstrating advanced depth.

    Difficult:
        No further escalation.
    """

    if difficulty >= MAX_DIFFICULTY:
        return False

    if level == "weak":
        return False

    if difficulty == 1:

        return level in ("ok", "strong")

    if difficulty == 2:

        return (
            level == "strong"
            and demonstrated_depth
        )

    return False


def _best_level(
    previous: Optional[str],
    current: str,
) -> str:
    """Preserve the best demonstrated skill level."""

    if previous is None:
        return current

    if LEVEL_ORDER[current] > LEVEL_ORDER[previous]:
        return current

    return previous


# ==================================================
# ASSESSMENT UPDATE
# ==================================================

def apply_update(
    state: InterviewState,
    skill: str,
    level: str,
    vague: bool,
    quote: str,
    turn: int,
    note: str = "",
    demonstrated_depth: bool = False,
) -> dict:
    """Record one evaluated answer.

    Quote verification happens in tools.py before
    this function is called.

    demonstrated_depth is separate from correctness.
    A simple correct answer can be strong without
    requiring a difficult follow-up question.
    """

    if state.phase == "ended":
        raise ValueError("interview already ended")

    if state.phase == "wrap_up":
        raise ValueError("interview is wrapping up")

    if skill not in state.skills:

        raise KeyError(
            f"unknown skill: {skill!r}"
        )

    if level not in VALID_LEVELS:

        raise ValueError(
            f"level must be one of {VALID_LEVELS}, "
            f"got {level!r}"
        )

    if not isinstance(vague, bool):

        raise ValueError(
            "vague must be a boolean"
        )

    if not isinstance(demonstrated_depth, bool):

        raise ValueError(
            "demonstrated_depth must be a boolean"
        )

    if turn in state.non_answer_turns:

        raise ValueError(
            "cannot assess a non-answer"
        )

    if state.elapsed_minutes() >= state.max_minutes:

        raise ValueError(
            "interview time limit reached"
        )

    # Both assessed and skipped questions consume
    # the available interview question budget.
    if state.resolved_count() >= state.max_questions:

        raise ValueError(
            "assessment limit reached"
        )

    question = state.latest_question()

    if (
        question is not None
        and question.number in state.skipped_questions
    ):

        raise ValueError(
            "cannot assess a skipped question"
        )

    s = state.skills[skill]

    if s.status == "covered":

        raise ValueError(
            f"skill {skill!r} is already covered"
        )

    if s.status == "skipped":

        raise ValueError(
            f"skill {skill!r} is already skipped"
        )

    if s.questions_asked >= MAX_QUESTIONS_PER_SKILL:

        raise ValueError(
            f"question limit reached for {skill!r}"
        )

    assessed_difficulty = s.difficulty

    s.questions_asked += 1

    # Store the result of this particular answer.
    assessment_note = (
        f"{note}; "
        if note
        else ""
    )

    assessment_note += (
        f"level={level}; "
        f"difficulty={assessed_difficulty}; "
        f"demonstrated_depth={demonstrated_depth}"
    )

    s.evidence.append(
        Evidence(
            turn=turn,
            quote=quote,
            note=assessment_note,
        )
    )

    # Preserve the best demonstrated understanding.
    # A weak advanced answer should not erase a
    # correct foundational answer.
    s.level = _best_level(
        s.level,
        level,
    )  # type: ignore[assignment]

    # Rule 1: Per-skill question limit.
    if s.questions_asked >= MAX_QUESTIONS_PER_SKILL:

        s.status = "covered"
        s.pending_mode = None

    # Rule 2: Clarify vague answers.
    elif (
        vague
        and s.followups_used < MAX_FOLLOWUPS
    ):

        s.followups_used += 1

        s.status = "probing"

        s.pending_mode = "follow_up"

    # Rule 3: Increase difficulty when appropriate.
    elif (
        not vague
        and _should_escalate(
            s.difficulty,
            level,
            demonstrated_depth,
        )
    ):

        s.difficulty += 1

        s.status = "probing"

        s.pending_mode = "harder"

    # Rule 4: Allow one additional resume assessment
    # after satisfactory moderate technical performance.
    elif (
        not vague
        and level in ("ok", "strong")
        and s.priority == "must"
        and assessed_difficulty == 2
        and question is not None
        and question.skill == skill
        and question.dimension in (
            "practical",
            "problem_solving",
            "technical_depth",
        )
        and sum(
            q.skill == skill and q.difficulty == 2
            for q in state.question_history
        ) == 1
        and questions_remaining(state) > sum(
            name != skill
            and other.status not in RESOLVED_STATUSES
            for name, other in state.skills.items()
        )
        and minutes_remaining(state) > 1.0
    ):

        s.status = "probing"

        s.pending_mode = "harder"

    # Rule 5: Complete skill assessment.
    else:

        s.status = "covered"

        s.pending_mode = None

    if state.phase == "intro":

        state.phase = "assessing"

    refresh_phase(state)

    return {
        "skill": skill,

        "status": s.status,

        # Best demonstrated skill level.
        "level": s.level,

        # Assessment of the latest answer.
        "latest_level": level,

        "assessed_difficulty": assessed_difficulty,

        "demonstrated_depth": demonstrated_depth,

        "followups_used": s.followups_used,

        "questions_asked": s.questions_asked,

        # Difficulty for the next question.
        "difficulty": s.difficulty,

        "difficulty_label": DIFFICULTY_LABELS[
            s.difficulty
        ],

        "pending_mode": s.pending_mode,
    }


# ==================================================
# EXPLICIT QUESTION SKIPPING
# ==================================================

def apply_skip(
    state: InterviewState,
    turn: int,
    quote: str,
    now: Optional[float] = None,
) -> dict:
    """Resolve an explicitly skipped question.

    The toolbox must verify candidate skip intent
    before calling this function.

    Skipping never creates assessment evidence,
    changes an existing score, or increases
    the assessed-answer counter.
    """

    if state.phase == "ended":

        raise ValueError(
            "interview already ended"
        )

    if state.phase == "wrap_up":

        raise ValueError(
            "interview is wrapping up"
        )

    if state.elapsed_minutes(now) >= state.max_minutes:

        raise ValueError(
            "interview time limit reached"
        )

    # The final recorded question can still be
    # skipped even when no new questions remain.
    if state.resolved_count() >= state.max_questions:

        raise ValueError(
            "assessment limit reached"
        )

    record = state.skip_current_question(
        turn=turn,
        quote=quote,
    )

    refresh_phase(state, now)

    skill = state.skills[record.skill]

    return {
        "question_number": record.question_number,

        "skill": record.skill,

        "status": skill.status,

        "level": skill.level,

        "difficulty": record.difficulty,

        "skipped": True,

        "reason": record.reason,

        "classified_turn": record.turn,

        "questions_used": questions_used(state),

        "questions_left": questions_remaining(state),

        "answers_assessed": state.answered_count(),

        "questions_skipped": state.skipped_count(),

        "questions_resolved": state.resolved_count(),

        "suggested_next": suggested_next(
            state,
            now,
        ),
    }


# ==================================================
# NEXT QUESTION SELECTION
# ==================================================

def _ask(
    state: InterviewState,
    name: str,
    skill,
    mode: str,
) -> dict:

    dimension = select_dimension(
        state,
        name,
        skill.difficulty,
        mode,
    )

    previous_moderate = [
        question
        for question in state.question_history
        if question.skill == name
        and question.difficulty == 2
    ]

    if (
        mode == "harder"
        and skill.priority == "must"
        and skill.difficulty == 2
        and len(previous_moderate) == 1
        and previous_moderate[0].dimension in (
            "practical",
            "problem_solving",
            "technical_depth",
        )
    ):
        dimension = "resume_claim"

    return {
        "action": "ask",

        "skill": name,

        "mode": mode,

        "dimension": dimension,

        "difficulty": skill.difficulty,

        "difficulty_label": DIFFICULTY_LABELS[
            skill.difficulty
        ],
    }


def suggested_next(
    state: InterviewState,
    now: Optional[float] = None,
) -> dict:

    if state.phase == "ended":

        return {
            "action": "end",
            "reason": "already_ended",
        }

    allowed, reason = can_end(
        state,
        now,
    )

    if allowed:

        return {
            "action": "wrap_up",
            "reason": reason,
        }

    # Exclude both covered and explicitly skipped
    # skills from future question selection.
    open_skills = [
        (name, skill)
        for name, skill in state.skills.items()
        if skill.status not in RESOLVED_STATUSES
    ]

    by_priority = lambda item: PRIORITY_ORDER[
        item[1].priority
    ]

    required_pending = sorted(
        [
            item
            for item in open_skills
            if (
                item[1].priority in END_REQUIRES
                and item[1].pending_mode
            )
        ],
        key=by_priority,
    )

    required_untested = sorted(
        [
            item
            for item in open_skills
            if (
                item[1].priority in END_REQUIRES
                and item[1].status == "untested"
            )
        ],
        key=by_priority,
    )

    optional_pending = sorted(
        [
            item
            for item in open_skills
            if (
                item[1].priority not in END_REQUIRES
                and item[1].pending_mode
            )
        ],
        key=by_priority,
    )

    optional_untested = sorted(
        [
            item
            for item in open_skills
            if (
                item[1].priority not in END_REQUIRES
                and item[1].status == "untested"
            )
        ],
        key=by_priority,
    )

    remaining = questions_remaining(state)

    # Reserve enough questions to assess every
    # previously untested required skill.
    reserve = (
        remaining <= len(required_untested)
    )

    # 1. Preserve targeted clarification when enough
    # budget remains for untested required skills.
    clarification_pending = [
        item
        for item in required_pending
        if item[1].pending_mode == "follow_up"
    ]

    if clarification_pending and not reserve:

        name, skill = clarification_pending[0]

        return _ask(state, name,
            skill,
            skill.pending_mode,
        )

    # 2. Establish foundational coverage before
    # escalating to deeper technical questions.
    if required_untested:

        name, skill = required_untested[0]

        return _ask(state, name,
            skill,
            "new",
        )

    # 3. Continue required assessments, balancing
    # question coverage within each priority group.
    if required_pending:

        required_pending.sort(
            key=lambda item: (
                item[1].questions_asked,
                PRIORITY_ORDER[item[1].priority],
            )
        )

        name, skill = required_pending[0]

        return _ask(state, name,
            skill,
            skill.pending_mode,
        )

    # 4. Cover optional skills with remaining budget.
    if optional_untested:

        name, skill = optional_untested[0]

        return _ask(state, name,
            skill,
            "new",
        )

    # 5. Continue optional follow-ups.
    if optional_pending:

        name, skill = optional_pending[0]

        return _ask(state, name,
            skill,
            skill.pending_mode,
        )

    return {
        "action": "wrap_up",
        "reason": "nothing_left",
    }

