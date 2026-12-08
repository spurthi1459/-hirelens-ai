
"""Tool implementations for the interviewer agent.

Pure Python (no LiveKit import), so they are unit-testable.
interviewer.py wraps these methods with LiveKit's @function_tool.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional, Protocol

from agent import policy
from agent.state import (
    DIFFICULTY_LABELS,
    InterviewState,
    normalize_text,
)


MIN_QUOTE_WORDS = 3
RECENT_UTTERANCES = 3

NON_ANSWER_REASONS = {
    "repeat_request",
    "clarification_request",
    "audio_issue",
    "conversation",
    "thinking_request",
    "skip_request",
    "incomplete_answer",
}

THINKING_REQUEST_PHRASES = {
    "give me a moment",
    "give me a second",
    "give me a minute",
    "give me some time",
    "give me some more time",
    "can i have more time",
    "can i have some time",
    "can i have a moment",
    "can i have a minute",
    "could i have more time",
    "could you give me a moment",
    "could you give me some time",
    "can you give me some time",
    "i need more time",
    "i need some time",
    "i need a moment",
    "i need a minute",
    "let me think",
    "let me think about it",
    "let me think for a moment",
    "one moment",
    "one second",
    "just a moment",
    "just a second",
    "a little more time",
    "more time",
    "please wait",
}

SKIP_REQUEST_PHRASES = {
    "skip",
    "skip this",
    "skip it",
    "skip question",
    "skip this question",
    "skip the question",
    "skip this one",
    "next question",
    "move to the next question",
    "move on to the next question",
    "let's skip",
    "let's skip this",
    "let's skip this question",
    "let's move on",
    "let's move to the next question",
    "let's move on to the next question",
    "can i skip",
    "can i skip this",
    "can i skip this one",
    "can i skip this question",
    "can we skip",
    "can we skip this",
    "can we skip this one",
    "can we skip this question",
    "could i skip this question",
    "could we skip this question",
    "can we move on",
    "can we move to the next question",
    "can we move on to the next question",
    "could we move to the next question",
    "could we move on to the next question",
    "can you ask the next question",
    "i want to skip",
    "i want to skip this question",
    "i want to skip the question",
    "i want to skip this",
    "i want to skip it",
    "i want to skip this one",
    "i would like to skip the question",
    "i would like to skip this one",
    "i'd like to skip the question",
    "i prefer to skip the question",
    "can i skip the question",
    "can we skip the question",
    "could i skip the question",
    "could we skip the question",
    "could you skip this question",
    "could you skip the question",
    "can you skip this question",
    "can you skip the question",
    "let's skip the question",
    "let's skip this one",
    "i don't know can we skip the question",
    "i don't know let's skip the question",
    "i don't know skip this question",
    "i don't know skip the question",
    "i am not sure can we skip this question",
    "i'm not sure can we skip this question",
    "can we go to the next question",
    "can we go to next question",
    "could you ask the next question",
    "please move on",
    "move on",
    "ask me the next question",
    "i would like to skip",
    "i would like to skip this question",
    "i prefer to skip this question",
    "i'd like to skip this question",
    "i don't know can we skip",
    "i don't know let's skip this question",
    "i don't know next question",
    "i don't know can we move on",
    "i don't know can we skip this question",
}

WITHDRAWAL_PHRASES = {
    "i want to exit the interview",
    "i would like to exit the interview",
    "please exit the interview",
    "exit the interview",
    "i want to leave the interview",
    "i would like to leave the interview",
    "i want to quit the interview",
    "i want to discontinue the interview",
    "can we end the session",
    "can we stop the session",
    "i want to exit the session",
    "i would like to end the session",
    "i don't want to continue the interview",
    "i do not want to continue the interview",
    "i want to withdraw from the interview",
    "finish the interview",
    "please finish the interview",
    "end the interview",
    "stop the interview",
    "i want to finish the interview",
    "i would like to stop the interview",
    "can we finish the interview",
    "i want to end the session",
    "please end the session",
    "i want to stop the session",
    "end the session",
    "stop the session",

    "i want to end the interview",
    "i want to stop the interview",
    "i would like to end the interview",
    "please end the interview",
    "please stop the interview",
    "can we end the interview",
    "can we stop the interview",
    "i want to withdraw",
    "i don't want to continue",
    "i do not want to continue",
    "i need to end the interview",
}

UNKNOWN_ANSWERS = {
    "i don t know",
    "i do not know",
    "no idea",
    "i have no idea",
    "i m not sure",
    "i am not sure",
}

STOPWORDS = {
    "a", "an", "the", "of", "and", "or", "to",
    "in", "on", "for", "with", "by", "at", "is",
    "are", "was", "were", "i", "me", "my", "we",
    "you", "your", "it", "this", "that", "how",
    "what", "about", "did", "do",
}


# ==================================================
# RESUME SEARCH
# ==================================================

@dataclass
class ResumeChunk:
    id: str
    section: str
    text: str
    is_claim: bool = False


class ResumeIndex(Protocol):

    def search(
        self,
        query: str,
        k: int = 3,
    ) -> list[dict]:
        ...


def _tokens(text: str) -> set[str]:

    out = set()

    for t in normalize_text(text).split():

        if t in STOPWORDS or len(t) < 2:
            continue

        out.add(
            t[:-1]
            if t.endswith("s") and len(t) > 3
            else t
        )

    return out


class KeywordResumeIndex:
    """Temporary keyword-based resume retrieval."""

    def __init__(
        self,
        chunks: list[ResumeChunk],
    ):

        self.chunks = list(chunks)

        self._tok = [
            _tokens(c.text)
            for c in self.chunks
        ]

    def search(
        self,
        query: str,
        k: int = 3,
    ) -> list[dict]:

        if k <= 0:
            return []

        q = _tokens(query)

        scored = []

        for c, t in zip(
            self.chunks,
            self._tok,
        ):

            overlap = len(q & t)

            if overlap:

                score = overlap + (
                    0.5 if c.is_claim else 0.0
                )

                scored.append((score, c))

        scored.sort(
            key=lambda x: -x[0]
        )

        return [
            {
                "chunk_id": c.id,
                "section": c.section,
                "text": c.text,
                "is_claim": c.is_claim,
            }
            for _, c in scored[:k]
        ]


# ==================================================
# QUOTE VERIFICATION
# ==================================================

def verify_quote(
    state: InterviewState,
    quote: str,
    n: int = RECENT_UTTERANCES,
    *,
    allow_short_answer: bool = False,
) -> tuple[bool, str, Optional[int]]:

    if not isinstance(quote, str):
        return False, "quote must be a string", None

    nq = normalize_text(quote)

    if not nq:
        return False, "quote cannot be empty", None

    if len(nq.split()) < MIN_QUOTE_WORDS:

        if allow_short_answer:

            latest = state.latest_candidate_utterance()

            if (
                latest is not None
                and nq == normalize_text(latest.text)
            ):
                return True, "", latest.turn

        return (
            False,
            f"quote too short "
            f"(need at least {MIN_QUOTE_WORDS} words "
            f"or the complete short answer)",
            None,
        )

    needle = f" {nq} "

    for u in reversed(
        state.recent_candidate_utterances(n)
    ):

        if needle in f" {normalize_text(u.text)} ":

            return True, "", u.turn

    if n == 1:

        return (
            False,
            "quote not found in the candidate's latest "
            "answer; copy the exact words they said",
            None,
        )

    return (
        False,
        "quote not found in the candidate's recent "
        "answers; copy the exact words they said",
        None,
    )


# ==================================================
# CANDIDATE REQUEST VERIFICATION
# ==================================================

def is_contextual_withdrawal(state) -> bool:
    """Verify withdrawal using the latest candidate message
    and the immediately preceding interviewer message.
    """

    latest = state.latest_candidate_utterance()

    if latest is None:
        return False

    if is_withdrawal_request(latest.text):
        return True

    normalized = normalize_text(latest.text)

    stop_responses = {
        "stop here",
        "please stop",
        "stop",
        "end it",
        "finish it",
        "let us stop",
        "i would prefer to stop",
        "want to stop here",
        "i want to stop here",
        "i would like to stop here",
        "please stop here",
        "let s stop here",
    }

    affirmative_responses = {
        "yes",
        "yes please",
        "yeah",
        "correct",
        "that is correct",
    }

    if normalized not in (
        stop_responses | affirmative_responses
    ):
        return False

    previous = None

    for index in range(
        len(state.utterances) - 1,
        -1,
        -1,
    ):
        if state.utterances[index] is latest:

            if index > 0:
                previous = state.utterances[index - 1]

            break

    if previous is None:
        return False

    if previous.speaker != "interviewer":
        return False

    prompt = normalize_text(previous.text)

    direct_confirmations = {
        "do you want to end the interview",
        "would you like to end the interview",
        "do you want to stop the interview",
        "would you like to stop the interview",
        "are you sure you want to end the interview",
        "could you please confirm if you would like to end the interview",
        "could you confirm if you would like to end the interview",
        "please confirm if you want to end the interview",
        "would you prefer to stop here",
    }

    if prompt in direct_confirmations:
        return True

    # A yes/no answer is ambiguous when the interviewer
    # offers both continuing and stopping.
    if normalized not in stop_responses:
        return False

    continue_options = (
        "continue with the interview",
        "continue the interview",
        "continue with our last question",
        "continue with the current question",
    )

    stop_options = (
        "stop here",
        "end the interview",
        "stop the interview",
    )

    return (
        "?" in previous.text
        and any(
            option in prompt
            for option in continue_options
        )
        and any(
            option in prompt
            for option in stop_options
        )
    )


def is_withdrawal_request(text: str) -> bool:

    normalized = normalize_text(text)

    return normalized in {
        normalize_text(phrase)
        for phrase in WITHDRAWAL_PHRASES
    }


def is_thinking_request(text: str) -> bool:
    """Recognize explicit requests for thinking time."""

    normalized = normalize_text(text)

    if normalized in THINKING_REQUEST_PHRASES:
        return True

    if normalized.startswith("please "):
        normalized = normalized[len("please "):]

    if normalized.endswith(" please"):
        normalized = normalized[:-len(" please")]

    return normalized in THINKING_REQUEST_PHRASES


INCOMPLETE_ANSWER_PHRASES = {
    "um",
    "umm",
    "uh",
    "uhh",
    "hmm",
    "erm",
    "well",
    "basically",
    "actually",
    "so",
    "the thing is",
    "the the thing is",
    "what i mean is",
    "what i am trying to say is",
    "what i m trying to say is",
    "let me explain",
    "it is like",
    "it is a",
    "it is an",
    "it s a",
    "it s an",
    "the answer is",
    "i think it is",
    "i think that",
    "because",
    "and then",
    "for example",
    "in python",
}


def is_incomplete_answer(text: str) -> bool:
    """Recognize obvious speech fragments without using word count."""

    normalized = normalize_text(text)

    if not normalized:
        return False

    words = normalized.split()

    # Collapse repeated consecutive words caused by hesitation.
    collapsed = []

    for word in words:
        if not collapsed or collapsed[-1] != word:
            collapsed.append(word)

    normalized = " ".join(collapsed)

    # Remove leading hesitation sounds.
    fillers = {"um", "umm", "uh", "uhh", "hmm", "erm"}

    while collapsed and collapsed[0] in fillers:
        collapsed.pop(0)

    without_fillers = " ".join(collapsed)

    return (
        normalized in INCOMPLETE_ANSWER_PHRASES
        or without_fillers in INCOMPLETE_ANSWER_PHRASES
        or not without_fillers
    )


def is_skip_request(text: str) -> bool:
    """Recognize explicit requests to skip a question.

    Match the complete normalized candidate message.

    A technical answer containing words such as
    'skip' or 'next question' must not automatically
    become a skip request.
    """

    normalized = normalize_text(text)

    phrases = {
        normalize_text(phrase)
        for phrase in SKIP_REQUEST_PHRASES
    }

    if normalized in phrases:
        return True

    if normalized.startswith("please "):
        normalized = normalized[len("please "):]

    if normalized.endswith(" please"):
        normalized = normalized[:-len(" please")]

    return normalized in phrases


# ==================================================
# INTERVIEW TOOLBOX
# ==================================================

class InterviewToolbox:

    def __init__(
        self,
        state: InterviewState,
        resume_index: ResumeIndex,
        clock: Callable[[], float] = time.time,
        thinking_clock: Callable[[], float] = time.monotonic,
    ):

        self.state = state
        self.index = resume_index
        self.clock = clock
        self.thinking_clock = thinking_clock

    # ==================================================
    # HELPER METHODS
    # ==================================================

    def _time_expired(self) -> bool:

        return (
            self.state.elapsed_minutes(
                self.clock()
            )
            >= policy.MAX_MINUTES
        )

    def _final_question_pending(self) -> bool:

        st = self.state

        return (
            st.phase not in ("wrap_up", "ended")
            and st.question_count() >= policy.MAX_QUESTIONS
            and st.resolved_count() < st.question_count()
            and not self._time_expired()
        )

    def _assessment_action(self) -> dict:

        return {
            "action": "assess",
            "tool": "update_coverage",
            "turn": self.state.turn_count,
        }

    def _thinking_request_action(self) -> dict:

        return {
            "action": "classify_non_answer",
            "tool": "handle_non_answer",
            "reason": "thinking_request",
            "turn": self.state.turn_count,
        }

    def _skip_request_action(self) -> dict:

        return {
            "action": "classify_non_answer",
            "tool": "handle_non_answer",
            "reason": "skip_request",
            "turn": self.state.turn_count,
        }

    def _incomplete_answer_action(self) -> dict:

        return {
            "action": "classify_non_answer",
            "tool": "handle_non_answer",
            "reason": "incomplete_answer",
            "turn": self.state.turn_count,
        }

    def _current_question_pending(self) -> bool:

        return self.state.current_question_pending()

    def _question_counters(self) -> dict:

        st = self.state

        return {
            "questions_used": policy.questions_used(st),

            "questions_left": policy.questions_remaining(st),

            "answers_assessed": st.answered_count(),

            "questions_skipped": st.skipped_count(),

            "questions_resolved": st.resolved_count(),

            "questions_pending": st.pending_count(),
        }

    def _wait_action(self, reason: str) -> dict:

        question = self.state.latest_question()

        action = {
            "action": "wait_for_answer",
            "reason": reason,
            "instruction": (
                "Allow the candidate time to think. "
                "Do not ask another question or "
                "assess the thinking request."
            ),
        }

        if question is not None:

            action.update({
                "skill": question.skill,
                "question_number": question.number,
                "question": question.text,
                "difficulty": question.difficulty,
                "difficulty_label": DIFFICULTY_LABELS[
                    question.difficulty
                ],
            })

        return action

    def _next(self) -> dict:

        st = self.state

        if st.phase == "ended":

            return {
                "action": "end",
                "reason": "already_ended",
            }

        if self._time_expired():

            return {
                "action": "wrap_up",
                "reason": "time_cap",
            }

        latest = st.latest_candidate_utterance()

        current_question = st.latest_question()

        if st.needs_judgment():

            if (
                latest is not None
                and current_question is not None
                and latest.turn > current_question.turn
                and self._current_question_pending()
            ):

                if is_skip_request(latest.text):

                    return self._skip_request_action()

                if is_thinking_request(latest.text):

                    return self._thinking_request_action()

                if is_incomplete_answer(latest.text):

                    return self._incomplete_answer_action()

            return self._assessment_action()

        if (
            latest is not None
            and current_question is not None
            and st.non_answer_turns.get(latest.turn)
            in ("thinking_request", "incomplete_answer")
            and self._current_question_pending()
            and latest.turn > current_question.turn
        ):

            return self._wait_action(
                st.non_answer_turns[latest.turn]
            )

        if self._final_question_pending():

            return {
                "action": "wait_for_answer",
                "reason": "final_question_pending",
            }

        return policy.suggested_next(
            st,
            self.clock(),
        )

    def _err(self, msg: str) -> dict:

        return {
            "error": msg,
            "suggested_next": self._next(),
        }

    def _resolve_skill(
        self,
        skill: str,
    ) -> Optional[str]:

        for name in self.state.skills:

            if (
                name.lower()
                == str(skill).strip().lower()
            ):
                return name

        return None

    def _assessment_required(self) -> dict:

        return self._err(
            "The candidate's latest answer has not "
            "been judged yet. Call update_coverage "
            "first. If the message is a clarification "
            "request, thinking request, skip request "
            "or audio issue, call handle_non_answer "
            "instead."
        )

    def _guard_read_tool(self) -> Optional[dict]:

        st = self.state

        if st.phase == "ended":
            return None

        if self._time_expired():

            return self._err(
                "The interview time limit has been reached."
            )

        if st.needs_judgment():

            return self._assessment_required()

        return None

    # ==================================================
    # TOOL 1: JOB REQUIREMENTS
    # ==================================================

    def get_job_requirements(self) -> dict:

        blocked = self._guard_read_tool()

        if blocked is not None:
            return blocked

        return {
            "skills": [
                {
                    "skill": n,
                    "priority": s.priority,
                }
                for n, s in self.state.skills.items()
            ]
        }

    # ==================================================
    # TOOL 2: RESUME SEARCH
    # ==================================================

    def search_resume(self, query: str) -> dict:

        blocked = self._guard_read_tool()

        if blocked is not None:
            return blocked

        hits = self.index.search(
            query,
            3,
        )

        if not hits:

            return {
                "results": [],
                "note": (
                    "Nothing relevant in the resume. "
                    "Do not invent resume details."
                ),
            }

        return {
            "results": hits,
        }

    # ==================================================
    # TOOL 3: COVERAGE STATE
    # ==================================================

    def get_coverage_state(self) -> dict:

        st = self.state

        now = self.clock()

        blocked = self._guard_read_tool()

        if blocked is not None:
            return blocked

        questions_used = policy.questions_used(st)

        questions_left = policy.questions_remaining(st)

        return {
            "phase": st.phase,

            "candidate_turns": st.turn_count,

            **self._question_counters(),

            "questions_recorded": st.question_count(),

            "non_answer_count": len(
                st.non_answer_turns
            ),

            "turns_used": questions_used,

            "turns_left": questions_left,

            "last_judged_turn": st.last_judged_turn,

            "minutes_left": round(
                policy.minutes_remaining(st, now),
                2,
            ),

            "warning_due": policy.warning_due(
                st,
                now,
            ),

            "skipped_skills": policy.skipped_skills(st),

            "skipped_questions": [
                {
                    "question_number": record.question_number,

                    "skill": record.skill,

                    "difficulty": record.difficulty,

                    "question": record.question,

                    "turn": record.turn,

                    "quote": record.quote,

                    "reason": record.reason,
                }
                for record in st.skipped_questions.values()
            ],

            "thinking": {
                "question_number": (
                    st.thinking.question_number
                ),
                "is_waiting": (
                    st.thinking.waiting_since is not None
                ),
                "waiting_seconds": round(
                    st.thinking.waiting_seconds(
                        self.thinking_clock()
                    ),
                    2,
                ),
                "extra_time_requests": (
                    st.thinking.extra_time_requests
                ),
                "reminder_count": (
                    st.thinking.reminder_count
                ),
                "offer_count": (
                    st.thinking.offer_count
                ),
            },

            "skills": {
                n: {
                    "priority": s.priority,

                    "status": s.status,

                    "level": s.level,

                    "difficulty": s.difficulty,

                    "difficulty_label": DIFFICULTY_LABELS[
                        s.difficulty
                    ],

                    "followups_used": s.followups_used,

                    "questions_asked": s.questions_asked,

                    "pending_mode": s.pending_mode,
                }
                for n, s in st.skills.items()
            },

            "recent_questions": (
                st.asked_questions[-5:]
                if st.asked_questions
                else [
                    u.text
                    for u in st.utterances
                    if u.speaker == "interviewer"
                ][-5:]
            ),

            "suggested_next": self._next(),
        }

    # ==================================================
    # TOOL 4: UPDATE COVERAGE
    # ==================================================

    def update_coverage(
        self,
        skill: str,
        level: str,
        vague: bool,
        quote: str,
        demonstrated_depth: bool = False,
    ) -> dict:

        st = self.state

        if st.phase == "ended":

            return self._err(
                "The interview has already ended."
            )

        if st.phase == "wrap_up":

            return self._err(
                "The interview is wrapping up."
            )

        if self._time_expired():

            return self._err(
                "The interview time limit has been reached."
            )

        name = self._resolve_skill(skill)

        if name is None:

            return self._err(
                f"unknown skill {skill!r}. "
                f"Valid skills: {list(st.skills)}"
            )

        if not isinstance(vague, bool):

            return self._err(
                "vague must be true or false"
            )

        if not isinstance(demonstrated_depth, bool):

            return self._err(
                "demonstrated_depth must be true or false"
            )

        level = str(level).strip().lower()

        if level not in policy.VALID_LEVELS:

            return self._err(
                f"level must be one of "
                f"{policy.VALID_LEVELS}"
            )

        latest = st.latest_candidate_utterance()

        if latest is None:

            return self._err(
                "No candidate answer is available "
                "for assessment."
            )

        if latest.turn <= st.last_judged_turn:

            return self._err(
                "This candidate answer has already "
                "been evaluated."
            )

        if latest.turn in st.non_answer_turns:

            return self._err(
                "Cannot assess a message marked "
                "as a non-answer."
            )

        if is_contextual_withdrawal(self.state):

            return {
                "error": (
                    "The candidate requested to end "
                    "the interview."
                ),
                "suggested_next": {
                    "action": "wrap_up",
                    "reason": "candidate_requested",
                },
            }

        current_question = st.latest_question()

        # Skip requests must never receive a score.
        if is_skip_request(latest.text):

            if (
                current_question is None
                or not self._current_question_pending()
                or latest.turn <= current_question.turn
            ):

                return self._err(
                    "There is no active unresolved "
                    "question for this skip request."
                )

            return {
                "error": (
                    "The candidate requested to skip "
                    "the current question. "
                    "Use handle_non_answer with reason "
                    "'skip_request' instead."
                ),
                "suggested_next": (
                    self._skip_request_action()
                ),
            }

        # Obvious unfinished speech must not receive a score.
        if (
            current_question is not None
            and self._current_question_pending()
            and latest.turn > current_question.turn
            and is_incomplete_answer(latest.text)
        ):
            return {
                "error": (
                    "The candidate has not finished answering. "
                    "Use handle_non_answer with reason "
                    "'incomplete_answer' instead."
                ),
                "suggested_next": self._incomplete_answer_action(),
            }

        # Thinking requests must not receive a score.
        if (
            current_question is not None
            and self._current_question_pending()
            and latest.turn > current_question.turn
            and is_thinking_request(latest.text)
        ):

            return {
                "error": (
                    "The candidate requested thinking time. "
                    "Use handle_non_answer with reason "
                    "'thinking_request' instead."
                ),
                "suggested_next": (
                    self._thinking_request_action()
                ),
            }

        if current_question is not None:

            if (
                current_question.number
                in st.skipped_questions
            ):

                return self._err(
                    "Cannot assess a skipped question."
                )

            if latest.turn <= current_question.turn:

                return self._err(
                    "No candidate answer has been "
                    "received for the current question."
                )

            if name != current_question.skill:

                return self._err(
                    f"The current question assesses "
                    f"{current_question.skill!r}, "
                    f"not {name!r}."
                )

        ok, err, turn = verify_quote(
            st,
            quote,
            n=1,
            allow_short_answer=True,
        )

        if not ok:
            return self._err(err)

        if turn is None or turn != latest.turn:

            return self._err(
                "Evidence must belong to the latest "
                "candidate answer."
            )

        if any(
            e.turn == turn
            for s in st.skills.values()
            for e in s.evidence
        ):

            return self._err(
                "This candidate answer has already "
                "been evaluated."
            )

        try:

            rec = policy.apply_update(
                st,
                name,
                level,
                vague,
                quote,
                turn,
                note=f"vague={vague}",
                demonstrated_depth=demonstrated_depth,
            )

        except (KeyError, ValueError) as e:

            return self._err(str(e))

        st.mark_judged(turn)

        return {
            "ok": True,

            "recorded": rec,

            "judged_turn": turn,

            **self._question_counters(),

            "suggested_next": self._next(),
        }

    # ==================================================
    # TOOL 5: HANDLE NON-ANSWER
    # ==================================================

    def handle_non_answer(
        self,
        reason: str,
        quote: str,
    ) -> dict:
        """Handle clarification, audio, thinking
        and explicit skip requests.
        """

        st = self.state

        if st.phase in ("wrap_up", "ended"):

            return self._err(
                "The interview is no longer assessing."
            )

        if self._time_expired():

            return self._err(
                "The interview time limit has been reached."
            )

        if reason not in NON_ANSWER_REASONS:

            return self._err(
                f"Invalid non-answer reason. "
                f"Valid reasons: "
                f"{sorted(NON_ANSWER_REASONS)}"
            )

        latest = st.latest_candidate_utterance()

        if latest is None:

            return self._err(
                "No candidate message available."
            )

        if latest.turn <= st.last_judged_turn:

            return self._err(
                "The candidate answer has already "
                "been assessed."
            )

        if latest.turn in st.non_answer_turns:

            return self._err(
                "Candidate message is already "
                "marked as a non-answer."
            )

        if normalize_text(latest.text) in UNKNOWN_ANSWERS:

            return self._err(
                "This is a valid assessment response. "
                "Use update_coverage instead."
            )

        if is_contextual_withdrawal(self.state):

            return {
                "error": (
                    "Use end_interview for a "
                    "candidate withdrawal request."
                ),
                "suggested_next": {
                    "action": "wrap_up",
                    "reason": "candidate_requested",
                },
            }

        ok, err, turn = verify_quote(
            st,
            quote,
            n=1,
            allow_short_answer=True,
        )

        if not ok:
            return self._err(err)

        if turn is None or turn != latest.turn:

            return self._err(
                "Quote must match the latest "
                "candidate message."
            )

        current_question = st.latest_question()

        # Correct initial classifications using the
        # candidate's complete actual message.
        if is_skip_request(latest.text):

            reason = "skip_request"

        elif is_thinking_request(latest.text):

            reason = "thinking_request"

        elif is_incomplete_answer(latest.text):

            reason = "incomplete_answer"

        # ----------------------------------------------
        # Explicit skip request.
        # ----------------------------------------------

        if reason == "skip_request":

            if not is_skip_request(latest.text):

                return self._err(
                    "The latest candidate message could "
                    "not be verified as a skip request."
                )

            if current_question is None:

                return self._err(
                    "No active question for a skip request."
                )

            if not self._current_question_pending():

                return self._err(
                    "The current question has already "
                    "been resolved."
                )

            if latest.turn <= current_question.turn:

                return self._err(
                    "Skip request must belong to "
                    "the current question."
                )

            try:

                # apply_skip records the non-answer,
                # updates skill state, clears thinking
                # time and refreshes interview phase.
                #
                # Do not call mark_non_answer before
                # apply_skip: that would mark the same
                # candidate message twice.

                rec = policy.apply_skip(
                    state=st,
                    turn=turn,
                    quote=latest.text,
                    now=self.clock(),
                )

            except (KeyError, ValueError) as e:

                return self._err(str(e))

            next_action = dict(
                rec["suggested_next"]
            )

            if next_action["action"] == "ask":

                next_action["instruction"] = (
                    "Briefly acknowledge the skip "
                    "without judgment. Then ask exactly "
                    "one new question using the specified "
                    "skill, mode and difficulty. "
                    "Do not repeat the skipped question "
                    "or assign a score to the skip."
                )

            elif next_action["action"] == "wrap_up":

                next_action["instruction"] = (
                    "The skipped question is resolved. "
                    "Do not ask another question. "
                    "Call end_interview and conclude "
                    "the interview politely."
                )

            return {
                "ok": True,

                "classified_turn": turn,

                "reason": "skip_request",

                "skipped": True,

                "recorded": rec,

                **self._question_counters(),

                "suggested_next": next_action,
            }

        # ----------------------------------------------
        # Validate thinking requests.
        # ----------------------------------------------

        if reason == "thinking_request":

            if not is_thinking_request(latest.text):

                return self._err(
                    "The latest candidate message could "
                    "not be verified as a thinking request."
                )

            if current_question is None:

                return self._err(
                    "No active question for a thinking request."
                )

            if not self._current_question_pending():

                return self._err(
                    "The current question has already "
                    "been assessed."
                )

            if latest.turn <= current_question.turn:

                return self._err(
                    "Thinking request must belong to "
                    "the current question."
                )

        if reason == "incomplete_answer":

            if not is_incomplete_answer(latest.text):
                return self._err(
                    "The message could not be verified "
                    "as an incomplete answer."
                )

            if (
                current_question is None
                or not self._current_question_pending()
                or latest.turn <= current_question.turn
            ):
                return self._err(
                    "No active unresolved question "
                    "for this incomplete answer."
                )

            try:
                st.mark_non_answer(turn, reason)

                st.start_thinking_time(
                    now=self.thinking_clock()
                )

            except ValueError as e:
                return self._err(str(e))

            next_action = self._wait_action(
                "incomplete_answer"
            )

            next_action["instruction"] = (
                "Allow the candidate to finish speaking. "
                "Briefly say 'Please continue' if needed. "
                "Do not repeat the question, ask another "
                "question or assign a score."
            )

            return {
                "ok": True,
                "classified_turn": turn,
                "reason": reason,
                **self._question_counters(),
                "suggested_next": next_action,
            }

        # Do not repeat a question that has already
        # been explicitly skipped.
        if (
            current_question is not None
            and current_question.number
            in st.skipped_questions
        ):

            return self._err(
                "The current question has already "
                "been skipped."
            )

        try:

            st.mark_non_answer(
                turn,
                reason,
            )

        except ValueError as e:

            return self._err(str(e))

        # ----------------------------------------------
        # Thinking request: keep the current question.
        # ----------------------------------------------

        if reason == "thinking_request":

            now = self.thinking_clock()

            if (
                st.thinking.question_number
                != current_question.number
            ):

                st.start_thinking_time(now=now)

            st.request_more_thinking_time(now=now)

            next_action = self._wait_action(
                "thinking_request"
            )

            next_action["instruction"] = (
                "Briefly acknowledge the request, "
                "then wait silently. "
                "Do not repeat the question, introduce "
                "another question, or assess this request."
            )

            return {
                "ok": True,

                "classified_turn": turn,

                "reason": reason,

                **self._question_counters(),

                "extra_time_requests": (
                    st.thinking.extra_time_requests
                ),

                "suggested_next": next_action,
            }

        # ----------------------------------------------
        # Existing clarification and repeat behavior.
        # ----------------------------------------------

        next_action = {
            "action": "repeat_current_question",

            "reason": reason,

            "instruction": (
                "Address the candidate's request "
                "briefly and repeat or rephrase "
                "the current question. Do not "
                "introduce a new assessment question."
            ),
        }

        if current_question is not None:

            next_action.update({
                "skill": current_question.skill,

                "difficulty": current_question.difficulty,

                "difficulty_label": DIFFICULTY_LABELS[
                    current_question.difficulty
                ],

                "question": current_question.text,

                "question_number": current_question.number,
            })

        return {
            "ok": True,

            "classified_turn": turn,

            "reason": reason,

            **self._question_counters(),

            "suggested_next": next_action,
        }

    # ==================================================
    # TOOL 6: END INTERVIEW
    # ==================================================

    def end_interview(
        self,
        reason: str,
        candidate_requested: bool = False,
        quote: str = "",
    ) -> dict:

        st = self.state

        if st.phase == "ended":

            return {
                "ended": True,

                "reason": "already_ended",

                "instruction": (
                    "Do not ask further questions."
                ),
            }

        verified_withdrawal = False

        if not self._time_expired():

            if not isinstance(candidate_requested, bool):

                return {
                    "ended": False,
                    "refused": (
                        "candidate_requested must "
                        "be true or false"
                    ),
                    "suggested_next": self._next(),
                }

            if candidate_requested:

                latest = st.latest_candidate_utterance()

                ok, err, turn = verify_quote(
                    st,
                    quote,
                    n=1,
                    allow_short_answer=True,
                )

                if not ok:

                    return {
                        "ended": False,
                        "refused": err,
                        "suggested_next": self._next(),
                    }

                if (
                    latest is None
                    or turn != latest.turn
                    or not is_contextual_withdrawal(self.state)
                ):

                    return {
                        "ended": False,
                        "refused": (
                            "Candidate withdrawal could "
                            "not be verified."
                        ),
                        "suggested_next": self._next(),
                    }

                verified_withdrawal = True

        if (
            self._final_question_pending()
            and not verified_withdrawal
        ):

            return {
                "ended": False,

                "refused": (
                    "The final question has not "
                    "been assessed yet. "
                    "The candidate must answer or "
                    "explicitly skip it."
                ),

                "suggested_next": self._next(),
            }

        if (
            not self._time_expired()
            and not verified_withdrawal
            and self._current_question_pending()
            and st.thinking.waiting_since is not None
        ):

            return {
                "ended": False,

                "refused": (
                    "The candidate is still thinking "
                    "about the current question."
                ),

                "suggested_next": self._wait_action(
                    "candidate_thinking"
                ),
            }

        ok, why = policy.can_end(
            st,
            self.clock(),
            candidate_requested=verified_withdrawal,
        )

        forced_end = (
            why in ("turn_cap", "time_cap")
            or verified_withdrawal
        )

        if not ok:

            return {
                "ended": False,

                "refused": (
                    "The latest candidate answer "
                    "must be assessed first."
                    if st.needs_judgment()
                    else why
                ),

                "suggested_next": self._next(),
            }

        if st.needs_judgment() and not forced_end:

            return {
                "ended": False,

                "refused": (
                    "The latest candidate answer "
                    "must be assessed first."
                ),

                "suggested_next": self._next(),
            }

        if verified_withdrawal:

            latest = st.latest_candidate_utterance()

            if (
                latest is not None
                and latest.turn > st.last_judged_turn
                and latest.turn not in st.non_answer_turns
            ):

                st.mark_non_answer(
                    latest.turn,
                    "candidate_requested",
                )

        st.stop_thinking_time()

        policy.mark_ended(st)

        return {
            "ended": True,

            "reason": why,

            "agent_reason": reason,

            **self._question_counters(),

            "elapsed_minutes": round(
                st.elapsed_minutes(self.clock()),
                2,
            ),

            "instruction": (
                "Say a brief, polite goodbye. "
                "Do not ask further questions. "
                "Do not reveal scores."
            ),
        }
