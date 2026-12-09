import pytest
from agent.state import InterviewState
from agent import policy
from agent.tools import (
    InterviewToolbox,
    KeywordResumeIndex,
    ResumeChunk,
    verify_quote,
)


# ==================================================
# SAMPLE RESUME DATA
# ==================================================

CHUNKS = [
    ResumeChunk(
        "c1",
        "experience",
        "Built a RAG chatbot over 2,000 PDFs using FAISS and FastAPI",
    ),
    ResumeChunk(
        "c2",
        "experience",
        "Reduced inference latency by 40% by batching requests",
        True,
    ),
    ResumeChunk(
        "c3",
        "skills",
        "Python, Docker, SQL, Git",
    ),
]


# ==================================================
# TEST HELPERS
# ==================================================


def make(skills=None):

    s = InterviewState.from_job(
        "i",
        "j",
        "r",
        skills or {
            "Python": "must",
            "LLM tools": "must",
            "Docker": "should",
        },
    )

    return s, InterviewToolbox(
        s,
        KeywordResumeIndex(CHUNKS),
    )


def say(s, text):

    return s.add_utterance(
        "candidate",
        text,
    )


def ask(
    s,
    skill="Python",
    text="Explain this concept.",
):

    sk = s.skills[skill]

    return s.record_question(
        skill=skill,
        difficulty=sk.difficulty,
        text=text,
        mode=sk.pending_mode or "new",
    )


# ==================================================
# QUOTE VERIFICATION TESTS
# ==================================================


def test_verify_quote_accepts_normalized_substring():

    s, _ = make()

    say(
        s,
        "I reduced the latency by 40%, mostly through batching.",
    )

    ok, _, turn = verify_quote(
        s,
        "Reduced the latency by 40% mostly through batching",
    )

    assert ok
    assert turn == 1


def test_verify_quote_rejects_short_and_invented():

    s, _ = make()

    say(s, "I used Python for data pipelines")

    ok, err, _ = verify_quote(s, "I used")

    assert not ok
    assert "short" in err

    ok, _, _ = verify_quote(
        s,
        "I led a team of five engineers",
    )

    assert not ok


def test_verify_quote_rejects_partial_word_match():

    s, _ = make()

    say(s, "we shipped the badge reader")

    ok, _, _ = verify_quote(
        s,
        "we shipped the bad",
    )

    assert not ok


def test_verify_quote_only_checks_recent_answers():

    s, _ = make()

    say(s, "first answer about python basics")
    say(s, "second answer here again ok")
    say(s, "third answer goes here now")
    say(s, "fourth answer is the latest one")

    ok, _, _ = verify_quote(
        s,
        "first answer about python basics",
    )

    assert not ok

    ok, _, turn = verify_quote(
        s,
        "second answer here again ok",
    )

    assert ok
    assert turn == 2


def test_verify_quote_rejects_invalid_type():

    s, _ = make()

    say(s, "I used Python for data pipelines")

    ok, err, turn = verify_quote(
        s,
        None,
    )

    assert ok is False
    assert "string" in err
    assert turn is None


# ==================================================
# COVERAGE UPDATE TESTS
# ==================================================


def test_update_coverage_rejects_fabricated_quote():

    s, tb = make()

    say(s, "I used Python for data pipelines")

    r = tb.update_coverage(
        "Python",
        "strong",
        False,
        "I led a team of five engineers",
    )

    assert "error" in r
    assert "suggested_next" in r

    sk = s.skills["Python"]

    assert sk.status == "untested"
    assert sk.evidence == []
    assert sk.questions_asked == 0

    assert s.last_judged_turn == 0
    assert s.needs_judgment()

    assert (
        r["suggested_next"]["action"]
        == "assess"
    )


def test_update_coverage_records_evidence_with_matched_turn():

    s, tb = make()

    say(s, "I used FastAPI for everything")

    say(s, "I reduced latency by 40% with batching")

    r = tb.update_coverage(
        "Python",
        "ok",
        False,
        "reduced latency by 40% with batching",
    )

    assert r["ok"]

    # An OK easy answer now earns a moderate question.
    assert r["recorded"]["status"] == "probing"

    ev = s.skills["Python"].evidence[0]

    assert ev.turn == 2

    assert "vague=False" in ev.note
    assert "level=ok" in ev.note
    assert "difficulty=1" in ev.note
    assert "demonstrated_depth=False" in ev.note

    assert s.skills["Python"].difficulty == 2
    assert s.skills["Python"].pending_mode == "harder"

    assert r["suggested_next"]["skill"] == "LLM tools"
    assert r["suggested_next"]["difficulty"] == 1
    assert r["suggested_next"]["mode"] == "new"

    assert r["judged_turn"] == 2

    assert s.last_judged_turn == 2

    assert not s.needs_judgment()


def test_update_coverage_unknown_skill_and_case_insensitive():

    s, tb = make()

    r = tb.update_coverage(
        "Nope",
        "ok",
        False,
        "whatever quote here",
    )

    assert "error" in r
    assert "Python" in r["error"]

    say(s, "I write Python every single day")

    r = tb.update_coverage(
        "python",
        "ok",
        False,
        "write Python every single day",
    )

    assert r["ok"] is True


def test_update_coverage_requires_bool_vague():

    s, tb = make()

    say(s, "I write Python every single day")

    r = tb.update_coverage(
        "Python",
        "ok",
        "yes",
        "write Python every single day",
    )

    assert "error" in r

    assert s.last_judged_turn == 0


def test_update_coverage_on_covered_skill_errors():

    s, tb = make()

    say(s, "I do not know the answer")

    first = tb.update_coverage(
        "Python",
        "weak",
        False,
        "I do not know the answer",
    )

    assert first["ok"]

    assert s.skills["Python"].status == "covered"

    say(s, "and also scripts for automation tasks")

    r = tb.update_coverage(
        "Python",
        "ok",
        False,
        "scripts for automation tasks",
    )

    assert "already covered" in r["error"]

    assert s.last_judged_turn == 1

    assert s.needs_judgment()


def test_update_coverage_normalizes_level():

    s, tb = make()

    say(s, "I used Python for data pipelines")

    r = tb.update_coverage(
        "Python",
        " OK ",
        False,
        "used Python for data pipelines",
    )

    assert r["ok"] is True

    assert s.skills["Python"].level == "ok"


def test_update_coverage_rejects_duplicate_answer():

    s, tb = make()

    say(s, "I used Python for data pipelines")

    r1 = tb.update_coverage(
        "Python",
        "ok",
        True,
        "used Python for data pipelines",
    )

    assert r1["ok"] is True

    r2 = tb.update_coverage(
        "Python",
        "ok",
        True,
        "used Python for data pipelines",
    )

    assert "error" in r2

    assert "already been evaluated" in r2["error"]

    sk = s.skills["Python"]

    assert len(sk.evidence) == 1

    assert sk.questions_asked == 1

    assert sk.followups_used == 1

    assert s.last_judged_turn == 1


# ==================================================
# RESUME RETRIEVAL TESTS
# ==================================================


def test_search_resume_finds_claim_first():

    _, tb = make()

    r = tb.search_resume(
        "latency improvements"
    )

    assert r["results"][0]["chunk_id"] == "c2"

    assert r["results"][0]["is_claim"]


def test_search_resume_empty_when_unrelated():

    _, tb = make()

    r = tb.search_resume(
        "kubernetes cluster"
    )

    assert r["results"] == []

    assert "note" in r


# ==================================================
# COVERAGE STATE TESTS
# ==================================================


def test_coverage_state_snapshot():

    s, tb = make()

    s.add_utterance(
        "interviewer",
        "Tell me about your Python work.",
    )

    snap = tb.get_coverage_state()

    assert (
        snap["turns_left"]
        == policy.MAX_QUESTIONS
    )

    assert snap["recent_questions"] == [
        "Tell me about your Python work."
    ]

    assert (
        snap["suggested_next"]["skill"]
        == "Python"
    )

    assert snap["last_judged_turn"] == 0

    assert snap["questions_used"] == 0

    assert snap["answers_assessed"] == 0


# ==================================================
# INTERVIEW TERMINATION TESTS
# ==================================================


def test_end_interview_refused_then_honored():

    s, tb = make()

    r = tb.end_interview("done")

    assert r["ended"] is False

    assert s.phase != "ended"

    # Assess all required skills.
    for skill in (
        "Python",
        "LLM tools",
        "Docker",
    ):

        say(
            s,
            "I do not know the answer",
        )

        result = tb.update_coverage(
            skill,
            "weak",
            False,
            "I do not know the answer",
        )

        assert result["ok"]

    r = tb.end_interview("all covered")

    assert r["ended"] is True

    assert s.phase == "ended"

    assert (
        r["reason"]
        == "all_required_covered"
    )


def test_end_interview_honored_on_time_cap():

    s, tb = make()

    s.started_at -= (
        policy.MAX_MINUTES + 1
    ) * 60

    r = tb.end_interview("out of time")

    assert r["ended"] is True

    assert r["reason"] == "time_cap"


# ==================================================
# ASSESSMENT ORDERING TESTS
# ==================================================


def test_coverage_state_blocked_until_latest_answer_judged():

    s, tb = make()

    say(s, "I use Python a lot.")

    r = tb.get_coverage_state()

    assert "error" in r

    assert "update_coverage" in r["error"]

    assert (
        r["suggested_next"]["action"]
        == "assess"
    )

    assert r["suggested_next"]["turn"] == 1

    result = tb.update_coverage(
        "Python",
        "weak",
        True,
        "I use Python a lot",
    )

    assert result["ok"] is True

    assert s.last_judged_turn == 1

    assert not s.needs_judgment()

    sk = s.skills["Python"]

    assert sk.status == "probing"

    assert sk.followups_used == 1

    assert sk.pending_mode == "follow_up"

    snap = tb.get_coverage_state()

    assert "error" not in snap

    assert snap["last_judged_turn"] == 1

    assert (
        snap["suggested_next"]["mode"]
        == "follow_up"
    )


def test_coverage_state_not_blocked_on_first_call_or_short_answer():

    s, tb = make()

    assert "error" not in tb.get_coverage_state()

    say(s, "Yes")

    assert not s.needs_judgment()

    assert "error" not in tb.get_coverage_state()


def test_resume_search_blocked_until_answer_judged():

    s, tb = make()

    say(s, "I built applications using Python")

    r = tb.search_resume("latency")

    assert "error" in r

    assert "update_coverage" in r["error"]

    assert (
        r["suggested_next"]["action"]
        == "assess"
    )

    result = tb.update_coverage(
        "Python",
        "ok",
        False,
        "I built applications using Python",
    )

    assert result["ok"]

    r = tb.search_resume("latency")

    assert "error" not in r

    assert r["results"][0]["chunk_id"] == "c2"


def test_job_requirements_blocked_until_answer_judged():

    s, tb = make()

    say(s, "I have worked with Python")

    r = tb.get_job_requirements()

    assert "error" in r

    assert "update_coverage" in r["error"]

    result = tb.update_coverage(
        "Python",
        "ok",
        False,
        "I have worked with Python",
    )

    assert result["ok"]

    r = tb.get_job_requirements()

    assert "error" not in r

    assert len(r["skills"]) == 3


# ==================================================
# LATEST-ANSWER EVIDENCE TESTS
# ==================================================


def test_update_coverage_rejects_quote_from_older_answer():

    s, tb = make()

    say(
        s,
        "Python lists are mutable collections",
    )

    say(
        s,
        "I am not sure about that",
    )

    r = tb.update_coverage(
        "Python",
        "strong",
        False,
        "Python lists are mutable collections",
    )

    assert "error" in r

    assert "latest" in r["error"]

    assert s.last_judged_turn == 0

    assert s.needs_judgment()

    assert s.skills["Python"].evidence == []

    assert (
        s.skills["Python"].status
        == "untested"
    )


def test_update_coverage_allows_retry_after_invalid_quote():

    s, tb = make()

    say(
        s,
        "Pristan Tappals are both ordered collections "
        "and these are mutable and tuples are immutable",
    )

    first = tb.update_coverage(
        "Python",
        "strong",
        False,
        "lists are mutable and tuples are immutable",
    )

    assert "error" in first

    assert s.last_judged_turn == 0

    assert s.needs_judgment()

    second = tb.update_coverage(
        "Python",
        "strong",
        False,
        "these are mutable and tuples are immutable",
    )

    assert second["ok"] is True

    assert second["judged_turn"] == 1

    assert s.last_judged_turn == 1

    assert not s.needs_judgment()

    sk = s.skills["Python"]

    assert len(sk.evidence) == 1

    assert sk.questions_asked == 1

    assert sk.level == "strong"

    assert sk.difficulty == 2

    assert sk.pending_mode == "harder"

    assert second["suggested_next"]["skill"] == "LLM tools"
    assert second["suggested_next"]["mode"] == "new"
    assert second["suggested_next"]["difficulty"] == 1


def test_update_coverage_rejects_duplicate_across_skills():

    s, tb = make()

    say(
        s,
        "I built tool calling agents using Python",
    )

    first = tb.update_coverage(
        "Python",
        "ok",
        False,
        "I built tool calling agents using Python",
    )

    assert first["ok"] is True

    second = tb.update_coverage(
        "LLM tools",
        "strong",
        False,
        "I built tool calling agents using Python",
    )

    assert "error" in second

    assert (
        "already been evaluated"
        in second["error"]
    )

    assert s.skills["LLM tools"].evidence == []

    assert (
        s.skills["LLM tools"].status
        == "untested"
    )

    assert s.last_judged_turn == 1


def test_update_coverage_without_candidate_answer():

    s, tb = make()

    r = tb.update_coverage(
        "Python",
        "ok",
        False,
        "Python is a programming language",
    )

    assert "error" in r

    assert "No candidate answer" in r["error"]

    assert s.last_judged_turn == 0

    assert s.skills["Python"].evidence == []


# ==================================================
# TERMINATION REGRESSION TESTS
# ==================================================


def test_end_interview_blocked_with_pending_assessment():

    s, tb = make()

    say(
        s,
        "I use Python for automation",
    )

    r = tb.end_interview("done")

    assert r["ended"] is False

    assert s.phase != "ended"

    assert (
        r["suggested_next"]["action"]
        == "assess"
    )

    assert (
        r["suggested_next"]["tool"]
        == "update_coverage"
    )


def test_end_interview_time_cap_with_pending_assessment():

    s, tb = make()

    say(
        s,
        "I use Python for automation",
    )

    assert s.needs_judgment()

    s.started_at -= (
        policy.MAX_MINUTES + 1
    ) * 60

    r = tb.end_interview("out of time")

    assert r["ended"] is True

    assert r["reason"] == "time_cap"

    assert s.phase == "ended"

    assert s.last_judged_turn == 0


# ==================================================
# NEW FEATURE REGRESSION TESTS
# ==================================================


# ---------- Adaptive difficulty ----------


def test_update_coverage_completes_moderate_with_depth():
    s, tb = make({"Python": "must"})

    ask(
        s,
        "Python",
        "What is a decorator?",
    )

    say(
        s,
        "Decorators wrap functions to extend their behavior",
    )

    first = tb.update_coverage(
        "Python",
        "strong",
        False,
        "Decorators wrap functions to extend their behavior",
    )

    assert first["ok"]
    assert first["suggested_next"]["difficulty"] == 2

    ask(
        s,
        "Python",
        "How do decorators preserve function metadata?",
    )

    say(
        s,
        "Using functools wraps preserves the original "
        "function metadata and wrapped reference",
    )

    second = tb.update_coverage(
        "Python",
        "strong",
        False,
        "functools wraps preserves the original function metadata",
        demonstrated_depth=True,
    )

    assert second["ok"]
    assert second["recorded"]["demonstrated_depth"]

    assert s.skills["Python"].difficulty == 2
    assert s.skills["Python"].status == "covered"
    assert s.skills["Python"].pending_mode is None

    assert second["suggested_next"]["action"] == "wrap_up"


def test_update_coverage_rejects_invalid_depth():

    s, tb = make()

    say(
        s,
        "Python decorators wrap existing functions",
    )

    r = tb.update_coverage(
        "Python",
        "strong",
        False,
        "Python decorators wrap existing functions",
        demonstrated_depth="yes",
    )

    assert "error" in r

    assert "demonstrated_depth" in r["error"]

    assert s.last_judged_turn == 0

    assert s.answered_count() == 0


# ---------- Short technical answers ----------


def test_update_coverage_accepts_complete_short_answer():

    s, tb = make()

    ask(
        s,
        "Python",
        "Are Python tuples mutable or immutable?",
    )

    say(s, "Immutable")

    r = tb.update_coverage(
        "Python",
        "strong",
        False,
        "Immutable",
    )

    assert r["ok"]

    assert s.last_judged_turn == 1

    assert s.answered_count() == 1

    assert s.skills["Python"].level == "strong"


def test_update_coverage_rejects_short_partial_quote():

    s, tb = make()

    say(
        s,
        "Python tuples are immutable collections",
    )

    r = tb.update_coverage(
        "Python",
        "strong",
        False,
        "immutable",
    )

    assert "error" in r

    assert "short" in r["error"]

    assert s.answered_count() == 0


# ---------- Clarification handling ----------


def test_non_answer_does_not_consume_question_budget():

    s, tb = make()

    ask(
        s,
        "Python",
        "What is a Python decorator?",
    )

    say(
        s,
        "Could you repeat the question?",
    )

    r = tb.handle_non_answer(
        reason="repeat_request",
        quote="Could you repeat the question",
    )

    assert r["ok"]

    assert r["classified_turn"] == 1

    assert s.turn_count == 1

    assert s.question_count() == 1

    assert s.answered_count() == 0

    assert s.last_judged_turn == 0

    assert not s.needs_judgment()

    assert s.non_answer_turns[1] == "repeat_request"

    assert (
        r["suggested_next"]["action"]
        == "repeat_current_question"
    )

    assert (
        r["suggested_next"]["question_number"]
        == 1
    )

    # A clarification must not modify the score.
    assert s.skills["Python"].level is None

    assert s.skills["Python"].evidence == []

    # The candidate now answers the same question.
    say(
        s,
        "Decorators wrap functions to extend their behavior",
    )

    result = tb.update_coverage(
        "Python",
        "strong",
        False,
        "Decorators wrap functions to extend their behavior",
    )

    assert result["ok"]

    assert s.question_count() == 1

    assert s.answered_count() == 1

    assert s.turn_count == 2


def test_unknown_answer_cannot_be_classified_as_non_answer():

    s, tb = make()

    ask(s, "Python")

    say(s, "No idea")

    r = tb.handle_non_answer(
        reason="conversation",
        quote="No idea",
    )

    assert "error" in r

    assert "update_coverage" in r["error"]

    assert s.non_answer_turns == {}

    result = tb.update_coverage(
        "Python",
        "weak",
        False,
        "No idea",
    )

    assert result["ok"]

    assert s.answered_count() == 1

    assert s.skills["Python"].level == "weak"


# ---------- Active skill validation ----------


def test_update_coverage_rejects_wrong_active_skill():

    s, tb = make()

    ask(
        s,
        "Python",
        "What is a Python generator?",
    )

    say(
        s,
        "Generators produce values lazily using yield",
    )

    r = tb.update_coverage(
        "LLM tools",
        "strong",
        False,
        "Generators produce values lazily using yield",
    )

    assert "error" in r

    assert "current question" in r["error"]

    assert s.answered_count() == 0

    assert s.last_judged_turn == 0

    assert s.skills["LLM tools"].evidence == []


# ---------- Final question handling ----------


def test_final_question_must_be_answered_before_ending():

    s, tb = make()

    # Simulate 11 completed assessments.
    s.skills["Python"].questions_asked = 4

    s.skills["LLM tools"].questions_asked = 4

    s.skills["Docker"].questions_asked = 3

    for i in range(policy.MAX_QUESTIONS - 1):

        s.record_question(
            skill="Python",
            difficulty=1,
            text=f"Previous question {i + 1}",
        )

    # Record the final assessment question.
    ask(
        s,
        "Python",
        "What is a Python context manager?",
    )

    assert s.question_count() == 12

    assert s.answered_count() == 11

    assert policy.questions_remaining(s) == 0

    # The agent must not end before the final answer.
    premature = tb.end_interview(
        "Question limit reached"
    )

    assert premature["ended"] is False

    assert (
        premature["suggested_next"]["action"]
        == "wait_for_answer"
    )

    say(
        s,
        "Context managers manage resources using with statements",
    )

    pending = tb.end_interview(
        "Question limit reached"
    )

    assert pending["ended"] is False

    assert (
        pending["suggested_next"]["action"]
        == "assess"
    )

    result = tb.update_coverage(
        "Python",
        "ok",
        False,
        "Context managers manage resources using with statements",
    )

    assert result["ok"]

    assert s.answered_count() == 12

    assert (
        result["suggested_next"]["action"]
        == "wrap_up"
    )

    final = tb.end_interview(
        "All available questions completed"
    )

    assert final["ended"] is True

    assert final["reason"] == "turn_cap"

    assert s.phase == "ended"


# ---------- Candidate withdrawal ----------


def test_verified_candidate_withdrawal():

    s, tb = make()

    say(
        s,
        "I want to end the interview",
    )

    r = tb.end_interview(
        reason="Candidate requested withdrawal",
        candidate_requested=True,
        quote="I want to end the interview",
    )

    assert r["ended"] is True

    assert r["reason"] == "candidate_requested"

    assert s.phase == "ended"

    assert s.answered_count() == 0

    assert (
        s.non_answer_turns[1]
        == "candidate_requested"
    )


def test_fabricated_candidate_withdrawal_rejected():

    s, tb = make()

    say(
        s,
        "I have experience with Python",
    )

    r = tb.end_interview(
        reason="Candidate requested withdrawal",
        candidate_requested=True,
        quote="I want to end the interview",
    )

    assert r["ended"] is False

    assert s.phase != "ended"

    assert s.non_answer_turns == {}


def test_non_withdrawal_quote_cannot_end_interview():

    s, tb = make()

    say(
        s,
        "I have experience with Python",
    )

    r = tb.end_interview(
        reason="Candidate requested withdrawal",
        candidate_requested=True,
        quote="I have experience with Python",
    )

    assert r["ended"] is False

    assert (
        "withdrawal could not be verified"
        in r["refused"]
    )

    assert s.phase != "ended"


# ---------- Hard time limit ----------


def test_time_cap_overrides_pending_final_question():

    s, tb = make()

    for i in range(policy.MAX_QUESTIONS):

        s.record_question(
            skill="Python",
            difficulty=1,
            text=f"Question {i + 1}",
        )

    assert s.question_count() == 12

    # Simulate time expiry while waiting for an answer.
    s.started_at -= (
        policy.MAX_MINUTES + 1
    ) * 60

    r = tb.end_interview(
        "Time limit reached"
    )

    assert r["ended"] is True

    assert r["reason"] == "time_cap"

    assert s.phase == "ended"


# ---------- Question counters ----------


def test_coverage_snapshot_separates_all_counters():

    s, tb = make()

    ask(
        s,
        "Python",
        "What is a decorator?",
    )

    say(
        s,
        "Could you repeat the question?",
    )

    clarification = tb.handle_non_answer(
        reason="repeat_request",
        quote="Could you repeat the question",
    )

    assert clarification["ok"]

    say(
        s,
        "Decorators wrap functions to extend behavior",
    )

    result = tb.update_coverage(
        "Python",
        "ok",
        False,
        "Decorators wrap functions to extend behavior",
    )

    assert result["ok"]

    snap = tb.get_coverage_state()

    assert snap["candidate_turns"] == 2

    assert snap["questions_recorded"] == 1

    assert snap["questions_used"] == 1

    assert snap["answers_assessed"] == 1

    assert snap["non_answer_count"] == 1

    assert snap["questions_left"] == 11

    assert snap["turns_used"] == 1

    assert snap["turns_left"] == 11

    assert snap["last_judged_turn"] == 2

    assert snap["skills"]["Python"]["difficulty"] == 2

    assert (
        snap["skills"]["Python"]["difficulty_label"]
        == "moderate"
    )

    # ==================================================
# THINKING REQUEST TESTS
# ==================================================

def test_thinking_request_returns_wait_action():
    s, tb = make()

    ask(s, "Python")
    s.start_thinking_time()
    say(s, "Give me a moment")

    result = tb.handle_non_answer(
        reason="thinking_request",
        quote="Give me a moment",
    )

    assert result["ok"] is True
    assert result["suggested_next"]["action"] == "wait_for_answer"
    assert result["suggested_next"]["question_number"] == 1
    assert s.thinking.extra_time_requests == 1
    assert s.thinking.waiting_since is not None
    assert s.non_answer_turns[1] == "thinking_request"
    assert not s.needs_judgment()


def test_thinking_request_does_not_change_assessment():
    s, tb = make()

    ask(s, "Python")
    s.start_thinking_time()
    say(s, "Can I have more time?")

    result = tb.handle_non_answer(
        reason="thinking_request",
        quote="Can I have more time?",
    )

    assert result["ok"]
    assert s.question_count() == 1
    assert s.answered_count() == 0
    assert s.last_judged_turn == 0
    assert s.skills["Python"].level is None
    assert s.skills["Python"].status == "untested"
    assert s.skills["Python"].evidence == []
    assert policy.questions_remaining(s) == 11


def test_short_thinking_request():
    s, tb = make()

    ask(s, "Python")
    s.start_thinking_time()
    say(s, "One moment")

    result = tb.handle_non_answer(
        reason="thinking_request",
        quote="One moment",
    )

    assert result["ok"]
    assert result["suggested_next"]["action"] == "wait_for_answer"


def test_polite_thinking_request():
    s, tb = make()

    ask(s, "Python")
    say(s, "Please give me a moment")

    result = tb.handle_non_answer(
        reason="thinking_request",
        quote="Please give me a moment",
    )

    assert result["ok"]
    assert s.thinking.extra_time_requests == 1


def test_thinking_request_without_active_question():
    s, tb = make()

    say(s, "Give me a moment")

    result = tb.handle_non_answer(
        reason="thinking_request",
        quote="Give me a moment",
    )

    assert "error" in result
    assert s.non_answer_turns == {}
    assert s.thinking.extra_time_requests == 0


def test_thinking_request_rejects_fabricated_quote():
    s, tb = make()

    ask(s, "Python")
    s.start_thinking_time()
    say(s, "Python is dynamically typed")

    result = tb.handle_non_answer(
        reason="thinking_request",
        quote="Give me a moment",
    )

    assert "error" in result
    assert s.non_answer_turns == {}
    assert s.thinking.extra_time_requests == 0
    assert s.needs_judgment()


def test_technical_answer_cannot_be_thinking_request():
    s, tb = make()

    ask(s, "Python")
    say(s, "Python is dynamically typed")

    result = tb.handle_non_answer(
        reason="thinking_request",
        quote="Python is dynamically typed",
    )

    assert "error" in result
    assert s.non_answer_turns == {}
    assert s.thinking.extra_time_requests == 0
    assert s.needs_judgment()


def test_duplicate_thinking_request_rejected():
    s, tb = make()

    ask(s, "Python")
    s.start_thinking_time()
    say(s, "Give me a moment")

    first = tb.handle_non_answer(
        reason="thinking_request",
        quote="Give me a moment",
    )

    assert first["ok"]

    second = tb.handle_non_answer(
        reason="thinking_request",
        quote="Give me a moment",
    )

    assert "error" in second
    assert s.thinking.extra_time_requests == 1


def test_answer_after_thinking_request():
    s, tb = make()

    ask(s, "Python", "What is a decorator?")
    s.start_thinking_time()
    say(s, "Give me a moment")

    request = tb.handle_non_answer(
        reason="thinking_request",
        quote="Give me a moment",
    )

    assert request["ok"]

    say(s, "Decorators wrap functions to extend behavior")

    result = tb.update_coverage(
        skill="Python",
        level="strong",
        vague=False,
        quote="Decorators wrap functions to extend behavior",
    )

    assert result["ok"]
    assert s.question_count() == 1
    assert s.answered_count() == 1
    assert s.last_judged_turn == 2
    assert s.thinking.waiting_since is None
    assert s.skills["Python"].difficulty == 2


def test_thinking_request_does_not_override_time_cap():
    s, tb = make()

    ask(s, "Python")
    s.start_thinking_time()
    say(s, "Give me a moment")

    s.started_at -= (policy.MAX_MINUTES + 1) * 60

    result = tb.handle_non_answer(
        reason="thinking_request",
        quote="Give me a moment",
    )

    assert "error" in result
    assert s.thinking.extra_time_requests == 0
    assert s.non_answer_turns == {}


def test_thinking_request_before_timer_started():
    s, tb = make()

    ask(s, "Python")
    say(s, "Give me a moment")

    result = tb.handle_non_answer(
        reason="thinking_request",
        quote="Give me a moment",
    )

    assert result["ok"]
    assert s.thinking.question_number == 1
    assert s.thinking.extra_time_requests == 1
    assert s.thinking.waiting_since is not None


def test_unknown_answer_is_not_thinking_request():
    s, tb = make()

    ask(s, "Python")
    s.start_thinking_time()
    say(s, "No idea")

    result = tb.handle_non_answer(
        reason="thinking_request",
        quote="No idea",
    )

    assert "error" in result
    assert s.non_answer_turns == {}
    assert s.thinking.extra_time_requests == 0


def test_thinking_request_on_final_question():
    s, tb = make()

    s.skills["Python"].questions_asked = 4
    s.skills["LLM tools"].questions_asked = 4
    s.skills["Docker"].questions_asked = 3

    for i in range(policy.MAX_QUESTIONS):
        ask(s, "Python", f"Question {i + 1}")

    s.start_thinking_time()
    say(s, "Give me a moment")

    result = tb.handle_non_answer(
        reason="thinking_request",
        quote="Give me a moment",
    )

    assert result["ok"]
    assert result["suggested_next"]["action"] == "wait_for_answer"
    assert s.question_count() == 12
    assert s.answered_count() == 11

    ending = tb.end_interview("Question limit reached")

    assert ending["ended"] is False


def test_thinking_request_cannot_receive_score():
    s, tb = make()

    ask(s, "Python")
    say(s, "Give me a moment")

    result = tb.update_coverage(
        skill="Python",
        level="weak",
        vague=False,
        quote="Give me a moment",
    )

    assert "error" in result
    assert result["suggested_next"]["tool"] == "handle_non_answer"
    assert s.answered_count() == 0
    assert s.skills["Python"].evidence == []
    assert s.skills["Python"].level is None


def test_thinking_request_recognized_from_conversation():
    s, tb = make()

    ask(s, "Python")
    say(s, "Let me think")

    result = tb.handle_non_answer(
        reason="conversation",
        quote="Let me think",
    )

    assert result["ok"]
    assert result["reason"] == "thinking_request"
    assert s.non_answer_turns[1] == "thinking_request"
    assert result["suggested_next"]["action"] == "wait_for_answer"


def test_coverage_state_waits_after_thinking_request():
    s, tb = make()

    ask(s, "Python")
    say(s, "Give me a moment")

    result = tb.handle_non_answer(
        reason="thinking_request",
        quote="Give me a moment",
    )

    assert result["ok"]

    snapshot = tb.get_coverage_state()

    assert snapshot["suggested_next"]["action"] == "wait_for_answer"
    assert snapshot["thinking"]["is_waiting"]
    assert snapshot["thinking"]["extra_time_requests"] == 1
    assert snapshot["answers_assessed"] == 0
    assert snapshot["questions_used"] == 1


def test_thinking_timer_restarts_with_injected_clock():
    s, _ = make()

    tb = InterviewToolbox(
        s,
        KeywordResumeIndex(CHUNKS),
        thinking_clock=lambda: 150.0,
    )

    ask(s, "Python")
    s.start_thinking_time(now=100.0)

    s.thinking.mark_action_sent("gentle_reminder")
    s.thinking.mark_action_sent("offer_more_time")

    say(s, "Can I have more time?")

    result = tb.handle_non_answer(
        reason="thinking_request",
        quote="Can I have more time?",
    )

    assert result["ok"]
    assert s.thinking.waiting_since == 150.0
    assert s.thinking.extra_time_requests == 1
    assert not s.thinking.reminder_sent
    assert not s.thinking.offer_sent
    assert s.thinking_action(now=169.0) == "none"
    assert s.thinking_action(now=170.0) == "gentle_reminder"


def test_multiple_thinking_requests_keep_same_question():
    s, tb = make()

    ask(s, "Python")

    for _ in range(3):
        say(s, "Give me a moment")

        result = tb.handle_non_answer(
            reason="thinking_request",
            quote="Give me a moment",
        )

        assert result["ok"]
        assert result["suggested_next"]["question_number"] == 1

    assert s.thinking.extra_time_requests == 3
    assert s.question_count() == 1
    assert s.answered_count() == 0
    assert len(s.non_answer_turns) == 3


def test_thinking_request_after_assessed_question_rejected():
    s, tb = make()

    ask(s, "Python")
    say(s, "Decorators wrap functions to extend behavior")

    assessment = tb.update_coverage(
        skill="Python",
        level="strong",
        vague=False,
        quote="Decorators wrap functions to extend behavior",
    )

    assert assessment["ok"]

    say(s, "Give me a moment")

    result = tb.handle_non_answer(
        reason="thinking_request",
        quote="Give me a moment",
    )

    assert "error" in result
    assert s.thinking.extra_time_requests == 0
    assert s.answered_count() == 1


def test_time_cap_ends_active_thinking_timer():
    s, tb = make()

    ask(s, "Python")
    say(s, "Give me a moment")

    request = tb.handle_non_answer(
        reason="thinking_request",
        quote="Give me a moment",
    )

    assert request["ok"]

    s.started_at -= (policy.MAX_MINUTES + 1) * 60

    result = tb.end_interview("Time limit reached")

    assert result["ended"] is True
    assert result["reason"] == "time_cap"
    assert s.thinking.waiting_since is None
    assert s.thinking.question_number is None
    assert s.answered_count() == 0


def test_candidate_withdrawal_during_thinking_time():
    s, tb = make()

    ask(s, "Python")
    say(s, "Give me a moment")

    request = tb.handle_non_answer(
        reason="thinking_request",
        quote="Give me a moment",
    )

    assert request["ok"]

    say(s, "I want to end the interview")

    result = tb.end_interview(
        reason="Candidate requested withdrawal",
        candidate_requested=True,
        quote="I want to end the interview",
    )

    assert result["ended"] is True
    assert result["reason"] == "candidate_requested"
    assert s.thinking.waiting_since is None
    assert s.answered_count() == 0

    # ==================================================
# SKIP REQUEST TESTS
# ==================================================

def test_skip_request_moves_to_next_skill():
    s, tb = make()
    ask(s, "Python")
    say(s, "Can we skip this question?")

    result = tb.handle_non_answer(
        reason="skip_request",
        quote="Can we skip this question?",
    )

    assert result["ok"]
    assert result["skipped"]
    assert result["reason"] == "skip_request"
    assert result["suggested_next"]["action"] == "ask"
    assert result["suggested_next"]["skill"] == "LLM tools"
    assert s.skills["Python"].status == "skipped"
    assert s.skipped_count() == 1
    assert not s.needs_judgment()


def test_skip_request_does_not_create_score():
    s, tb = make()
    ask(s)
    say(s, "Skip this question")

    result = tb.handle_non_answer(
        "skip_request", "Skip this question"
    )

    assert result["ok"]

    sk = s.skills["Python"]

    assert sk.level is None
    assert sk.evidence == []
    assert sk.questions_asked == 0
    assert sk.followups_used == 0
    assert sk.pending_mode is None
    assert s.answered_count() == 0
    assert s.last_judged_turn == 0


def test_skip_request_question_budget():
    s, tb = make()
    ask(s)
    say(s, "Skip this question")

    result = tb.handle_non_answer(
        "skip_request", "Skip this question"
    )

    assert result["ok"]
    assert s.question_count() == 1
    assert s.answered_count() == 0
    assert s.skipped_count() == 1
    assert s.resolved_count() == 1
    assert s.pending_count() == 0
    assert result["questions_used"] == 1
    assert result["questions_left"] == 11
    assert result["questions_skipped"] == 1
    assert result["questions_resolved"] == 1


def test_short_skip_request():
    s, tb = make()
    ask(s)
    say(s, "Skip")

    result = tb.handle_non_answer("skip_request", "Skip")

    assert result["ok"]
    assert s.skipped_count() == 1


def test_polite_skip_request():
    s, tb = make()
    ask(s)
    say(s, "Please skip this question")

    result = tb.handle_non_answer(
        "skip_request", "Please skip this question"
    )

    assert result["ok"]
    assert s.skipped_count() == 1


def test_move_to_next_question_request():
    s, tb = make()
    ask(s)
    say(s, "Can we move to the next question?")

    result = tb.handle_non_answer(
        "skip_request", "Can we move to the next question?"
    )

    assert result["ok"]
    assert result["suggested_next"]["skill"] == "LLM tools"


def test_skip_request_without_active_question():
    s, tb = make()
    say(s, "Skip this question")

    result = tb.handle_non_answer(
        "skip_request", "Skip this question"
    )

    assert "error" in result
    assert s.skipped_count() == 0
    assert s.non_answer_turns == {}


def test_skip_request_rejects_fabricated_quote():
    s, tb = make()
    ask(s)
    say(s, "Python is dynamically typed")

    result = tb.handle_non_answer(
        "skip_request", "Skip this question"
    )

    assert "error" in result
    assert s.skipped_count() == 0
    assert s.non_answer_turns == {}
    assert s.needs_judgment()


def test_technical_answer_cannot_be_skip_request():
    s, tb = make()
    ask(s, "Python", "What does continue do in Python?")

    answer = "Continue skips the current iteration"
    say(s, answer)

    result = tb.handle_non_answer("skip_request", answer)

    assert "error" in result
    assert s.skipped_count() == 0
    assert s.non_answer_turns == {}
    assert s.needs_judgment()

    assessment = tb.update_coverage(
        "Python", "strong", False, answer
    )

    assert assessment["ok"]
    assert s.answered_count() == 1


def test_duplicate_skip_request_rejected():
    s, tb = make()
    ask(s)
    say(s, "Skip this question")

    first = tb.handle_non_answer(
        "skip_request", "Skip this question"
    )

    assert first["ok"]

    second = tb.handle_non_answer(
        "skip_request", "Skip this question"
    )

    assert "error" in second
    assert s.skipped_count() == 1
    assert len(s.non_answer_turns) == 1


def test_skip_request_cannot_receive_score():
    s, tb = make()
    ask(s)
    say(s, "Can we skip this question?")

    result = tb.update_coverage(
        "Python",
        "weak",
        False,
        "Can we skip this question?",
    )

    assert "error" in result
    assert result["suggested_next"]["action"] == "classify_non_answer"
    assert result["suggested_next"]["tool"] == "handle_non_answer"
    assert result["suggested_next"]["reason"] == "skip_request"

    assert s.answered_count() == 0
    assert s.skipped_count() == 0
    assert s.skills["Python"].level is None
    assert s.skills["Python"].evidence == []


def test_skip_request_recognized_from_conversation():
    s, tb = make()
    ask(s)
    say(s, "Can we skip this question?")

    result = tb.handle_non_answer(
        "conversation", "Can we skip this question?"
    )

    assert result["ok"]
    assert result["reason"] == "skip_request"
    assert s.non_answer_turns[1] == "skip_request"
    assert s.skipped_count() == 1


def test_coverage_state_identifies_pending_skip_request():
    s, tb = make()
    ask(s)
    say(s, "Skip this question")

    result = tb.get_coverage_state()

    assert "error" in result
    assert result["suggested_next"]["action"] == "classify_non_answer"
    assert result["suggested_next"]["tool"] == "handle_non_answer"
    assert result["suggested_next"]["reason"] == "skip_request"


def test_skip_after_thinking_request():
    s, tb = make()
    ask(s)
    say(s, "Give me a moment")

    thinking = tb.handle_non_answer(
        "thinking_request", "Give me a moment"
    )

    assert thinking["ok"]
    assert s.thinking.waiting_since is not None

    say(s, "Skip this question")

    result = tb.handle_non_answer(
        "skip_request", "Skip this question"
    )

    assert result["ok"]
    assert s.thinking.waiting_since is None
    assert s.thinking.question_number is None
    assert s.thinking.extra_time_requests == 1
    assert s.skipped_count() == 1
    assert s.answered_count() == 0
    assert s.non_answer_turns[1] == "thinking_request"
    assert s.non_answer_turns[2] == "skip_request"


def test_skip_preserves_previous_assessment():
    s, tb = make()
    ask(s, "Python", "What is a decorator?")

    answer = "Decorators wrap functions to extend behavior"
    say(s, answer)

    first = tb.update_coverage(
        "Python", "strong", False, answer
    )

    assert first["ok"]

    sk = s.skills["Python"]
    previous_evidence = list(sk.evidence)

    ask(s, "Python", "How does functools wraps work?")
    say(s, "Skip this question")

    result = tb.handle_non_answer(
        "skip_request", "Skip this question"
    )

    assert result["ok"]
    assert sk.level == "strong"
    assert sk.evidence == previous_evidence
    assert sk.questions_asked == 1
    assert sk.status == "covered"
    assert sk.pending_mode is None
    assert s.answered_count() == 1
    assert s.skipped_count() == 1
    assert s.resolved_count() == 2


def test_skip_after_assessed_question_rejected():
    s, tb = make()
    ask(s)

    answer = "Python is dynamically typed"
    say(s, answer)

    first = tb.update_coverage(
        "Python", "strong", False, answer
    )

    assert first["ok"]

    # No new question has been asked.
    say(s, "Skip this question")

    result = tb.handle_non_answer(
        "skip_request", "Skip this question"
    )

    assert "error" in result
    assert s.skipped_count() == 0
    assert s.answered_count() == 1


def test_cannot_assess_previously_skipped_question():
    s, tb = make()
    ask(s)
    say(s, "Skip this question")

    skipped = tb.handle_non_answer(
        "skip_request", "Skip this question"
    )

    assert skipped["ok"]

    # No new question has been recorded yet.
    answer = "Python is dynamically typed"
    say(s, answer)

    result = tb.update_coverage(
        "Python", "strong", False, answer
    )

    assert "error" in result
    assert s.answered_count() == 0
    assert s.skipped_count() == 1
    assert s.skills["Python"].evidence == []


def test_answer_next_question_after_skip():
    s, tb = make()
    ask(s, "Python")
    say(s, "Skip this question")

    skipped = tb.handle_non_answer(
        "skip_request", "Skip this question"
    )

    assert skipped["ok"]

    next_skill = skipped["suggested_next"]["skill"]
    assert next_skill == "LLM tools"

    ask(s, next_skill, "What is function calling?")

    answer = "Function calling lets models request external tools"
    say(s, answer)

    result = tb.update_coverage(
        next_skill, "strong", False, answer
    )

    assert result["ok"]
    assert s.question_count() == 2
    assert s.answered_count() == 1
    assert s.skipped_count() == 1
    assert s.resolved_count() == 2
    assert s.pending_count() == 0
    assert s.skills["Python"].level is None
    assert s.skills[next_skill].level == "strong"


def test_skip_final_question_allows_ending():
    s, tb = make()

    # Simulate 11 completed assessments.
    s.skills["Python"].questions_asked = 4
    s.skills["LLM tools"].questions_asked = 4
    s.skills["Docker"].questions_asked = 3

    for i in range(policy.MAX_QUESTIONS):
        ask(s, "Python", f"Question {i + 1}")

    premature = tb.end_interview("Question limit reached")

    assert premature["ended"] is False

    say(s, "Skip this question")

    result = tb.handle_non_answer(
        "skip_request", "Skip this question"
    )

    assert result["ok"]
    assert result["suggested_next"]["action"] == "wrap_up"
    assert s.question_count() == 12
    assert s.answered_count() == 11
    assert s.skipped_count() == 1
    assert s.resolved_count() == 12
    assert s.pending_count() == 0

    ending = tb.end_interview("All questions resolved")

    assert ending["ended"]
    assert ending["reason"] == "turn_cap"
    assert s.phase == "ended"


def test_skip_request_does_not_override_time_cap():
    s, tb = make()
    ask(s)
    say(s, "Skip this question")

    s.started_at -= (policy.MAX_MINUTES + 1) * 60

    result = tb.handle_non_answer(
        "skip_request", "Skip this question"
    )

    assert "error" in result
    assert result["suggested_next"]["reason"] == "time_cap"
    assert s.skipped_count() == 0
    assert s.non_answer_turns == {}

    ending = tb.end_interview("Time limit reached")

    assert ending["ended"]
    assert ending["reason"] == "time_cap"


def test_unknown_answer_is_not_skip_request():
    s, tb = make()
    ask(s)
    say(s, "I don't know")

    result = tb.handle_non_answer(
        "skip_request", "I don't know"
    )

    assert "error" in result
    assert s.skipped_count() == 0
    assert s.non_answer_turns == {}

    assessment = tb.update_coverage(
        "Python", "weak", False, "I don't know"
    )

    assert assessment["ok"]
    assert s.answered_count() == 1
    assert s.skills["Python"].level == "weak"


def test_coverage_snapshot_contains_skip_history():
    s, tb = make()
    ask(s, "Python", "What is a decorator?")
    say(s, "Skip this question")

    result = tb.handle_non_answer(
        "skip_request", "Skip this question"
    )

    assert result["ok"]

    snapshot = tb.get_coverage_state()

    assert snapshot["questions_recorded"] == 1
    assert snapshot["questions_used"] == 1
    assert snapshot["questions_left"] == 11
    assert snapshot["answers_assessed"] == 0
    assert snapshot["questions_skipped"] == 1
    assert snapshot["questions_resolved"] == 1
    assert snapshot["questions_pending"] == 0
    assert snapshot["non_answer_count"] == 1
    assert "Python" in snapshot["skipped_skills"]
    assert snapshot["skills"]["Python"]["status"] == "skipped"

    history = snapshot["skipped_questions"]

    assert len(history) == 1
    assert history[0]["question_number"] == 1
    assert history[0]["skill"] == "Python"
    assert history[0]["question"] == "What is a decorator?"
    assert history[0]["quote"] == "Skip this question"
    assert history[0]["turn"] == 1

    # ==================================================
# NATURAL WITHDRAWAL REGRESSION TESTS
# ==================================================


@pytest.mark.parametrize(
    "phrase",
    [
        "Finish the interview.",
        "End the interview.",
        "Stop the interview.",
        "Please finish the interview.",
        "I want to end the session.",
    ],
)
def test_natural_withdrawal_ends_interview(phrase):

    s, tb = make()

    ask(s, "Python")
    say(s, phrase)

    result = tb.end_interview(
        reason="Candidate requested withdrawal",
        candidate_requested=True,
        quote=phrase,
    )

    assert result["ended"] is True
    assert result["reason"] == "candidate_requested"

    assert s.phase == "ended"
    assert s.answered_count() == 0
    assert s.skipped_count() == 0

    assert (
        s.non_answer_turns[s.turn_count]
        == "candidate_requested"
    )


@pytest.mark.parametrize(
    "phrase",
    [
        "Finish the interview.",
        "End the interview.",
        "Stop the interview.",
        "I want to end the session.",
    ],
)
def test_withdrawal_cannot_receive_technical_score(phrase):

    s, tb = make()

    ask(s, "Python")
    say(s, phrase)

    result = tb.update_coverage(
        skill="Python",
        level="weak",
        vague=True,
        quote=phrase,
        demonstrated_depth=False,
    )

    assert not result.get("ok")
    assert "error" in result

    assert (
        result["suggested_next"]["action"]
        == "wrap_up"
    )

    assert (
        result["suggested_next"]["reason"]
        == "candidate_requested"
    )

    assert s.answered_count() == 0
    assert s.phase != "ended"


@pytest.mark.parametrize(
    "phrase",
    [
        "The application should end the session.",
        "A generator stops when exhausted.",
        "I don't want to end the interview.",
        "Stop iteration is an exception.",
    ],
)
def test_technical_statements_cannot_end_interview(phrase):

    s, tb = make()

    ask(s, "Python")
    say(s, phrase)

    result = tb.end_interview(
        reason="Candidate requested withdrawal",
        candidate_requested=True,
        quote=phrase,
    )

    assert result["ended"] is False
    assert s.phase != "ended"
    assert s.answered_count() == 0
    assert s.non_answer_turns == {}