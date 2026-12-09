
import pytest

from agent import policy as P
from agent.state import InterviewState


# ==================================================
# TEST HELPERS
# ==================================================

def make(skills=None):
    return InterviewState.from_job(
        "i",
        "j",
        "r",
        skills or {
            "Python": "must",
            "LLM tools": "must",
            "Docker": "should",
        },
    )


def answer(
    s,
    skill,
    level,
    vague=False,
    demonstrated_depth=False,
):
    sk = s.skills[skill]

    s.record_question(
        skill=skill,
        difficulty=sk.difficulty,
        text=f"Question about {skill}",
        mode=sk.pending_mode or "new",
    )

    s.add_utterance(
        "candidate",
        "some answer",
    )

    result = P.apply_update(
        s,
        skill,
        level,
        vague,
        quote="some answer",
        turn=s.turn_count,
        demonstrated_depth=demonstrated_depth,
    )

    s.mark_judged(s.turn_count)

    return result


def cover(s, skill):
    answer(s, skill, "weak")


# ==================================================
# INITIAL QUESTION SELECTION
# ==================================================

def test_first_suggestion_is_highest_priority_untested():
    n = P.suggested_next(make())

    assert (
        n["action"],
        n["skill"],
        n["mode"],
        n["difficulty"],
        n["difficulty_label"],
    ) == (
        "ask",
        "Python",
        "new",
        1,
        "easy",
    )


# ==================================================
# FOLLOW-UP BEHAVIOUR
# ==================================================

def test_vague_triggers_followup_on_same_skill():
    s = make()

    answer(s, "Python", "ok", vague=True)

    n = P.suggested_next(s)

    assert n["skill"] == "Python"
    assert n["mode"] == "follow_up"
    assert n["difficulty"] == 1
    assert s.skills["Python"].followups_used == 1


def test_followups_capped_at_two():
    s = make()

    for _ in range(3):
        answer(s, "Python", "weak", vague=True)

    sk = s.skills["Python"]

    assert sk.followups_used == 2
    assert sk.status == "covered"


def test_vague_answer_does_not_escalate():
    s = make()

    answer(
        s,
        "Python",
        "strong",
        vague=True,
        demonstrated_depth=True,
    )

    assert s.skills["Python"].difficulty == 1
    assert s.skills["Python"].pending_mode == "follow_up"


# ==================================================
# ADAPTIVE DIFFICULTY
# ==================================================

def test_ok_easy_answer_earns_moderate_question():
    s = make()

    answer(s, "Python", "ok")

    sk = s.skills["Python"]

    assert sk.difficulty == 2
    assert sk.status == "probing"
    assert sk.pending_mode == "harder"
    assert P.suggested_next(s)["skill"] == "LLM tools"

    cover(s, "LLM tools")
    cover(s, "Docker")

    next_question = P.suggested_next(s)

    assert next_question["skill"] == "Python"
    assert next_question["difficulty_label"] == "moderate"
    assert next_question["mode"] == "harder"


def test_strong_easy_answer_earns_moderate_question():
    s = make()

    answer(
        s,
        "Python",
        "strong",
        demonstrated_depth=True,
    )

    sk = s.skills["Python"]

    assert sk.difficulty == 2
    assert sk.status == "probing"


def test_ok_moderate_answer_completes_skill():
    s = make()

    answer(s, "Python", "ok")
    answer(s, "Python", "ok")

    sk = s.skills["Python"]

    assert sk.difficulty == 2
    assert sk.status == "covered"
    assert sk.pending_mode is None


def test_strong_moderate_without_depth_completes_skill():
    s = make()

    answer(s, "Python", "strong")

    answer(
        s,
        "Python",
        "strong",
        demonstrated_depth=False,
    )

    sk = s.skills["Python"]

    assert sk.difficulty == 2
    assert sk.status == "covered"


def test_strong_moderate_with_depth_completes_skill():
    s = make()

    answer(s, "Python", "strong")

    answer(
        s,
        "Python",
        "strong",
        demonstrated_depth=True,
    )

    sk = s.skills["Python"]

    assert sk.difficulty == 2
    assert sk.status == "covered"
    assert sk.pending_mode is None
    assert sk.level == "strong"

    next_action = P.suggested_next(s)

    assert next_action["skill"] == "LLM tools"
    assert next_action["difficulty"] == 1


def test_ok_moderate_with_depth_does_not_escalate():
    s = make()

    answer(s, "Python", "ok")

    answer(
        s,
        "Python",
        "ok",
        demonstrated_depth=True,
    )

    assert s.skills["Python"].difficulty == 2
    assert s.skills["Python"].status == "covered"


def test_difficulty_never_exceeds_two():
    s = make()

    for _ in range(2):
        answer(
            s,
            "Python",
            "strong",
            demonstrated_depth=True,
        )

    sk = s.skills["Python"]

    assert sk.difficulty == 2
    assert sk.status == "covered"
    assert sk.pending_mode is None

    with pytest.raises(
        ValueError,
        match="already covered",
    ):
        answer(
            s,
            "Python",
            "strong",
            demonstrated_depth=True,
        )

    assert sk.difficulty == 2
    assert sk.questions_asked == 2


def test_weak_answer_does_not_escalate():
    s = make()

    answer(s, "Python", "weak")

    sk = s.skills["Python"]

    assert sk.difficulty == 1
    assert sk.status == "covered"


def test_maximum_five_questions_per_skill():
    s = make()

    answer(s, "Python", "weak", vague=True)
    answer(s, "Python", "weak", vague=True)
    answer(s, "Python", "strong")

    answer(
        s,
        "Python",
        "strong",
        demonstrated_depth=True,
    )

    sk = s.skills["Python"]

    assert sk.questions_asked == 4
    assert sk.followups_used == 2
    assert sk.difficulty == 2
    assert sk.status == "covered"

    assert sk.questions_asked <= P.MAX_QUESTIONS_PER_SKILL

    with pytest.raises(
        ValueError,
        match="already covered",
    ):
        answer(s, "Python", "strong")


# ==================================================
# FAIR ASSESSMENT
# ==================================================

def test_weak_moderate_answer_preserves_previous_level():
    s = make()

    answer(s, "Python", "strong")

    result = answer(s, "Python", "weak")

    sk = s.skills["Python"]

    assert sk.level == "strong"
    assert result["latest_level"] == "weak"
    assert result["assessed_difficulty"] == 2
    assert len(sk.evidence) == 2
    assert sk.status == "covered"


def test_level_can_improve_after_followup():
    s = make()

    answer(s, "Python", "weak", vague=True)
    answer(s, "Python", "strong")

    assert s.skills["Python"].level == "strong"


def test_evidence_records_assessed_difficulty():
    s = make()

    answer(s, "Python", "strong")

    answer(
        s,
        "Python",
        "strong",
        demonstrated_depth=True,
    )

    evidence = s.skills["Python"].evidence

    assert "difficulty=1" in evidence[0].note
    assert "difficulty=2" in evidence[1].note
    assert "demonstrated_depth=True" in evidence[1].note


# ==================================================
# SKILL COVERAGE
# ==================================================

def test_must_skills_alone_do_not_end_interview():
    s = make()

    cover(s, "Python")
    cover(s, "LLM tools")

    assert P.can_end(s)[0] is False
    assert P.suggested_next(s)["skill"] == "Docker"


def test_wrap_up_when_required_skills_covered():
    s = make()

    cover(s, "Python")
    cover(s, "LLM tools")
    cover(s, "Docker")

    assert P.can_end(s) == (
        True,
        "all_required_covered",
    )

    assert P.suggested_next(s)["action"] == "wrap_up"
    assert s.phase == "wrap_up"


def test_optional_skill_is_assessed_when_budget_permits():
    s = make({
        "Python": "must",
        "FastAPI": "should",
        "Docker": "nice",
    })

    cover(s, "Python")
    cover(s, "FastAPI")

    n = P.suggested_next(s)

    assert n["skill"] == "Docker"
    assert n["difficulty"] == 1

    cover(s, "Docker")

    assert P.can_end(s)[0] is True


def test_required_skills_take_priority_over_optional():
    s = make({
        "Docker": "nice",
        "FastAPI": "should",
        "Python": "must",
    })

    assert P.suggested_next(s)["skill"] == "Python"

    cover(s, "Python")

    assert P.suggested_next(s)["skill"] == "FastAPI"

    cover(s, "FastAPI")

    assert P.suggested_next(s)["skill"] == "Docker"


def test_cannot_end_early():
    allowed, reason = P.can_end(make())

    assert allowed is False
    assert "Python" in reason


# ==================================================
# QUESTION LIMIT
# ==================================================

def test_question_cap_forces_end():
    s = make()

    for i in range(P.MAX_QUESTIONS):
        s.record_question(
            skill="Python",
            difficulty=1,
            text=f"Question {i + 1}",
        )

    assert P.can_end(s) == (
        True,
        "turn_cap",
    )

    assert P.suggested_next(s)["action"] == "wrap_up"


def test_raw_candidate_turns_do_not_consume_budget():
    s = make()

    for _ in range(P.MAX_QUESTIONS + 3):
        s.add_utterance(
            "candidate",
            "Could you repeat the question?",
        )

    assert s.turn_count == 15
    assert P.questions_used(s) == 0
    assert P.cap_hit(s) is None


def test_answered_count_fallback():
    s = make()

    s.skills["Python"].questions_asked = 3

    assert P.questions_used(s) == 3
    assert P.questions_remaining(s) == 9


def test_questions_remaining_never_negative():
    s = make()

    s.skills["Python"].questions_asked = 15

    assert P.questions_remaining(s) == 0


def test_reserves_questions_for_untested_required_skills():
    s = make({
        "A": "must",
        "B": "should",
    })

    answer(s, "A", "ok", vague=True)

    for i in range(P.MAX_QUESTIONS - 2):
        s.record_question(
            skill="A",
            difficulty=1,
            text=f"Previous question {i + 1}",
        )

    assert P.questions_remaining(s) == 1

    n = P.suggested_next(s)

    assert n["skill"] == "B"
    assert n["mode"] == "new"


def test_optional_skill_skipped_when_cap_reached():
    s = make({
        "Python": "must",
        "Docker": "nice",
    })

    cover(s, "Python")

    for i in range(P.MAX_QUESTIONS - 1):
        s.record_question(
            skill="Python",
            difficulty=1,
            text=f"Previous question {i + 1}",
        )

    assert P.can_end(s) == (
        True,
        "turn_cap",
    )

    assert s.skills["Docker"].status == "untested"


def test_final_question_can_still_be_assessed():
    s = make()

    s.skills["Python"].questions_asked = 4
    s.skills["LLM tools"].questions_asked = 4
    s.skills["Docker"].questions_asked = 3

    for i in range(P.MAX_QUESTIONS - 1):
        s.record_question(
            skill="Python",
            difficulty=1,
            text=f"Previous question {i + 1}",
        )

    result = answer(s, "Python", "weak")

    assert result["latest_level"] == "weak"
    assert s.answered_count() == 12
    assert P.questions_used(s) == 12
    assert s.phase == "wrap_up"


# ==================================================
# TIME LIMIT AND WARNING
# ==================================================

def test_time_cap_forces_end():
    s = make()

    now = s.started_at + P.MAX_MINUTES * 60

    assert P.can_end(s, now=now) == (
        True,
        "time_cap",
    )


def test_time_cap_precedes_question_cap():
    s = make()

    s.skills["Python"].questions_asked = P.MAX_QUESTIONS

    now = s.started_at + P.MAX_MINUTES * 60

    assert P.cap_hit(s, now=now) == "time_cap"


def test_time_cap_precedes_completed_coverage():
    s = make({
        "Python": "must",
    })

    cover(s, "Python")

    now = s.started_at + P.MAX_MINUTES * 60

    assert P.can_end(s, now=now) == (
        True,
        "time_cap",
    )


def test_warning_not_due_before_fourteen_minutes():
    s = make()

    now = s.started_at + 13 * 60

    assert P.warning_due(s, now) is False


def test_warning_due_at_fourteen_minutes():
    s = make()

    now = s.started_at + 14 * 60

    assert P.warning_due(s, now) is True
    assert P.minutes_remaining(s, now) == 1.0


def test_warning_not_due_after_time_cap():
    s = make()

    now = s.started_at + 15 * 60

    assert P.warning_due(s, now) is False
    assert P.minutes_remaining(s, now) == 0.0


def test_warning_not_due_after_interview_ended():
    s = make()

    P.mark_ended(s)

    now = s.started_at + 14 * 60

    assert P.warning_due(s, now) is False


def test_cannot_assess_after_time_limit():
    s = make()

    s.started_at -= 16 * 60

    s.add_utterance(
        "candidate",
        "some answer",
    )

    with pytest.raises(ValueError, match="time limit"):
        P.apply_update(
            s,
            "Python",
            "ok",
            False,
            "some answer",
            s.turn_count,
        )


# ==================================================
# CANDIDATE WITHDRAWAL
# ==================================================

def test_candidate_can_request_early_end():
    s = make()

    assert P.can_end(
        s,
        candidate_requested=True,
    ) == (
        True,
        "candidate_requested",
    )


def test_already_ended_interview():
    s = make()

    P.mark_ended(s)

    assert P.can_end(s) == (
        True,
        "already_ended",
    )

    assert P.suggested_next(s) == {
        "action": "end",
        "reason": "already_ended",
    }


# ==================================================
# VALIDATION
# ==================================================

def test_update_errors():
    s = make()

    with pytest.raises(KeyError):
        P.apply_update(
            s, "Nope", "ok", False, "q", 1
        )

    with pytest.raises(ValueError):
        P.apply_update(
            s, "Python", "great", False, "q", 1
        )

    cover(s, "Python")

    with pytest.raises(ValueError, match="already covered"):
        P.apply_update(
            s, "Python", "ok", False, "q", 2
        )


def test_cannot_assess_non_answer():
    s = make()

    s.add_utterance(
        "candidate",
        "Could you repeat the question?",
    )

    s.mark_non_answer(
        turn=1,
        reason="repeat_request",
    )

    with pytest.raises(ValueError, match="non-answer"):
        P.apply_update(
            s,
            "Python",
            "weak",
            False,
            "repeat the question",
            1,
        )

    assert s.answered_count() == 0


def test_cannot_assess_after_wrap_up():
    s = make()

    s.phase = "wrap_up"

    with pytest.raises(ValueError, match="wrapping up"):
        P.apply_update(
            s,
            "Python",
            "ok",
            False,
            "some answer",
            1,
        )


def test_cannot_assess_after_end():
    s = make()

    P.mark_ended(s)

    with pytest.raises(ValueError, match="already ended"):
        P.apply_update(
            s,
            "Python",
            "ok",
            False,
            "some answer",
            1,
        )


def test_invalid_demonstrated_depth_rejected():
    s = make()

    with pytest.raises(ValueError, match="demonstrated_depth"):
        P.apply_update(
            s,
            "Python",
            "strong",
            False,
            "some answer",
            1,
            demonstrated_depth="yes",
        )


# ==================================================
# NEW: SKIP POLICY TEST HELPERS
# ==================================================

def ask_for_skip(s, skill):
    sk = s.skills[skill]

    s.record_question(
        skill=skill,
        difficulty=sk.difficulty,
        text=f"Question about {skill}",
        mode=sk.pending_mode or "new",
    )

    return s.add_utterance(
        "candidate",
        "Can we skip this question?",
    )


def skip(s, skill):
    u = ask_for_skip(s, skill)

    return P.apply_skip(
        state=s,
        turn=u.turn,
        quote=u.text,
    )


# ==================================================
# NEW: EXPLICIT QUESTION SKIPPING
# ==================================================

def test_skip_moves_to_next_required_skill():
    s = make()

    result = skip(s, "Python")

    assert result["skipped"] is True
    assert result["status"] == "skipped"
    assert result["level"] is None
    assert result["suggested_next"]["action"] == "ask"
    assert result["suggested_next"]["skill"] == "LLM tools"

    assert P.suggested_next(s)["skill"] == "LLM tools"
    assert s.phase == "assessing"


def test_skip_consumes_question_budget_without_score():
    s = make()

    result = skip(s, "Python")

    assert P.questions_used(s) == 1
    assert P.questions_remaining(s) == 11

    assert s.answered_count() == 0
    assert s.skipped_count() == 1
    assert s.resolved_count() == 1

    assert result["questions_used"] == 1
    assert result["questions_left"] == 11
    assert result["answers_assessed"] == 0
    assert result["questions_skipped"] == 1
    assert result["questions_resolved"] == 1

    assert s.skills["Python"].level is None
    assert s.skills["Python"].evidence == []


def test_skipped_skill_is_uncovered_but_resolved():
    s = make()

    skip(s, "Python")

    assert "Python" in P.uncovered_required(s)
    assert "Python" not in P.unresolved_required(s)
    assert "Python" in P.skipped_skills(s)

    assert P.can_end(s)[0] is False


def test_skip_preserves_previous_score_and_evidence():
    s = make()

    answer(s, "Python", "strong")

    sk = s.skills["Python"]

    previous_evidence = list(sk.evidence)
    previous_level = sk.level
    previous_count = sk.questions_asked

    result = skip(s, "Python")

    assert result["level"] == previous_level
    assert sk.level == "strong"
    assert sk.status == "covered"
    assert sk.evidence == previous_evidence
    assert sk.questions_asked == previous_count
    assert sk.pending_mode is None

    assert s.answered_count() == 1
    assert s.skipped_count() == 1
    assert s.resolved_count() == 2

    assert result["suggested_next"]["skill"] == "LLM tools"


def test_all_skills_resolved_with_skips_allows_wrap_up():
    s = make({
        "Python": "must",
        "FastAPI": "should",
    })

    skip(s, "Python")
    cover(s, "FastAPI")

    assert P.can_end(s) == (
        True,
        "all_skills_resolved_with_skips",
    )

    assert s.phase == "wrap_up"
    assert s.answered_count() == 1
    assert s.skipped_count() == 1

    assert P.suggested_next(s) == {
        "action": "wrap_up",
        "reason": "all_skills_resolved_with_skips",
    }


def test_skipping_all_skills_does_not_create_assessments():
    s = make({
        "Python": "must",
        "FastAPI": "should",
        "Docker": "nice",
    })

    skip(s, "Python")
    skip(s, "FastAPI")
    skip(s, "Docker")

    assert s.answered_count() == 0
    assert s.skipped_count() == 3
    assert s.resolved_count() == 3
    assert s.question_count() == 3

    assert P.can_end(s) == (
        True,
        "all_skills_resolved_with_skips",
    )

    assert s.phase == "wrap_up"

    for skill in s.skills.values():
        assert skill.status == "skipped"
        assert skill.level is None
        assert skill.evidence == []


def test_optional_skip_allows_wrap_up():
    s = make({
        "Python": "must",
        "Docker": "nice",
    })

    cover(s, "Python")

    result = skip(s, "Docker")

    assert "Docker" in P.uncovered_optional(s)
    assert "Docker" not in P.unresolved_optional(s)

    assert result["suggested_next"]["action"] == "wrap_up"
    assert s.phase == "wrap_up"


def test_final_question_can_be_skipped():
    s = make()

    # Simulate eleven previously assessed questions.
    s.skills["Python"].questions_asked = 4
    s.skills["LLM tools"].questions_asked = 4
    s.skills["Docker"].questions_asked = 3

    for i in range(P.MAX_QUESTIONS - 1):
        s.record_question(
            skill="Python",
            difficulty=1,
            text=f"Previous question {i + 1}",
        )

    u = ask_for_skip(s, "Python")

    assert P.questions_used(s) == 12
    assert P.questions_remaining(s) == 0

    # The final question is still unresolved.
    P.refresh_phase(s)

    assert s.phase != "wrap_up"

    result = P.apply_skip(
        s,
        u.turn,
        u.text,
    )

    assert s.answered_count() == 11
    assert s.skipped_count() == 1
    assert s.resolved_count() == 12

    assert s.phase == "wrap_up"

    assert result["suggested_next"] == {
        "action": "wrap_up",
        "reason": "turn_cap",
    }


def test_time_limit_prevents_skip():
    s = make()

    u = ask_for_skip(s, "Python")

    now = s.started_at + P.MAX_MINUTES * 60

    with pytest.raises(ValueError, match="time limit"):
        P.apply_skip(
            s,
            u.turn,
            u.text,
            now=now,
        )

    assert s.skipped_count() == 0
    assert s.answered_count() == 0

    assert P.can_end(s, now=now) == (
        True,
        "time_cap",
    )


def test_duplicate_policy_skip_rejected():
    s = make()

    u = ask_for_skip(s, "Python")

    P.apply_skip(s, u.turn, u.text)

    with pytest.raises(ValueError):
        P.apply_skip(s, u.turn, u.text)

    assert s.skipped_count() == 1
    assert P.questions_used(s) == 1


def test_cannot_assess_skipped_question():
    s = make()

    skip(s, "Python")

    u = s.add_utterance(
        "candidate",
        "Python is a programming language",
    )

    with pytest.raises(ValueError, match="skipped"):
        P.apply_update(
            s,
            "Python",
            "strong",
            False,
            u.text,
            u.turn,
        )

    assert s.answered_count() == 0
    assert s.skills["Python"].level is None
    assert s.skills["Python"].evidence == []


def test_skip_then_assess_next_skill():
    s = make()

    skip(s, "Python")

    result = answer(
        s,
        "LLM tools",
        "weak",
    )

    assert result["status"] == "covered"
    assert s.skills["Python"].status == "skipped"

    assert s.answered_count() == 1
    assert s.skipped_count() == 1
    assert s.resolved_count() == 2
    assert P.questions_used(s) == 2

    assert P.suggested_next(s)["skill"] == "Docker"
