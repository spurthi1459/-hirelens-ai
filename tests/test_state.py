import pytest

from agent.state import (
    InterviewState,
    ThinkingState,
    normalize_text,
    DIFFICULTY_LABELS,
)


# ==================================================
# TEST HELPERS
# ==================================================

def make():

    return InterviewState.from_job(
        interview_id="test-interview",
        job_id="job-1",
        resume_id="resume-1",
        skills={
            "Python": "must",
            "FastAPI": "should",
        },
    )


def make_waiting_state():

    state = make()

    state.record_question(
        skill="Python",
        difficulty=1,
        text="What is a Python decorator?",
    )

    state.start_thinking_time(now=100.0)

    return state


# ==================================================
# EXISTING STATE TESTS
# ==================================================

def test_defaults():

    state = make()

    assert state.phase == "intro"
    assert state.turn_count == 0
    assert state.last_judged_turn == 0

    assert state.skills["Python"].priority == "must"
    assert state.skills["Python"].status == "untested"
    assert state.skills["Python"].level is None
    assert state.skills["Python"].difficulty == 1

    assert state.question_count() == 0
    assert state.answered_count() == 0
    assert state.non_answer_turns == {}


def test_bad_priority_rejected():

    with pytest.raises(ValueError):

        InterviewState.from_job(
            interview_id="test",
            job_id="job",
            resume_id="resume",
            skills={"Python": "invalid"},
        )


def test_turn_advances_only_on_candidate():

    state = make()

    state.add_utterance(
        "interviewer",
        "What is Python?",
    )

    assert state.turn_count == 0

    state.add_utterance(
        "candidate",
        "Python is a programming language.",
    )

    assert state.turn_count == 1

    state.add_utterance(
        "interviewer",
        "What is a decorator?",
    )

    assert state.turn_count == 1


def test_normalize_text():

    assert normalize_text(
        "Python, LISTS are mutable!"
    ) == "python lists are mutable"


def test_to_dict():

    state = make()

    result = state.to_dict()

    assert result["interview_id"] == "test-interview"

    assert result["skills"]["Python"]["priority"] == "must"

    assert result["last_judged_turn"] == 0

    assert result["question_count"] == 0
    assert result["answered_count"] == 0
    assert result["non_answer_count"] == 0


def test_latest_candidate_utterance():

    state = make()

    assert state.latest_candidate_utterance() is None

    state.add_utterance(
        "candidate",
        "Python is dynamically typed.",
    )

    state.add_utterance(
        "interviewer",
        "Can you explain that?",
    )

    latest = state.latest_candidate_utterance()

    assert latest.turn == 1
    assert latest.text == "Python is dynamically typed."


def test_needs_judgment():

    state = make()

    assert not state.needs_judgment()

    state.add_utterance(
        "candidate",
        "I built an ETL pipeline",
    )

    assert state.needs_judgment()

    state.mark_judged(1)

    assert not state.needs_judgment()


def test_short_answer_does_not_require_judgment():

    state = make()

    state.add_utterance(
        "candidate",
        "Yes",
    )

    # No assessment question has been recorded.

    assert not state.needs_judgment()


def test_new_answer_requires_judgment():

    state = make()

    state.add_utterance(
        "candidate",
        "Python lists are mutable",
    )

    state.mark_judged(1)

    assert not state.needs_judgment()

    state.add_utterance(
        "candidate",
        "Python tuples are immutable",
    )

    assert state.needs_judgment()


def test_cannot_mark_old_answer_as_judged():

    state = make()

    state.add_utterance(
        "candidate",
        "Python lists are mutable",
    )

    state.add_utterance(
        "candidate",
        "Python tuples are immutable",
    )

    with pytest.raises(
        ValueError,
        match="Only the latest",
    ):

        state.mark_judged(1)

    assert state.last_judged_turn == 0


def test_cannot_judge_same_answer_twice():

    state = make()

    state.add_utterance(
        "candidate",
        "Python lists are mutable",
    )

    state.mark_judged(1)

    with pytest.raises(
        ValueError,
        match="already assessed",
    ):

        state.mark_judged(1)


def test_cannot_judge_without_candidate_answer():

    state = make()

    with pytest.raises(
        ValueError,
        match="No candidate answer",
    ):

        state.mark_judged(1)


# ==================================================
# QUESTION TRACKING TESTS
# ==================================================

def test_difficulty_labels():

    assert DIFFICULTY_LABELS == {
        1: "easy",
        2: "moderate",
        3: "difficult",
    }


def test_answered_count_sums_assessed_answers():

    state = make()

    assert state.answered_count() == 0

    state.skills["Python"].questions_asked = 2
    state.skills["FastAPI"].questions_asked = 1

    assert state.answered_count() == 3


def test_raw_turns_do_not_increase_answered_count():

    state = make()

    state.add_utterance(
        "candidate",
        "Could you repeat the question?",
    )

    state.add_utterance(
        "candidate",
        "Can you hear me?",
    )

    assert state.turn_count == 2
    assert state.answered_count() == 0


def test_record_question():

    state = make()

    question = state.record_question(
        skill="Python",
        difficulty=1,
        text="What is a Python decorator?",
        mode="new",
    )

    assert question.number == 1
    assert question.skill == "Python"
    assert question.difficulty == 1
    assert question.mode == "new"

    assert state.question_count() == 1

    assert state.asked_questions == [
        "What is a Python decorator?"
    ]

    assert state.latest_question() == question


def test_multiple_questions_are_numbered_correctly():

    state = make()

    first = state.record_question(
        skill="Python",
        difficulty=1,
        text="What is a decorator?",
    )

    second = state.record_question(
        skill="Python",
        difficulty=2,
        text="How would you implement a decorator?",
        mode="harder",
    )

    assert first.number == 1
    assert second.number == 2

    assert state.question_count() == 2

    assert state.latest_question() == second


def test_question_and_answer_counts_are_independent():

    state = make()

    state.record_question(
        skill="Python",
        difficulty=1,
        text="What is a decorator?",
    )

    state.add_utterance(
        "candidate",
        "Could you repeat the question?",
    )

    state.mark_non_answer(
        turn=1,
        reason="repeat_request",
    )

    state.add_utterance(
        "interviewer",
        "Can you explain Python decorators?",
    )

    assert state.turn_count == 1
    assert state.question_count() == 1
    assert state.answered_count() == 0


def test_record_question_rejects_invalid_input():

    state = make()

    with pytest.raises(
        ValueError,
        match="Unknown skill",
    ):

        state.record_question(
            skill="Docker",
            difficulty=1,
            text="What is Docker?",
        )

    with pytest.raises(
        ValueError,
        match="Difficulty",
    ):

        state.record_question(
            skill="Python",
            difficulty=4,
            text="Explain Python",
        )

    with pytest.raises(
        ValueError,
        match="Question cannot be empty",
    ):

        state.record_question(
            skill="Python",
            difficulty=1,
            text="   ",
        )

    with pytest.raises(
        ValueError,
        match="Invalid question mode",
    ):

        state.record_question(
            skill="Python",
            difficulty=1,
            text="Explain Python",
            mode="invalid",
        )

    assert state.question_count() == 0


def test_cannot_record_question_after_wrap_up():

    state = make()

    for phase in ("wrap_up", "ended"):

        state.phase = phase

        with pytest.raises(
            ValueError,
            match="Cannot record a question",
        ):

            state.record_question(
                skill="Python",
                difficulty=1,
                text="Explain Python",
            )


# ==================================================
# NON-ANSWER TESTS
# ==================================================

def test_mark_non_answer_clears_pending_judgment():

    state = make()

    state.add_utterance(
        "candidate",
        "Could you repeat the question?",
    )

    assert state.needs_judgment()

    state.mark_non_answer(
        turn=1,
        reason="repeat_request",
    )

    assert not state.needs_judgment()

    assert state.non_answer_turns == {
        1: "repeat_request"
    }

    assert state.answered_count() == 0
    assert state.last_judged_turn == 0


def test_new_answer_after_clarification_requires_judgment():

    state = make()

    state.add_utterance(
        "candidate",
        "Could you explain the question again?",
    )

    state.mark_non_answer(
        turn=1,
        reason="clarification_request",
    )

    assert not state.needs_judgment()

    state.add_utterance(
        "candidate",
        "Python decorators wrap existing functions.",
    )

    assert state.needs_judgment()

    state.mark_judged(2)

    assert not state.needs_judgment()
    assert state.last_judged_turn == 2


def test_cannot_assess_non_answer():

    state = make()

    state.add_utterance(
        "candidate",
        "Your microphone is not clear",
    )

    state.mark_non_answer(
        turn=1,
        reason="audio_issue",
    )

    with pytest.raises(
        ValueError,
        match="marked as a non-answer",
    ):

        state.mark_judged(1)


def test_cannot_mark_invalid_non_answer():

    state = make()

    with pytest.raises(
        ValueError,
        match="No candidate message",
    ):

        state.mark_non_answer(
            turn=1,
            reason="repeat_request",
        )

    state.add_utterance(
        "candidate",
        "Could you repeat that?",
    )

    with pytest.raises(
        ValueError,
        match="reason cannot be empty",
    ):

        state.mark_non_answer(
            turn=1,
            reason="",
        )

    state.mark_non_answer(
        turn=1,
        reason="repeat_request",
    )

    with pytest.raises(
        ValueError,
        match="already marked",
    ):

        state.mark_non_answer(
            turn=1,
            reason="repeat_request",
        )

    state.add_utterance(
        "candidate",
        "Python lists are mutable",
    )

    with pytest.raises(
        ValueError,
        match="Only the latest",
    ):

        state.mark_non_answer(
            turn=1,
            reason="repeat_request",
        )

    state.mark_judged(2)

    with pytest.raises(
        ValueError,
        match="already assessed",
    ):

        state.mark_non_answer(
            turn=2,
            reason="repeat_request",
        )


def test_transcript_contains_question_and_answer_counts():

    state = make()

    state.record_question(
        skill="Python",
        difficulty=1,
        text="What is a decorator?",
    )

    state.add_utterance(
        "candidate",
        "Could you repeat the question?",
    )

    state.mark_non_answer(
        turn=1,
        reason="repeat_request",
    )

    state.add_utterance(
        "candidate",
        "Decorators wrap existing functions.",
    )

    state.skills["Python"].questions_asked = 1

    state.mark_judged(2)

    result = state.to_dict()

    assert result["turn_count"] == 2
    assert result["question_count"] == 1
    assert result["answered_count"] == 1
    assert result["non_answer_count"] == 1

    assert result["question_history"][0]["skill"] == "Python"

    assert result["question_history"][0]["difficulty"] == 1


def test_recent_candidate_utterances_with_zero_limit():

    state = make()

    state.add_utterance(
        "candidate",
        "Python lists are mutable",
    )

    assert state.recent_candidate_utterances(0) == []

    assert state.recent_candidate_utterances(-1) == []


# ==================================================
# NEW THINKING-TIME TESTS
# ==================================================

def test_thinking_state_defaults():

    state = make()

    assert state.thinking.question_number is None

    assert state.thinking.waiting_since is None

    assert not state.thinking.candidate_speaking

    assert not state.thinking.reminder_sent

    assert not state.thinking.offer_sent

    assert state.thinking.extra_time_requests == 0

    assert state.thinking.reminder_seconds == 20.0

    assert state.thinking.offer_seconds == 40.0


def test_question_recording_does_not_start_thinking_timer():

    state = make()

    state.record_question(
        skill="Python",
        difficulty=1,
        text="What is a decorator?",
    )

    assert state.thinking.waiting_since is None

    assert state.thinking_action(now=1000) == "none"


def test_thinking_timer_starts_after_playback():

    state = make_waiting_state()

    assert state.thinking.question_number == 1

    assert state.thinking.waiting_since == 100.0

    assert state.thinking.waiting_seconds(
        now=110.0
    ) == 10.0


def test_no_reminder_before_twenty_seconds():

    state = make_waiting_state()

    assert state.thinking_action(
        now=119.9
    ) == "none"


def test_reminder_due_at_twenty_seconds():

    state = make_waiting_state()

    assert state.thinking_action(
        now=120.0
    ) == "gentle_reminder"


def test_reminder_is_not_repeated():

    state = make_waiting_state()

    state.thinking.mark_action_sent(
        "gentle_reminder"
    )

    assert state.thinking.reminder_sent

    assert state.thinking_action(
        now=125.0
    ) == "none"

    state.thinking.mark_action_sent(
        "gentle_reminder"
    )

    assert state.thinking.reminder_count == 1


def test_offer_more_time_after_forty_seconds():

    state = make_waiting_state()

    state.thinking.mark_action_sent(
        "gentle_reminder"
    )

    assert state.thinking_action(
        now=139.9
    ) == "none"

    assert state.thinking_action(
        now=140.0
    ) == "offer_more_time"


def test_offer_more_time_is_not_repeated():

    state = make_waiting_state()

    state.thinking.mark_action_sent(
        "offer_more_time"
    )

    assert state.thinking_action(
        now=180.0
    ) == "none"

    state.thinking.mark_action_sent(
        "offer_more_time"
    )

    assert state.thinking.offer_count == 1


def test_late_monitor_prioritizes_offer():

    state = make_waiting_state()

    assert state.thinking_action(
        now=145.0
    ) == "offer_more_time"


def test_silence_does_not_affect_assessment():

    state = make_waiting_state()

    state.thinking_action(now=120.0)

    state.thinking.mark_action_sent(
        "gentle_reminder"
    )

    state.thinking_action(now=140.0)

    state.thinking.mark_action_sent(
        "offer_more_time"
    )

    assert state.question_count() == 1

    assert state.turn_count == 0

    assert state.answered_count() == 0

    assert state.skills["Python"].level is None

    assert state.skills["Python"].status == "untested"

    assert not state.needs_judgment()


def test_candidate_speaking_cancels_silence_reminders():

    state = make_waiting_state()

    state.candidate_started_speaking()

    assert state.thinking.candidate_speaking

    assert state.thinking.waiting_since is None

    assert state.thinking_action(
        now=150.0
    ) == "none"


def test_pause_during_answer_does_not_restart_timer():

    state = make_waiting_state()

    state.candidate_started_speaking()

    state.candidate_stopped_speaking()

    assert not state.thinking.candidate_speaking

    assert state.thinking.waiting_since is None

    assert state.thinking_action(
        now=150.0
    ) == "none"


def test_candidate_answer_stops_thinking_timer():

    state = make_waiting_state()

    state.add_utterance(
        "candidate",
        "Decorators wrap existing functions.",
    )

    assert state.thinking.waiting_since is None

    assert state.needs_judgment()

    assert state.thinking_action(
        now=150.0
    ) == "none"


def test_request_more_time_restarts_same_question():

    state = make_waiting_state()

    state.thinking.mark_action_sent(
        "gentle_reminder"
    )

    state.thinking.mark_action_sent(
        "offer_more_time"
    )

    state.add_utterance(
        "candidate",
        "Give me a moment",
    )

    state.mark_non_answer(
        turn=1,
        reason="thinking_request",
    )

    state.request_more_thinking_time(
        now=145.0
    )

    assert state.question_count() == 1

    assert state.answered_count() == 0

    assert state.thinking.question_number == 1

    assert state.thinking.extra_time_requests == 1

    assert state.thinking.waiting_since == 145.0

    assert not state.thinking.reminder_sent

    assert not state.thinking.offer_sent

    assert state.thinking_action(
        now=164.0
    ) == "none"

    assert state.thinking_action(
        now=165.0
    ) == "gentle_reminder"


def test_new_question_clears_previous_thinking_state():

    state = make_waiting_state()

    state.thinking.mark_action_sent(
        "gentle_reminder"
    )

    state.record_question(
        skill="Python",
        difficulty=2,
        text="How do you implement a decorator?",
        mode="harder",
    )

    assert state.question_count() == 2

    assert state.thinking.waiting_since is None

    state.start_thinking_time(now=200.0)

    assert state.thinking.question_number == 2

    assert not state.thinking.reminder_sent

    # Cumulative statistics are preserved.

    assert state.thinking.reminder_count == 1


def test_thinking_time_requires_active_question():

    state = make()

    with pytest.raises(
        ValueError,
        match="No active question",
    ):

        state.start_thinking_time(now=100.0)


def test_more_time_requires_active_question():

    state = make()

    with pytest.raises(
        ValueError,
        match="No active question",
    ):

        state.request_more_thinking_time(
            now=100.0
        )


@pytest.mark.parametrize(
    "phase",
    ["wrap_up", "ended"],
)
def test_thinking_actions_disabled_after_wrap_up(phase):

    state = make_waiting_state()

    state.phase = phase

    assert state.thinking_action(
        now=150.0
    ) == "none"

    with pytest.raises(
        ValueError,
        match="after wrap-up",
    ):

        state.start_thinking_time(now=150.0)

    with pytest.raises(
        ValueError,
        match="after wrap-up",
    ):

        state.request_more_thinking_time(
            now=150.0
        )


def test_stop_thinking_time():

    state = make_waiting_state()

    state.stop_thinking_time()

    assert state.thinking.question_number is None

    assert state.thinking.waiting_since is None

    assert state.thinking_action(
        now=200.0
    ) == "none"


def test_thinking_statistics_are_serialized():

    state = make_waiting_state()

    state.thinking.mark_action_sent(
        "gentle_reminder"
    )

    state.thinking.mark_action_sent(
        "offer_more_time"
    )

    state.request_more_thinking_time(
        now=150.0
    )

    result = state.to_dict()

    thinking = result["thinking"]

    assert thinking["reminder_count"] == 1

    assert thinking["offer_count"] == 1

    assert thinking["extra_time_requests"] == 1

    assert thinking["is_waiting"]

    assert "waiting_since" not in thinking


def test_custom_thinking_time_configuration():

    thinking = ThinkingState(
        reminder_seconds=5.0,
        offer_seconds=10.0,
    )

    thinking.start_waiting(
        question_number=1,
        now=100.0,
    )

    assert thinking.next_action(
        now=104.9
    ) == "none"

    assert thinking.next_action(
        now=105.0
    ) == "gentle_reminder"

    assert thinking.next_action(
        now=110.0
    ) == "offer_more_time"


@pytest.mark.parametrize(
    "reminder,offer",
    [
        (0, 40),
        (-10, 40),
        (40, 20),
        (20, 20),
        (20, float("inf")),
    ],
)
def test_invalid_thinking_time_configuration(
    reminder,
    offer,
):

    with pytest.raises(
        ValueError,
        match="Thinking time limits",
    ):

        ThinkingState(
            reminder_seconds=reminder,
            offer_seconds=offer,
        )


# ==================================================
# SHORT TECHNICAL ANSWER REGRESSION TESTS
# ==================================================

def test_one_word_technical_answer_requires_judgment():

    state = make()

    state.record_question(
        skill="Python",
        difficulty=1,
        text="Are Python lists mutable or immutable?",
    )

    state.add_utterance(
        "candidate",
        "Mutable",
    )

    assert state.needs_judgment()


def test_short_unknown_answer_requires_judgment():

    state = make_waiting_state()

    state.add_utterance(
        "candidate",
        "No idea",
    )

    assert state.needs_judgment()


def test_short_non_answer_can_be_classified():

    state = make_waiting_state()

    state.add_utterance(
        "candidate",
        "One moment",
    )

    assert state.needs_judgment()

    state.mark_non_answer(
        turn=1,
        reason="thinking_request",
    )

    assert not state.needs_judgment()

    assert state.answered_count() == 0


def test_assessment_clears_thinking_state():

    state = make_waiting_state()

    state.add_utterance(
        "candidate",
        "Decorators wrap functions.",
    )

    state.mark_judged(1)

    assert state.thinking.question_number is None

    assert state.thinking.waiting_since is None

    assert not state.needs_judgment()

    # ==================================================
# SKIPPED QUESTION TESTS
# ==================================================

def make_skip_state():
    return InterviewState.from_job(
        interview_id="skip-test",
        job_id="job-1",
        resume_id="resume-1",
        skills={
            "Python": "must",
            "FastAPI": "should",
        },
    )


def test_skip_state_defaults():
    s = make_skip_state()

    assert s.skipped_questions == {}
    assert s.skipped_count() == 0
    assert s.resolved_count() == 0
    assert s.pending_count() == 0
    assert not s.current_question_pending()


def test_skip_current_question():
    s = make_skip_state()

    s.record_question(
        "Python", 1, "What is a decorator?"
    )

    s.start_thinking_time()

    u = s.add_utterance(
        "candidate", "Can we skip this question?"
    )

    result = s.skip_current_question(
        u.turn, u.text
    )

    assert result.question_number == 1
    assert result.skill == "Python"
    assert result.difficulty == 1
    assert result.reason == "candidate_requested_skip"
    assert s.skipped_count() == 1
    assert s.answered_count() == 0
    assert s.resolved_count() == 1
    assert s.pending_count() == 0
    assert s.question_count() == 1
    assert not s.current_question_pending()


def test_skip_does_not_create_score():
    s = make_skip_state()

    s.record_question(
        "Python", 1, "What is a decorator?"
    )

    u = s.add_utterance(
        "candidate", "Skip this question"
    )

    s.skip_current_question(u.turn, u.text)

    skill = s.skills["Python"]

    assert skill.status == "skipped"
    assert skill.level is None
    assert skill.evidence == []
    assert skill.questions_asked == 0
    assert skill.followups_used == 0
    assert skill.pending_mode is None


def test_skip_preserves_previous_assessment():
    s = make_skip_state()

    s.record_question(
        "Python", 1, "What is a decorator?"
    )

    answer = s.add_utterance(
        "candidate", "It wraps another function"
    )

    skill = s.skills["Python"]

    skill.level = "strong"
    skill.status = "probing"
    skill.questions_asked = 1
    skill.difficulty = 2
    skill.pending_mode = "harder"

    s.mark_judged(answer.turn)

    s.record_question(
        "Python",
        2,
        "Explain decorators with arguments",
        mode="harder",
    )

    u = s.add_utterance(
        "candidate", "Can we skip this question?"
    )

    s.skip_current_question(u.turn, u.text)

    assert skill.level == "strong"
    assert skill.status == "covered"
    assert skill.questions_asked == 1
    assert skill.pending_mode is None
    assert s.answered_count() == 1
    assert s.skipped_count() == 1
    assert s.resolved_count() == 2


def test_skip_without_active_question():
    s = make_skip_state()

    u = s.add_utterance(
        "candidate", "Skip this question"
    )

    with pytest.raises(ValueError):
        s.skip_current_question(u.turn, u.text)

    assert s.skipped_count() == 0


def test_duplicate_skip_rejected():
    s = make_skip_state()

    s.record_question(
        "Python", 1, "What is Python?"
    )

    u = s.add_utterance(
        "candidate", "Skip this question"
    )

    s.skip_current_question(u.turn, u.text)

    with pytest.raises(ValueError):
        s.skip_current_question(u.turn, u.text)

    assert s.skipped_count() == 1


def test_skip_after_assessment_rejected():
    s = make_skip_state()

    s.record_question(
        "Python", 1, "What is Python?"
    )

    answer = s.add_utterance(
        "candidate", "A programming language"
    )

    s.mark_judged(answer.turn)

    u = s.add_utterance(
        "candidate", "Skip this question"
    )

    with pytest.raises(ValueError):
        s.skip_current_question(u.turn, u.text)

    assert s.skipped_count() == 0


def test_skip_rejects_fabricated_quote():
    s = make_skip_state()

    s.record_question(
        "Python", 1, "What is Python?"
    )

    u = s.add_utterance(
        "candidate", "Python is dynamically typed"
    )

    with pytest.raises(ValueError):
        s.skip_current_question(
            u.turn, "Skip this question"
        )

    assert s.skipped_count() == 0
    assert s.non_answer_turns == {}


def test_skip_rejects_old_candidate_turn():
    s = make_skip_state()

    s.record_question(
        "Python", 1, "What is Python?"
    )

    old = s.add_utterance(
        "candidate", "Skip this question"
    )

    s.add_utterance(
        "candidate", "Actually, let me answer"
    )

    with pytest.raises(ValueError):
        s.skip_current_question(old.turn, old.text)

    assert s.skipped_count() == 0


def test_skip_clears_thinking_state():
    s = make_skip_state()

    s.record_question(
        "Python", 1, "What is Python?"
    )

    s.start_thinking_time(now=100.0)

    u = s.add_utterance(
        "candidate", "Skip this question"
    )

    s.skip_current_question(u.turn, u.text)

    assert s.thinking.waiting_since is None
    assert s.thinking.question_number is None
    assert s.thinking_action(now=200.0) == "none"


def test_skip_marks_candidate_message_as_non_answer():
    s = make_skip_state()

    s.record_question(
        "Python", 1, "What is Python?"
    )

    u = s.add_utterance(
        "candidate", "Skip this question"
    )

    s.skip_current_question(u.turn, u.text)

    assert s.non_answer_turns[u.turn] == "skip_request"
    assert not s.needs_judgment()
    assert s.last_judged_turn == 0

    with pytest.raises(ValueError):
        s.mark_judged(u.turn)


def test_cannot_restart_timer_for_skipped_question():
    s = make_skip_state()

    s.record_question(
        "Python", 1, "What is Python?"
    )

    u = s.add_utterance(
        "candidate", "Skip this question"
    )

    s.skip_current_question(u.turn, u.text)

    with pytest.raises(ValueError):
        s.start_thinking_time()

    with pytest.raises(ValueError):
        s.request_more_thinking_time()


def test_new_question_after_skip():
    s = make_skip_state()

    s.record_question(
        "Python", 1, "What is Python?"
    )

    u = s.add_utterance(
        "candidate", "Skip this question"
    )

    s.skip_current_question(u.turn, u.text)

    question = s.record_question(
        "FastAPI", 1, "What is FastAPI?"
    )

    assert question.number == 2
    assert s.question_count() == 2
    assert s.skipped_count() == 1
    assert s.pending_count() == 1
    assert s.current_question_pending()

    s.start_thinking_time(now=100.0)

    assert s.thinking.question_number == 2

    s.add_utterance(
        "candidate", "A Python web framework"
    )

    assert s.needs_judgment()


def test_skip_after_wrap_up_rejected():
    s = make_skip_state()

    s.record_question(
        "Python", 1, "What is Python?"
    )

    u = s.add_utterance(
        "candidate", "Skip this question"
    )

    s.phase = "wrap_up"

    with pytest.raises(ValueError):
        s.skip_current_question(u.turn, u.text)

    assert s.skipped_count() == 0


def test_skipped_question_serialization():
    s = make_skip_state()

    s.record_question(
        "Python", 1, "What is Python?"
    )

    u = s.add_utterance(
        "candidate", "Skip this question"
    )

    s.skip_current_question(u.turn, u.text)

    result = s.to_dict()

    assert result["question_count"] == 1
    assert result["answered_count"] == 0
    assert result["skipped_count"] == 1
    assert result["resolved_count"] == 1
    assert result["pending_count"] == 0
    assert result["non_answer_count"] == 1

    record = result["skipped_questions"][1]

    assert record["skill"] == "Python"
    assert record["question_number"] == 1
    assert record["quote"] == "Skip this question"
    assert result["skills"]["Python"]["level"] is None
    assert result["skills"]["Python"]["status"] == "skipped"