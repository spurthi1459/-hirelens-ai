"""Per-session interview budget tests."""

from uuid import uuid4

import pytest

from agent import policy

from agent.limits import (
    InterviewLimits,
    OWNER_LIMITS,
    DEMO_LIMITS,
    limits_for_owner,
)

from agent.state import InterviewState
from api.auth import OWNER_ID


@pytest.fixture(autouse=True)
def configure_demo(monkeypatch):

    monkeypatch.setenv("DEMO_MAX_MINUTES", "5")
    monkeypatch.setenv("DEMO_MAX_QUESTIONS", "6")


def make_state(limits=None):

    state = InterviewState.from_job(
        interview_id=str(uuid4()),
        job_id=str(uuid4()),
        resume_id=str(uuid4()),
        skills={"Python": "must"},
        limits=limits,
    )

    state.started_at = 1000.0

    return state


def test_owner_limits():

    assert limits_for_owner(OWNER_ID) == OWNER_LIMITS

    assert OWNER_LIMITS.max_minutes == 15
    assert OWNER_LIMITS.max_questions == 12
    assert OWNER_LIMITS.warning_minutes == 14


def test_demo_limits():

    assert limits_for_owner(uuid4()) == DEMO_LIMITS

    assert DEMO_LIMITS.max_minutes == 5
    assert DEMO_LIMITS.max_questions == 6
    assert DEMO_LIMITS.warning_minutes == 4


def test_independent_session_budgets():

    demo = make_state(DEMO_LIMITS)
    owner = make_state(OWNER_LIMITS)

    assert policy.questions_remaining(demo) == 6
    assert policy.questions_remaining(owner) == 12

    now = 1000 + 240

    assert policy.minutes_remaining(demo, now) == 1
    assert policy.minutes_remaining(owner, now) == 11


def test_demo_time_limit():

    state = make_state(DEMO_LIMITS)

    assert policy.cap_hit(
        state, 1000 + 299
    ) is None

    assert policy.cap_hit(
        state, 1000 + 300
    ) == "time_cap"


def test_owner_not_affected_by_demo_time_limit():

    state = make_state(OWNER_LIMITS)

    assert policy.cap_hit(
        state, 1000 + 300
    ) is None

    assert policy.cap_hit(
        state, 1000 + 900
    ) == "time_cap"


def test_demo_warning():

    state = make_state(DEMO_LIMITS)

    assert not policy.warning_due(
        state, 1000 + 239
    )

    assert policy.warning_due(
        state, 1000 + 240
    )

    assert not policy.warning_due(
        state, 1000 + 300
    )


def test_owner_warning():

    state = make_state(OWNER_LIMITS)

    assert not policy.warning_due(
        state, 1000 + 240
    )

    assert policy.warning_due(
        state, 1000 + 840
    )


def test_independent_question_limits():

    demo = make_state(DEMO_LIMITS)
    owner = make_state(OWNER_LIMITS)

    for state in (demo, owner):

        for number in range(6):

            state.record_question(
                skill="Python",
                difficulty=1,
                text=f"Question {number + 1}?",
            )

    assert policy.cap_hit(
        demo, 1001
    ) == "turn_cap"

    assert policy.cap_hit(
        owner, 1001
    ) is None

    assert policy.questions_remaining(demo) == 0
    assert policy.questions_remaining(owner) == 6


def test_explicit_limits_ignore_global_changes(
    monkeypatch,
):

    monkeypatch.setattr(
        policy, "MAX_MINUTES", 1.0
    )

    monkeypatch.setattr(
        policy, "MAX_QUESTIONS", 2
    )

    demo = make_state(DEMO_LIMITS)
    owner = make_state(OWNER_LIMITS)

    assert demo.max_minutes == 5
    assert demo.max_questions == 6

    assert owner.max_minutes == 15
    assert owner.max_questions == 12


def test_legacy_development_timer(monkeypatch):

    monkeypatch.setattr(
        policy, "MAX_MINUTES", 0.5
    )

    monkeypatch.setattr(
        policy, "WARNING_MINUTES", 0.25
    )

    state = make_state()

    assert state.max_minutes == 0.5
    assert state.warning_minutes == 0.25

    assert policy.cap_hit(
        state, 1030
    ) == "time_cap"


@pytest.mark.parametrize(
    "minutes,questions",
    [
        ("6", "6"),
        ("5", "7"),
        ("0", "6"),
        ("5", "0"),
        ("abc", "6"),
        ("nan", "6"),
        ("inf", "6"),
        ("5", "abc"),
    ],
)
def test_invalid_demo_configuration(
    monkeypatch,
    minutes,
    questions,
):

    monkeypatch.setenv(
        "DEMO_MAX_MINUTES", minutes
    )

    monkeypatch.setenv(
        "DEMO_MAX_QUESTIONS", questions
    )

    with pytest.raises(ValueError):
        limits_for_owner(uuid4())


def test_reduced_demo_budget(monkeypatch):

    monkeypatch.setenv(
        "DEMO_MAX_MINUTES", "3"
    )

    monkeypatch.setenv(
        "DEMO_MAX_QUESTIONS", "4"
    )

    limits = limits_for_owner(uuid4())

    assert limits.max_minutes == 3
    assert limits.max_questions == 4
    assert limits.warning_minutes == 2


def test_invalid_owner_rejected():

    with pytest.raises(ValueError):
        limits_for_owner(None)


def test_limits_serialized():

    state = make_state(DEMO_LIMITS)

    assert state.to_dict()["limits"] == {
        "max_minutes": 5.0,
        "max_questions": 6,
        "warning_minutes": 4.0,
    }
