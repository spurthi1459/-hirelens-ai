"""Tests for interview report generation and persistence."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from api.services import report_service as service


@pytest.fixture
def interview_id():
    return uuid4()


@pytest.fixture
def payload(interview_id):

    return {
        "interview_id": str(interview_id),
        "job_id": str(uuid4()),
        "resume_id": str(uuid4()),
        "skills": {
            "Python": {
                "priority": "must",
                "evidence": [],
            },
        },
        "utterances": [],
        "question_history": [],
        "non_answer_turns": {},
        "skipped_questions": {},
        "elapsed_minutes": 1.5,
        "end_reason": "candidate_requested",
    }


@pytest.fixture
def database(monkeypatch, payload):

    db = MagicMock()

    interview = SimpleNamespace(
        id=service.UUID(
            payload["interview_id"]
        ),
        job_id=service.UUID(
            payload["job_id"]
        ),
        resume_id=service.UUID(
            payload["resume_id"]
        ),
        status="completed",
    )

    job = SimpleNamespace(
        title="AI Engineer",
    )

    def get_record(model, record_id):

        if model is service.Interview:
            return interview

        if model is service.Job:
            return job

        return None

    db.get.side_effect = get_record

    db.execute.return_value.scalar_one_or_none.return_value = (
        SimpleNamespace(
            transcript_data=payload,
        )
    )

    factory = MagicMock()

    factory.return_value.__enter__.return_value = db

    monkeypatch.setattr(
        service,
        "Session",
        factory,
    )

    monkeypatch.setattr(
        service,
        "get_engine",
        MagicMock(),
    )

    return db, interview, job


def test_load_report_input(
    interview_id,
    payload,
    database,
):

    result, title = service.load_report_input(
        interview_id
    )

    assert result == payload
    assert title == "AI Engineer"


def test_missing_interview(
    interview_id,
    database,
):

    db, _, _ = database

    db.get.side_effect = None
    db.get.return_value = None

    with pytest.raises(
        service.ReportInterviewNotFoundError
    ):

        service.load_report_input(
            interview_id
        )


@pytest.mark.parametrize(
    "status",
    ["created", "in_progress"],
)
def test_unfinished_interview(
    interview_id,
    database,
    status,
):

    _, interview, _ = database

    interview.status = status

    with pytest.raises(
        service.ReportNotReadyError
    ):

        service.load_report_input(
            interview_id
        )


@pytest.mark.parametrize(
    "status",
    ["completed", "cancelled", "failed"],
)
def test_terminal_interview(
    interview_id,
    database,
    status,
):

    _, interview, _ = database

    interview.status = status

    payload, title = service.load_report_input(
        interview_id
    )

    assert payload
    assert title == "AI Engineer"


def test_missing_transcript(
    interview_id,
    database,
):

    db, _, _ = database

    db.execute.return_value.scalar_one_or_none.return_value = None

    with pytest.raises(
        service.ReportNotReadyError
    ):

        service.load_report_input(
            interview_id
        )


def test_missing_job(
    interview_id,
    database,
):

    db, interview, _ = database

    db.get.side_effect = [
        interview,
        None,
    ]

    with pytest.raises(
        service.ReportNotReadyError
    ):

        service.load_report_input(
            interview_id
        )


@pytest.mark.parametrize(
    "field",
    [
        "interview_id",
        "job_id",
        "resume_id",
    ],
)
def test_transcript_id_mismatch(
    interview_id,
    payload,
    database,
    field,
):

    payload[field] = str(uuid4())

    with pytest.raises(
        service.ReportGenerationError
    ):

        service.load_report_input(
            interview_id
        )


@pytest.mark.asyncio
async def test_empty_interview_requires_no_llm(
    monkeypatch,
    payload,
):

    caller = MagicMock(
        side_effect=AssertionError(
            "Unexpected Gemini initialization."
        )
    )

    monkeypatch.setattr(
        service,
        "gemini_json_call",
        caller,
    )

    report = await service.generate_report_data(
        payload,
        "AI Engineer",
    )

    assert report["summary"]["overall_score"] is None

    assert (
        report["evaluation"]["status"]
        == "insufficient_evidence"
    )

    assert (
        report["interview"]["job_title"]
        == "AI Engineer"
    )

    caller.assert_not_called()


@pytest.mark.asyncio
async def test_failed_evaluation_not_cached(
    monkeypatch,
    payload,
):

    evaluator = AsyncMock(
        return_value=SimpleNamespace(
            status="failed",
        )
    )

    monkeypatch.setattr(
        service,
        "evaluate_transcript",
        evaluator,
    )

    with pytest.raises(
        service.ReportGenerationError
    ):

        await service.generate_report_data(
            payload,
            "AI Engineer",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status",
    ["completed", "partial"],
)
async def test_adaptive_followups(
    monkeypatch,
    payload,
    status,
):

    evaluation = SimpleNamespace(
        status=status,
    )

    monkeypatch.setattr(
        service,
        "evaluate_transcript",
        AsyncMock(
            return_value=evaluation
        ),
    )

    monkeypatch.setattr(
        service,
        "build_report",
        MagicMock(
            return_value={
                "follow_up_topics": [],
            }
        ),
    )

    followup = {
        "skill": "Python",
        "question": "What is a generator?",
    }

    generator = AsyncMock(
        return_value={
            "items": [followup],
            "status": "completed",
        }
    )

    monkeypatch.setattr(
        service,
        "generate_followups",
        generator,
    )

    result = await service.generate_report_data(
        payload,
        "AI Engineer",
    )

    assert result["follow_up_topics"] == [
        followup
    ]

    assert (
        result["followup_generation"]["status"]
        == "completed"
    )

    generator.assert_awaited_once()


@pytest.mark.asyncio
async def test_disable_ai_followups(
    monkeypatch,
    payload,
):

    monkeypatch.setattr(
        service,
        "evaluate_transcript",
        AsyncMock(
            return_value=SimpleNamespace(
                status="completed",
            )
        ),
    )

    monkeypatch.setattr(
        service,
        "build_report",
        MagicMock(
            return_value={
                "follow_up_topics": [],
            }
        ),
    )

    generator = AsyncMock()

    monkeypatch.setattr(
        service,
        "generate_followups",
        generator,
    )

    await service.generate_report_data(
        payload,
        "AI Engineer",
        enable_ai_followups=False,
    )

    generator.assert_not_called()


def test_get_report(interview_id):

    db = MagicMock()

    expected = SimpleNamespace(
        interview_id=interview_id,
        report_data={},
    )

    db.execute.return_value.scalar_one_or_none.return_value = (
        expected
    )

    assert service.get_report(
        db,
        interview_id,
    ) is expected


def test_get_missing_report(interview_id):

    db = MagicMock()

    db.execute.return_value.scalar_one_or_none.return_value = None

    assert service.get_report(
        db,
        interview_id,
    ) is None


def test_save_report(
    monkeypatch,
    interview_id,
    database,
):

    db, _, _ = database

    expected = SimpleNamespace(
        interview_id=interview_id,
        report_data={},
    )

    monkeypatch.setattr(
        service,
        "get_report",
        MagicMock(
            return_value=expected
        ),
    )

    payload = {
        "interview": {
            "interview_id": str(interview_id),
        },
    }

    result = service.save_report(
        interview_id,
        payload,
    )

    assert result is expected

    statement = db.execute.call_args.args[0]

    assert "ON CONFLICT" in str(statement)
    assert "DO NOTHING" in str(statement)


def test_invalid_report_id(interview_id):

    with pytest.raises(
        service.ReportGenerationError
    ):

        service.save_report(
            interview_id,
            {
                "interview": {
                    "interview_id": str(uuid4()),
                },
            },
        )


def test_invalid_report_json(interview_id):

    with pytest.raises(
        service.ReportGenerationError
    ):

        service.save_report(
            interview_id,
            {
                "interview": {
                    "interview_id": str(interview_id),
                },
                "score": float("nan"),
            },
        )


def test_existing_report_reused(
    monkeypatch,
    interview_id,
    database,
):

    expected = SimpleNamespace(
        interview_id=interview_id,
    )

    monkeypatch.setattr(
        service,
        "get_report",
        MagicMock(
            return_value=expected
        ),
    )

    generator = AsyncMock()

    monkeypatch.setattr(
        service,
        "generate_report_data",
        generator,
    )

    result = service.generate_and_save_report(
        interview_id
    )

    assert result is expected

    generator.assert_not_called()


def test_generate_and_save_new_report(
    monkeypatch,
    interview_id,
    payload,
    database,
):

    monkeypatch.setattr(
        service,
        "get_report",
        MagicMock(return_value=None),
    )

    monkeypatch.setattr(
        service,
        "load_report_input",
        MagicMock(
            return_value=(
                payload,
                "AI Engineer",
            )
        ),
    )

    report = {
        "interview": {
            "interview_id": str(interview_id),
        },
    }

    generator = AsyncMock(
        return_value=report
    )

    monkeypatch.setattr(
        service,
        "generate_report_data",
        generator,
    )

    expected = SimpleNamespace(
        report_data=report,
    )

    saver = MagicMock(
        return_value=expected
    )

    monkeypatch.setattr(
        service,
        "save_report",
        saver,
    )

    result = service.generate_and_save_report(
        interview_id
    )

    assert result is expected

    generator.assert_awaited_once_with(
        payload,
        "AI Engineer",
    )

    saver.assert_called_once_with(
        interview_id,
        report,
    )


def test_concurrent_generation_rejected(
    monkeypatch,
    interview_id,
    database,
):

    monkeypatch.setattr(
        service,
        "get_report",
        MagicMock(return_value=None),
    )

    lock = service._GENERATION_LOCKS[
        interview_id.int
        % len(service._GENERATION_LOCKS)
    ]

    lock.acquire()

    try:

        with pytest.raises(
            service.ReportGenerationInProgressError
        ):

            service.generate_and_save_report(
                interview_id
            )

    finally:
        lock.release()


def test_lock_released_after_failure(
    monkeypatch,
    interview_id,
    database,
):

    monkeypatch.setattr(
        service,
        "get_report",
        MagicMock(return_value=None),
    )

    monkeypatch.setattr(
        service,
        "load_report_input",
        MagicMock(
            side_effect=service.ReportNotReadyError(
                "Transcript unavailable."
            )
        ),
    )

    with pytest.raises(
        service.ReportNotReadyError
    ):

        service.generate_and_save_report(
            interview_id
        )

    lock = service._GENERATION_LOCKS[
        interview_id.int
        % len(service._GENERATION_LOCKS)
    ]

    assert lock.acquire(blocking=False)

    lock.release()


@pytest.fixture
def retry_environment(
    monkeypatch,
    interview_id,
    payload,
    database,
):
    from api.services.report_retry import ReportRetryGuard

    now = [1000.0]

    guard = ReportRetryGuard(
        clock=lambda: now[0]
    )

    monkeypatch.setattr(
        service,
        "report_retry_guard",
        guard,
    )

    getter = MagicMock(return_value=None)

    loader = MagicMock(
        return_value=(payload, "AI Engineer")
    )

    generator = AsyncMock(
        return_value={
            "interview": {
                "interview_id": str(interview_id),
            },
        }
    )

    saver = MagicMock(
        return_value=SimpleNamespace(
            interview_id=interview_id,
        )
    )

    monkeypatch.setattr(service, "get_report", getter)
    monkeypatch.setattr(service, "load_report_input", loader)
    monkeypatch.setattr(service, "generate_report_data", generator)
    monkeypatch.setattr(service, "save_report", saver)

    return SimpleNamespace(
        guard=guard,
        now=now,
        getter=getter,
        loader=loader,
        generator=generator,
        saver=saver,
    )


def test_report_failure_starts_retry_cooldown(
    interview_id,
    retry_environment,
):
    env = retry_environment

    env.generator.side_effect = service.ReportGenerationError(
        "Provider unavailable."
    )

    with pytest.raises(service.ReportGenerationError):
        service.generate_and_save_report(interview_id)

    with pytest.raises(service.ReportRetryLimitError) as exc:
        service.generate_and_save_report(interview_id)

    assert exc.value.retry_after == 30
    assert env.generator.await_count == 1

    env.saver.assert_not_called()


def test_unexpected_generation_failure_starts_cooldown(
    interview_id,
    retry_environment,
):
    env = retry_environment

    env.generator.side_effect = RuntimeError(
        "Unexpected provider failure."
    )

    with pytest.raises(service.ReportGenerationError):
        service.generate_and_save_report(interview_id)

    with pytest.raises(service.ReportRetryLimitError):
        service.generate_and_save_report(interview_id)

    assert env.generator.await_count == 1


def test_report_retry_allowed_after_cooldown(
    interview_id,
    retry_environment,
):
    env = retry_environment

    env.guard.record_failure(interview_id)
    env.now[0] += 30

    result = service.generate_and_save_report(interview_id)

    assert result is env.saver.return_value
    env.generator.assert_awaited_once()


def test_successful_report_clears_failure_history(
    interview_id,
    retry_environment,
):
    env = retry_environment

    env.guard.record_failure(interview_id)
    env.now[0] += 30

    service.generate_and_save_report(interview_id)

    assert interview_id not in env.guard._failures


def test_cached_report_bypasses_retry_restrictions(
    interview_id,
    retry_environment,
):
    env = retry_environment

    env.guard.record_failure(interview_id)

    existing = SimpleNamespace(
        interview_id=interview_id,
    )

    env.getter.return_value = existing

    result = service.generate_and_save_report(interview_id)

    assert result is existing

    env.generator.assert_not_called()
    env.saver.assert_not_called()


def test_missing_transcript_does_not_count_as_failure(
    interview_id,
    retry_environment,
):
    env = retry_environment

    env.loader.side_effect = service.ReportNotReadyError(
        "Transcript unavailable."
    )

    for _ in range(4):
        with pytest.raises(service.ReportNotReadyError):
            service.generate_and_save_report(interview_id)

    env.guard.check(interview_id)

    assert interview_id not in env.guard._failures

    env.generator.assert_not_called()


def test_three_generation_failures_block_provider_calls(
    interview_id,
    retry_environment,
):
    env = retry_environment

    env.generator.side_effect = service.ReportGenerationError(
        "Provider unavailable."
    )

    for _ in range(3):

        with pytest.raises(service.ReportGenerationError):
            service.generate_and_save_report(interview_id)

        env.now[0] += 30

    with pytest.raises(service.ReportRetryLimitError) as exc:
        service.generate_and_save_report(interview_id)

    assert exc.value.retry_after == 810
    assert env.generator.await_count == 3


def test_report_persistence_failure_starts_cooldown(
    interview_id,
    retry_environment,
):
    env = retry_environment

    env.saver.side_effect = RuntimeError(
        "Database unavailable."
    )

    with pytest.raises(service.ReportGenerationError):
        service.generate_and_save_report(interview_id)

    with pytest.raises(service.ReportRetryLimitError):
        service.generate_and_save_report(interview_id)

    assert env.generator.await_count == 1
    assert env.saver.call_count == 1


def test_report_generation_lock_released_when_retry_blocked(
    interview_id,
    retry_environment,
):
    env = retry_environment

    env.guard.record_failure(interview_id)

    with pytest.raises(service.ReportRetryLimitError):
        service.generate_and_save_report(interview_id)

    lock = service._GENERATION_LOCKS[
        interview_id.int % len(service._GENERATION_LOCKS)
    ]

    assert lock.acquire(blocking=False)

    lock.release()
