from uuid import uuid4

import pytest

from api.services.report_retry import (
    ReportRetryGuard,
    ReportRetryLimitError,
)


@pytest.fixture
def guard():
    now = [1000.0]
    return ReportRetryGuard(clock=lambda: now[0]), now


def test_initial_attempt_allowed(guard):
    service, _ = guard
    service.check(uuid4())


def test_failure_starts_cooldown(guard):
    service, _ = guard
    key = uuid4()
    service.record_failure(key)

    with pytest.raises(ReportRetryLimitError) as exc:
        service.check(key)

    assert exc.value.retry_after == 30


def test_retry_after_cooldown(guard):
    service, now = guard
    key = uuid4()
    service.record_failure(key)
    now[0] += 30
    service.check(key)


def test_remaining_cooldown(guard):
    service, now = guard
    key = uuid4()
    service.record_failure(key)
    now[0] += 10

    with pytest.raises(ReportRetryLimitError) as exc:
        service.check(key)

    assert exc.value.retry_after == 20


def test_three_failures_trigger_long_block(guard):
    service, now = guard
    key = uuid4()

    for _ in range(3):
        service.check(key)
        service.record_failure(key)
        now[0] += 30

    with pytest.raises(ReportRetryLimitError) as exc:
        service.check(key)

    assert exc.value.retry_after == 810


def test_failure_window_expiration(guard):
    service, now = guard
    key = uuid4()

    for _ in range(3):
        service.check(key)
        service.record_failure(key)
        now[0] += 30

    now[0] = 1900.0
    service.check(key)


def test_success_clears_failures(guard):
    service, _ = guard
    key = uuid4()
    service.record_failure(key)
    service.clear(key)
    service.check(key)

    assert key not in service._failures


def test_independent_interviews(guard):
    service, _ = guard
    first = uuid4()
    second = uuid4()

    service.record_failure(first)
    service.check(second)

    with pytest.raises(ReportRetryLimitError):
        service.check(first)


def test_blocked_request_does_not_extend_cooldown(guard):
    service, now = guard
    key = uuid4()
    service.record_failure(key)
    now[0] += 15

    with pytest.raises(ReportRetryLimitError):
        service.check(key)

    now[0] += 15
    service.check(key)


def test_bounded_storage():
    service = ReportRetryGuard(max_interviews=2)
    service.record_failure(uuid4())
    service.record_failure(uuid4())

    with pytest.raises(ReportRetryLimitError):
        service.check(uuid4())

    service.record_failure(uuid4())

    assert len(service._failures) == 2


def test_expired_storage_reclaimed():
    now = [1000.0]
    service = ReportRetryGuard(
        max_interviews=1,
        clock=lambda: now[0],
    )

    first = uuid4()
    second = uuid4()

    service.record_failure(first)
    now[0] += 900

    service.check(second)
    service.record_failure(second)

    assert first not in service._failures
    assert second in service._failures


@pytest.mark.parametrize(
    "settings",
    [
        {"cooldown_seconds": 0},
        {"window_seconds": 0},
        {"max_failures": 0},
        {"max_interviews": 0},
        {"cooldown_seconds": 100, "window_seconds": 60},
    ],
)
def test_invalid_settings(settings):
    with pytest.raises(ValueError):
        ReportRetryGuard(**settings)
