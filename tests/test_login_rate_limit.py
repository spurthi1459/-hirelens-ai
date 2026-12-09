from concurrent.futures import ThreadPoolExecutor

import pytest

from api.services.login_rate_limit import (
    LoginRateLimiter,
    LoginRateLimitExceeded,
)


@pytest.fixture
def limiter():

    now = [1000.0]

    instance = LoginRateLimiter(
        max_attempts=3,
        window_seconds=60,
        max_clients=2,
        clock=lambda: now[0],
    )

    return instance, now


def test_allowed_attempts(limiter):

    service, _ = limiter

    for _ in range(3):
        service.check("client-a")


def test_exceeded_attempts(limiter):

    service, _ = limiter

    for _ in range(3):
        service.check("client-a")

    with pytest.raises(
        LoginRateLimitExceeded
    ) as exc:
        service.check("client-a")

    assert exc.value.retry_after == 60


def test_independent_clients(limiter):

    service, _ = limiter

    for _ in range(3):
        service.check("client-a")

    service.check("client-b")


def test_window_expiration(limiter):

    service, now = limiter

    for _ in range(3):
        service.check("client-a")

    now[0] += 60

    service.check("client-a")


def test_retry_after(limiter):

    service, now = limiter

    for _ in range(3):
        service.check("client-a")

    now[0] += 20

    with pytest.raises(
        LoginRateLimitExceeded
    ) as exc:
        service.check("client-a")

    assert exc.value.retry_after == 40


def test_blocked_attempt_does_not_extend_window(
    limiter,
):

    service, now = limiter

    for _ in range(3):
        service.check("client-a")

    now[0] += 30

    with pytest.raises(LoginRateLimitExceeded):
        service.check("client-a")

    now[0] += 30

    service.check("client-a")


def test_bounded_clients(limiter):

    service, _ = limiter

    service.check("client-a")
    service.check("client-b")

    with pytest.raises(LoginRateLimitExceeded):
        service.check("client-c")

    assert len(service._attempts) == 2


def test_expired_clients_are_removed(limiter):

    service, now = limiter

    service.check("client-a")
    service.check("client-b")

    now[0] += 60

    service.check("client-c")

    assert "client-a" not in service._attempts
    assert "client-b" not in service._attempts


def test_rolling_window(limiter):

    service, now = limiter

    service.check("client-a")

    now[0] += 10

    service.check("client-a")
    service.check("client-a")

    now[0] += 50

    service.check("client-a")

    with pytest.raises(
        LoginRateLimitExceeded
    ) as exc:
        service.check("client-a")

    assert exc.value.retry_after == 10


def test_concurrent_attempts(limiter):

    service, _ = limiter

    def attempt(_):

        try:
            service.check("client-a")
            return True

        except LoginRateLimitExceeded:
            return False

    with ThreadPoolExecutor(
        max_workers=8
    ) as executor:

        results = list(
            executor.map(attempt, range(20))
        )

    assert sum(results) == 3


@pytest.mark.parametrize(
    "setting",
    [
        {"max_attempts": 0},
        {"window_seconds": 0},
        {"max_clients": 0},
    ],
)
def test_invalid_configuration(setting):

    with pytest.raises(ValueError):
        LoginRateLimiter(**setting)
