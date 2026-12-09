"""Bounded, thread-safe login rate limiting."""

import math
import time

from collections import deque
from threading import Lock
from typing import Callable


class LoginRateLimitExceeded(RuntimeError):

    def __init__(self, retry_after: int):
        super().__init__(
            "Too many login attempts. Please try again later."
        )
        self.retry_after = retry_after


class LoginRateLimiter:

    def __init__(
        self,
        *,
        max_attempts: int = 10,
        window_seconds: int = 300,
        max_clients: int = 10000,
        clock: Callable[[], float] = time.monotonic,
    ):
        if min(
            max_attempts,
            window_seconds,
            max_clients,
        ) <= 0:
            raise ValueError(
                "Rate limit settings must be positive."
            )

        self.max_attempts = max_attempts
        self.window_seconds = window_seconds
        self.max_clients = max_clients

        self._clock = clock
        self._lock = Lock()
        self._attempts: dict[str, deque[float]] = {}

    def check(self, client_key: str) -> None:

        with self._lock:

            now = self._clock()
            cutoff = now - self.window_seconds

            attempts = self._attempts.get(client_key)

            if attempts is None:

                if len(self._attempts) >= self.max_clients:

                    expired = [
                        key
                        for key, timestamps
                        in self._attempts.items()
                        if not timestamps
                        or timestamps[-1] <= cutoff
                    ]

                    for key in expired:
                        del self._attempts[key]

                if len(self._attempts) >= self.max_clients:
                    raise LoginRateLimitExceeded(
                        self.window_seconds
                    )

                attempts = deque()
                self._attempts[client_key] = attempts

            while attempts and attempts[0] <= cutoff:
                attempts.popleft()

            if len(attempts) >= self.max_attempts:

                retry_after = max(
                    1,
                    math.ceil(
                        attempts[0]
                        + self.window_seconds
                        - now
                    ),
                )

                raise LoginRateLimitExceeded(
                    retry_after
                )

            attempts.append(now)


login_rate_limiter = LoginRateLimiter()
