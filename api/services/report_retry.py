"""Bounded retry protection for report generation."""

import math
import time

from collections import deque
from threading import Lock
from typing import Callable
from uuid import UUID


class ReportRetryLimitError(RuntimeError):

    def __init__(self, retry_after: int):

        self.retry_after = max(1, retry_after)

        super().__init__(
            "Report generation is temporarily unavailable. "
            f"Please retry after {self.retry_after} seconds."
        )


class ReportRetryGuard:

    def __init__(
        self,
        *,
        cooldown_seconds: int = 30,
        window_seconds: int = 900,
        max_failures: int = 3,
        max_interviews: int = 10000,
        clock: Callable[[], float] = time.monotonic,
    ):

        if min(
            cooldown_seconds,
            window_seconds,
            max_failures,
            max_interviews,
        ) <= 0:
            raise ValueError(
                "Retry settings must be positive."
            )

        if cooldown_seconds > window_seconds:
            raise ValueError(
                "Cooldown cannot exceed the failure window."
            )

        self.cooldown_seconds = cooldown_seconds
        self.window_seconds = window_seconds
        self.max_failures = max_failures
        self.max_interviews = max_interviews

        self._clock = clock
        self._lock = Lock()

        self._failures: dict[
            UUID, deque[float]
        ] = {}

    def _prune(
        self,
        interview_id: UUID,
        now: float,
    ) -> deque[float] | None:

        failures = self._failures.get(interview_id)

        if failures is None:
            return None

        cutoff = now - self.window_seconds

        while failures and failures[0] <= cutoff:
            failures.popleft()

        if not failures:
            del self._failures[interview_id]
            return None

        return failures

    def check(self, interview_id: UUID) -> None:

        with self._lock:

            now = self._clock()

            failures = self._prune(
                interview_id,
                now,
            )

            if failures is None:

                if len(self._failures) >= self.max_interviews:

                    for key in list(self._failures):
                        self._prune(key, now)

                if len(self._failures) >= self.max_interviews:
                    raise ReportRetryLimitError(
                        self.window_seconds
                    )

                return

            blocked_until = (
                failures[-1]
                + self.cooldown_seconds
            )

            if len(failures) >= self.max_failures:

                blocked_until = max(
                    blocked_until,
                    failures[0] + self.window_seconds,
                )

            if now < blocked_until:

                raise ReportRetryLimitError(
                    math.ceil(blocked_until - now)
                )

    def record_failure(
        self,
        interview_id: UUID,
    ) -> None:

        with self._lock:

            now = self._clock()

            failures = self._prune(
                interview_id,
                now,
            )

            if failures is None:

                if len(self._failures) >= self.max_interviews:

                    for key in list(self._failures):
                        self._prune(key, now)

                if len(self._failures) >= self.max_interviews:
                    return

                failures = deque(
                    maxlen=self.max_failures
                )

                self._failures[interview_id] = failures

            failures.append(now)

    def clear(self, interview_id: UUID) -> None:

        with self._lock:
            self._failures.pop(
                interview_id,
                None,
            )


report_retry_guard = ReportRetryGuard()
