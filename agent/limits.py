"""Independent interview limits for owner and demo sessions."""

import math
import os

from dataclasses import dataclass
from uuid import UUID


@dataclass(frozen=True)
class InterviewLimits:

    max_minutes: float = 15.0
    max_questions: int = 12
    warning_minutes: float = 14.0

    def __post_init__(self):

        if (
            isinstance(self.max_minutes, bool)
            or not isinstance(self.max_minutes, (int, float))
            or not math.isfinite(self.max_minutes)
            or self.max_minutes <= 0
        ):
            raise ValueError("Invalid interview duration.")

        if (
            type(self.max_questions) is not int
            or not 1 <= self.max_questions <= 12
        ):
            raise ValueError("Invalid question limit.")

        if (
            isinstance(self.warning_minutes, bool)
            or not isinstance(self.warning_minutes, (int, float))
            or not math.isfinite(self.warning_minutes)
            or not 0 <= self.warning_minutes < self.max_minutes
        ):
            raise ValueError("Invalid warning time.")


OWNER_LIMITS = InterviewLimits()

DEMO_LIMITS = InterviewLimits(
    max_minutes=5.0,
    max_questions=6,
    warning_minutes=4.0,
)


def limits_for_owner(owner_id: UUID) -> InterviewLimits:
    """Resolve limits using trusted database ownership."""

    from api.auth import OWNER_ID

    if not isinstance(owner_id, UUID):
        raise ValueError("Invalid interview owner.")

    if owner_id == OWNER_ID:
        return OWNER_LIMITS

    try:

        minutes = float(
            os.getenv("DEMO_MAX_MINUTES", "5")
        )

        questions = int(
            os.getenv("DEMO_MAX_QUESTIONS", "6")
        )

    except (ValueError, TypeError) as exc:

        raise ValueError(
            "Invalid demo interview configuration."
        ) from exc

    if not (
        1 <= minutes <= 5
        and 1 <= questions <= 6
    ):

        raise ValueError(
            "Demo limits exceed the permitted budget."
        )

    return InterviewLimits(
        max_minutes=minutes,
        max_questions=questions,
        warning_minutes=minutes - 1,
    )
