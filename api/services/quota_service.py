"""Database-backed global demo interview quota."""

import os

from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from api.auth import OWNER_ID
from api.models import Interview


DEFAULT_DAILY_LIMIT = 10

DEMO_QUOTA_LOCK_ID = 728194601


class DemoQuotaExceededError(RuntimeError):

    def __init__(self, retry_after: int):

        super().__init__(
            "The daily demo interview limit has been reached. "
            "Please try again tomorrow."
        )

        self.retry_after = retry_after


class QuotaConfigurationError(RuntimeError):
    pass


def get_daily_limit() -> int:

    raw = os.getenv(
        "DEMO_DAILY_LIMIT",
        str(DEFAULT_DAILY_LIMIT),
    )

    try:
        limit = int(raw)

    except ValueError as exc:

        raise QuotaConfigurationError(
            "Invalid demo quota configuration."
        ) from exc

    if not 1 <= limit <= 1000:

        raise QuotaConfigurationError(
            "Invalid demo quota configuration."
        )

    return limit


def utc_day_bounds(
    now: datetime,
) -> tuple[datetime, datetime]:

    if now.tzinfo is None:

        raise ValueError(
            "Timezone-aware datetime required."
        )

    now = now.astimezone(timezone.utc)

    start = now.replace(
        hour=0,
        minute=0,
        second=0,
        microsecond=0,
    )

    return start, start + timedelta(days=1)


def enforce_demo_quota(db: Session) -> datetime:
    """Reserve creation capacity inside the current transaction.

    The transaction lock remains held until the caller
    commits or rolls back the interview creation.
    """

    limit = get_daily_limit()

    db.execute(
        text(
            "SELECT pg_advisory_xact_lock(:lock_id)"
        ),
        {"lock_id": DEMO_QUOTA_LOCK_ID},
    )

    # Read the database clock after acquiring the lock.
    now = db.scalar(
        select(func.clock_timestamp())
    )

    if not isinstance(now, datetime) or now.tzinfo is None:

        raise QuotaConfigurationError(
            "Database clock unavailable."
        )

    start, end = utc_day_bounds(now)

    statement = (
        select(func.count(Interview.id))
        .where(
            Interview.owner_id != OWNER_ID,
            Interview.created_at >= start,
            Interview.created_at < end,
        )
    )

    count = db.scalar(statement)

    if not isinstance(count, int):

        raise QuotaConfigurationError(
            "Demo quota count unavailable."
        )

    if count >= limit:

        retry_after = max(
            1,
            int((end - now).total_seconds()) + 1,
        )

        raise DemoQuotaExceededError(
            retry_after=retry_after,
        )

    return now
