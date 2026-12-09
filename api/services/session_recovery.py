
"""Conservative recovery of expired interview sessions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import update
from sqlalchemy.orm import Session

from api.models import Interview


CREATED_TIMEOUT_MINUTES = 60
ACTIVE_TIMEOUT_MINUTES = 60


@dataclass(frozen=True)
class RecoveryResult:

    expired_created: int = 0
    expired_active: int = 0

    @property
    def total(self) -> int:
        return self.expired_created + self.expired_active


def recover_stale_sessions(
    db: Session,
    *,
    now: datetime | None = None,
    created_timeout_minutes: int = CREATED_TIMEOUT_MINUTES,
    active_timeout_minutes: int = ACTIVE_TIMEOUT_MINUTES,
) -> RecoveryResult:
    """Expire abandoned sessions using conditional updates.

    The caller owns the database transaction.

    Terminal interviews are never modified.
    Unknown interview durations remain unknown.
    """

    for timeout in (
        created_timeout_minutes,
        active_timeout_minutes,
    ):
        if type(timeout) is not int or timeout < 60:
            raise ValueError(
                "Recovery timeout must be at least 60 minutes."
            )

    if now is None:
        now = datetime.now(timezone.utc)

    if not isinstance(now, datetime):
        raise ValueError("Recovery time must be a datetime.")

    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("Recovery time must be timezone-aware.")

    now = now.astimezone(timezone.utc)

    created_cutoff = now - timedelta(
        minutes=created_timeout_minutes
    )

    active_cutoff = now - timedelta(
        minutes=active_timeout_minutes
    )

    created_statement = (
        update(Interview)
        .where(
            Interview.status == "created",
            Interview.created_at <= created_cutoff,
            Interview.started_at.is_(None),
            Interview.ended_at.is_(None),
        )
        .values(
            status="failed",
            end_reason="session_not_started",
            ended_at=now,
            duration_seconds=0.0,
        )
        .returning(Interview.id)
        .execution_options(synchronize_session=False)
    )

    expired_created = len(
        db.execute(
            created_statement
        ).scalars().all()
    )

    active_statement = (
        update(Interview)
        .where(
            Interview.status == "in_progress",
            Interview.started_at.is_not(None),
            Interview.started_at <= active_cutoff,
            Interview.ended_at.is_(None),
        )
        .values(
            status="failed",
            end_reason="stale_session",
            ended_at=now,
        )
        .returning(Interview.id)
        .execution_options(synchronize_session=False)
    )

    expired_active = len(
        db.execute(
            active_statement
        ).scalars().all()
    )

    return RecoveryResult(
        expired_created=expired_created,
        expired_active=expired_active,
    )
