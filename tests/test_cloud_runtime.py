
"""Tests for cloud interview runtime."""

import json

from types import SimpleNamespace
from unittest.mock import MagicMock

from uuid import uuid4

import pytest

from agent import cloud_runtime as runtime

from agent.database_session import (
    InterviewSessionError,
)


def test_valid_dispatch_metadata():

    interview_id = uuid4()

    result = runtime.parse_dispatch_metadata(
        json.dumps(
            {
                "interview_id": str(interview_id),
            }
        ),
        f"hirelens-{interview_id.hex}",
    )

    assert result == interview_id


@pytest.mark.parametrize(
    "metadata",
    [
        "",
        "invalid",
        "[]",
        "{}",
        '{"interview_id":"invalid"}',
        '{"interview_id":null}',
        None,
    ],
)
def test_invalid_dispatch_metadata(metadata):

    with pytest.raises(InterviewSessionError):

        runtime.parse_dispatch_metadata(
            metadata,
            "invalid-room",
        )


def test_dispatch_wrong_room():

    with pytest.raises(
        InterviewSessionError,
        match="room does not match",
    ):

        runtime.parse_dispatch_metadata(
            json.dumps(
                {
                    "interview_id": str(uuid4()),
                }
            ),
            "wrong-room",
        )


@pytest.fixture
def cloud_session(monkeypatch):

    interview_id = uuid4()

    session = runtime.CloudInterviewRuntime(
        interview_id,
        f"hirelens-{interview_id.hex}",
    )

    data = MagicMock()

    interviewer = SimpleNamespace(
        finished=MagicMock(),
        end_reason="completed",
    )

    interviewer.finished.is_set.return_value = True

    state = MagicMock()

    claim = MagicMock(return_value=data)

    build = MagicMock(
        return_value=(interviewer, state)
    )

    finish = MagicMock(return_value=True)

    monkeypatch.setattr(
        runtime,
        "claim_interview",
        claim,
    )

    monkeypatch.setattr(
        runtime,
        "build_cloud_interviewer",
        build,
    )

    monkeypatch.setattr(
        runtime,
        "finish_interview",
        finish,
    )

    return SimpleNamespace(
        session=session,
        interviewer=interviewer,
        state=state,
        claim=claim,
        build=build,
        finish=finish,
    )


@pytest.mark.asyncio
async def test_initialize(cloud_session):

    interviewer, state = (
        await cloud_session.session.initialize()
    )

    assert cloud_session.session.claimed

    assert interviewer is cloud_session.interviewer
    assert state is cloud_session.state

    cloud_session.claim.assert_called_once()
    cloud_session.build.assert_called_once()


@pytest.mark.asyncio
async def test_duplicate_initialize(cloud_session):

    await cloud_session.session.initialize()

    with pytest.raises(InterviewSessionError):
        await cloud_session.session.initialize()

    cloud_session.claim.assert_called_once()


@pytest.mark.asyncio
async def test_claim_failure(cloud_session):

    cloud_session.claim.side_effect = (
        InterviewSessionError("Already claimed")
    )

    with pytest.raises(InterviewSessionError):
        await cloud_session.session.initialize()

    assert not cloud_session.session.claimed

    cloud_session.build.assert_not_called()
    cloud_session.finish.assert_not_called()


@pytest.mark.asyncio
async def test_build_failure(cloud_session):

    cloud_session.build.side_effect = (
        RuntimeError("Index initialization failed")
    )

    with pytest.raises(RuntimeError):
        await cloud_session.session.initialize()

    cloud_session.finish.assert_called_once()

    kwargs = cloud_session.finish.call_args.kwargs

    assert kwargs["status"] == "failed"

    assert (
        kwargs["end_reason"]
        == "initialization_failed"
    )


@pytest.mark.asyncio
async def test_completed_interview(cloud_session):

    await cloud_session.session.initialize()

    result = await cloud_session.session.finalize(
        duration_seconds=120,
    )

    assert result is True

    kwargs = cloud_session.finish.call_args.kwargs

    assert kwargs["status"] == "completed"
    assert kwargs["duration_seconds"] == 120


@pytest.mark.asyncio
async def test_candidate_withdrawal(cloud_session):

    await cloud_session.session.initialize()

    cloud_session.interviewer.end_reason = (
        "candidate_requested"
    )

    await cloud_session.session.finalize(
        duration_seconds=40,
    )

    kwargs = cloud_session.finish.call_args.kwargs

    assert kwargs["status"] == "cancelled"


@pytest.mark.asyncio
async def test_unexpected_shutdown(cloud_session):

    await cloud_session.session.initialize()

    cloud_session.interviewer.finished.is_set.return_value = (
        False
    )

    cloud_session.interviewer.end_reason = None

    await cloud_session.session.finalize(
        duration_seconds=30,
    )

    kwargs = cloud_session.finish.call_args.kwargs

    assert kwargs["status"] == "failed"

    assert (
        kwargs["end_reason"]
        == "session_shutdown"
    )


@pytest.mark.asyncio
async def test_duplicate_finalization(cloud_session):

    await cloud_session.session.initialize()

    first = await cloud_session.session.finalize(
        duration_seconds=10,
    )

    second = await cloud_session.session.finalize(
        duration_seconds=10,
    )

    assert first is True
    assert second is False

    cloud_session.finish.assert_called_once()


@pytest.mark.asyncio
async def test_unclaimed_finalization(cloud_session):

    result = await cloud_session.session.finalize()

    assert result is False

    cloud_session.finish.assert_not_called()


@pytest.mark.asyncio
async def test_finalization_retry(cloud_session):

    await cloud_session.session.initialize()

    cloud_session.finish.side_effect = [
        RuntimeError("Database unavailable"),
        True,
    ]

    with pytest.raises(RuntimeError):
        await cloud_session.session.finalize(
            duration_seconds=10,
        )

    assert not cloud_session.session.finalized

    result = await cloud_session.session.finalize(
        duration_seconds=10,
    )

    assert result is True
    assert cloud_session.session.finalized
