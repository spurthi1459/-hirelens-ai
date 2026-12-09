
import asyncio
from unittest.mock import Mock

import pytest

from api import main


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "value",
    ["false", "", "0"],
)
async def test_recovery_disabled(monkeypatch, value):

    monkeypatch.setenv(
        "SESSION_RECOVERY_ENABLED",
        value,
    )

    recover = Mock()

    monkeypatch.setattr(
        main,
        "run_recovery",
        recover,
    )

    async with main.lifespan(main.app):
        await asyncio.sleep(0)

    recover.assert_not_called()


@pytest.mark.asyncio
async def test_recovery_enabled(monkeypatch):

    monkeypatch.setenv(
        "SESSION_RECOVERY_ENABLED",
        "true",
    )

    started = asyncio.Event()
    stopped = asyncio.Event()

    async def loop():

        started.set()

        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    monkeypatch.setattr(
        main,
        "recovery_loop",
        loop,
    )

    async with main.lifespan(main.app):

        await asyncio.wait_for(
            started.wait(),
            timeout=2,
        )

        assert not stopped.is_set()

    assert stopped.is_set()


@pytest.mark.asyncio
async def test_recovery_loop_repeats(monkeypatch):

    calls = []

    async def run_in_thread(function):

        calls.append(function)

        if len(calls) == 2:
            raise asyncio.CancelledError()

    monkeypatch.setattr(
        main.asyncio,
        "to_thread",
        run_in_thread,
    )

    monkeypatch.setattr(
        main,
        "RECOVERY_INTERVAL_SECONDS",
        0,
    )

    with pytest.raises(asyncio.CancelledError):
        await main.recovery_loop()

    assert calls == [
        main.run_recovery,
        main.run_recovery,
    ]


@pytest.mark.asyncio
async def test_recovery_loop_survives_database_error(
    monkeypatch,
):

    calls = []

    async def run_in_thread(function):

        calls.append(function)

        if len(calls) == 1:
            raise RuntimeError("Database unavailable")

        raise asyncio.CancelledError()

    monkeypatch.setattr(
        main.asyncio,
        "to_thread",
        run_in_thread,
    )

    monkeypatch.setattr(
        main,
        "RECOVERY_INTERVAL_SECONDS",
        0,
    )

    with pytest.raises(asyncio.CancelledError):
        await main.recovery_loop()

    assert len(calls) == 2
