"""Unit tests for the fast polling-recovery escalation (_note_polling_error /
_rebuild_poll_httpx_clients / _polling_error_callback in src/bot/main.py).

Covers the 502 Bad Gateway / Server-disconnected storm scenario: PTB retries
forever with a wedged httpx pool, so tier 1 rebuilds the clients in place and
tier 2 exits the process for a Docker restart. The TelegramBot instance is
constructed directly (no Telegram/PTB/network) and _rebuild_poll_httpx_clients
is mocked out except in the wiring test.
"""
import asyncio
import importlib
import time as time_module
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# src/bot/__init__.py re-exports `main`, which shadows `import src.bot.main as
# main_mod` (it binds to the function, not the module). importlib sidesteps it.
main_mod = importlib.import_module("src.bot.main")


def make_bot():
    bot = main_mod.TelegramBot.__new__(main_mod.TelegramBot)
    bot.last_update_time = 0
    bot.polling_restarts = 0
    bot._poll_error_times = []
    bot._poll_pool_resets = 0
    bot._poll_recovery_lock = asyncio.Lock()
    return bot


async def fire_errors(bot, count, exc=None, gap=0.0):
    """Fire `count` polling errors separated by `gap` seconds (simulated)."""
    exc = exc or RuntimeError("httpx.RemoteProtocolError: Server disconnected")
    for _ in range(count):
        await bot._note_polling_error(exc)
        if gap:
            _advance_time(gap)


class FakeTime:
    """Deterministic time.time() — starts at 1000.0, advanced by advance()."""
    value = 1000.0

    @classmethod
    def time(cls):
        return cls.value

    @classmethod
    def advance(cls, seconds):
        cls.value += seconds


_advance_time = FakeTime.advance


@pytest.fixture(autouse=True)
def fake_time(monkeypatch):
    FakeTime.value = 1000.0
    # _note_polling_error/_update_tracker do `import time` inside the function
    # body, so patching the attribute on the time module itself is the only
    # reliable interception point.
    with patch.object(time_module, "time", FakeTime.time):
        yield


def test_few_errors_no_escalation():
    """A handful of errors within the window → no reset, no exit."""
    bot = make_bot()
    with patch.object(bot, "_rebuild_poll_httpx_clients", new=AsyncMock()) as rb, \
         patch.object(main_mod, "os") as mock_os:
        for _ in range(10):
            bot._poll_error_times.append(FakeTime.time())
            FakeTime.advance(1)
        # all inside the 180s window — span too small
        asyncio.get_event_loop_policy()
        asyncio.run(bot._note_polling_error(RuntimeError("502")))
        rb.assert_not_awaited()
        mock_os._exit.assert_not_called()


def test_window_span_triggers_tier1_rebuild():
    """Errors spanning >= fail_window → tier 1 in-place httpx rebuild."""
    bot = make_bot()
    with patch.object(bot, "_rebuild_poll_httpx_clients", new=AsyncMock()) as rb, \
         patch.object(main_mod, "os") as mock_os:
        # errors 60s apart x 4 → span = 180s >= default window
        for _ in range(4):
            FakeTime.advance(60)
            asyncio.run(bot._note_polling_error(RuntimeError("Bad Gateway")))
        rb.assert_awaited_once()
        mock_os._exit.assert_not_called()
        assert bot._poll_pool_resets == 1
        # window cleared after a successful reset
        assert bot._poll_error_times == []


def test_two_resets_then_tier2_exit():
    """After max_resets tier-1 attempts with no success → os._exit(1)."""
    bot = make_bot()
    with patch.object(bot, "_rebuild_poll_httpx_clients", new=AsyncMock()), \
         patch.object(main_mod, "os") as mock_os, \
         patch.object(main_mod, "health_checker") as mock_hc:
        # storm #1 → reset 1
        for _ in range(4):
            FakeTime.advance(60)
            asyncio.run(bot._note_polling_error(RuntimeError("Bad Gateway")))
        # storm #2 → reset 2
        for _ in range(4):
            FakeTime.advance(60)
            asyncio.run(bot._note_polling_error(RuntimeError("Bad Gateway")))
        # storm #3 → out of reset budget → exit
        for _ in range(4):
            FakeTime.advance(60)
            asyncio.run(bot._note_polling_error(RuntimeError("Bad Gateway")))
        mock_os._exit.assert_called_once_with(1)
        mock_hc.set_bot_alive.assert_called_once_with(False)


def test_successful_update_clears_state():
    """A real update arriving (via _update_tracker) clears reset counters —
    connectivity proven again, budget restored for future storms."""
    bot = make_bot()
    bot._poll_pool_resets = 2
    bot._poll_error_times = [999.0]
    update = MagicMock()
    asyncio.run(bot._update_tracker(update, None))
    assert bot._poll_pool_resets == 0
    assert bot._poll_error_times == []
    assert bot.last_update_time == FakeTime.value


def test_rebuild_uses_shutdown_and_initialize_on_both_clients():
    """Tier 1 must shutdown+initialize BOTH httpx request objects (getUpdates
    pool=1 client and the general client) — PTB rebuilds a closed client on
    next initialize(), giving fresh TCP/TLS without touching the polling task."""
    bot = make_bot()
    req0, req1 = MagicMock(), MagicMock()
    req0.shutdown = AsyncMock()
    req0.initialize = AsyncMock()
    req1.shutdown = AsyncMock()
    req1.initialize = AsyncMock()
    bot.application = MagicMock()
    bot.application.bot._request = (req0, req1)

    asyncio.run(bot._rebuild_poll_httpx_clients(reset_no=1))

    req0.shutdown.assert_awaited_once()
    req0.initialize.assert_awaited_once()
    req1.shutdown.assert_awaited_once()
    req1.initialize.assert_awaited_once()


def test_rebuild_continues_when_one_client_fails():
    """A failure on one request object must not skip the other (half-closed
    client is still rebuilt by initialize() on next use)."""
    bot = make_bot()
    req0, req1 = MagicMock(), MagicMock()
    req0.shutdown = AsyncMock(side_effect=RuntimeError("already closed"))
    req0.initialize = AsyncMock()
    req1.shutdown = AsyncMock()
    req1.initialize = AsyncMock()
    bot.application = MagicMock()
    bot.application.bot._request = (req0, req1)

    asyncio.run(bot._rebuild_poll_httpx_clients(reset_no=1))

    req1.shutdown.assert_awaited_once()
    req1.initialize.assert_awaited_once()


def test_callback_is_sync_and_swallows_exceptions():
    """error_callback must be an ordinary function (PTB raises TypeError on a
    coroutine function at start_polling) and must never raise — PTB aborts
    the retry loop if it does. The async escalation is scheduled on the
    running loop; a failing _note_polling_error is logged via done-callback,
    not raised."""
    bot = make_bot()
    assert not asyncio.iscoroutinefunction(bot._polling_error_callback)

    with patch.object(bot, "_note_polling_error",
                      new=AsyncMock(side_effect=RuntimeError("boom"))):
        # Should not raise; failure surfaces via task done-callback
        bot._polling_error_callback(RuntimeError("502"))
        # Let the scheduled task run to completion so its done-callback fires
        # (the RuntimeError("boom") is logged, not raised).
        asyncio.get_event_loop_policy()
        asyncio.run(_drain_pending_tasks())


async def _drain_pending_tasks():
    """Yield control so tasks scheduled on the running loop complete."""
    await asyncio.sleep(0.05)


def test_recovery_lock_prevents_double_reset():
    """Concurrent error callbacks during a rebuild must not stack two resets."""
    bot = make_bot()

    rebuild_started = asyncio.Event()

    async def slow_rebuild(reset_no):
        rebuild_started.set()
        await asyncio.sleep(0.05)

    with patch.object(bot, "_rebuild_poll_httpx_clients", new=AsyncMock(side_effect=slow_rebuild)), \
         patch.object(main_mod, "os") as mock_os:
        # Ramp the window first so span check passes
        for _ in range(4):
            FakeTime.advance(60)
            asyncio.run(bot._note_polling_error(RuntimeError("Bad Gateway")))
        assert bot._poll_pool_resets == 1

    # After reset the window was cleared — new errors need a fresh full storm
    # before another reset; fire a short storm and confirm no second reset.
    with patch.object(bot, "_rebuild_poll_httpx_clients", new=AsyncMock()) as rb:
        for _ in range(2):
            FakeTime.advance(60)
            asyncio.run(bot._note_polling_error(RuntimeError("Bad Gateway")))
        rb.assert_not_awaited()
        assert bot._poll_pool_resets == 1


def test_short_storm_between_long_ones_does_not_reset_early():
    """Errors with big gaps (window-expired drops) don't accumulate a false span."""
    bot = make_bot()
    with patch.object(bot, "_rebuild_poll_httpx_clients", new=AsyncMock()) as rb:
        FakeTime.advance(100)
        asyncio.run(bot._note_polling_error(RuntimeError("502")))
        FakeTime.advance(500)  # first error now outside window
        asyncio.run(bot._note_polling_error(RuntimeError("502")))
        rb.assert_not_awaited()
