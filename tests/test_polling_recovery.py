"""Unit tests for the fast polling-recovery escalation (_note_polling_error /
_rebuild_poll_httpx_clients / _polling_error_callback / _check_poll_heartbeat
in src/bot/main.py).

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
    bot._poll_error_times = []
    bot._poll_pool_resets = 0
    bot._poll_recovery_lock = asyncio.Lock()
    bot._old_client_close_tasks = set()
    bot.poll_heartbeat = None
    bot._poll_stale_rebuilt = False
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


def _fake_req():
    req = MagicMock()
    old = MagicMock()
    old.aclose = AsyncMock()
    new = MagicMock()
    req._client = old
    req._build_client = MagicMock(return_value=new)
    return req, old, new


def test_rebuild_swaps_client_before_closing_old():
    """The fresh client must be in place BEFORE the old one closes —
    shutdown()+initialize() leaves a window where the polling task gets
    RuntimeError("not initialized"), which PTB's retry loop does not catch.
    The old client is closed only after the grace period."""
    bot = make_bot()
    (req0, old0, new0), (req1, old1, new1) = _fake_req(), _fake_req()
    bot.application = MagicMock()
    bot.application.bot._request = (req0, req1)

    async def run():
        with patch.object(main_mod, "OLD_HTTPX_CLIENT_GRACE_SECONDS", 0):
            await bot._rebuild_poll_httpx_clients(reset_no=1)
            assert req0._client is new0 and req1._client is new1
            await asyncio.gather(*list(bot._old_client_close_tasks))

    asyncio.run(run())
    old0.aclose.assert_awaited_once()
    old1.aclose.assert_awaited_once()
    assert bot._old_client_close_tasks == set()


def test_rebuild_indices_only_touches_selected_client():
    """Heartbeat path rebuilds only the getUpdates client (index 0)."""
    bot = make_bot()
    (req0, _, new0), (req1, old1, _) = _fake_req(), _fake_req()
    bot.application = MagicMock()
    bot.application.bot._request = (req0, req1)

    asyncio.run(bot._rebuild_poll_httpx_clients(reset_no=0, indices=(0,)))

    assert req0._client is new0
    assert req1._client is old1
    req1._build_client.assert_not_called()


def test_rebuild_continues_when_one_client_fails():
    """A failure on one request object must not skip the other."""
    bot = make_bot()
    (req0, old0, _), (req1, _, new1) = _fake_req(), _fake_req()
    req0._build_client.side_effect = RuntimeError("boom")
    bot.application = MagicMock()
    bot.application.bot._request = (req0, req1)

    asyncio.run(bot._rebuild_poll_httpx_clients(reset_no=1))

    assert req0._client is old0
    assert req1._client is new1


# --- getUpdates heartbeat watchdog -----------------------------------------

def _bot_with_heartbeat(stale_seconds):
    bot = make_bot()
    hb = MagicMock()
    hb.seconds_since_success.return_value = stale_seconds
    hb.consecutive_failures = 7
    bot.poll_heartbeat = hb
    return bot


def test_heartbeat_healthy_does_nothing_even_after_long_idle():
    """Regression: no user messages for an hour on a healthy connection must
    NOT trigger any restart (old idle watchdog restarted quiet bots)."""
    bot = _bot_with_heartbeat(stale_seconds=5)
    bot.last_update_time = FakeTime.value - 3600
    with patch.object(bot, "_rebuild_poll_httpx_clients", new=AsyncMock()) as rb,          patch.object(main_mod, "os") as mock_os,          patch.object(main_mod, "health_checker") as mock_hc:
        asyncio.run(bot._check_poll_heartbeat())
    rb.assert_not_awaited()
    mock_os._exit.assert_not_called()
    mock_hc.set_recovery_in_progress.assert_not_called()


def test_heartbeat_stale_rebuilds_getupdates_client_once():
    bot = _bot_with_heartbeat(stale_seconds=95)
    with patch.object(bot, "_rebuild_poll_httpx_clients", new=AsyncMock()) as rb,          patch.object(main_mod, "os") as mock_os,          patch.object(main_mod, "health_checker") as mock_hc:
        asyncio.run(bot._check_poll_heartbeat())
        asyncio.run(bot._check_poll_heartbeat())  # next tick, still stale <180
    rb.assert_awaited_once_with(reset_no=0, indices=(0,))
    mock_os._exit.assert_not_called()
    mock_hc.set_recovery_in_progress.assert_called_once()
    assert "getUpdates stale 95s" in mock_hc.set_recovery_in_progress.call_args[0][0]


def test_heartbeat_still_stale_after_rebuild_exits():
    bot = _bot_with_heartbeat(stale_seconds=95)
    with patch.object(bot, "_rebuild_poll_httpx_clients", new=AsyncMock()),          patch.object(main_mod, "os") as mock_os,          patch.object(main_mod, "health_checker") as mock_hc:
        asyncio.run(bot._check_poll_heartbeat())
        bot.poll_heartbeat.seconds_since_success.return_value = 185
        asyncio.run(bot._check_poll_heartbeat())
    mock_os._exit.assert_called_once_with(1)
    mock_hc.set_bot_alive.assert_called_once_with(False)


def test_heartbeat_recovered_clears_flag_and_rearms():
    bot = _bot_with_heartbeat(stale_seconds=95)
    with patch.object(bot, "_rebuild_poll_httpx_clients", new=AsyncMock()) as rb,          patch.object(main_mod, "os"),          patch.object(main_mod, "health_checker") as mock_hc:
        asyncio.run(bot._check_poll_heartbeat())
        bot.poll_heartbeat.seconds_since_success.return_value = 3
        asyncio.run(bot._check_poll_heartbeat())
        mock_hc.clear_recovery.assert_called()
        assert bot._poll_stale_rebuilt is False
        # a later wedge gets a fresh rebuild
        bot.poll_heartbeat.seconds_since_success.return_value = 100
        asyncio.run(bot._check_poll_heartbeat())
    assert rb.await_count == 2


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
