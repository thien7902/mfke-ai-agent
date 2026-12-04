"""Unit tests for the health-probe recovery-in-progress signal.

When automatic polling recovery runs (tier-1 httpx rebuild after an error
storm, or the idle-watchdog in-place polling restart), /health /live /ready
expose `recovering: true` + `recovery_reason` so ops can see WHY the bot is
quiet without reading container logs. Status codes stay 200 while bot_alive
is still True — recovery can succeed, unlike a fatal exit.
"""
import asyncio
import importlib
from unittest.mock import MagicMock, patch

import pytest

main_mod = importlib.import_module("src.bot.main")
health_mod = importlib.import_module("src.bot.utils.health")
health_checker = health_mod.health_checker


@pytest.fixture(autouse=True)
def reset_health():
    """Isolate the global HealthChecker state between tests."""
    health_checker.status.recovering = False
    health_checker.status.recovery_reason = ""
    health_checker.status.bot_alive = True
    yield
    health_checker.status.recovering = False
    health_checker.status.recovery_reason = ""
    health_checker.status.bot_alive = True


async def _json_of(handler) -> dict:
    """Call an aiohttp handler with a mocked request, return parsed JSON."""
    request = MagicMock()
    request.json = MagicMock()  # unused; handlers return Response directly
    resp = await handler(request)
    import json
    return json.loads(resp.text)


async def test_live_shows_recovering_during_tier1_rebuild():
    """_note_polling_error sets the flag before rebuilding httpx clients."""
    bot = main_mod.TelegramBot.__new__(main_mod.TelegramBot)
    bot.last_update_time = 0
    bot.polling_restarts = 0
    bot._poll_error_times = []
    bot._poll_pool_resets = 0
    bot._poll_recovery_lock = asyncio.Lock()

    async def slow_rebuild(reset_no):
        body = await _json_of(health_checker.liveness_handler)
        assert body["recovering"] is True
        assert "rebuild #1" in body["recovery_reason"]
        assert body["bot"] is True  # recovery can succeed — still alive

    with patch.object(bot, "_rebuild_poll_httpx_clients",
                      new=MagicMock(side_effect=slow_rebuild)):
        for _ in range(4):
            await bot._note_polling_error(RuntimeError("Bad Gateway"))


async def test_update_tracker_clears_recovery():
    """A real update arriving clears the recovering flag."""
    bot = main_mod.TelegramBot.__new__(main_mod.TelegramBot)
    bot.last_update_time = 0
    bot.polling_restarts = 0
    bot._poll_error_times = []
    bot._poll_pool_resets = 0

    health_checker.set_recovery_in_progress("idle watchdog - polling restart #1")
    await bot._update_tracker(MagicMock(), None)

    body = await _json_of(health_checker.liveness_handler)
    assert body["recovering"] is False
    assert body["recovery_reason"] == ""


async def test_set_bot_alive_false_clears_recovery():
    """Fatal exit path clears the flag — a dying bot is not 'recovering'."""
    health_checker.set_recovery_in_progress("storm rebuild")
    health_checker.set_bot_alive(False)

    body = await _json_of(health_checker.liveness_handler)
    assert body["status"] == "not_alive"
    assert body["recovering"] is False


async def test_health_and_ready_expose_flag():
    """/health and /ready also carry the flag (all three probes)."""
    health_checker.set_recovery_in_progress("test reason")
    health_checker.set_holmes_ready(True)
    health_checker.set_mongodb_connected(True)

    for handler in (health_checker.health_handler, health_checker.readiness_handler):
        body = await _json_of(handler)
        assert body["recovering"] is True
        assert body["recovery_reason"] == "test reason"
