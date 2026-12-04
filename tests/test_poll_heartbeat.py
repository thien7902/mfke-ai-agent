"""Unit tests for PollHeartbeatRequest (getUpdates transport liveness)."""
import socket
import time as time_module
from unittest.mock import AsyncMock, patch

import pytest
from telegram.error import TimedOut
from telegram.request import HTTPXRequest

from src.bot.utils.poll_heartbeat import PollHeartbeatRequest, tcp_keepalive_socket_options


@pytest.fixture
def req():
    return PollHeartbeatRequest(connection_pool_size=4)


async def test_success_updates_last_success_and_resets_failures(req):
    req.last_success = 0
    req.consecutive_failures = 3
    with patch.object(HTTPXRequest, "do_request", new=AsyncMock(return_value=(200, b"{}"))):
        status, _ = await req.do_request("url", "POST")
    assert status == 200
    assert req.consecutive_failures == 0
    assert req.seconds_since_success() < 5


async def test_timeout_counts_failure_and_reraises(req):
    req.last_success = 1000.0
    with patch.object(HTTPXRequest, "do_request", new=AsyncMock(side_effect=TimedOut("Pool timeout"))):
        with pytest.raises(TimedOut):
            await req.do_request("url", "POST")
        with pytest.raises(TimedOut):
            await req.do_request("url", "POST")
    assert req.consecutive_failures == 2
    assert req.last_success == 1000.0


async def test_5xx_is_not_liveness(req):
    req.last_success = 1000.0
    with patch.object(HTTPXRequest, "do_request", new=AsyncMock(return_value=(502, b"Bad Gateway"))):
        await req.do_request("url", "POST")
    assert req.last_success == 1000.0
    assert req.consecutive_failures == 1


async def test_4xx_counts_as_liveness(req):
    """A 409/401 is a real Telegram answer — the transport works."""
    req.last_success = 0
    with patch.object(HTTPXRequest, "do_request", new=AsyncMock(return_value=(409, b"{}"))):
        await req.do_request("url", "POST")
    assert req.seconds_since_success() < 5


async def test_initialize_restarts_grace_period(req):
    req.last_success = 0
    req.consecutive_failures = 5
    await req.initialize()
    assert req.seconds_since_success() < 5
    assert req.consecutive_failures == 0
    await req.shutdown()


def test_keepalive_opts_empty_without_linux_constants(monkeypatch):
    monkeypatch.delattr(socket, "TCP_KEEPIDLE", raising=False)
    assert tcp_keepalive_socket_options() == []


def test_keepalive_opts_when_supported(monkeypatch):
    monkeypatch.setattr(socket, "TCP_KEEPIDLE", 4, raising=False)
    monkeypatch.setattr(socket, "TCP_KEEPINTVL", 5, raising=False)
    monkeypatch.setattr(socket, "TCP_KEEPCNT", 6, raising=False)
    opts = tcp_keepalive_socket_options()
    assert (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1) in opts
    assert (socket.IPPROTO_TCP, 4, 30) in opts
