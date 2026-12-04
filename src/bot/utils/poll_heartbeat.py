"""getUpdates liveness tracking for the polling watchdog.

PTB's network_retry_loop swallows TimedOut (incl. PoolTimeout) at DEBUG and
never calls error_callback, so a wedged getUpdates connection is invisible
to logs and exception hooks. The transport itself is the only reliable
signal: a healthy long-poll returns an HTTP response at least every
`timeout` seconds even when nobody is chatting.
"""
import socket
import time

from telegram.request import HTTPXRequest


def tcp_keepalive_socket_options() -> list[tuple[int, int, int]]:
    """Kernel keepalive so a silently dropped TCP connection (NAT/firewall
    idle drop, no FIN/RST) errors out in ~60s instead of hanging. Empty on
    platforms without the Linux TCP_KEEP* constants (Windows dev boxes)."""
    if not all(hasattr(socket, n) for n in ("TCP_KEEPIDLE", "TCP_KEEPINTVL", "TCP_KEEPCNT")):
        return []
    return [
        (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),
        (socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 30),
        (socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 10),
        (socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3),
    ]


class PollHeartbeatRequest(HTTPXRequest):
    """HTTPXRequest used only for getUpdates; records transport liveness."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Startup counts as a success so the watchdog grace period starts now.
        self.last_success: float = time.time()
        self.consecutive_failures: int = 0

    async def initialize(self) -> None:
        # Bot startup (Holmes/memory init) can take minutes between __init__
        # and the first getUpdates; restart the grace period at PTB init.
        await super().initialize()
        self.last_success = time.time()
        self.consecutive_failures = 0

    async def do_request(self, *args, **kwargs):
        try:
            status, content = await super().do_request(*args, **kwargs)
        except BaseException:
            self.consecutive_failures += 1
            raise
        # 5xx means the path to Telegram is broken (gateway/proxy) — the
        # error-storm tier handles those; don't count them as liveness.
        if status < 500:
            self.last_success = time.time()
            self.consecutive_failures = 0
        else:
            self.consecutive_failures += 1
        return status, content

    def seconds_since_success(self) -> float:
        return time.time() - self.last_success
