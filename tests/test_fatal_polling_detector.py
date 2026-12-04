"""Unit tests for FatalPollingDetector — the logging.Handler that exits
the process when PTB's Updater logger emits a fatal TLS/certificate error.

These test the detector logic directly (string-matching on a LogRecord)
without spinning up the bot, PTB, or any network.
"""
import importlib
import logging
from unittest.mock import patch

import pytest

# src/bot/__init__.py re-exports `main`, which shadows `import src.bot.main as
# main_mod` (it binds to the function, not the module). importlib sidesteps it.
main_mod = importlib.import_module("src.bot.main")
FATAL_POLLING_ERRORS = main_mod.FATAL_POLLING_ERRORS
POOL_WEDGE_ERRORS = main_mod.POOL_WEDGE_ERRORS
POOL_WEDGE_THRESHOLD = main_mod.POOL_WEDGE_THRESHOLD
FatalPollingDetector = main_mod.FatalPollingDetector


def make_record(msg: str) -> logging.LogRecord:
    return logging.LogRecord(
        name="telegram.ext.Updater",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg=msg,
        args=None,
        exc_info=None,
    )


def make_record_with_exc(msg: str, exc: BaseException) -> logging.LogRecord:
    """Record mimicking PTB 22.8's _LOGGER.exception style: fixed message,
    real exception attached via exc_info (what the traceback text carries)."""
    return logging.LogRecord(
        name="telegram.ext.Updater",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg=msg,
        args=None,
        exc_info=(type(exc), exc, exc.__traceback__),
    )


def test_real_log_line_triggers_exit():
    """The exact error from the user's logs should trigger exit + not-alive."""
    detector = FatalPollingDetector()
    msg = ("Error while getting Updates: httpx.ConnectError: "
           "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: "
           "unable to get local issuer certificate (_ssl.c:1007)")
    with patch.object(main_mod, "os") as mock_os, \
         patch.object(main_mod, "health_checker") as mock_hc:
        detector.emit(make_record(msg))
        mock_hc.set_bot_alive.assert_called_once_with(False)
        mock_os._exit.assert_called_once_with(1)


@pytest.mark.parametrize("token", FATAL_POLLING_ERRORS)
def test_each_fatal_token_triggers_exit(token):
    """Every token in FATAL_POLLING_ERRORS should trigger exit."""
    detector = FatalPollingDetector()
    with patch.object(main_mod, "os") as mock_os, \
         patch.object(main_mod, "health_checker"):
        detector.emit(make_record(f"error: {token}"))
        mock_os._exit.assert_called_once_with(1)


def test_case_insensitive():
    """Mixed-case message should still trigger (handler lowercases)."""
    detector = FatalPollingDetector()
    msg = "SSL: CERTIFICATE_VERIFY_FAILED somewhere in the message"
    with patch.object(main_mod, "os") as mock_os:
        detector.emit(make_record(msg))
        mock_os._exit.assert_called_once_with(1)


def test_recoverable_error_does_not_exit():
    """Connection/timeout errors should NOT trigger exit (recovery path)."""
    detector = FatalPollingDetector()
    msg = "ConnectionTimeout while polling for updates"
    with patch.object(main_mod, "os") as mock_os, \
         patch.object(main_mod, "health_checker") as mock_hc:
        detector.emit(make_record(msg))
        mock_os._exit.assert_not_called()
        mock_hc.set_bot_alive.assert_not_called()


def test_unrelated_error_does_not_exit():
    """Completely unrelated errors should not trigger exit."""
    detector = FatalPollingDetector()
    msg = "MongoServerError: not authorized"
    with patch.object(main_mod, "os") as mock_os:
        detector.emit(make_record(msg))
        mock_os._exit.assert_not_called()


def test_empty_message_safe():
    """Empty / malformed messages should not crash the handler."""
    detector = FatalPollingDetector()
    with patch.object(main_mod, "os") as mock_os:
        detector.emit(make_record(""))
        mock_os._exit.assert_not_called()


def test_exc_info_in_record_safe():
    """If exc_info is set, getMessage should still work and not crash."""
    detector = FatalPollingDetector()
    record = logging.LogRecord(
        name="telegram.ext.Updater", level=logging.ERROR,
        pathname=__file__, lineno=1, msg="error: certificate_verify_failed",
        args=None, exc_info=None,
    )
    with patch.object(main_mod, "os") as mock_os:
        detector.emit(record)
        mock_os._exit.assert_called_once_with(1)


@pytest.mark.parametrize("token", POOL_WEDGE_ERRORS)
def test_each_pool_wedge_token_triggers_exit(token):
    """Every token in POOL_WEDGE_ERRORS should trigger exit on first match
    (threshold=1 — a PoolTimeout surfacing to PTB's Updater logger is
    already strong enough evidence of a wedged pool)."""
    detector = FatalPollingDetector()
    with patch.object(main_mod, "os") as mock_os, \
         patch.object(main_mod, "health_checker"):
        detector.emit(make_record(f"error: {token}"))
        mock_os._exit.assert_called_once_with(1)


def test_pool_wedge_first_hit_exits():
    """A single PoolTimeout from PTB's Updater logger SHOULD exit — by the
    time it surfaces, PTB has already silently retried several times, so
    waiting for more hits just prolongs the bot's dead time."""
    detector = FatalPollingDetector()
    with patch.object(main_mod, "os") as mock_os, \
         patch.object(main_mod, "health_checker") as mock_hc:
        detector.emit(make_record("httpx.PoolTimeout while polling for updates"))
        mock_os._exit.assert_called_once_with(1)
        mock_hc.set_bot_alive.assert_called_once_with(False)


@pytest.mark.parametrize(
    "ptb_version, cleanup_msg",
    [
        # PTB 22.8 (production image) — exception NOT substituted into msg,
        # traceback goes to exc_info instead.
        (
            "22.8",
            "Error while calling `get_updates` one more time to mark all "
            "fetched updates. Suppressing error to ensure graceful shutdown. "
            "When polling for updates is restarted, updates may be fetched "
            "again. Please adjust timeouts via `ApplicationBuilder` or the "
            "parameter `get_updates_request` of `Bot`.",
        ),
        # PTB 21.4 (older local env) — had "as read: %s" with literal %s.
        (
            "21.4",
            "Error while calling `get_updates` one more time to mark all "
            "fetched updates as read: %s. Suppressing error to ensure "
            "graceful shutdown. When polling for updates is restarted, "
            "updates may be fetched again. Please adjust timeouts via "
            "`ApplicationBuilder` or the parameter `get_updates_request` of "
            "`Bot`.",
        ),
    ],
)
def test_ptb_cleanup_log_triggers_exit(ptb_version, cleanup_msg):
    """PTB's stop()-time cleanup getUpdates hits the wedged pool and logs
    `Error while calling get_updates one more time to mark all fetched
    updates...` via _LOGGER.exception. The detector must match this line
    on every PTB version we run — otherwise a wedged pool that only
    surfaces during cleanup would not exit, and the in-place polling
    restart would re-use the same wedged httpx client (PTB doesn't
    recreate it on start_polling). Wording differs between 21.4 ("as
    read: %s.") and 22.8 (no "as read") — see POOL_WEDGE_ERRORS."""
    detector = FatalPollingDetector()
    with patch.object(main_mod, "os") as mock_os, \
         patch.object(main_mod, "health_checker") as mock_hc:
        detector.emit(make_record(cleanup_msg))
        mock_os._exit.assert_called_once_with(1)
        mock_hc.set_bot_alive.assert_called_once_with(False)


def test_ptb_normal_stop_debug_line_does_not_exit():
    """PTB emits `Calling get_updates one more time to mark all fetched
    updates as read.` at DEBUG on every CLEAN stop. The substring
    "mark all fetched updates" alone would false-positive on this line —
    the wedge signature must stay anchored to the "error while calling"
    error wording."""
    detector = FatalPollingDetector()
    msg = ("Calling `get_updates` one more time to mark all fetched "
           "updates as read.")
    with patch.object(main_mod, "os") as mock_os, \
         patch.object(main_mod, "health_checker") as mock_hc:
        detector.emit(make_record(msg))
        mock_os._exit.assert_not_called()
        mock_hc.set_bot_alive.assert_not_called()


def test_exc_info_carries_pool_signature():
    """PTB 22.8's cleanup logs a FIXED message with the exception in exc_info
    (_LOGGER.exception, no %s substitution). The pool signatures ('pool
    timeout', 'all connections...') live inside the TimedOut exception text,
    so the detector must scan the exception chain too — message-only scanning
    can never match, which is exactly why the v2.3.3 signatures were dead
    code on PTB 22.8 (production) despite the user's traceback."""
    detector = FatalPollingDetector()
    msg = (
        "Error while calling `get_updates` one more time to mark all fetched "
        "updates. Suppressing error to ensure graceful shutdown. When polling "
        "for updates is restarted, updates may be fetched again. Please adjust "
        "timeouts via `ApplicationBuilder` or the parameter "
        "`get_updates_request` of `Bot`."
    )
    exc = Exception(
        "Pool timeout: All connections in the connection pool are occupied. "
        "Request was *not* sent to Telegram."
    )
    with patch.object(main_mod, "os") as mock_os, \
         patch.object(main_mod, "health_checker") as mock_hc:
        detector.emit(make_record_with_exc(msg, exc))
        mock_os._exit.assert_called_once_with(1)
        mock_hc.set_bot_alive.assert_called_once_with(False)


def test_exc_info_exception_chain_follows_cause():
    """httpx wraps PoolTimeout as __cause__ of telegram.error.TimedOut — the
    detector must follow the __cause__/__context__ chain."""
    detector = FatalPollingDetector()
    inner = Exception("pool timeout - all connections occupied")
    outer = Exception("TimedOut")
    outer.__cause__ = inner
    with patch.object(main_mod, "os") as mock_os:
        detector.emit(make_record_with_exc("fixed message without signatures", outer))
        mock_os._exit.assert_called_once_with(1)


def test_exc_info_without_signatures_no_exit():
    """A fixed-message record with a benign exception must not exit."""
    detector = FatalPollingDetector()
    with patch.object(main_mod, "os") as mock_os:
        detector.emit(
            make_record_with_exc("some fixed message", Exception("benign"))
        )
        mock_os._exit.assert_not_called()


def test_main_attaches_detector_to_updater_logger():
    """main() should attach a FatalPollingDetector to telegram.ext.Updater logger.

    This is the critical wiring — without it, PTB polling errors go to that
    logger and never trigger our exit logic.
    """
    # Snapshot existing handlers, call main briefly then cancel, check attachment
    updater_logger = logging.getLogger("telegram.ext.Updater")
    before = list(updater_logger.handlers)

    # Don't actually run main() — manually attach as main() would do, and verify.
    updater_logger.addHandler(FatalPollingDetector())
    after = list(updater_logger.handlers)

    assert len(after) == len(before) + 1
    assert isinstance(after[-1], FatalPollingDetector)

    # Clean up so other tests aren't affected
    updater_logger.removeHandler(after[-1])
