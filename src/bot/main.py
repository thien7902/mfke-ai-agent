"""Main bot entry point."""
import asyncio
import logging
import os
import signal
import sys
from concurrent.futures import ThreadPoolExecutor

import structlog
from telegram.ext import (
    Application,
    CommandHandler as TelegramCommandHandler,
    MessageHandler as TelegramMessageHandler,
    CallbackQueryHandler,
    filters,
)

from src.bot.utils.config import config
from src.bot.utils.mongodb import MongoDB
from src.bot.utils.health import health_checker
from src.bot.services.holmes_service import HolmesService, _holmes_executor
from src.bot.services.conversation_service import ConversationService
from src.bot.services.permission_service import PermissionService
from src.bot.services.memory_service import MemoryService
from src.bot.services.cluster_probe_service import ClusterProbeService
from src.bot.services.jira_oncall_service import JiraOncallService
from src.bot.handlers.message_handler import MessageHandler
from src.bot.handlers.command_handler import CommandHandler as BotCommandHandler
from src.bot.commands.add_memory import AddMemoryCommand
from src.bot.commands.send_file import SendFileCommand
from src.bot.commands.oncall_command import OncallCommand
from src.bot.handlers.privilege_handler import PrivilegeHandler
from src.bot.utils import file_sender

# Configure structlog
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
        structlog.processors.JSONRenderer(),
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    cache_logger_on_first_use=True,
)

# Configure standard logging
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=getattr(logging, config.log_level.upper(), logging.INFO),
)

logger = structlog.get_logger(__name__)

# Fatal polling errors: PTB logs these via the `telegram.ext.Updater` logger
# and never routes them through application.add_error_handler. So we attach
# a logging handler on that logger to detect them and exit — Docker/K8s
# restarts the container with a fresh network/TLS environment. Same restart
# semantics as the 90-min idle watchdog at main.py:285.
FATAL_POLLING_ERRORS = (
    'certificate_verify_failed',
    'unable to get local issuer certificate',
    'ssl: handshake failed',
    'tls handshake',
)

# Pool-wedge signatures: PTB logs these when getUpdates can't acquire a pooled
# httpx connection, OR when the cleanup-after-stop call also wedges. Any of
# these reaching PTB's Updater logger means the httpx pool is unusable — by
# the time it surfaces, PTB has silently retried several times already.
# Exit immediately on first match; Docker restarts us with a fresh pool.
POOL_WEDGE_ERRORS = (
    'pool timeout',
    'pooltimeout',
    'all connections in the connection pool are occupied',
    # PTB's stop()-time cleanup getUpdates call logs this fixed message when
    # it hits the wedged pool (Updater._get_updates_cleanup, _LOGGER.exception).
    # Wording differs across PTB versions — 21.4: "...mark all fetched updates
    # as read: %s.", 22.8: "...mark all fetched updates." — so match the
    # shared prefix. Deliberately starts with "error while calling" so the
    # normal DEBUG line "Calling `get_updates` one more time to mark all
    # fetched updates as read." (emitted on every clean stop) never matches.
    'error while calling `get_updates` one more time to mark all fetched updates',
)
# Exit after this many pool-wedge log lines within this many seconds.
# Threshold = 1 because a single PoolTimeout from PTB's Updater is enough
# signal that the httpx pool is wedged — by the time the error reaches
# the logger, PTB has already retried silently several times. Keeps
# recovery latency near-zero instead of waiting for 3 hits to accumulate
# (during which the user sees the bot as dead).
POOL_WEDGE_THRESHOLD = 1
POOL_WEDGE_WINDOW_SECONDS = 60.0


def _log_poll_recovery_task_failure(task: "asyncio.Task") -> None:
    """Done-callback for the polling-recovery task. PTB's error_callback must
    not raise, and exceptions inside a fire-and-forget task are otherwise
    swallowed — log them instead so escalation failures stay visible."""
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.error(
            "polling_recovery_task_failed",
            error=f"{type(exc).__name__}: {exc}",
        )


class FatalPollingDetector(logging.Handler):
    """Exit the process when PTB logs a fatal polling error.

    Two failure classes:
      - TLS/certificate errors (FATAL_POLLING_ERRORS): never transient, exit
        on first match.
      - httpx pool wedge (POOL_WEDGE_ERRORS): a single PoolTimeout reaching
        PTB's Updater logger is already strong evidence the httpx pool is
        wedged — by the time it surfaces, PTB has silently retried several
        times. Exit on first match; Docker restarts us with a fresh pool.
    """

    def __init__(self):
        super().__init__()
        self._wedge_hits: list[float] = []

    def emit(self, record):
        try:
            msg = record.getMessage().lower()
        except Exception:
            return
        # PTB 22.8 logs most error paths with the exception in exc_info rather
        # than substituted into the message text (e.g. _get_updates_cleanup's
        # _LOGGER.exception, polling_action_cb's _LOGGER.critical). The pool
        # signatures ('pool timeout', ...) live inside the TimedOut exception
        # raised by HTTPXRequest — scan the formatted exception chain too,
        # otherwise those signatures can never match.
        exc_text = ""
        if record.exc_info:
            try:
                parts = []
                exc = record.exc_info[1]
                while exc is not None and len(parts) < 5:
                    parts.append(f"{type(exc).__name__}: {exc}")
                    exc = exc.__cause__ or exc.__context__
                exc_text = " | ".join(parts).lower()
            except Exception:
                exc_text = ""
        full_text = msg + "\n" + exc_text
        if any(sig in full_text for sig in FATAL_POLLING_ERRORS):
            logger.error(
                "Fatal TLS/certificate error in PTB Updater - exiting for container restart",
                error=record.getMessage(),
            )
            health_checker.set_bot_alive(False)
            os._exit(1)
        if any(sig in full_text for sig in POOL_WEDGE_ERRORS):
            import time
            now = time.time()
            self._wedge_hits = [t for t in self._wedge_hits if now - t <= POOL_WEDGE_WINDOW_SECONDS]
            self._wedge_hits.append(now)
            if len(self._wedge_hits) >= POOL_WEDGE_THRESHOLD:
                logger.error(
                    "httpx pool wedge detected - exiting for container restart",
                    hits=len(self._wedge_hits),
                    window_seconds=POOL_WEDGE_WINDOW_SECONDS,
                    last_error=record.getMessage(),
                )
                health_checker.set_bot_alive(False)
                os._exit(1)


class TelegramBot:
    """Main Telegram bot application."""

    def __init__(self):
        self.application: Application = None
        self.holmes_service: HolmesService = None
        self.conversation_service: ConversationService = None
        self.permission_service: PermissionService = None
        self.memory_service: MemoryService = None
        self.distilled_fact_store = None
        self.kb_store = None
        self.consolidator_service = None
        self.cluster_probe_service: ClusterProbeService = ClusterProbeService()
        # On-call precheck scheduler (Jira→MCP→Topic→Holmes read-only).
        # Ungated instantiation — start() is the gate. See JiraOncallService.
        self.jira_oncall_service: JiraOncallService = JiraOncallService()
        self.last_update_time: float = 0  # Track last received update
        self.polling_restarts: int = 0    # Consecutive in-place restarts with no updates since
        # Fast polling-recovery state (see config.poll_recovery_*): consecutive
        # getUpdates failure timestamps + how many httpx-pool resets we've done
        # since the last real update. A successful update clears both.
        self._poll_error_times: list[float] = []
        self._poll_pool_resets: int = 0
        self._poll_recovery_lock = asyncio.Lock()

    async def initialize(self):
        """Initialize all services and the Telegram application."""
        logger.info("Initializing bot...")

        # Initialize MongoDB connection
        MongoDB.get_database()
        logger.info("MongoDB connected")
        health_checker.set_mongodb_connected(True)

        # Initialize services
        self.memory_service = MemoryService()
        # Memory init is best-effort: if FalkorDB is unreachable or graphiti
        # fails to come up, the bot still runs — memory retrieval just returns
        # [] and /addmemory replies with an error. Memory start failures are
        # logged but never fatal.
        try:
            await self.memory_service.initialize()
        except Exception as e:
            logger.error(
                "memory_init_failed_bot_continues",
                error=str(e),
                error_type=type(e).__name__,
                exc_info=True,
            )
            # Also print to stdout so it's impossible to miss in docker logs
            # even when structlog formatting is being filtered by log level.
            import traceback
            print(f"[MEMORY INIT FAILED] {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()

        self.conversation_service = ConversationService()
        self.permission_service = PermissionService()

        # Distilled-fact store (MongoDB) — built unconditionally so
        # HolmesService can inject the facts block when enabled. The
        # consolidator that POPULATES this store is gated by
        # config.consolidator_enabled below; the store itself is harmless
        # when empty (all reads return []).
        from src.bot.services.distilled_fact_store import DistilledFactStore
        self.distilled_fact_store = DistilledFactStore()
        # Kick off the background dedup cache so each Holmes turn reads
        # O(1) from memory instead of paying multi-second cosine cost.
        # No-op when DISTILLED_DEDUP_CACHE_SECONDS=0 (config-disabled).
        self.distilled_fact_store.start_background_refresh()

        # KBStore (MongoDB `kb_rules`) — distilled if-then rules from the
        # FPT Container KB. Built unconditionally: when KB_ENABLED=false
        # all reads return [] and the bash-stdout injection in
        # holmes_service._maybe_inject_kb_rules short-circuits. KB rule
        # matching happens in-process (no HTTP) — the snapshot tool's
        # stdout is scanned for snapshot command markers and the top-K
        # rules block is appended before Holmes sees the next LLM round.
        from src.bot.services.kb_store import KBStore
        self.kb_store = KBStore()

        self.holmes_service = HolmesService(
            memory_service=self.memory_service,
            distilled_fact_store=self.distilled_fact_store,
            kb_store=self.kb_store,
        )
        await self.holmes_service.initialize()
        health_checker.set_holmes_ready(True)

        # Wire dependencies into the on-call precheck scheduler. start()
        # is gated by config.oncall_enabled and config.oncall_chat_id; the
        # set_*() calls here are ungated so the scheduler is always ready
        # to fire via `/oncall test` even if the loop isn't running.
        self.jira_oncall_service.set_holmes(self.holmes_service)
        self.jira_oncall_service.set_permissions(self.permission_service)
        self.jira_oncall_service.set_conversation_service(self.conversation_service)

        # Background consolidator — populates distilled_fact_store on idle.
        # Best-effort init: failure doesn't block the bot, mirroring the
        # memory_service pattern above.
        if config.consolidator_enabled:
            from src.bot.services.consolidator_service import ConsolidatorService
            try:
                self.consolidator_service = ConsolidatorService(
                    distilled_store=self.distilled_fact_store,
                    conversation_service=self.conversation_service,
                )
                logger.info(
                    "consolidator_enabled",
                    model=config.consolidator_model,
                    idle_seconds=config.consolidator_idle_seconds,
                    min_turns=config.consolidator_min_turns,
                    max_turns=config.consolidator_max_turns,
                )
            except Exception as e:
                logger.error(
                    "consolidator_init_failed_bot_continues",
                    error=str(e),
                    error_type=type(e).__name__,
                    exc_info=True,
                )
                self.consolidator_service = None
            else:
                # Backfill: schedule consolidation for every persisted topic
                # so conversations that existed before this restart still
                # get distilled. Without this, only newly-active topics ever
                # fire the consolidator (MessageHandler only arms the idle
                # timer on a new incoming message). Wrap in try/except so
                # a Mongo enumeration failure doesn't block bot startup.
                try:
                    await self.consolidator_service.backfill_all_topics()
                except Exception as e:
                    logger.warning(
                        "consolidator_backfill_failed",
                        error=str(e),
                        error_type=type(e).__name__,
                    )

        # Create Telegram application
        # Defaults (PTB HTTPXRequest) are read/write=5s, pool=1s, pool_size=1 — too tight
        # for concurrent send/edit_message_text under .concurrent_updates(True). The
        # start_polling timeouts below only cover getUpdates, not bot API sends, so raise
        # the general request's timeouts and pool size here to avoid telegram.error.TimedOut
        # ("Timed out") on long/concurrent responses.
        self.application = (
            Application.builder()
            .token(config.telegram_bot_token)
            .concurrent_updates(True)  # Enable concurrent update processing
            .connection_pool_size(8)  # Multiple concurrent bot API requests
            .read_timeout(60)  # Large send_message payloads can exceed the 5s default
            .write_timeout(60)
            .connect_timeout(15)
            .pool_timeout(15)  # Waiting for a free pooled connection shouldn't blow up in 1s
            .build()
        )

        # Register the live bot + loop for outbound document delivery. The
        # chat_send_file tool runs on a Holmes worker thread and bridges back
        # here via asyncio.run_coroutine_threadsafe (src/bot/utils/file_sender.py).
        file_sender.configure_file_sender(
            self.application.bot, asyncio.get_running_loop()
        )
        try:
            outbox = file_sender.ensure_outbox_dir()
            file_sender.prune_outbox()
            logger.info("Outbound file outbox ready", path=str(outbox))
        except Exception as e:
            # A read-only or missing /root/.holmes is a misconfiguration, not a
            # startup blocker: sending files fails with a clear message and the
            # rest of the bot keeps working.
            logger.error("Failed to prepare outbound file outbox", error=str(e))

        # Initialize handlers
        msg_handler = MessageHandler(
            self.holmes_service,
            self.conversation_service,
            self.permission_service,
            consolidator=self.consolidator_service,
        )
        cmd_handler = BotCommandHandler(
            self.permission_service, self.conversation_service, holmes_service=self.holmes_service
        )
        priv_handler = PrivilegeHandler(self.permission_service)
        add_memory_handler = AddMemoryCommand(self.memory_service, self.permission_service)
        send_file_handler = SendFileCommand()
        oncall_handler = OncallCommand(self.jira_oncall_service)

        # Register command handlers
        self.application.add_handler(TelegramCommandHandler("start", cmd_handler.start_command))
        self.application.add_handler(TelegramCommandHandler("help", cmd_handler.help_command))
        self.application.add_handler(TelegramCommandHandler("permissions", cmd_handler.permissions_command))
        self.application.add_handler(TelegramCommandHandler("clear", cmd_handler.clear_command))
        self.application.add_handler(TelegramCommandHandler("new", cmd_handler.new_command))
        self.application.add_handler(TelegramCommandHandler("stop", msg_handler.stop_command))
        self.application.add_handler(TelegramCommandHandler("ping", msg_handler.ping_command))
        self.application.add_handler(TelegramCommandHandler("shell", cmd_handler.shell_command))
        self.application.add_handler(TelegramCommandHandler("reconcile", cmd_handler.reconcile_command))
        self.application.add_handler(TelegramCommandHandler("kshell", cmd_handler.kshell_command))
        # /claude — admin only; routes a one-shot turn through the enterprise
        # model configured via CLAUDE_ENTERPRISE_MODEL (key in
        # ~/.holmes/model_list.yaml). See CommandHandler.claude_command.
        self.application.add_handler(TelegramCommandHandler("claude", cmd_handler.claude_command))
        self.application.add_handler(TelegramCommandHandler("check", cmd_handler.check_command))
        # /addmemory — admin only; ingests replied message text or attached file
        # content as a knowledge episode into Graphiti (see src/bot/commands/add_memory.py)
        self.application.add_handler(TelegramCommandHandler("addmemory", add_memory_handler.handle))

        # /oncall — admin only; register/list/rm/purge on-call shifts and
        # fire the precheck scheduler manually for testing. See
        # src/bot/commands/oncall_command.py.
        self.application.add_handler(TelegramCommandHandler("oncall", oncall_handler.handle))

        # /sendfile — deliver a file from the outbox into this topic. The
        # assistant normally does this itself via the chat_send_file tool; the
        # command is the manual fallback. See src/bot/commands/send_file.py.
        self.application.add_handler(TelegramCommandHandler("sendfile", send_file_handler.handle))

        # Privilege commands
        self.application.add_handler(TelegramCommandHandler("grant", priv_handler.grant_command))
        self.application.add_handler(TelegramCommandHandler("revoke", priv_handler.revoke_command))
        self.application.add_handler(TelegramCommandHandler("user_permissions", priv_handler.user_permissions_command))
        self.application.add_handler(TelegramCommandHandler("pending", priv_handler.pending_command))
        self.application.add_handler(TelegramCommandHandler("approve", priv_handler.approve_command))
        self.application.add_handler(TelegramCommandHandler("deny", priv_handler.deny_command))

        # Callback query handler for inline buttons
        self.application.add_handler(CallbackQueryHandler(priv_handler.handle_callback_query))

        # Message handler for regular text (non-commands)
        self.application.add_handler(
            TelegramMessageHandler(filters.TEXT & ~filters.COMMAND, msg_handler.handle_message)
        )

        # Document/photo uploads with caption starting with `/claude` — same
        # PTB limitation as /addmemory: a command only in `caption` never
        # reaches CommandHandler. Registering this in group 0 *before*
        # handle_file matters: PTB runs at most one handler per group and stops
        # at the first match, so a later group means handle_file already
        # answered the image with the default model and the enterprise model
        # would then answer the same upload a second time.
        self.application.add_handler(
            TelegramMessageHandler(
                (filters.Document.ALL | filters.PHOTO)
                & filters.CaptionRegex(r"^/claude(\s|$|@)"),
                cmd_handler.claude_upload_command,
            )
        )

        # Document/photo uploads with caption starting with `/addmemory` —
        # PTB's CommandHandler only matches commands in `message.text`, not in
        # `message.caption`, so a file upload captioned "/addmemory" would
        # otherwise fall through to handle_file as a normal user message. This
        # handler catches that case and routes to AddMemoryCommand.handle_upload.
        # Registered before the generic handle_file handler so it wins the match.
        #
        # The CaptionRegex filter matches the command form, including an optional
        # "/addmemory@BotName" suffix and any text after it. The handler parses
        # trailing args as extra caption text to ingest alongside the file.
        self.application.add_handler(
            TelegramMessageHandler(
                (filters.Document.ALL | filters.PHOTO)
                & filters.CaptionRegex(r"^/addmemory(\s|$|@)"),
                add_memory_handler.handle_upload,
            ),
            group=1,  # Separate group so a non-/addmemory caption still falls through to handle_file
        )

        # Document/photo uploads: download, extract text, and run through the
        # same batch/streaming pipeline as text messages. See MessageHandler.handle_file.
        self.application.add_handler(
            TelegramMessageHandler(filters.Document.ALL | filters.PHOTO, msg_handler.handle_file)
        )

        # Add update tracker to monitor connection health (runs before all other handlers)
        self.application.add_handler(
            TelegramMessageHandler(filters.ALL, self._update_tracker), group=-1
        )

        # Forum topic created handler
        self.application.add_handler(
            TelegramMessageHandler(filters.StatusUpdate.FORUM_TOPIC_CREATED, msg_handler.handle_topic_created)
        )

        # Error handler
        self.application.add_error_handler(self._error_handler)

        logger.info("Bot initialized successfully")

    async def _update_tracker(self, update: object, context: "ContextTypes.DEFAULT_TYPE"):
        """Track when we receive updates to detect silent connection failures."""
        import time
        self.last_update_time = time.time()
        # A real update arrived — the polling connection (and any previous in-place
        # restart) worked. Clear the consecutive-restart counter so the watchdog
        # starts fresh if polling sticks again later.
        self.polling_restarts = 0
        # Fast-recovery state: connectivity is proven good again.
        self._poll_error_times.clear()
        self._poll_pool_resets = 0
        health_checker.clear_recovery()

    async def _note_polling_error(self, exc: BaseException) -> None:
        """Record a getUpdates failure and escalate when the storm persists.

        Called from the PTB polling error callback for every getUpdates
        exception (502 Bad Gateway, RemoteProtocolError, ...). PTB itself
        retries forever with backoff, but its retries reuse the same httpx
        connection pool — when the pool or the route is wedged, only fresh
        connections help. Tier 1 rebuilds the httpx clients in place; tier 2
        exits so Docker starts a clean container (same as a manual restart).
        """
        import time
        now = time.time()
        self._poll_error_times = [
            t for t in self._poll_error_times
            if now - t <= config.poll_recovery_fail_window_seconds
        ]
        self._poll_error_times.append(now)

        # Not enough signal yet — PTB's own retry loop may ride out a blip.
        if len(self._poll_error_times) < 2:
            return
        span = self._poll_error_times[-1] - self._poll_error_times[0]
        if span < config.poll_recovery_fail_window_seconds:
            return

        async with self._poll_recovery_lock:
            # Re-check under the lock: a concurrent reset may have just
            # cleared the window (e.g. error callback storm while tier 1
            # rebuilds the client).
            now = time.time()
            self._poll_error_times = [
                t for t in self._poll_error_times
                if now - t <= config.poll_recovery_fail_window_seconds
            ]
            span = (
                self._poll_error_times[-1] - self._poll_error_times[0]
                if len(self._poll_error_times) >= 2 else 0
            )
            if span < config.poll_recovery_fail_window_seconds:
                return

            if self._poll_pool_resets >= config.poll_recovery_max_resets:
                logger.error(
                    "polling_still_failing_after_pool_resets - exiting for container restart",
                    resets=self._poll_pool_resets,
                    consecutive_errors=len(self._poll_error_times),
                    last_error=f"{type(exc).__name__}: {exc}",
                )
                health_checker.set_bot_alive(False)
                os._exit(1)

            self._poll_pool_resets += 1
            reset_no = self._poll_pool_resets
            logger.warning(
                "polling_error_storm - rebuilding httpx clients in place",
                reset_number=reset_no,
                max_resets=config.poll_recovery_max_resets,
                consecutive_errors=len(self._poll_error_times),
                last_error=f"{type(exc).__name__}: {exc}",
            )
            self._poll_error_times.clear()
            health_checker.set_recovery_in_progress(
                f"polling error storm - httpx client rebuild #{reset_no}"
            )
            await self._rebuild_poll_httpx_clients(reset_no)

    async def _rebuild_poll_httpx_clients(self, reset_no: int) -> None:
        """Force-fresh TCP/TLS connections for both PTB request objects.

        PTB's Bot holds two HTTPXRequest instances: _request[0] for getUpdates
        (pool size 1) and _request[1] for everything else. shutdown() closes
        the underlying httpx.AsyncClient; the next request calls initialize()
        which rebuilds it because is_closed is now True. The polling task and
        the network_retry_loop state machine stay untouched — we only swap the
        transport underneath them, avoiding the stop/start_polling edge cases
        (PTB suppresses PoolTimeout from its internal cleanup, and
        start_polling returns normally even when polling can't reach Telegram).
        """
        bot = self.application.bot
        rebuilt = 0
        for idx, req in enumerate(bot._request):
            try:
                await req.shutdown()
                await req.initialize()
                rebuilt += 1
            except Exception as e:
                # A half-closed client still gets rebuilt by initialize() on
                # next use; log and continue with the other request object.
                logger.warning(
                    "poll_httpx_client_rebuild_failed",
                    request_index=idx,
                    error=str(e),
                    error_type=type(e).__name__,
                )
        logger.info(
            "poll_httpx_clients_rebuilt",
            rebuilt=rebuilt,
            reset_number=reset_no,
        )

    def _polling_error_callback(self, exc: BaseException) -> None:
        """error_callback for updater.start_polling. PTB requires an ordinary
        (sync) function — a coroutine function raises TypeError at
        start_polling — and it must not raise either (PTB aborts the retry
        loop if it does). Schedule the async escalation on the running loop;
        a dropped scheduling (no running loop) is logged and skipped."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.error(
                "polling_error_callback_no_running_loop",
                error=f"{type(exc).__name__}: {exc}",
            )
            return
        task = loop.create_task(self._note_polling_error(exc))
        # Surface escalation failures without aborting PTB's retry loop.
        task.add_done_callback(_log_poll_recovery_task_failure)

    async def _error_handler(self, update: object, context: "ContextTypes.DEFAULT_TYPE"):
        """Global error handler with connection recovery."""
        error_str = str(context.error)
        logger.error("Unhandled error", error=error_str, update=str(update)[:200])

        error_lower = error_str.lower()

        # Recoverable network errors — try to restore MongoDB and keep going.
        # Fatal TLS/cert errors during polling are caught by FatalPollingDetector
        # (PTB routes polling errors to its own logger, not this handler).
        if any(keyword in error_lower for keyword in [
            'connection', 'timeout', 'network', 'unreachable',
        ]):
            logger.warning("Detected connection error, checking connections...")
            try:
                # Test MongoDB connection
                MongoDB.get_database().command('ping')
            except Exception as e:
                logger.error("MongoDB connection failed, reconnecting", error=str(e))
                MongoDB.close()
                MongoDB.get_database()

    async def start(self):
        """Start the bot."""
        if not self.application:
            await self.initialize()

        logger.info("Starting bot...")
        await self.application.initialize()
        await self.application.start()
        await self.application.updater.start_polling(
            allowed_updates=Update.ALL_TYPES,
            drop_pending_updates=True,  # Clear any pending updates from other instances
            # Fast polling recovery: PTB calls this for every getUpdates
            # exception. _note_polling_error escalates to in-place httpx pool
            # rebuild and then container exit when the storm persists.
            error_callback=self._polling_error_callback,
        )
        health_checker.set_bot_alive(True)
        logger.info("Bot started successfully")

        # Start the cluster probe background task. Best-effort: a probe start
        # failure never kills the bot (mirrors the MemoryService init pattern at
        # L156-169). Only starts when CLUSTER_PROBE_ENABLED=true AND
        # CLUSTER_PROBE_CHAT_ID is set — otherwise the service stays idle.
        if config.cluster_probe_enabled and config.cluster_probe_chat_id:
            try:
                await self.cluster_probe_service.start(self.application.bot)
            except Exception as e:
                logger.error(
                    "cluster_probe_start_failed_bot_continues",
                    error=str(e),
                    error_type=type(e).__name__,
                )
        else:
            logger.info(
                "cluster_probe_disabled",
                enabled=config.cluster_probe_enabled,
                chat_id_set=bool(config.cluster_probe_chat_id),
            )

        # Start the on-call precheck scheduler. Best-effort: failures never
        # kill the bot. Only starts when ONCALL_ENABLED=true AND
        # ONCALL_CHAT_ID is set. JiraOncallService.start() also refuses to
        # spawn the loop if ONCALL_BOT_USER_ID is in ADMIN_USER_IDS (guard
        # against accidentally giving the auto-investigation admin powers).
        if config.oncall_enabled and config.oncall_chat_id:
            try:
                await self.jira_oncall_service.start(self.application.bot, self)
            except Exception as e:
                logger.error(
                    "oncall_start_failed_bot_continues",
                    error=str(e),
                    error_type=type(e).__name__,
                )
        else:
            logger.info(
                "oncall_disabled",
                enabled=config.oncall_enabled,
                chat_id_set=bool(config.oncall_chat_id),
            )

    async def stop(self):
        """Stop the bot gracefully."""
        logger.info("Stopping bot...")
        health_checker.set_bot_alive(False)

        if self.application:
            await self.application.updater.stop()
            await self.application.stop()
            await self.application.shutdown()

        if self.holmes_service:
            await self.holmes_service.close()
            health_checker.set_holmes_ready(False)

        file_sender.reset_file_sender()

        if self.memory_service:
            await self.memory_service.close()

        if self.consolidator_service:
            try:
                await self.consolidator_service.stop()
            except Exception as e:
                logger.warning("consolidator_stop_failed", error=str(e))
            self.consolidator_service = None

        if self.distilled_fact_store:
            self.distilled_fact_store.stop_background_refresh()
            self.distilled_fact_store = None

        # Stop the cluster probe task before the Holmes executor shuts down
        # so the probe's subprocesses don't outlive the executor they were
        # spawned alongside.
        if getattr(self, "cluster_probe_service", None):
            try:
                await self.cluster_probe_service.stop()
            except Exception as e:
                logger.warning("cluster_probe_stop_failed", error=str(e))

        # Stop the on-call scheduler before the Holmes executor shuts down
        # so any in-flight investigation's subprocesses don't outlive the
        # executor they were spawned alongside.
        if getattr(self, "jira_oncall_service", None):
            try:
                await self.jira_oncall_service.stop()
            except Exception as e:
                logger.warning("oncall_stop_failed", error=str(e))

        # Shutdown the Holmes thread pool executor
        _holmes_executor.shutdown(wait=True)

        MongoDB.close()
        health_checker.set_mongodb_connected(False)

        logger.info("Bot stopped")


async def main():
    """Main entry point."""
    # Attach the fatal-polling detector to PTB's Updater logger. Polling errors
    # (SSL/cert/TLS handshake failures during getUpdates) are logged here and
    # never reach application.add_error_handler, so we hook the logger stream.
    logging.getLogger("telegram.ext.Updater").addHandler(FatalPollingDetector())

    # Start health check server first
    await health_checker.start()

    bot = TelegramBot()

    # Setup signal handlers for graceful shutdown (Unix only)
    loop = asyncio.get_running_loop()

    def signal_handler():
        logger.info("Received shutdown signal")
        asyncio.create_task(bot.stop())

    # Signal handlers not available on Windows
    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, signal_handler)
    except NotImplementedError:
        # Windows doesn't support add_signal_handler
        pass

    try:
        await bot.initialize()
        await bot.start()

        # Keep running until stopped with periodic health checks
        last_health_check = asyncio.get_event_loop().time()
        import time
        bot.last_update_time = time.time()  # Initialize

        while True:
            await asyncio.sleep(60)  # Check every minute

            # Periodic connection health check
            current_time = asyncio.get_event_loop().time()
            if current_time - last_health_check >= 300:  # Every 5 minutes
                try:
                    # Ping MongoDB to ensure connection is alive
                    MongoDB.get_database().command('ping')
                    logger.debug("MongoDB connection healthy")
                except Exception as e:
                    logger.error("MongoDB connection lost, reconnecting", error=str(e))
                    MongoDB.close()
                    MongoDB.get_database()  # Reconnect

                # Check if Telegram polling is stuck (no updates for N minutes).
                # This detects silent connection failures.
                #
                # Three-tier recovery (30 / 60 / 90 min):
                #   30 min → in-place restart (attempt #1)
                #   60 min → in-place restart (attempt #2; restart #1 didn't help)
                #   90 min → exit process so Docker's `restart: unless-stopped` starts a
                #            fresh container with fresh httpx/TCP connections
                #
                # We can't rely on exceptions from `stop()`/`start_polling()` to detect a
                # failed restart: PTB suppresses the `PoolTimeout` from its internal
                # `_get_updates_cleanup` during `stop()`, and `start_polling()` returns
                # normally even when the resulting polling task can't reach Telegram.
                # "No updates arrived since the last restart" is the only reliable signal.
                # `polling_restarts` is reset to 0 in `_update_tracker` when a real update
                # arrives, confirming the restart worked.
                time_since_update = time.time() - bot.last_update_time
                if time_since_update >= 5400:  # 90 minutes — two restarts already failed
                    logger.error(
                        "No Telegram updates for 90+ minutes - exiting for container restart",
                        minutes_idle=time_since_update / 60,
                        consecutive_restarts=bot.polling_restarts,
                    )
                    raise SystemExit(1)
                elif time_since_update >= 1800:  # 30+ minutes — try in-place restart
                    bot.polling_restarts += 1
                    logger.warning(
                        "No Telegram updates received for 30+ minutes - restarting polling",
                        minutes_idle=time_since_update / 60,
                        attempt=bot.polling_restarts,
                    )
                    health_checker.set_recovery_in_progress(
                        f"idle watchdog - in-place polling restart #{bot.polling_restarts}"
                    )
                    try:
                        await bot.application.updater.stop()
                        await asyncio.sleep(2)
                        await bot.application.updater.start_polling(
                            allowed_updates=Update.ALL_TYPES,
                            drop_pending_updates=False,  # Keep backlog — don't lose user messages
                            error_callback=bot._polling_error_callback,
                        )
                        logger.info("Telegram polling restarted successfully")
                        # NOTE: do NOT reset last_update_time here. If the restart worked,
                        # _update_tracker will update it when the next real update arrives,
                        # and _update_tracker resets polling_restarts to 0 at the same time.
                        # If the restart failed, last_update_time stays stale and the next
                        # watchdog trip will either restart again (at 60 min) or exit (at 90).
                    except Exception as restart_error:
                        logger.error(
                            "Failed to restart polling - exiting for container restart",
                            error=str(restart_error)
                        )
                        raise SystemExit(1)

                last_health_check = current_time

    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received")
    except Exception as e:
        logger.error("Fatal error", error=str(e))
        sys.exit(1)
    finally:
        await bot.stop()
        await health_checker.stop()


if __name__ == "__main__":
    # Import Update here to avoid circular import
    from telegram import Update
    from telegram.ext import ContextTypes

    asyncio.run(main())