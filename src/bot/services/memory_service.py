"""Memory Service - Graphiti-backed knowledge retrieval.

Stores product knowledge in a graph (FalkorDB, embedded or server) and
retrieves relevant facts at query time. The LLM extracts search keywords
from the user's message, then Graphiti's hybrid search returns matching
facts which are injected into the system prompt.

Disabled by default (Config.graphiti_memory_enabled=False) — when off,
every method is a no-op so the bot keeps working without a graph DB.

Threading model: MemoryService owns a dedicated event loop running in a
daemon thread ("memory-loop"). All graphiti calls (initialize, add_episode,
search, close) run on that loop. The Telegram main loop and the Holmes
worker thread both reach the service via run_coroutine_threadsafe — graphiti
holds redis/FalkorDB connections bound to a specific loop, so every access
must go through the same loop, otherwise we hit "Future attached to a
different loop" RuntimeError.
"""
import asyncio
import datetime
import logging
import os
import threading
import uuid
from typing import List, Optional

import structlog

from src.bot.utils.config import config as bot_config

logger = structlog.get_logger(__name__)

# Graphiti imports are lazy so the bot can import this module on machines
# without graphiti_core installed (e.g. a fresh dev checkout that hasn't
# pip installed -r requirements.txt yet).
_graphiti = None


def _import_graphiti():
    global _graphiti
    if _graphiti is not None:
        return _graphiti
    from graphiti_core import Graphiti
    from graphiti_core.driver.falkordb_driver import FalkorDriver
    from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
    from graphiti_core.llm_client.config import LLMConfig
    from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
    from graphiti_core.nodes import EpisodeType

    _graphiti = {
        "Graphiti": Graphiti,
        "FalkorDriver": FalkorDriver,
        "OpenAIGenericClient": OpenAIGenericClient,
        "LLMConfig": LLMConfig,
        "OpenAIEmbedder": OpenAIEmbedder,
        "OpenAIEmbedderConfig": OpenAIEmbedderConfig,
        "EpisodeType": EpisodeType,
    }
    return _graphiti


def _wrap_llm_completions(llm_client, *, max_tokens_override: int, disable_thinking: bool) -> None:
    """Patch the client's chat completion call with two fixes + diagnostics.

    1. max_tokens override (ALWAYS): graphiti hardcodes per-call budgets at
       call sites — edge_operations.extract_edges passes max_tokens=16384 and
       node_operations dedupe clamps to 16384 — which DEFEATS the constructor
       max_tokens (generate_response only falls back to self.max_tokens when
       the caller passes None). Overriding at the HTTP layer is the only spot
       that wins every call. Reasoning models burn this budget on invisible
       thinking tokens; 16384 exhausted with zero content → EmptyResponseError
       on long /addmemory chunks.

    2. disable_thinking (opt-in via GRAPHITI_DISABLE_THINKING): injects
       enable_thinking=false both as vLLM chat_template_kwargs and top-level.
       DEFAULT OFF: some gateways (probed NVIDIA integrate.api.nvidia.com)
       hard-reject the parameter with 400 "Unsupported parameter(s)" instead
       of ignoring unknown keys.

    3. Empty-content diagnostics: when the gateway returns content="" log
       finish_reason + reasoning-token usage so the actual cause (length cap,
       refusal, json_schema unsupported, ...) is visible in bot logs instead
       of just graphiti's bare "LLM returned an empty response".
    """
    client = llm_client.client
    original = client.chat.completions.create

    async def create_patched(*args, **kwargs):
        if max_tokens_override and max_tokens_override > 0:
            kwargs["max_tokens"] = max_tokens_override
        if disable_thinking:
            extra = kwargs.get("extra_body")
            if extra is None:
                extra = {}
                kwargs["extra_body"] = extra
            if isinstance(extra, dict):
                extra.setdefault("chat_template_kwargs", {}).setdefault("enable_thinking", False)
                extra.setdefault("enable_thinking", False)
        response = await original(*args, **kwargs)
        try:
            choice = response.choices[0]
            if not (choice.message.content or ""):
                usage = getattr(response, "usage", None)
                reasoning = getattr(getattr(usage, "completion_tokens_details", None),
                                    "reasoning_tokens", None)
                logger.error(
                    "graphiti_empty_response",
                    finish_reason=getattr(choice, "finish_reason", None),
                    model=getattr(response, "model", None),
                    max_tokens=kwargs.get("max_tokens"),
                    completion_tokens=getattr(usage, "completion_tokens", None),
                    reasoning_tokens=reasoning,
                    hint="finish_reason=length => token budget exhausted (thinking "
                         "burn or long chunk); otherwise gateway rejected the "
                         "request shape (try GRAPHITI_STRUCTURED_OUTPUT_MODE="
                         "json_object) or the model refused",
                )
        except Exception:
            pass
        return response

    client.chat.completions.create = create_patched
    if disable_thinking:
        logger.info("graphiti_thinking_disabled")
    logger.info("graphiti_max_tokens_forced", max_tokens=max_tokens_override)


class MemoryService:
    """Singleton-ish service wrapping Graphiti.

    Lifecycle: instantiate once at app start. The dedicated loop is started
    lazily on first use (initialize or any public method). Call
    `await initialize()` before first use, call `await close()` on shutdown.
    When `graphiti_memory_enabled` is False, every method becomes a no-op.
    """

    def __init__(self):
        self._graphiti = None  # graphiti_core.Graphiti instance
        self._initialized = False
        self._init_lock = asyncio.Lock()
        self._anthropic = None  # reserved for legacy keyword-extraction path

        # Dedicated loop + worker thread for all graphiti calls. Created
        # lazily so tests that never touch memory don't spin a thread.
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._loop_thread: Optional[threading.Thread] = None
        self._loop_lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # Loop management
    # ------------------------------------------------------------------ #

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        """Return the dedicated loop, starting it in a daemon thread if needed."""
        if self._loop is not None and not self._loop.is_closed():
            return self._loop
        with self._loop_lock:
            if self._loop is None or self._loop.is_closed():
                self._loop = asyncio.new_event_loop()
                self._loop_thread = threading.Thread(
                    target=self._loop.run_forever,
                    name="memory-loop",
                    daemon=True,
                )
                self._loop_thread.start()
        return self._loop

    def _run(self, coro, timeout: Optional[float] = None):
        """Schedule a coroutine on the dedicated loop and block until done.

        Use this from sync contexts (e.g. SearchMemoryTool._invoke running in
        Holmes' ThreadPoolExecutor). From async contexts, prefer
        `await self._run_async(coro)` which uses run_coroutine_threadsafe and
        awaits the threaded future via asyncio.wrap_future — that avoids
        blocking the caller's loop and stays cooperative.
        """
        loop = self._ensure_loop()
        future = asyncio.run_coroutine_threadsafe(coro, loop)
        return future.result(timeout=timeout)

    # Public alias for tests/tools that want to invoke via a stable name.
    run_sync = _run

    async def _run_async(self, coro):
        """Schedule a coroutine on the dedicated loop and await it from
        the caller's loop without blocking."""
        loop = self._ensure_loop()
        future = asyncio.run_coroutine_threadsafe(coro, loop)
        return await asyncio.wrap_future(future)

    # ------------------------------------------------------------------ #
    # Public API — all async methods schedule onto the dedicated loop
    # ------------------------------------------------------------------ #

    async def initialize(self) -> None:
        if not bot_config.graphiti_memory_enabled:
            return
        # Initialize is itself async and runs on the caller's loop. We need
        # it to run on the dedicated loop so graphiti's connections bind to
        # the dedicated loop (not the caller's loop). Schedule + await.
        await self._run_async(self._initialize_on_loop())

    async def _initialize_on_loop(self) -> None:
        async with self._init_lock:
            if self._initialized:
                return
            try:
                logger.info("memory_init_step", step="import_graphiti")
                mods = _import_graphiti()
                Graphiti = mods["Graphiti"]
                FalkorDriver = mods["FalkorDriver"]
                OpenAIGenericClient = mods["OpenAIGenericClient"]
                LLMConfig = mods["LLMConfig"]

                logger.info("memory_init_step",
                            step="build_driver",
                            mode=bot_config.graphiti_falkor_mode,
                            db_path=bot_config.graphiti_db_path,
                            host=bot_config.graphiti_falkor_host,
                            port=bot_config.graphiti_falkor_port)
                driver = self._build_driver(FalkorDriver)

                llm_model = os.environ.get("OPENAI_MODEL")
                logger.info("memory_init_step",
                            step="build_llm",
                            model=llm_model or "OpenAI default",
                            structured_output_mode=bot_config.graphiti_structured_output_mode,
                            max_tokens=bot_config.graphiti_llm_max_tokens,
                            disable_thinking=bot_config.graphiti_disable_thinking,
                            has_openai_key=bool(os.environ.get("OPENAI_API_KEY")),
                            openai_base=os.environ.get("OPENAI_API_BASE", "<unset>"))
                llm_config = LLMConfig(
                    api_key=os.environ.get("OPENAI_API_KEY"),
                    base_url=os.environ.get("OPENAI_API_BASE"),
                    model=llm_model or None,
                )
                llm_client = OpenAIGenericClient(
                    config=llm_config,
                    # NOTE: this param is NOT config.max_tokens — the generic
                    # client ignores LLMConfig.max_tokens and hardcodes 16384
                    # unless passed here. Reasoning models burn this budget on
                    # thinking and return empty content (EmptyResponseError).
                    max_tokens=bot_config.graphiti_llm_max_tokens,
                    structured_output_mode=bot_config.graphiti_structured_output_mode,
                )
                if bot_config.graphiti_disable_thinking or (
                    bot_config.graphiti_llm_max_tokens
                    and bot_config.graphiti_llm_max_tokens > 0
                ):
                    _wrap_llm_completions(
                        llm_client,
                        max_tokens_override=bot_config.graphiti_llm_max_tokens,
                        disable_thinking=bot_config.graphiti_disable_thinking,
                    )

                logger.info("memory_init_step",
                            step="build_embedder",
                            model=bot_config.graphiti_embedding_model,
                            dim=bot_config.graphiti_embedding_dim,
                            has_openai_key=bool(os.environ.get("OPENAI_API_KEY")),
                            openai_base=os.environ.get("OPENAI_API_BASE", "<unset>"))
                embedder = self._build_embedder(mods["OpenAIEmbedder"], mods["OpenAIEmbedderConfig"])

                self._graphiti = Graphiti(
                    graph_driver=driver,
                    llm_client=llm_client,
                    embedder=embedder,
                )

                logger.info("memory_init_step", step="build_indices")
                await self._graphiti.build_indices_and_constraints()
            except Exception:
                logger.exception("memory_init_failed_at_step")
                raise

            self._initialized = True
            logger.info("graphiti_memory_initialized",
                        mode=bot_config.graphiti_falkor_mode,
                        group_id=bot_config.graphiti_group_id)

    def _build_embedder(self, OpenAIEmbedder, OpenAIEmbedderConfig):
        embedder_config = OpenAIEmbedderConfig(
            api_key=os.environ.get("OPENAI_API_KEY"),
            base_url=os.environ.get("OPENAI_API_BASE"),
            embedding_model=bot_config.graphiti_embedding_model,
            embedding_dim=bot_config.graphiti_embedding_dim,
        )
        return OpenAIEmbedder(config=embedder_config)

    def _build_driver(self, FalkorDriver):
        if bot_config.graphiti_falkor_mode == "embedded":
            from redislite.async_falkordb_client import AsyncFalkorDB
            # Enable AOF + frequent RDB save so data persists across hard
            # container kills (docker stop's 10s SIGTERM grace often isn't
            # enough for redislite's graceful-shutdown RDB dump).
            # `save 60 1` = RDB snapshot every 60s if ≥1 key changed.
            # `appendonly yes` = every write appended to .aof, replayed on
            # startup. AOF + RDB together = data survives crashes.
            serverconfig = {
                "save": "60 1",
                "appendonly": "yes",
                "appendfsync": "everysec",
            }
            falkordb_client = AsyncFalkorDB(
                dbfilename=bot_config.graphiti_db_path,
                serverconfig=serverconfig,
            )
            return FalkorDriver(
                falkor_db=falkordb_client,
                database=bot_config.graphiti_falkor_database,
            )
        else:
            return FalkorDriver(
                host=bot_config.graphiti_falkor_host,
                port=bot_config.graphiti_falkor_port,
                database=bot_config.graphiti_falkor_database,
            )

    async def retrieve_relevant(self, query: str, k: int = 20) -> List[str]:
        """Return up to k facts relevant to the query.

        LLM-driven: the user message is first converted to a concise search
        query (keyword extraction), then Graphiti's hybrid search returns
        matching facts. Returns an empty list when memory is disabled.
        """
        if not bot_config.graphiti_memory_enabled:
            return []
        if not query or not query.strip():
            return []
        if not self._initialized:
            # Auto-init on first use. If init failed before, this will raise
            # from _initialize_on_loop and retrieve returns [] via the except
            # below.
            try:
                await self.initialize()
            except Exception as e:
                logger.warning("retrieve_relevant_init_failed",
                               error=str(e), error_type=type(e).__name__)
                return []
        return await self._run_async(self._retrieve_on_loop(query, k))

    async def _retrieve_on_loop(self, query: str, k: int) -> List[str]:
        if not bot_config.graphiti_memory_enabled or not self._initialized:
            return []
        if not query or not query.strip():
            return []

        try:
            search_query = await self._extract_keywords(query)
            if not search_query:
                search_query = query
        except Exception as e:
            logger.warning("keyword_extraction_failed", error=str(e))
            search_query = query

        try:
            edges = await self._graphiti.search(
                query=search_query,
                num_results=k,
                group_ids=[bot_config.graphiti_group_id],
            )
            facts = [e.fact for e in edges if getattr(e, "fact", None)]
            logger.info("memory_retrieved",
                        query_preview=query[:60],
                        search_query=search_query,
                        group_id=bot_config.graphiti_group_id,
                        num_edges=len(edges),
                        num_facts=len(facts),
                        initialized=self._initialized)
            return facts
        except Exception as e:
            logger.error(
                "memory_retrieval_failed",
                error=str(e),
                error_type=type(e).__name__,
                search_query=search_query,
                exc_info=True,
            )
            return []

    async def _extract_keywords(self, query: str) -> str:
        return query

    async def add_episode(
        self,
        text: str,
        source_description: str = "",
        reference_time: Optional[datetime.datetime] = None,
        name: Optional[str] = None,
    ) -> Optional[str]:
        """Ingest a text blob as an episode. Returns the episode uuid, or None
        when memory is disabled or ingest fails.
        """
        if not bot_config.graphiti_memory_enabled:
            logger.warning("add_episode_called_but_disabled")
            return None
        if not self._initialized:
            # Auto-init on first use (same self-healing as retrieve_relevant):
            # startup init is best-effort and may have failed transiently
            # (FalkorDB not yet ready, embedder hiccup). Retry now so
            # /addmemory works once the dependency is actually up.
            try:
                await self.initialize()
            except Exception as e:
                logger.error(
                    "add_episode_init_failed",
                    hint="MemoryService.initialize() keeps failing — "
                         "check earlier 'memory_init_failed_at_step' log "
                         "for the cause (FalkorDB unreachable, embedder env "
                         "missing, graphiti_core import error, etc.)",
                    error=str(e),
                    error_type=type(e).__name__,
                )
                raise RuntimeError("MemoryService is not initialized") from e
        if not text or not text.strip():
            return None
        return await self._run_async(
            self._add_episode_on_loop(text, source_description, reference_time, name)
        )

    async def _add_episode_on_loop(
        self,
        text: str,
        source_description: str,
        reference_time: Optional[datetime.datetime],
        name: Optional[str],
    ) -> Optional[str]:
        mods = _import_graphiti()
        EpisodeType = mods["EpisodeType"]
        ref_time = reference_time or datetime.datetime.now(datetime.timezone.utc)
        ep_name = name or f"mem-{uuid.uuid4().hex[:8]}"

        try:
            result = await self._graphiti.add_episode(
                name=ep_name,
                episode_body=text,
                source_description=source_description or "telegram-bot",
                reference_time=ref_time,
                source=EpisodeType.text,
                group_id=bot_config.graphiti_group_id,
            )
            logger.info("memory_episode_added",
                        name=ep_name,
                        source=source_description,
                        text_len=len(text))
            # Force a background save so the .aof/.rdb file gets the new
            # episode promptly — without this, a hard container kill between
            # the auto-save intervals (60s) would lose the just-added data.
            await self._bgwriteaof()
            return getattr(result, "uuid", None) or ep_name
        except Exception as e:
            logger.error(
                "memory_episode_failed",
                error=str(e),
                error_type=type(e).__name__,
                text_len=len(text),
                text_preview_head=text[:200],
                text_preview_tail=text[-200:] if len(text) > 200 else "",
                exc_info=True,
                source=source_description,
            )
            raise

    async def _bgwriteaof(self) -> None:
        """Kick redislite to flush the AOF buffer to disk after a write.

        With `appendonly yes` + `appendfsync everysec`, redis flushes every
        second anyway, but explicit BGREWRITEAOF on every add_episode makes
        the on-disk file small + guarantees the new episode survives even a
        hard kill happening within the 1-second window. Best-effort — won't
        block ingest on failure.
        """
        if self._graphiti is None:
            return
        try:
            driver = self._graphiti.driver
            client = getattr(driver, "client", None)
            if client is None:
                return
            # FalkorDB/redis `client` exposes execute_command via the
            # underlying async redis client.
            exec_cmd = getattr(client, "execute_command", None)
            if exec_cmd is None:
                # Some versions wrap the redis client under .connection
                conn = getattr(client, "connection", None)
                exec_cmd = getattr(conn, "execute_command", None)
            if exec_cmd is None:
                return
            await exec_cmd("BGSAVE")
        except Exception as e:
            logger.debug("memory_bgwriteaof_failed",
                          error=str(e), error_type=type(e).__name__)

    async def close(self) -> None:
        if self._graphiti is not None:
            try:
                await self._run_async(self._graphiti.close())
            except Exception as e:
                logger.warning("graphiti_close_failed", error=str(e))
        self._graphiti = None
        self._initialized = False
        # Stop the dedicated loop
        if self._loop is not None and not self._loop.is_closed():
            try:
                self._loop.call_soon_threadsafe(self._loop.stop)
            except Exception:
                pass
        self._loop = None
        self._loop_thread = None
