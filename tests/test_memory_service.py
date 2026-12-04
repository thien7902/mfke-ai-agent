"""Tests for MemoryService — the Graphiti-backed knowledge retrieval layer.

Disabled-mode behaviour is tested with the real (non-mocked) MemoryService
constructor. Enabled-mode behaviour mocks Graphiti to avoid needing FalkorDB.
"""
import asyncio
import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.bot.services.memory_service import MemoryService


@pytest.mark.asyncio
async def test_disabled_service_is_noop():
    """When config.graphiti_memory_enabled is False, every method short-circuits."""
    with patch("src.bot.services.memory_service.bot_config") as cfg:
        cfg.graphiti_memory_enabled = False
        svc = MemoryService()
        await svc.initialize()
        assert svc._initialized is False
        assert await svc.retrieve_relevant("anything") == []
        assert await svc.add_episode("some text") is None
        await svc.close()


@pytest.mark.asyncio
async def test_retrieve_relevant_returns_empty_when_not_initialized():
    """Even if config is enabled, retrieve before initialize() returns []."""
    with patch("src.bot.services.memory_service.bot_config") as cfg:
        cfg.graphiti_memory_enabled = True
        svc = MemoryService()
        # Don't call initialize() — should not blow up, just return []
        assert await svc.retrieve_relevant("hello") == []


@pytest.mark.asyncio
async def test_retrieve_relevant_extracts_keywords_then_searches():
    """Keyword extraction runs first, then graphiti.search is called with the result."""
    with patch("src.bot.services.memory_service.bot_config") as cfg:
        cfg.graphiti_memory_enabled = True
        cfg.graphiti_falkor_mode = "server"
        cfg.graphiti_group_id = "global"

        svc = MemoryService()
        svc._initialized = True
        svc._anthropic = MagicMock()
        # Keyword extraction returns a distilled query
        svc._extract_keywords = AsyncMock(return_value="deploy kubernetes")

        # Mock graphiti.search returns EntityEdge-like objects with .fact
        edge1 = MagicMock()
        edge1.fact = "deploys use kubectl apply"
        edge2 = MagicMock()
        edge2.fact = "pods restart on crash"
        svc._graphiti = MagicMock()
        svc._graphiti.search = AsyncMock(return_value=[edge1, edge2])

        facts = await svc.retrieve_relevant("How do I deploy to k8s?", k=5)

        assert facts == ["deploys use kubectl apply", "pods restart on crash"]
        svc._graphiti.search.assert_awaited_once()
        # The search query passed to Graphiti should be the extracted keywords
        call_kwargs = svc._graphiti.search.call_args.kwargs
        assert call_kwargs["query"] == "deploy kubernetes"
        assert call_kwargs["num_results"] == 5
        # Search must target the same graph add_episode writes to (group_id),
        # otherwise it queries default_db and finds nothing.
        assert call_kwargs["group_ids"] == ["global"]


@pytest.mark.asyncio
async def test_retrieve_relevant_falls_back_to_raw_query_on_extraction_failure():
    """If keyword extraction raises, retrieve_relevant still searches with the raw query."""
    with patch("src.bot.services.memory_service.bot_config") as cfg:
        cfg.graphiti_memory_enabled = True
        cfg.graphiti_falkor_mode = "server"

        svc = MemoryService()
        svc._initialized = True
        svc._extract_keywords = AsyncMock(side_effect=Exception("boom"))
        svc._graphiti = MagicMock()
        svc._graphiti.search = AsyncMock(return_value=[])

        facts = await svc.retrieve_relevant("raw user query")
        assert facts == []
        call_kwargs = svc._graphiti.search.call_args.kwargs
        # Falls back to the raw user message
        assert call_kwargs["query"] == "raw user query"


@pytest.mark.asyncio
async def test_retrieve_relevant_empty_query_returns_empty():
    with patch("src.bot.services.memory_service.bot_config") as cfg:
        cfg.graphiti_memory_enabled = True
        svc = MemoryService()
        svc._initialized = True
        svc._graphiti = MagicMock()
        svc._graphiti.search = AsyncMock()
        assert await svc.retrieve_relevant("") == []
        assert await svc.retrieve_relevant("   ") == []
        svc._graphiti.search.assert_not_awaited()


@pytest.mark.asyncio
async def test_retrieve_relevant_swallows_search_errors():
    """Graphiti search failures should never break the bot — return [] instead."""
    with patch("src.bot.services.memory_service.bot_config") as cfg:
        cfg.graphiti_memory_enabled = True
        svc = MemoryService()
        svc._initialized = True
        svc._extract_keywords = AsyncMock(return_value="kw")
        svc._graphiti = MagicMock()
        svc._graphiti.search = AsyncMock(side_effect=RuntimeError("graph db down"))
        assert await svc.retrieve_relevant("q") == []


@pytest.mark.asyncio
async def test_add_episode_disabled_returns_none():
    with patch("src.bot.services.memory_service.bot_config") as cfg:
        cfg.graphiti_memory_enabled = False
        svc = MemoryService()
        assert await svc.add_episode("hello world") is None


@pytest.mark.asyncio
async def test_add_episode_passes_through_to_graphiti():
    with patch("src.bot.services.memory_service.bot_config") as cfg:
        cfg.graphiti_memory_enabled = True
        cfg.graphiti_group_id = "global"

        svc = MemoryService()
        svc._initialized = True

        # Mock the graphiti instance and the EpisodeType import inside add_episode
        fake_result = MagicMock()
        fake_result.uuid = "ep-123"
        svc._graphiti = MagicMock()
        svc._graphiti.add_episode = AsyncMock(return_value=fake_result)

        ref_time = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
        uuid_out = await svc.add_episode(
            text="some knowledge blob",
            source_description="telegram-addmemory",
            reference_time=ref_time,
            name="test-ep",
        )

        assert uuid_out == "ep-123"
        svc._graphiti.add_episode.assert_awaited_once()
        call_kwargs = svc._graphiti.add_episode.call_args.kwargs
        assert call_kwargs["name"] == "test-ep"
        assert call_kwargs["episode_body"] == "some knowledge blob"
        assert call_kwargs["source_description"] == "telegram-addmemory"
        assert call_kwargs["reference_time"] == ref_time
        assert call_kwargs["group_id"] == "global"


@pytest.mark.asyncio
async def test_add_episode_empty_text_returns_none():
    with patch("src.bot.services.memory_service.bot_config") as cfg:
        cfg.graphiti_memory_enabled = True
        svc = MemoryService()
        svc._initialized = True
        svc._graphiti = MagicMock()
        svc._graphiti.add_episode = AsyncMock()
        assert await svc.add_episode("") is None
        assert await svc.add_episode("   ") is None
        svc._graphiti.add_episode.assert_not_awaited()


@pytest.mark.asyncio
async def test_add_episode_raises_on_ingest_failure():
    """add_episode now re-raises so callers see the actual exception."""
    with patch("src.bot.services.memory_service.bot_config") as cfg:
        cfg.graphiti_memory_enabled = True
        svc = MemoryService()
        svc._initialized = True
        svc._graphiti = MagicMock()
        svc._graphiti.add_episode = AsyncMock(side_effect=RuntimeError("ingest failed"))
        with pytest.raises(RuntimeError, match="ingest failed"):
            await svc.add_episode("valid text")


@pytest.mark.asyncio
async def test_add_episode_auto_inits_then_raises_when_init_keeps_failing():
    """add_episode retries init on first use; if init still fails, RuntimeError surfaces."""
    with patch("src.bot.services.memory_service.bot_config") as cfg:
        cfg.graphiti_memory_enabled = True
        svc = MemoryService()
        svc._initialized = False
        svc.initialize = AsyncMock(side_effect=RuntimeError("embedder down"))
        with pytest.raises(RuntimeError, match="not initialized"):
            await svc.add_episode("valid text")
        svc.initialize.assert_awaited_once()


@pytest.mark.asyncio
async def test_add_episode_auto_init_recovers():
    """If the delayed init succeeds, add_episode proceeds instead of failing."""
    with patch("src.bot.services.memory_service.bot_config") as cfg:
        cfg.graphiti_memory_enabled = True
        cfg.graphiti_group_id = "global"

        svc = MemoryService()
        svc._initialized = False

        async def fake_initialize():
            svc._initialized = True

        svc.initialize = AsyncMock(side_effect=fake_initialize)

        fake_result = MagicMock()
        fake_result.uuid = "ep-999"
        svc._graphiti = MagicMock()
        svc._graphiti.add_episode = AsyncMock(return_value=fake_result)

        uuid_out = await svc.add_episode("recovered text")
        assert uuid_out == "ep-999"
        svc.initialize.assert_awaited_once()


def test_build_embedder_uses_config_defaults():
    """_build_embedder pulls model + dim from config and creds from env."""
    import os as _os
    with patch("src.bot.services.memory_service.bot_config") as cfg, \
         patch.dict(_os.environ, {
             "OPENAI_API_KEY": "sk-test",
             "OPENAI_API_BASE": "https://embed.test/v1",
         }):
        cfg.graphiti_embedding_model = "Vietnamese_Embedding"
        cfg.graphiti_embedding_dim = 1024

        # Fake OpenAIEmbedder/OpenAIEmbedderConfig to capture the kwargs passed
        seen = {}

        class FakeConfig:
            def __init__(self, **kwargs):
                seen["config"] = kwargs

        class FakeEmbedder:
            def __init__(self, config=None):
                seen["embedder"] = config

        svc = MemoryService()
        out = svc._build_embedder(FakeEmbedder, FakeConfig)

        # Returns the embedder instance
        assert out is not None
        # Embedder received the config object
        assert seen["embedder"] is not None
        # Config was built with the correct model + dim from graphiti config
        assert seen["config"]["embedding_model"] == "Vietnamese_Embedding"
        assert seen["config"]["embedding_dim"] == 1024
        assert seen["config"]["api_key"] == "sk-test"
        assert seen["config"]["base_url"] == "https://embed.test/v1"


@pytest.mark.asyncio
async def test_openai_generic_client_gets_structured_output_mode():
    """OpenAIGenericClient is constructed with the configured structured-output
    mode — gateways without native json_schema support return empty responses
    and /addmemory fails with EmptyResponseError; GRAPHITI_STRUCTURED_OUTPUT_MODE
    =json_object switches to prompt-injected schema."""
    with patch("src.bot.services.memory_service.bot_config") as cfg:
        cfg.graphiti_memory_enabled = True
        cfg.graphiti_falkor_mode = "server"
        cfg.graphiti_structured_output_mode = "json_object"

        svc = MemoryService()

        captured = {}

        class FakeClient:
            def __init__(self, config=None, structured_output_mode=None,
                         max_tokens=None):
                captured["mode"] = structured_output_mode
                captured["max_tokens"] = max_tokens
                self.client = MagicMock()

        class FakeGraphiti:
            def __init__(self, graph_driver=None, llm_client=None, embedder=None):
                captured["llm_client"] = llm_client

            async def build_indices_and_constraints(self):
                pass

        fake_driver = object()

        def fake_build_driver(FalkorDriver):
            return fake_driver

        cfg.graphiti_llm_max_tokens = 32768
        cfg.graphiti_disable_thinking = True

        with patch("src.bot.services.memory_service._import_graphiti") as imp, \
             patch.object(svc, "_build_driver", side_effect=fake_build_driver), \
             patch.object(svc, "_build_embedder", return_value=object()):
            imp.return_value = {
                "Graphiti": FakeGraphiti,
                "FalkorDriver": MagicMock(),
                "OpenAIGenericClient": FakeClient,
                "OpenAIEmbedder": MagicMock(),
                "OpenAIEmbedderConfig": MagicMock(),
                "LLMConfig": MagicMock(),
            }
            await svc._initialize_on_loop()

    assert captured["mode"] == "json_object"
    assert captured["max_tokens"] == 32768

@pytest.mark.asyncio
async def test_disable_thinking_wraps_completion_create():
    """GRAPHITI_DISABLE_THINKING wraps the OpenAI client's completion create
    so every graphiti extraction call sends enable_thinking=false (both vLLM
    chat_template_kwargs style and top-level) — reasoning-token budget burn
    is the root cause of EmptyResponseError on long /addmemory chunks."""
    from src.bot.services.memory_service import _wrap_llm_completions

    seen_kwargs = {}

    async def fake_create(**kwargs):
        seen_kwargs.update(kwargs)
        return MagicMock()

    chat = MagicMock()
    chat.completions.create = fake_create

    class FakeLLMClient:
        pass

    llm = FakeLLMClient()
    llm.client = MagicMock()
    llm.client.chat = chat

    _wrap_llm_completions(llm, max_tokens_override=262144, disable_thinking=True)
    await llm.client.chat.completions.create(model="m", messages=[])

    assert seen_kwargs["max_tokens"] == 262144
    extra = seen_kwargs["extra_body"]
    assert extra["chat_template_kwargs"]["enable_thinking"] is False
    assert extra["enable_thinking"] is False


@pytest.mark.asyncio
async def test_disable_thinking_preserves_existing_extra_body():
    """Wrapper must not clobber extra_body keys a caller already set."""
    from src.bot.services.memory_service import _wrap_llm_completions

    seen_kwargs = {}

    async def fake_create(**kwargs):
        seen_kwargs.update(kwargs)
        return MagicMock()

    chat = MagicMock()
    chat.completions.create = fake_create

    llm = MagicMock()
    llm.client.chat.completions.create = fake_create

    _wrap_llm_completions(llm, max_tokens_override=262144, disable_thinking=True)
    await llm.client.chat.completions.create(
        model="m", messages=[], extra_body={"keep": 1}
    )

    extra = seen_kwargs["extra_body"]
    assert extra["keep"] == 1
    assert extra["enable_thinking"] is False


@pytest.mark.asyncio
async def test_max_tokens_override_applies_even_when_caller_passes_lower():
    """Graphiti call sites (edge_operations etc.) pass max_tokens=16384
    explicitly, which defeats the constructor value. The wrapper must win."""
    from src.bot.services.memory_service import _wrap_llm_completions

    seen_kwargs = {}

    async def fake_create(**kwargs):
        seen_kwargs.update(kwargs)
        return MagicMock()

    llm = MagicMock()
    llm.client.chat.completions.create = fake_create

    _wrap_llm_completions(llm, max_tokens_override=262144, disable_thinking=False)
    await llm.client.chat.completions.create(model="m", messages=[], max_tokens=16384)

    assert seen_kwargs["max_tokens"] == 262144


@pytest.mark.asyncio
async def test_empty_response_logs_diagnostics(caplog):
    """When the gateway returns content='', the wrapper logs finish_reason
    and reasoning-token usage so the real cause is visible in bot logs."""
    from src.bot.services.memory_service import _wrap_llm_completions

    empty_resp = MagicMock()
    empty_resp.choices[0].message.content = ""
    empty_resp.choices[0].finish_reason = "length"
    empty_resp.model = "test-model"
    usage = MagicMock()
    usage.completion_tokens = 16384
    usage.completion_tokens_details.reasoning_tokens = 16380
    empty_resp.usage = usage

    async def fake_create(**kwargs):
        return empty_resp

    llm = MagicMock()
    llm.client.chat.completions.create = fake_create

    _wrap_llm_completions(llm, max_tokens_override=262144, disable_thinking=False)
    with caplog.at_level("ERROR"):
        resp = await llm.client.chat.completions.create(model="m", messages=[])
    assert resp is empty_resp  # response passes through untouched

    assert any("graphiti_empty_response" in r.message for r in caplog.records)
    # structlog's stdlib renderer serializes kwargs into the formatted msg
    assert any('"finish_reason": "length"' in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_nonempty_response_no_diagnostics(caplog):
    """Normal (non-empty) responses must not trigger the diagnostic log."""
    from src.bot.services.memory_service import _wrap_llm_completions

    ok_resp = MagicMock()
    ok_resp.choices[0].message.content = '{"nodes": []}'

    async def fake_create(**kwargs):
        return ok_resp

    llm = MagicMock()
    llm.client.chat.completions.create = fake_create

    _wrap_llm_completions(llm, max_tokens_override=262144, disable_thinking=False)
    with caplog.at_level("ERROR"):
        await llm.client.chat.completions.create(model="m", messages=[])
    assert not any("graphiti_empty_response" in r.message for r in caplog.records)
