from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest

from semcache_sdk import AsyncClient, Client, Keyring, ObserveEvent
from semcache_sdk.integrations import (
    AsyncSemcacheQueryEngine,
    SemcacheQueryEngine,
    async_cached_anthropic_message,
    async_cached_openai_chat,
    async_cached_openai_response,
    async_semcache_node,
    async_semcache_tool,
    cached_anthropic_message,
    cached_openai_chat,
    cached_openai_response,
    semcache_node,
    semcache_tool,
)

CACHE_ID = "01960000-0000-7000-8000-000000000001"


def _make_mock_transport(
    *,
    encrypted: bool = False,
) -> tuple[httpx2.MockTransport, list[tuple[str, dict[str, Any]]]]:
    recorded: list[tuple[str, dict[str, Any]]] = []
    store: dict[tuple[str, str], tuple[str, str, int]] = {}

    def handler(req: httpx2.Request) -> httpx2.Response:
        op = req.url.path.rsplit("/", 1)[-1]
        body = json.loads(req.content.decode("utf-8"))
        recorded.append((op, body))
        if op == "get":
            key = (body["bundle_id"], body.get("bundle_version", "default"))
            entry = store.get(key)
            if entry is None:
                return httpx2.Response(
                    200,
                    json={
                        "cache_id": CACHE_ID,
                        "encrypted": encrypted,
                        "candidates": [],
                        "reason": "no_entries",
                    },
                )
            q_stored, ans_stored, rev = entry
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "encrypted": encrypted,
                    "candidates": [
                        {
                            "question": q_stored,
                            "answer": ans_stored,
                            "etag": "ef" * 32,
                            "revision": rev,
                            "probability": 0.99,
                            "matched_by": (
                                "exact_text" if q_stored == body["question"] else "meaning"
                            ),
                        }
                    ],
                },
            )
        if op == "set":
            key = (body["bundle_id"], body.get("bundle_version", "default"))
            prev = store.get(key)
            rev = (prev[2] if prev else 0) + 1
            store[key] = (body["question"], body["answer"], rev)
            return httpx2.Response(
                200,
                json={"cache_id": CACHE_ID, "stored": True, "etag": "12" * 32, "revision": rev},
            )
        raise AssertionError(f"unexpected op {op}")

    return httpx2.MockTransport(handler), recorded


class _SyncCallableAPI:
    def __init__(self, fn: Any) -> None:
        self._fn = fn

    def create(self, **kwargs: Any) -> Any:
        return self._fn(**kwargs)


class _AsyncCallableAPI:
    def __init__(self, fn: Any) -> None:
        self._fn = fn

    async def create(self, **kwargs: Any) -> Any:
        return await self._fn(**kwargs)


class _SyncChatWrapper:
    def __init__(self, completions: _SyncCallableAPI) -> None:
        self.completions = completions


class _AsyncChatWrapper:
    def __init__(self, completions: _AsyncCallableAPI) -> None:
        self.completions = completions


class _FakeSyncOpenAI:
    def __init__(self) -> None:
        self.calls = 0
        self.responses = _SyncCallableAPI(self._create_response)
        self.chat = _SyncChatWrapper(_SyncCallableAPI(self._create_chat))

    def _create_response(self, **kwargs: Any) -> Any:
        self.calls += 1
        return SimpleNamespace(
            output_text=f"OpenAI response #{self.calls}",
            status="completed",
            output=[SimpleNamespace(type="message")],
        )

    def _create_chat(self, **kwargs: Any) -> Any:
        self.calls += 1
        if kwargs.get("force_tool_call"):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="tool_calls",
                        message=SimpleNamespace(content="", tool_calls=[{"id": "tc1"}]),
                    )
                ]
            )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=f"Chat answer #{self.calls}", tool_calls=None),
                )
            ]
        )


class _FakeAsyncOpenAI:
    def __init__(self) -> None:
        self.calls = 0
        self.responses = _AsyncCallableAPI(self._create_response)
        self.chat = _AsyncChatWrapper(_AsyncCallableAPI(self._create_chat))

    async def _create_response(self, **kwargs: Any) -> Any:
        self.calls += 1
        return SimpleNamespace(
            output_text=f"Async OpenAI #{self.calls}", status="completed", output=[]
        )

    async def _create_chat(self, **kwargs: Any) -> Any:
        self.calls += 1
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=f"Async chat #{self.calls}", tool_calls=None),
                )
            ]
        )


class _FakeSyncAnthropic:
    def __init__(self) -> None:
        self.calls = 0
        self.messages = _SyncCallableAPI(self._create)

    def _create(self, **kwargs: Any) -> Any:
        self.calls += 1
        if kwargs.get("force_tool_use"):
            return SimpleNamespace(
                stop_reason="tool_use",
                content=[SimpleNamespace(type="tool_use", id="tu1")],
            )
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text=f"Claude answer #{self.calls}")],
        )


class _FakeAsyncAnthropic:
    def __init__(self) -> None:
        self.calls = 0
        self.messages = _AsyncCallableAPI(self._create)

    async def _create(self, **kwargs: Any) -> Any:
        self.calls += 1
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text=f"Async Claude #{self.calls}")],
        )


class _FakeSyncQueryEngine:
    def __init__(self) -> None:
        self.calls = 0

    def query(self, str_or_query_bundle: Any) -> Any:
        self.calls += 1
        return SimpleNamespace(
            response=f"RAG answer #{self.calls}",
            source_nodes=["node-1"],
            metadata={"source": "policy.pdf"},
        )


class _FakeAsyncQueryEngine:
    def __init__(self) -> None:
        self.calls = 0

    async def aquery(self, str_or_query_bundle: Any) -> Any:
        self.calls += 1
        return SimpleNamespace(
            response=f"Async RAG #{self.calls}",
            source_nodes=["node-a"],
            metadata={"source": "contract.pdf"},
        )


def test_should_cache_openai_responses_and_chat_and_skip_tool_calls() -> None:
    transport, recorded = _make_mock_transport()
    fake_oai = _FakeSyncOpenAI()

    with Client(
        endpoint="http://localhost:8080", api_key="semc_test", transport=transport
    ) as client:
        bundle = client.cache(CACHE_ID).bundle("policy", "v1")

        r1 = cached_openai_response(
            bundle,
            fake_oai,
            question="What is the flood deductible?",
            model="gpt-5-mini",
            input="What is the flood deductible?",
        )
        assert r1.hit is False
        assert r1.stored is True
        assert r1.answer == "OpenAI response #1"

        r2 = cached_openai_response(
            bundle,
            fake_oai,
            question="How much is the flood deductible?",
            model="gpt-5-mini",
            input="How much is the flood deductible?",
        )
        assert r2.hit is True
        assert r2.matched_by == "meaning"
        assert r2.answer == "OpenAI response #1"
        assert fake_oai.calls == 1

        # Streaming rejected explicitly
        with pytest.raises(ValueError, match="stream=True"):
            cached_openai_response(
                bundle,
                fake_oai,
                question="Q?",
                model="gpt-5-mini",
                input="Q?",
                stream=True,
            )

        # Tool calls in Chat Completions are never stored
        chat_bundle = client.cache(CACHE_ID).bundle("chat-bundle", "v1")
        tc = cached_openai_chat(
            chat_bundle,
            fake_oai,
            question="Run tool?",
            model="gpt-4o",
            messages=[{"role": "user", "content": "Run tool?"}],
            force_tool_call=True,
        )
        assert tc.stored is False
        chat_sets = [op for op, b in recorded if op == "set" and b["bundle_id"] == "chat-bundle"]
        assert len(chat_sets) == 0


@pytest.mark.asyncio
async def test_should_cache_async_openai_and_anthropic_with_encryption() -> None:
    keyring = Keyring(Keyring.generate_key_base64())
    transport, _ = _make_mock_transport(encrypted=True)
    fake_oai = _FakeAsyncOpenAI()
    fake_ant = _FakeAsyncAnthropic()

    async with AsyncClient(
        endpoint="http://localhost:8080",
        api_key="semc_test",
        transport=transport,
    ) as client:
        cache = client.cache(CACHE_ID, keyring=keyring)

        o1 = await async_cached_openai_response(
            cache,
            fake_oai,
            bundle_id="sec-10k",
            bundle_version="fy2025",
            question="What was cloud revenue?",
            model="gpt-5-mini",
            input="What was cloud revenue?",
        )
        o2 = await async_cached_openai_response(
            cache,
            fake_oai,
            bundle_id="sec-10k",
            bundle_version="fy2025",
            question="Cloud revenue figure?",
            model="gpt-5-mini",
            input="Cloud revenue figure?",
        )
        assert o1.hit is False
        assert o2.hit is True
        assert o2.answer == "Async OpenAI #1"
        assert fake_oai.calls == 1

        c1 = await async_cached_openai_chat(
            cache,
            fake_oai,
            bundle_id="chat-async",
            bundle_version="v1",
            question="SLA?",
            model="gpt-4o",
            messages=[{"role": "user", "content": "SLA?"}],
        )
        assert c1.stored is True

        a1 = await async_cached_anthropic_message(
            cache,
            fake_ant,
            bundle_id="hipaa",
            bundle_version="2024",
            question="Breach notice window?",
            model="claude-sonnet-4-6",
            max_tokens=256,
            messages=[{"role": "user", "content": "Breach notice window?"}],
        )
        a2 = await async_cached_anthropic_message(
            cache,
            fake_ant,
            bundle_id="hipaa",
            bundle_version="2024",
            question="How many days to report a breach?",
            model="claude-sonnet-4-6",
            max_tokens=256,
            messages=[{"role": "user", "content": "How many days to report a breach?"}],
        )
        assert a1.hit is False
        assert a2.hit is True
        assert a2.answer == "Async Claude #1"
        assert fake_ant.calls == 1


def test_should_skip_anthropic_tool_use_and_support_observe_mode() -> None:
    transport, _ = _make_mock_transport()
    fake_ant = _FakeSyncAnthropic()
    events: list[ObserveEvent] = []

    with Client(
        endpoint="http://localhost:8080", api_key="semc_test", transport=transport
    ) as client:
        bundle = client.cache(CACHE_ID).bundle("msa", "v1")
        tool_res = cached_anthropic_message(
            bundle,
            fake_ant,
            question="Call lookup?",
            model="claude-sonnet-4-6",
            max_tokens=128,
            messages=[],
            force_tool_use=True,
        )
        assert tool_res.stored is False

        first = cached_anthropic_message(
            bundle,
            fake_ant,
            question="Liability cap?",
            mode="observe",
            on_observe=events.append,
            model="claude-sonnet-4-6",
            max_tokens=128,
            messages=[],
        )
        second = cached_anthropic_message(
            bundle,
            fake_ant,
            question="What is the limitation of liability?",
            mode="observe",
            on_observe=events.append,
            model="claude-sonnet-4-6",
            max_tokens=128,
            messages=[],
        )
        assert first.answer == "Claude answer #2"
        assert second.answer == "Claude answer #3"
        assert second.observed is not None
        assert second.observed.hit is True
        assert second.observed.cached_answer == "Claude answer #2"
        assert len(events) == 2


def test_should_wrap_langgraph_node_and_agent_tool_safely() -> None:
    transport, recorded = _make_mock_transport()
    node_calls = 0

    def _answer_node(state: dict[str, Any]) -> dict[str, Any]:
        nonlocal node_calls
        node_calls += 1
        return {"answer": f"Node answer #{node_calls}", "citations": ["p.12"]}

    with Client(
        endpoint="http://localhost:8080", api_key="semc_test", transport=transport
    ) as client:
        cache = client.cache(CACHE_ID)
        cached_node = semcache_node(cache, _answer_node)

        # Missing bundle_id passes straight through without calling Semcache
        pass_through = cached_node({"question": "Hello?"})
        assert pass_through["answer"] == "Node answer #1"
        assert len(recorded) == 0

        # cacheable=False bypasses Semcache
        private_res = cached_node(
            {"question": "Private?", "bundle_id": "docs", "cacheable": False}
        )
        assert private_res["answer"] == "Node answer #2"
        assert len(recorded) == 0

        # Miss preserves extra keys and populates cache
        miss = cached_node(
            {"question": "What is the SLA?", "bundle_id": "docs", "bundle_version": "v1"}
        )
        assert miss["answer"] == "Node answer #3"
        assert miss["citations"] == ["p.12"]
        assert miss["semcache"]["hit"] is False
        assert miss["semcache"]["stored"] is True

        # Rephrased hit skips node execution completely
        hit = cached_node(
            {"question": "Uptime SLA percentage?", "bundle_id": "docs", "bundle_version": "v1"}
        )
        assert hit["answer"] == "Node answer #3"
        assert hit["semcache"]["hit"] is True
        assert node_calls == 3

        # Read-only agent tool wrapper
        tool_calls = 0

        def _lookup(q: str) -> str:
            nonlocal tool_calls
            tool_calls += 1
            return f"Tool answer #{tool_calls} for {q}"

        wrapped_tool = semcache_tool(cache.bundle("faq", "v1"), _lookup)
        assert wrapped_tool("Refunds?") == "Tool answer #1 for Refunds?"
        assert wrapped_tool("How do refunds work?") == "Tool answer #1 for Refunds?"
        assert tool_calls == 1


@pytest.mark.asyncio
async def test_should_wrap_async_langgraph_node_and_tool_and_llamaindex_engines() -> None:
    transport, _ = _make_mock_transport()
    node_calls = 0

    async def _async_node(state: dict[str, Any]) -> dict[str, Any]:
        nonlocal node_calls
        node_calls += 1
        return {"answer": f"Async node #{node_calls}"}

    tool_calls = 0

    async def _async_tool(q: str) -> str:
        nonlocal tool_calls
        tool_calls += 1
        return f"Async tool #{tool_calls}"

    async with AsyncClient(
        endpoint="http://localhost:8080",
        api_key="semc_test",
        transport=transport,
    ) as client:
        bundle = client.cache(CACHE_ID).bundle("sop", "v1")
        wrapped_node = async_semcache_node(bundle, _async_node)
        r1 = await wrapped_node({"question": "Escalation path?"})
        r2 = await wrapped_node({"question": "How do we escalate incidents?"})
        assert r1["answer"] == "Async node #1"
        assert r2["answer"] == "Async node #1"
        assert r2["semcache"]["hit"] is True
        assert node_calls == 1

        wrapped_tool = async_semcache_tool(
            client.cache(CACHE_ID).bundle("tool-b", "v1"), _async_tool
        )
        assert await wrapped_tool("Q1") == "Async tool #1"
        assert await wrapped_tool("Q1 rephrased") == "Async tool #1"
        assert tool_calls == 1

        # Async LlamaIndex query engine wrapper + version bump
        raw_engine = _FakeAsyncQueryEngine()
        engine_v1 = AsyncSemcacheQueryEngine(
            raw_engine, client.cache(CACHE_ID).bundle("llama", "v1")
        )
        q1 = await engine_v1.aquery("Notice period?")
        q2 = await engine_v1.aquery(SimpleNamespace(query_str="Termination notice?"))
        assert str(q1) == "Async RAG #1"
        assert q1.source_nodes == ["node-a"]
        assert q2.cached.hit is True
        assert str(q2) == "Async RAG #1"
        assert raw_engine.calls == 1

        engine_v2 = engine_v1.with_version("v2")
        q3 = await engine_v2.aquery("Notice period?")
        assert q3.cached.hit is False
        assert str(q3) == "Async RAG #2"
        assert raw_engine.calls == 2


def test_should_wrap_sync_llamaindex_query_engine_with_versioning() -> None:
    transport, _ = _make_mock_transport()
    raw_engine = _FakeSyncQueryEngine()

    with Client(
        endpoint="http://localhost:8080", api_key="semc_test", transport=transport
    ) as client:
        engine = SemcacheQueryEngine(raw_engine, client.cache(CACHE_ID).bundle("handbook", "v1"))
        r1 = engine.query("Travel reimbursement?")
        r2 = engine.query("How are travel expenses reimbursed?")
        assert str(r1) == "RAG answer #1"
        assert r1.source_nodes == ["node-1"]
        assert r2.cached.hit is True
        assert str(r2) == "RAG answer #1"
        assert raw_engine.calls == 1

        r3 = engine.with_version("v2").query("Travel reimbursement?")
        assert r3.cached.hit is False
        assert str(r3) == "RAG answer #2"
        assert raw_engine.calls == 2
