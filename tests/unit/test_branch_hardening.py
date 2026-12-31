from __future__ import annotations

from typing import Any

import httpx2
import pytest

from semcache_sdk import AsyncClient, Client, GetOrSetMiss, ObserveEvent, ProducedAnswer
from semcache_sdk._http import resolve_trusted_redirect_endpoint
from semcache_sdk.integrations.anthropic import cached_anthropic_message
from semcache_sdk.integrations.langgraph import semcache_node, semcache_tool
from semcache_sdk.integrations.llamaindex import AsyncSemcacheQueryEngine, SemcacheQueryEngine
from semcache_sdk.integrations.openai import cached_openai_chat, cached_openai_response
from semcache_sdk.models import MAX_QUESTION_CHARS

CACHE_ID = "01960000-0000-7000-8000-000000000001"


def test_resolve_trusted_redirect_endpoint_handles_malformed_url_and_port() -> None:
    assert (
        resolve_trusted_redirect_endpoint(
            "https://eu-central-1.api.semcache.io:99999",
            "https://api.semcache.io",
        )
        is None
    )
    assert (
        resolve_trusted_redirect_endpoint(
            "https://[invalid-ipv6",
            "https://api.semcache.io",
        )
        is None
    )
    assert (
        resolve_trusted_redirect_endpoint(
            "https://eu-central-1.api.semcache.io",
            "https://api.semcache.io",
        )
        == "https://eu-central-1.api.semcache.io"
    )


def test_integrations_validate_expiry_options_upfront() -> None:
    transport = httpx2.MockTransport(lambda _req: httpx2.Response(500))
    client = Client(
        endpoint="http://127.0.0.1:18080",
        api_key="semc_test",
        transport=transport,
    )
    async_client = AsyncClient(
        endpoint="http://127.0.0.1:18080",
        api_key="semc_test",
        transport=transport,
    )
    bundle = client.cache(CACHE_ID).bundle("faq")
    async_bundle = async_client.cache(CACHE_ID).bundle("faq")

    called = False

    class DummyOpenAI:
        class _Api:
            def create(self, **_kwargs: Any) -> Any:
                nonlocal called
                called = True
                return None

        class _Chat:
            completions: DummyOpenAI._Api

            def __init__(self, api: DummyOpenAI._Api) -> None:
                self.completions = api

        responses = _Api()
        chat = _Chat(_Api())

    class DummyAnthropic:
        class _Messages:
            def create(self, **_kwargs: Any) -> Any:
                nonlocal called
                called = True
                return None

        messages = _Messages()

    class DummyEngine:
        def query(self, str_or_query_bundle: Any) -> str:
            nonlocal called
            called = True
            return "ok"

        async def aquery(self, str_or_query_bundle: Any) -> str:
            nonlocal called
            called = True
            return "ok"

    with pytest.raises(ValueError):
        cached_openai_response(bundle, DummyOpenAI(), question="Hi", expire_in_seconds=0)
    with pytest.raises(ValueError):
        cached_openai_chat(bundle, DummyOpenAI(), question="Hi", expire_in_seconds=-1)
    with pytest.raises(ValueError):
        cached_anthropic_message(
            bundle,
            DummyAnthropic(),
            question="Hi",
            expire_in_seconds=60,
            expire_at="2099-01-01T00:00:00Z",
        )
    def _noop_node(s: dict[str, Any]) -> dict[str, Any]:
        return s

    def _noop_tool(q: str) -> str:
        return q

    with pytest.raises(ValueError):
        semcache_node(bundle, _noop_node, expire_in_seconds=-10)
    with pytest.raises(ValueError):
        semcache_tool(bundle, _noop_tool, expire_in_seconds=0)
    with pytest.raises(ValueError):
        SemcacheQueryEngine(DummyEngine(), bundle, expire_in_seconds=-5)
    with pytest.raises(ValueError):
        AsyncSemcacheQueryEngine(DummyEngine(), async_bundle, expire_in_seconds=-5)

    assert not called


def test_sync_get_or_set_emits_observe_event_for_oversized_question() -> None:
    transport = httpx2.MockTransport(lambda _req: httpx2.Response(500))
    client = Client(
        endpoint="http://127.0.0.1:18080",
        api_key="semc_test",
        transport=transport,
    )
    events: list[ObserveEvent] = []
    oversized = "q" * (MAX_QUESTION_CHARS + 10)
    outcome = client.get_or_set(
        CACHE_ID,
        bundle_id="faq",
        question=oversized,
        produce=lambda: ProducedAnswer(answer="live answer"),
        mode="observe",
        on_observe=events.append,
    )
    assert isinstance(outcome, GetOrSetMiss)
    assert outcome.answer == "live answer"
    assert outcome.observed is not None
    assert len(events) == 1
    assert events[0].hit is False
    assert events[0].stored is False
    assert events[0].live_answer == "live answer"


@pytest.mark.asyncio
async def test_async_get_or_set_emits_observe_event_for_oversized_question() -> None:
    transport = httpx2.MockTransport(lambda _req: httpx2.Response(500))
    client = AsyncClient(
        endpoint="http://127.0.0.1:18080",
        api_key="semc_test",
        transport=transport,
    )
    events: list[ObserveEvent] = []

    async def produce() -> ProducedAnswer:
        return ProducedAnswer(answer="async live answer")

    oversized = "q" * (MAX_QUESTION_CHARS + 10)
    outcome = await client.get_or_set(
        CACHE_ID,
        bundle_id="faq",
        question=oversized,
        produce=produce,
        mode="observe",
        on_observe=events.append,
    )
    assert isinstance(outcome, GetOrSetMiss)
    assert outcome.answer == "async live answer"
    assert outcome.observed is not None
    assert len(events) == 1
    assert events[0].hit is False
    assert events[0].live_answer == "async live answer"
