from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any

import httpx2
import pytest

from semcache_sdk import AsyncClient, Client, GetOrSetMiss, Keyring, ObserveEvent, ProducedAnswer
from semcache_sdk._http import resolve_trusted_redirect_endpoint
from semcache_sdk.crypto import encrypt_envelope
from semcache_sdk.integrations.anthropic import cached_anthropic_message
from semcache_sdk.integrations.langgraph import async_semcache_node, semcache_node, semcache_tool
from semcache_sdk.integrations.llamaindex import AsyncSemcacheQueryEngine, SemcacheQueryEngine
from semcache_sdk.integrations.openai import cached_openai_chat, cached_openai_response
from semcache_sdk.models import MAX_QUESTION_CHARS, validate_positive_seconds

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


def test_p3_validation_blank_question_str_sequences_and_bundle_override() -> None:
    # BB-264: floats (including nan/inf/3600.0) are rejected for expire_in_seconds.
    with pytest.raises(ValueError):
        validate_positive_seconds(3600.0, name="expire_in_seconds")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        validate_positive_seconds(float("nan"), name="expire_in_seconds")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        validate_positive_seconds(float("inf"), name="expire_in_seconds")  # type: ignore[arg-type]

    # BB-266: blank/control-only question bypasses /get instead of hitting 400.
    calls: list[str] = []

    def handler(req: httpx2.Request) -> httpx2.Response:
        calls.append(str(req.url))
        return httpx2.Response(500)

    client = Client(
        endpoint="http://127.0.0.1:18080",
        api_key="semc_test",
        transport=httpx2.MockTransport(handler),
    )
    outcome = client.get_or_set(
        CACHE_ID,
        bundle_id="faq",
        question="\x00\x01   ",
        produce=lambda: ProducedAnswer("live fallback"),
    )
    assert isinstance(outcome, GetOrSetMiss)
    assert outcome.answer == "live fallback"
    assert outcome.stored is False
    assert calls == []

    # BB-271: bare str rejected by sequence parameters instead of character-splitting.
    with pytest.raises(TypeError):
        client.delete_bundles(CACHE_ID, "hr")
    with pytest.raises(TypeError):
        client.upsert_bundle_metadata(CACHE_ID, bundle_id="hr", tags="public")
    with pytest.raises(TypeError):
        client.golden_copy_version(
            CACHE_ID, bundle_id="hr", from_version="v1", to_version="v2", questions="What?"
        )

    # BB-270: overriding bundle_id on a BundleHandle must NOT carry over old bundle_version.
    seen_versions: list[str | None] = []

    def ver_handler(req: httpx2.Request) -> httpx2.Response:
        import json

        body = json.loads(req.content)
        seen_versions.append(body.get("bundle_version"))
        return httpx2.Response(
            200,
            json={"cache_id": CACHE_ID, "encrypted": False, "candidates": []},
        )

    c2 = Client(
        endpoint="http://127.0.0.1:18080",
        api_key="semc_test",
        transport=httpx2.MockTransport(ver_handler),
    )
    handbook = c2.cache(CACHE_ID).bundle("handbook", "sha256:handbook-v1")
    from semcache_sdk.integrations._common import resolve_sync_bundle

    pricing = resolve_sync_bundle(handbook, bundle_id="pricing")
    assert pricing.bundle_id == "pricing"
    assert pricing.bundle_version is None


def test_p3_undecryptable_match_degrades_without_overwriting_cache() -> None:
    # BB-267: wrong-key match surfaces undecryptable_count and skips self.set overwrite.
    right_kr = Keyring(Keyring.generate_key_base64())
    wrong_kr = Keyring(Keyring.generate_key_base64())
    env_bytes = encrypt_envelope(
        right_kr,
        CACHE_ID,
        "contracts",
        "default",
        "What is the SLA?",
        "99.95%",
    )
    enc_b64 = base64.b64encode(env_bytes).decode("ascii")
    paths: list[str] = []

    def handler(req: httpx2.Request) -> httpx2.Response:
        paths.append(req.url.path)
        if req.url.path.endswith("/get"):
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "encrypted": True,
                    "served_bundle_version": "default",
                    "candidates": [
                        {
                            "question": "What is the SLA?",
                            "answer": enc_b64,
                            "etag": "e1",
                            "probability": 1.0,
                            "matched_by": "exact",
                        }
                    ],
                },
            )
        return httpx2.Response(200, json={"cache_id": CACHE_ID, "stored": True})

    client = Client(
        endpoint="http://127.0.0.1:18080",
        api_key="semc_test",
        keyring=wrong_kr,
        transport=httpx2.MockTransport(handler),
    )
    outcome = client.get_or_set(
        CACHE_ID,
        bundle_id="contracts",
        question="What is the SLA?",
        produce=lambda: ProducedAnswer("Fresh answer"),
    )
    assert isinstance(outcome, GetOrSetMiss)
    assert outcome.degraded is True
    assert outcome.stored is False
    assert outcome.undecryptable_count == 1
    assert outcome.degrade_error is not None
    assert not any(p.endswith("/set") for p in paths)


@pytest.mark.asyncio
async def test_p3_langgraph_node_supports_dataclass_state_with_config_arg() -> None:
    # BB-268: non-Mapping state objects (dataclass/Pydantic) work without binding `config` as state.
    @dataclass
    class QAState:
        question: str
        bundle_id: str = "handbook"
        cacheable: bool = True

    def handler(req: httpx2.Request) -> httpx2.Response:
        if req.url.path.endswith("/get"):
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "encrypted": False,
                    "candidates": [
                        {
                            "question": "What is the refund policy?",
                            "answer": "30 days.",
                            "etag": "e1",
                            "probability": 1.0,
                            "matched_by": "exact",
                        }
                    ],
                },
            )
        return httpx2.Response(500)

    c_sync = Client(
        endpoint="http://127.0.0.1:18080",
        api_key="semc_test",
        transport=httpx2.MockTransport(handler),
    )
    c_async = AsyncClient(
        endpoint="http://127.0.0.1:18080",
        api_key="semc_test",
        transport=httpx2.MockTransport(handler),
    )
    called = 0

    def my_node(state: QAState, config: dict[str, Any]) -> dict[str, Any]:
        nonlocal called
        called += 1
        return {"answer": f"live:{state.question}:{config['tag']}"}

    async def my_async_node(state: QAState, config: dict[str, Any]) -> dict[str, Any]:
        nonlocal called
        called += 1
        return {"answer": f"live:{state.question}:{config['tag']}"}

    wrapped_sync = semcache_node(c_sync.cache(CACHE_ID), my_node)
    out_sync = wrapped_sync(QAState("What is the refund policy?"), {"tag": "cfg"})
    assert out_sync["answer"] == "30 days."
    assert out_sync["semcache"]["hit"] is True

    wrapped_async = async_semcache_node(c_async.cache(CACHE_ID), my_async_node)
    out_async = await wrapped_async(QAState("What is the refund policy?"), {"tag": "cfg"})
    assert out_async["answer"] == "30 days."
    assert out_async["semcache"]["hit"] is True
    assert called == 0
