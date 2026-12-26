from __future__ import annotations

import json
from typing import Any

import httpx2
import pytest

from semcache_sdk import (
    AsyncClient,
    Client,
    GetOrSetMiss,
    Keyring,
    ObserveEvent,
    ProducedAnswer,
)

CACHE_ID = "01960000-0000-7000-8000-000000000001"


def _make_mock_transport(
    *,
    encrypted: bool = False,
    fail_get_status: int | None = None,
) -> tuple[
    httpx2.MockTransport,
    list[tuple[str, dict[str, Any]]],
    dict[tuple[str, str], tuple[str, str, int]],
]:
    recorded: list[tuple[str, dict[str, Any]]] = []
    store: dict[tuple[str, str], tuple[str, str, int]] = {}

    def handler(req: httpx2.Request) -> httpx2.Response:
        op = req.url.path.rsplit("/", 1)[-1]
        body = json.loads(req.content.decode("utf-8"))
        recorded.append((op, body))

        if op == "get":
            if fail_get_status is not None:
                return httpx2.Response(
                    fail_get_status,
                    json={
                        "title": "error",
                        "status": fail_get_status,
                        "detail": f"forced {fail_get_status}",
                        "kind": "unauthorized" if fail_get_status == 401 else "unavailable",
                    },
                )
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
                            "etag": "ab" * 32,
                            "revision": rev,
                            "probability": 0.98,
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
                json={"cache_id": CACHE_ID, "stored": True, "etag": "cd" * 32, "revision": rev},
            )

        raise AssertionError(f"unexpected op {op}")

    return httpx2.MockTransport(handler), recorded, store


def test_should_shadow_lookup_and_seed_in_sync_observe_mode() -> None:
    transport, recorded, _ = _make_mock_transport()
    events: list[ObserveEvent] = []

    with Client(
        endpoint="http://localhost:8080", api_key="semc_test", transport=transport
    ) as client:
        cache = client.cache(
            CACHE_ID,
            default_expire_in_seconds=3600,
            mode="observe",
            on_observe=events.append,
        )
        bundle = cache.bundle("handbook", "v1")

        first = bundle.get_or_set(
            "What is the refund window?",
            lambda: ProducedAnswer("30 days from purchase."),
        )
        assert isinstance(first, GetOrSetMiss)
        assert first.answer == "30 days from purchase."
        assert first.stored is True
        assert first.observed is not None
        assert first.observed.hit is False

        calls = 0

        def _produce_second() -> ProducedAnswer:
            nonlocal calls
            calls += 1
            return ProducedAnswer("Live answer: 30 days.")

        second = bundle.get_or_set("How many days to request a refund?", _produce_second)
        assert calls == 1
        assert isinstance(second, GetOrSetMiss)
        assert second.answer == "Live answer: 30 days."
        assert second.stored is False
        assert second.observed is not None
        assert second.observed.hit is True
        assert second.observed.cached_answer == "30 days from purchase."
        assert second.observed.live_answer == "Live answer: 30 days."
        assert second.observed.matched_by == "meaning"

    assert len(events) == 2
    assert len([op for op, _ in recorded if op == "set"]) == 1


def test_should_never_break_live_response_on_401_or_broken_callback_in_observe_mode() -> None:
    transport, _, _ = _make_mock_transport(fail_get_status=401)
    seen: list[ObserveEvent] = []

    def _broken_cb(ev: ObserveEvent) -> None:
        seen.append(ev)
        raise RuntimeError("observability backend down")

    with Client(
        endpoint="http://localhost:8080", api_key="semc_bad", transport=transport
    ) as client:
        bundle = client.cache(CACHE_ID, mode="observe", on_observe=_broken_cb).bundle("docs", "v1")
        out = bundle.get_or_set("SLA?", lambda: ProducedAnswer("99.9% uptime."))

    assert isinstance(out, GetOrSetMiss)
    assert out.answer == "99.9% uptime."
    assert out.degraded is True
    assert out.degrade_error is not None
    assert out.degrade_error.kind == "unauthorized"
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_should_run_async_observe_mode_with_encryption_and_async_callback() -> None:
    keyring = Keyring(Keyring.generate_key_base64())
    transport, _, store = _make_mock_transport(encrypted=True)
    events: list[ObserveEvent] = []

    async def _on_observe(ev: ObserveEvent) -> None:
        events.append(ev)

    async with AsyncClient(
        endpoint="http://localhost:8080",
        api_key="semc_test",
        transport=transport,
    ) as client:
        bundle = client.cache(
            CACHE_ID,
            keyring=keyring,
            mode="observe",
            on_observe=_on_observe,
        ).bundle("contracts", "v1")

        async def _p1() -> ProducedAnswer:
            return ProducedAnswer("60 days written notice.")

        async def _p2() -> ProducedAnswer:
            return ProducedAnswer("Live: 60 days.")

        await bundle.get_or_set("What is the notice period?", _p1)
        assert "60 days written notice." not in store[("contracts", "v1")][1]

        second = await bundle.get_or_set("Termination notice?", _p2)
        assert isinstance(second, GetOrSetMiss)
        assert second.answer == "Live: 60 days."
        assert second.observed is not None
        assert second.observed.hit is True
        assert second.observed.cached_answer == "60 days written notice."

    assert len(events) == 2


@pytest.mark.asyncio
async def test_should_propagate_produce_exception_cleanly_in_async_observe_mode() -> None:
    transport, _, _ = _make_mock_transport()

    async with AsyncClient(
        endpoint="http://localhost:8080",
        api_key="semc_test",
        transport=transport,
    ) as client:
        bundle = client.cache(CACHE_ID, mode="observe").bundle("docs", "v1")

        async def _boom() -> ProducedAnswer:
            raise ValueError("upstream llm failed")

        with pytest.raises(ValueError, match="upstream llm failed"):
            await bundle.get_or_set("Q?", _boom)


def test_should_reject_invalid_cache_mode() -> None:
    transport, _, _ = _make_mock_transport()
    with (
        Client(
            endpoint="http://localhost:8080", api_key="semc_test", transport=transport
        ) as client,
        pytest.raises(ValueError, match="mode must be"),
    ):
        client.cache(CACHE_ID, mode="invalid")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_should_preserve_live_answer_on_post_produce_errors_in_observe_mode() -> None:
    transport, _, _ = _make_mock_transport()
    events: list[ObserveEvent] = []

    with Client(
        endpoint="http://localhost:8080", api_key="semc_test", transport=transport
    ) as client:
        out_surr = client.get_or_set(
            CACHE_ID,
            bundle_id="docs",
            question="Q?",
            produce=lambda: ProducedAnswer("observe\ud800live"),
            mode="observe",
            on_observe=events.append,
        )
        assert isinstance(out_surr, GetOrSetMiss)
        assert out_surr.answer == "observe\ud800live"
        assert out_surr.stored is False
        assert out_surr.store_error is not None
        assert out_surr.store_error.kind == "invalid_input"

        bad_produced = ProducedAnswer("observe-bad-ttl")
        object.__setattr__(bad_produced, "expire_in_seconds", 0)
        out_ttl = client.get_or_set(
            CACHE_ID,
            bundle_id="docs",
            question="Q2?",
            produce=lambda: bad_produced,
            mode="observe",
            on_observe=events.append,
        )
        assert isinstance(out_ttl, GetOrSetMiss)
        assert out_ttl.answer == "observe-bad-ttl"
        assert out_ttl.stored is False
        assert out_ttl.store_error is not None
        assert out_ttl.store_error.kind == "invalid_input"

    async with AsyncClient(
        endpoint="http://localhost:8080", api_key="semc_test", transport=transport
    ) as aclient:

        async def _prod() -> ProducedAnswer:
            return ProducedAnswer("async-observe\ud800live")

        aout = await aclient.get_or_set(
            CACHE_ID,
            bundle_id="docs",
            question="Q3?",
            produce=_prod,
            mode="observe",
            on_observe=events.append,
        )
        assert isinstance(aout, GetOrSetMiss)
        assert aout.answer == "async-observe\ud800live"
        assert aout.stored is False
        assert aout.store_error is not None
        assert aout.store_error.kind == "invalid_input"

    assert len(events) == 3
    assert all(ev.store_error is not None for ev in events)
