from __future__ import annotations

import asyncio
import base64
import copy
import email.utils
import json
import pickle
import threading
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import httpx2
import pytest

from semcache_sdk import (
    DEFAULT_BUNDLE_VERSION,
    DEFAULT_ENDPOINT,
    MAX_QUESTION_CHARS,
    AsyncClient,
    Client,
    GetOrSetHit,
    GetOrSetMiss,
    Keyring,
    ProducedAnswer,
    RegionInfo,
    RegionsResult,
    RetryPolicy,
    SemcacheError,
    encrypt_envelope,
    regional_endpoint,
    sanitize_question,
)
from semcache_sdk._http import (
    compute_backoff,
    decode_error_response,
    parse_retry_after,
    validate_endpoint,
)

CACHE_ID = "01960000-0000-7000-8000-000000000001"


def _make_plumbing_handler(
    captured: list[tuple[str, str, dict[str, Any] | None]],
    *,
    keyring: Keyring | None = None,
) -> Any:
    def handler(req: httpx2.Request) -> httpx2.Response:
        body: dict[str, Any] | None = (
            json.loads(req.content.decode("utf-8")) if req.content else None
        )
        captured.append((req.method, req.url.path, body))

        if req.method == "GET" and req.url.path == "/v1/regions":
            return httpx2.Response(
                200,
                json={
                    "global_endpoint": "https://api.semcache.io",
                    "regions": [
                        {
                            "id": "us-east-1",
                            "label": "US East (Virginia)",
                            "short_label": "US East",
                            "endpoint": "https://us-east-1.api.semcache.io",
                            "accepts_new_caches": True,
                        },
                        {
                            "id": "eu-central-1",
                            "label": "EU Central (Frankfurt)",
                            "short_label": "EU Central",
                            "endpoint": "https://eu-central-1.api.semcache.io",
                            "accepts_new_caches": False,
                        },
                    ],
                },
            )

        op = req.url.path.rsplit("/", 1)[-1]
        if op == "set":
            return httpx2.Response(
                200,
                json={"cache_id": CACHE_ID, "stored": True, "etag": "aa" * 32, "revision": 1},
            )
        if op == "get":
            ans = "A"
            enc = False
            if keyring is not None:
                ver = str((body or {}).get("bundle_version", DEFAULT_BUNDLE_VERSION))
                ans = base64.b64encode(
                    encrypt_envelope(keyring, CACHE_ID, "b1", ver, "Q?", "A")
                ).decode("ascii")
                enc = True
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "encrypted": enc,
                    "candidates": [
                        {
                            "question": "Q?",
                            "answer": ans,
                            "etag": "aa" * 32,
                            "probability": 1.0,
                            "matched_by": "exact_text",
                            "revision": 2,
                        }
                    ],
                },
            )
        if op == "delete":
            return httpx2.Response(200, json={"cache_id": CACHE_ID, "deleted": True})
        if op == "delete-bundle":
            return httpx2.Response(200, json={"cache_id": CACHE_ID, "deleted": True})
        if op == "versions":
            return httpx2.Response(
                200,
                json={
                    "items": [
                        {
                            "bundle_version": "v2",
                            "first_seen_at": "2026-02-01T00:00:00Z",
                            "previous_version": "v1",
                        }
                    ],
                    "next_cursor": None,
                },
            )
        if op == "diff":
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "encrypted": False,
                    "question": "Q?",
                    "from": {
                        "bundle_version": "v1",
                        "candidate": {
                            "question": "Q?",
                            "answer": "old",
                            "etag": "11" * 32,
                            "probability": 1.0,
                            "matched_by": "exact_text",
                            "revision": 1,
                        },
                        "answer_digest": "d1",
                    },
                    "to": {
                        "bundle_version": "v2",
                        "candidate": {
                            "question": "Q?",
                            "answer": "new",
                            "etag": "22" * 32,
                            "probability": 0.98,
                            "matched_by": "meaning",
                            "revision": 2,
                        },
                        "answer_digest": "d2",
                    },
                    "answer_changed": True,
                },
            )
        if op == "entries":
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "encrypted": False,
                    "items": [
                        {
                            "id": "01960000-0000-7000-8000-000000000099",
                            "bundle_id": "b1",
                            "bundle_version": "v1",
                            "question": "Q?",
                            "answer": "A",
                            "answer_bytes": 1,
                            "etag": "aa" * 32,
                            "revision": 3,
                            "created_at": "2026-01-01T00:00:00Z",
                            "updated_at": "2026-01-01T00:00:00Z",
                            "expires_at": None,
                        }
                    ],
                    "next_cursor": None,
                },
            )
        if op == "bundles":
            return httpx2.Response(
                200,
                json={
                    "items": [
                        {
                            "bundle_id": "b1",
                            "created_at": "2026-01-01T00:00:00Z",
                            "version_count": 2,
                            "entry_count": 4,
                        }
                    ],
                    "next_cursor": None,
                },
            )
        return httpx2.Response(404)

    return handler


def test_should_support_all_nine_plumbing_endpoints_sync() -> None:
    captured: list[tuple[str, str, dict[str, Any] | None]] = []
    with Client(
        "http://localhost:8080",
        "semc_test",
        transport=httpx2.MockTransport(_make_plumbing_handler(captured)),
    ) as client:
        assert client.endpoint == "http://localhost:8080"

        regions = client.list_regions()
        assert regions == RegionsResult(
            global_endpoint="https://api.semcache.io",
            regions=(
                RegionInfo(
                    id="us-east-1",
                    label="US East (Virginia)",
                    short_label="US East",
                    endpoint="https://us-east-1.api.semcache.io",
                    accepts_new_caches=True,
                ),
                RegionInfo(
                    id="eu-central-1",
                    label="EU Central (Frankfurt)",
                    short_label="EU Central",
                    endpoint="https://eu-central-1.api.semcache.io",
                    accepts_new_caches=False,
                ),
            ),
        )

        set_res = client.set(
            CACHE_ID, bundle_id="b1", bundle_version="v1", question="Q?", answer="A"
        )
        assert set_res.stored is True
        assert set_res.revision == 1

        get_res = client.get(
            CACHE_ID, bundle_id="b1", bundle_version="v1", question="Q?", consistent=True
        )
        assert get_res.candidates[0].answer == "A"
        assert get_res.candidates[0].revision == 2
        assert not hasattr(get_res, "threshold_applied")

        assert client.delete(CACHE_ID, bundle_id="b1", bundle_version="v1", question="Q?") is True
        assert client.delete_bundle(CACHE_ID, bundle_id="b1") is True

        diff_res = client.diff(
            CACHE_ID, bundle_id="b1", from_version="v1", to_version="v2", question="Q?"
        )
        assert diff_res.answer_changed is True
        assert not hasattr(diff_res, "threshold")
        assert diff_res.to_side.candidate is not None
        assert diff_res.to_side.candidate.matched_by == "meaning"

        entries = client.list_entries(
            CACHE_ID,
            bundle_id="b1",
            bundle_version="v1",
            match="*Q*",
            include_answers=True,
            all_versions=True,
            limit=10,
            cursor="c0",
            consistent=True,
        )
        assert len(entries.items) == 1
        assert entries.items[0].revision == 3

        bundles = client.list_bundles(CACHE_ID, match="b*", limit=10, cursor="c0", consistent=True)
        assert bundles.items[0].entry_count == 4

        versions = client.bundle_versions(CACHE_ID, bundle_id="b1", limit=10, cursor="c0")
        assert versions.items[0].bundle_version == "v2"
        assert versions.items[0].previous_version == "v1"

    methods_and_paths = [(m, p) for m, p, _ in captured]
    assert methods_and_paths == [
        ("GET", "/v1/regions"),
        ("POST", f"/v1/caches/{CACHE_ID}/set"),
        ("POST", f"/v1/caches/{CACHE_ID}/get"),
        ("POST", f"/v1/caches/{CACHE_ID}/delete"),
        ("POST", f"/v1/caches/{CACHE_ID}/delete-bundle"),
        ("POST", f"/v1/caches/{CACHE_ID}/diff"),
        ("POST", f"/v1/caches/{CACHE_ID}/entries"),
        ("POST", f"/v1/caches/{CACHE_ID}/bundles"),
        ("POST", f"/v1/caches/{CACHE_ID}/versions"),
    ]
    get_and_diff_bodies = [
        body for _, path, body in captured if path.endswith("/get") or path.endswith("/diff")
    ]
    assert len(get_and_diff_bodies) == 2
    for body in get_and_diff_bodies:
        assert body is not None
        assert "threshold" not in body


async def test_should_support_all_nine_plumbing_endpoints_async() -> None:
    captured: list[tuple[str, str, dict[str, Any] | None]] = []
    async with AsyncClient(
        "http://localhost:8080",
        "semc_test",
        transport=httpx2.MockTransport(_make_plumbing_handler(captured)),
    ) as client:
        assert client.endpoint == "http://localhost:8080"

        regions = await client.list_regions()
        assert regions.global_endpoint == "https://api.semcache.io"
        assert len(regions.regions) == 2

        set_res = await client.set(CACHE_ID, bundle_id="b1", question="Q?", answer="A")
        assert set_res.stored is True
        get_res = await client.get(CACHE_ID, bundle_id="b1", question="Q?")
        assert get_res.candidates[0].answer == "A"
        assert not hasattr(get_res, "threshold_applied")
        assert await client.delete(CACHE_ID, bundle_id="b1", question="Q?") is True
        assert await client.delete_bundle(CACHE_ID, bundle_id="b1") is True
        diff_res = await client.diff(
            CACHE_ID, bundle_id="b1", from_version="v1", to_version="v2", question="Q?"
        )
        assert diff_res.answer_changed is True
        assert not hasattr(diff_res, "threshold")
        assert len((await client.list_entries(CACHE_ID, include_answers=True)).items) == 1
        assert len((await client.list_bundles(CACHE_ID)).items) == 1
        assert len((await client.bundle_versions(CACHE_ID, bundle_id="b1")).items) == 1

    assert len(captured) == 9
    assert captured[0] == ("GET", "/v1/regions", None)
    get_and_diff_bodies = [
        body for _, path, body in captured if path.endswith("/get") or path.endswith("/diff")
    ]
    assert len(get_and_diff_bodies) == 2
    for body in get_and_diff_bodies:
        assert body is not None
        assert "threshold" not in body


def test_should_validate_set_options_client_side_without_network_calls() -> None:
    calls = 0

    def fail_transport(_req: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        raise AssertionError("network must not be called when client-side validation fails")

    with Client(
        "http://localhost:8080",
        "semc_test",
        transport=httpx2.MockTransport(fail_transport),
    ) as client:
        # expire_in_seconds <= 0 or bool
        for bad_ttl in (0, -1, -3600, True, False):
            with pytest.raises(ValueError, match="expire_in_seconds"):
                client.set(
                    CACHE_ID,
                    bundle_id="b1",
                    question="Q?",
                    answer="A",
                    expire_in_seconds=bad_ttl,  # type: ignore[arg-type]
                )

        # expire_in_seconds and expire_at mutually exclusive
        with pytest.raises(ValueError, match="not both"):
            client.set(
                CACHE_ID,
                bundle_id="b1",
                question="Q?",
                answer="A",
                expire_in_seconds=60,
                expire_at=datetime(2027, 1, 1, tzinfo=UTC),
            )

        # only_if_new / if_match / if_revision mutually exclusive
        with pytest.raises(ValueError, match="at most one"):
            client.set(
                CACHE_ID,
                bundle_id="b1",
                question="Q?",
                answer="A",
                only_if_new=True,
                if_match="aa" * 32,
            )
        with pytest.raises(ValueError, match="at most one"):
            client.set(
                CACHE_ID,
                bundle_id="b1",
                question="Q?",
                answer="A",
                only_if_new=True,
                if_revision=1,
            )
        with pytest.raises(ValueError, match="at most one"):
            client.set(
                CACHE_ID,
                bundle_id="b1",
                question="Q?",
                answer="A",
                if_match="aa" * 32,
                if_revision=1,
            )

        # if_revision < 1 or bool
        for bad_rev in (0, -2, True, False):
            with pytest.raises(ValueError, match="if_revision"):
                client.set(
                    CACHE_ID,
                    bundle_id="b1",
                    question="Q?",
                    answer="A",
                    if_revision=bad_rev,  # type: ignore[arg-type]
                )

        # ProducedAnswer validation
        with pytest.raises(ValueError, match="not both"):
            ProducedAnswer("A", expire_in_seconds=60, expire_at="2027-01-01T00:00:00Z")
        with pytest.raises(ValueError, match="expire_in_seconds"):
            ProducedAnswer("A", expire_in_seconds=0)

        # Pagination & concurrency validation
        with pytest.raises(ValueError, match="page_size"):
            client.iter_entries(CACHE_ID, page_size=0)
        with pytest.raises(ValueError, match="page_size"):
            client.iter_bundles(CACHE_ID, page_size=-5)
        with pytest.raises(ValueError, match="page_size"):
            client.iter_bundle_versions(CACHE_ID, bundle_id="b1", page_size=0)
        with pytest.raises(ValueError, match="concurrency"):
            client.delete_bundles(CACHE_ID, ["b1"], concurrency=0)

    assert calls == 0


def test_should_retry_transient_errors_and_block_redirects_and_conditional_set() -> None:
    now = 1_700_000_000.0
    assert parse_retry_after("3", now) == 3.0
    assert parse_retry_after("", now) is None
    assert parse_retry_after("bogus", now) is None
    future_date = email.utils.formatdate(now + 4, usegmt=True)
    assert parse_retry_after(future_date, now) == pytest.approx(4.0, abs=1.0)
    assert parse_retry_after("Wed, 21 Oct 2015 07:28:00") == 0.0
    assert compute_backoff(1, RetryPolicy(initial_backoff=0.0, max_backoff=0.0), None) == 0.0

    attempts = {
        "get": 0,
        "regions": 0,
        "only_if_new": 0,
        "if_match": 0,
        "if_revision": 0,
        "redirect": 0,
    }

    def handler(req: httpx2.Request) -> httpx2.Response:
        if req.url.path == "/v1/regions":
            attempts["regions"] += 1
            if attempts["regions"] == 1:
                return httpx2.Response(
                    503,
                    headers={"content-type": "application/problem+json"},
                    json={"kind": "unavailable", "detail": "temporary"},
                )
            return httpx2.Response(
                200,
                json={"global_endpoint": "https://api.semcache.io", "regions": []},
            )

        body = json.loads(req.content.decode("utf-8"))
        if req.url.path.endswith("/get"):
            if body["question"] == "redirect?":
                attempts["redirect"] += 1
                return httpx2.Response(
                    307,
                    headers={"location": "https://evil.example.com/steal"},
                )
            attempts["get"] += 1
            if attempts["get"] == 1:
                return httpx2.Response(
                    429,
                    headers={"retry-after": "0", "content-type": "application/problem+json"},
                    json={"kind": "rate_limited", "detail": "slow down", "request_id": "r1"},
                )
            if attempts["get"] == 2:
                return httpx2.Response(
                    503,
                    headers={"content-type": "application/problem+json"},
                    json={"kind": "unavailable", "detail": "restarting"},
                )
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "encrypted": False,
                    "candidates": [],
                    "reason": "no_entries",
                },
            )

        if req.url.path.endswith("/set"):
            if body.get("only_if_new"):
                attempts["only_if_new"] += 1
            elif body.get("if_match"):
                attempts["if_match"] += 1
            elif body.get("if_revision"):
                attempts["if_revision"] += 1
            return httpx2.Response(
                503,
                headers={"content-type": "application/problem+json"},
                json={"kind": "unavailable", "detail": "ambiguous write"},
            )
        return httpx2.Response(404)

    policy = RetryPolicy(max_attempts=3, initial_backoff=0.005, max_backoff=0.02)
    with Client(
        "http://localhost:8080",
        "semc_test",
        retry=policy,
        transport=httpx2.MockTransport(handler),
    ) as client:
        res = client.get(CACHE_ID, bundle_id="b1", question="Q?")
        assert res.reason == "no_entries"
        assert attempts["get"] == 3

        regions = client.list_regions()
        assert regions.global_endpoint == "https://api.semcache.io"
        assert attempts["regions"] == 2

        # Redirects must NOT be followed and must NOT be retried.
        with pytest.raises(SemcacheError) as redir_exc:
            client.get(CACHE_ID, bundle_id="b1", question="redirect?")
        assert redir_exc.value.status == 307
        assert attempts["redirect"] == 1

        # Conditional sets must NEVER be retried.
        with pytest.raises(SemcacheError) as exc1:
            client.set(CACHE_ID, bundle_id="b1", question="Q?", answer="A", only_if_new=True)
        assert exc1.value.is_retryable() is True
        assert attempts["only_if_new"] == 1

        with pytest.raises(SemcacheError):
            client.set(CACHE_ID, bundle_id="b1", question="Q?", answer="A", if_match="aa" * 32)
        assert attempts["if_match"] == 1

        with pytest.raises(SemcacheError):
            client.set(CACHE_ID, bundle_id="b1", question="Q?", answer="A", if_revision=1)
        assert attempts["if_revision"] == 1


def test_should_expose_error_helper_methods_and_decode_problem_responses() -> None:
    for kind in ("unavailable", "rate_limited"):
        err = SemcacheError(kind=kind, status=503, detail="transient")
        assert err.is_retryable() is True
        assert err.is_degradable() is True

    for kind in ("deadline_exceeded", "internal"):
        err_deg = SemcacheError(kind=kind, status=500, detail="degradable")
        assert err_deg.is_retryable() is False
        assert err_deg.is_degradable() is True

    for kind in (
        "invalid_input",
        "unauthorized",
        "forbidden",
        "not_found",
        "method_not_allowed",
        "conflict",
        "payload_too_large",
        "wrong_region",
    ):
        err = SemcacheError(kind=kind, status=400, detail="non-retryable")
        assert err.is_retryable() is False
        assert err.is_degradable() is False

    resp_array = httpx2.Response(
        400,
        headers={"content-type": "application/problem+json", "x-request-id": "req-1"},
        json={
            "type": "https://semcache.io/problems/invalid_input",
            "kind": "invalid_input",
            "detail": "bad fields",
            "fields": [{"field": "question", "message": "must not be empty"}],
            "retry_after_ms": 250,
        },
    )
    decoded = decode_error_response(resp_array)
    assert decoded.fields == {"question": "must not be empty"}
    assert decoded.retry_after_ms == 250
    assert decoded.request_id == "req-1"
    assert "[request_id=req-1]" in str(decoded)

    err_405 = decode_error_response(httpx2.Response(405, text="method not allowed"))
    assert err_405.kind == "method_not_allowed"

    err_bad_json = decode_error_response(
        httpx2.Response(502, headers={"content-type": "application/json"}, content=b"{bad")
    )
    assert err_bad_json.kind == "unavailable"


def test_should_resolve_endpoints_and_handle_421_wrong_region() -> None:
    assert DEFAULT_ENDPOINT == "https://api.semcache.io"
    assert regional_endpoint("eu-central-1") == "https://eu-central-1.api.semcache.io"

    with pytest.raises(ValueError, match="invalid endpoint"):
        validate_endpoint("ftp://bad.local")
    with pytest.raises(ValueError, match="invalid region"):
        regional_endpoint("EU_CENTRAL_1")
    with pytest.raises(ValueError, match="not both"):
        Client("https://api.semcache.io", "semc_test", region="eu-central-1")
    with pytest.raises(ValueError, match="call_timeout"):
        Client("http://localhost:8080", "semc_test", call_timeout=0)
    with pytest.raises(ValueError, match="get_timeout"):
        Client("http://localhost:8080", "semc_test", get_timeout=0)
    with pytest.raises(ValueError, match="max_attempts"):
        RetryPolicy(max_attempts=0).validate()
    with pytest.raises(ValueError, match="initial_backoff"):
        RetryPolicy(initial_backoff=-0.1).validate()
    with pytest.raises(ValueError, match="max_backoff"):
        RetryPolicy(initial_backoff=2.0, max_backoff=1.0).validate()

    seen_urls: list[str] = []

    def handler(req: httpx2.Request) -> httpx2.Response:
        seen_urls.append(str(req.url))
        return httpx2.Response(
            421,
            headers={"content-type": "application/problem+json"},
            json={
                "type": "https://semcache.io/problems/wrong_region",
                "title": "Wrong region",
                "status": 421,
                "kind": "wrong_region",
                "detail": "This cache is hosted in region 'eu-central-1'.",
                "region": "eu-central-1",
                "endpoint": "https://eu-central-1.api.semcache.io",
                "request_id": "req-421",
            },
        )

    with Client(
        region="us-east-1",
        api_key="semc_test",
        retry=RetryPolicy(max_attempts=3, initial_backoff=0.0, max_backoff=0.0),
        transport=httpx2.MockTransport(handler),
    ) as client:
        with pytest.raises(SemcacheError) as exc_info:
            client.get(CACHE_ID, bundle_id="b1", question="Q?")
        err = exc_info.value
        assert err.kind == "wrong_region"
        assert err.status == 421
        assert err.region == "eu-central-1"
        assert err.endpoint == "https://eu-central-1.api.semcache.io"
        assert err.request_id == "req-421"
        assert err.is_retryable() is False
        assert err.is_degradable() is False
        assert seen_urls == [f"https://us-east-1.api.semcache.io/v1/caches/{CACHE_ID}/get"]

        produced = False

        def produce() -> ProducedAnswer:
            nonlocal produced
            produced = True
            return ProducedAnswer("should not run")

        with pytest.raises(SemcacheError) as gos_exc:
            client.get_or_set(CACHE_ID, bundle_id="b1", question="Q?", produce=produce)
        assert gos_exc.value.kind == "wrong_region"
        assert produced is False


async def test_should_handle_get_or_set_matrix_async_and_sync() -> None:
    mode = "hit"
    set_payloads: list[dict[str, Any]] = []
    set_fail = False

    def handler(req: httpx2.Request) -> httpx2.Response:
        body = json.loads(req.content.decode("utf-8"))
        if req.url.path.endswith("/set"):
            set_payloads.append(body)
            if set_fail:
                return httpx2.Response(
                    500,
                    headers={"content-type": "application/problem+json"},
                    json={
                        "kind": "internal",
                        "detail": "write failed",
                        "request_id": "req-set-500",
                    },
                )
            return httpx2.Response(
                200,
                json={"cache_id": CACHE_ID, "stored": True, "etag": "ee" * 32, "revision": 4},
            )
        if mode == "timeout":
            raise httpx2.ReadTimeout("timed out")
        if mode == "unauth":
            return httpx2.Response(
                401,
                headers={"content-type": "application/problem+json"},
                json={"kind": "unauthorized", "detail": "bad api key"},
            )
        if mode == "miss":
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "encrypted": False,
                    "candidates": [],
                    "reason": "no_match",
                },
            )
        return httpx2.Response(
            200,
            json={
                "cache_id": CACHE_ID,
                "encrypted": False,
                "candidates": [
                    {
                        "question": "Q?",
                        "answer": "cached-hit",
                        "etag": "cc" * 32,
                        "probability": 0.97,
                        "matched_by": "meaning",
                        "revision": 7,
                    }
                ],
            },
        )

    # Sync verification
    with Client(
        "http://localhost:8080",
        "semc_test",
        get_timeout=0.05,
        retry=RetryPolicy(max_attempts=1),
        transport=httpx2.MockTransport(handler),
    ) as client:
        hit = client.get_or_set(
            CACHE_ID,
            bundle_id="b1",
            question="Q?",
            produce=lambda: (_ for _ in ()).throw(AssertionError("must not call produce")),
        )
        assert isinstance(hit, GetOrSetHit)
        assert hit.answer == "cached-hit"
        assert hit.revision == 7

        mode = "timeout"
        deg = client.get_or_set(
            CACHE_ID,
            bundle_id="b1",
            question="Q?",
            produce=lambda: ProducedAnswer("fallback-answer"),
        )
        assert isinstance(deg, GetOrSetMiss)
        assert deg.degraded is True
        assert deg.stored is False
        assert deg.degrade_error is not None
        assert deg.degrade_error.kind == "deadline_exceeded"
        assert deg.store_error is None
        assert len(set_payloads) == 0

        mode = "miss"
        exp_dt = datetime(2027, 6, 1, 12, 0, 0, tzinfo=UTC)
        miss_exp_at = client.get_or_set(
            CACHE_ID,
            bundle_id="b1",
            question="Q?",
            produce=lambda: ProducedAnswer("fresh-dt", expire_at=exp_dt),
            default_expire_in_seconds=3600,
        )
        assert isinstance(miss_exp_at, GetOrSetMiss)
        assert miss_exp_at.stored is True
        assert miss_exp_at.revision == 4
        assert miss_exp_at.etag == "ee" * 32
        assert set_payloads[-1]["expire_at"].startswith("2027-06-01T12:00:00")
        assert "expire_in_seconds" not in set_payloads[-1]

        set_fail = True
        miss_set_err = client.get_or_set(
            CACHE_ID,
            bundle_id="b1",
            question="Q?",
            produce=lambda: ProducedAnswer("fresh-unsaved"),
            default_expire_in_seconds=900,
        )
        assert isinstance(miss_set_err, GetOrSetMiss)
        assert miss_set_err.stored is False
        assert miss_set_err.degraded is False
        assert miss_set_err.store_error is not None
        assert miss_set_err.store_error.kind == "internal"
        assert miss_set_err.store_error.request_id == "req-set-500"
        assert set_payloads[-1]["expire_in_seconds"] == 900

        mode = "unauth"
        with pytest.raises(SemcacheError) as exc_401:
            client.get_or_set(
                CACHE_ID,
                bundle_id="b1",
                question="Q?",
                produce=lambda: ProducedAnswer("never"),
            )
        assert exc_401.value.kind == "unauthorized"

    # Async verification
    set_fail = False
    mode = "miss"
    async with AsyncClient(
        "http://localhost:8080",
        "semc_test",
        get_timeout=0.05,
        retry=RetryPolicy(max_attempts=1),
        transport=httpx2.MockTransport(handler),
    ) as aclient:

        async def prod_uncacheable() -> ProducedAnswer:
            return ProducedAnswer("ephemeral", cacheable=False)

        before = len(set_payloads)
        unc = await aclient.get_or_set(
            CACHE_ID, bundle_id="b1", question="Q?", produce=prod_uncacheable
        )
        assert isinstance(unc, GetOrSetMiss)
        assert unc.stored is False
        assert unc.degraded is False
        assert unc.degrade_error is None
        assert unc.store_error is None
        assert len(set_payloads) == before

        set_fail = True

        async def prod_store_fail() -> ProducedAnswer:
            return ProducedAnswer("async-fresh", expire_in_seconds=120)

        stored_fail = await aclient.get_or_set(
            CACHE_ID, bundle_id="b1", question="Q?", produce=prod_store_fail
        )
        assert isinstance(stored_fail, GetOrSetMiss)
        assert stored_fail.stored is False
        assert stored_fail.store_error is not None
        assert stored_fail.store_error.kind == "internal"
        assert set_payloads[-1]["expire_in_seconds"] == 120

        mode = "timeout"
        async_deg = await aclient.get_or_set(
            CACHE_ID, bundle_id="b1", question="Q?", produce=prod_store_fail
        )
        assert isinstance(async_deg, GetOrSetMiss)
        assert async_deg.degraded is True
        assert async_deg.degrade_error is not None
        assert async_deg.degrade_error.kind == "deadline_exceeded"


async def test_should_bound_concurrency_and_handle_partial_failures_in_delete_bundles() -> None:
    # Sync bounded concurrency test
    lock = threading.Lock()
    active = 0
    max_active = 0
    seen_sync: list[str] = []

    def sync_handler(req: httpx2.Request) -> httpx2.Response:
        nonlocal active, max_active
        bid = json.loads(req.content.decode("utf-8"))["bundle_id"]
        with lock:
            active += 1
            max_active = max(max_active, active)
            seen_sync.append(bid)
        time.sleep(0.01)
        with lock:
            active -= 1
        if bid == "forbidden-b":
            return httpx2.Response(
                403,
                headers={"content-type": "application/problem+json"},
                json={"kind": "forbidden", "detail": "denied"},
            )
        return httpx2.Response(200, json={"cache_id": CACHE_ID, "deleted": True})

    with Client(
        "http://localhost:8080",
        "semc_test",
        transport=httpx2.MockTransport(sync_handler),
    ) as client:
        assert client.delete_bundles(CACHE_ID, []) == {}
        res = client.delete_bundles(
            CACHE_ID,
            ["b1", "b2", "b1", "forbidden-b", "b3", "b4"],
            concurrency=2,
        )
        assert max_active <= 2
        assert len(seen_sync) == 5  # duplicate "b1" deduplicated
        assert res["b1"] is True
        assert res["b4"] is True
        assert isinstance(res["forbidden-b"], SemcacheError)
        assert res["forbidden-b"].kind == "forbidden"

    # Async bounded concurrency test
    async_active = 0
    async_max_active = 0
    seen_async: list[str] = []

    async def async_handler(req: httpx2.Request) -> httpx2.Response:
        nonlocal async_active, async_max_active
        bid = json.loads(req.content.decode("utf-8"))["bundle_id"]
        async_active += 1
        async_max_active = max(async_max_active, async_active)
        seen_async.append(bid)
        await asyncio.sleep(0.01)
        async_active -= 1
        if bid == "err-b":
            return httpx2.Response(
                403,
                headers={"content-type": "application/problem+json"},
                json={"kind": "forbidden", "detail": "denied"},
            )
        return httpx2.Response(200, json={"cache_id": CACHE_ID, "deleted": True})

    async with AsyncClient(
        "http://localhost:8080",
        "semc_test",
        transport=httpx2.MockTransport(async_handler),
    ) as aclient:
        assert await aclient.delete_bundles(CACHE_ID, []) == {}
        ares = await aclient.delete_bundles(
            CACHE_ID,
            ["a1", "a2", "a3", "err-b", "a2"],
            concurrency=2,
        )
        assert async_max_active <= 2
        assert len(seen_async) == 4
        assert ares["a1"] is True
        assert isinstance(ares["err-b"], SemcacheError)


async def test_should_auto_paginate_and_guard_empty_and_repeated_cursors() -> None:
    calls = {"entries": 0, "bundles": 0, "versions": 0}

    def handler(req: httpx2.Request) -> httpx2.Response:
        body = json.loads(req.content.decode("utf-8"))
        cur = body.get("cursor")
        op = req.url.path.rsplit("/", 1)[-1]

        if op == "entries":
            calls["entries"] += 1
            if cur is None:
                return httpx2.Response(
                    200,
                    json={
                        "cache_id": CACHE_ID,
                        "encrypted": False,
                        "items": [
                            {
                                "id": "id-1",
                                "bundle_id": "b1",
                                "bundle_version": "v1",
                                "question": "Q1?",
                                "answer": "A1",
                                "answer_bytes": 2,
                                "etag": "11" * 32,
                                "created_at": "2026-01-01T00:00:00Z",
                                "updated_at": "2026-01-01T00:00:00Z",
                            }
                        ],
                        "next_cursor": "p2",
                    },
                )
            if cur == "p2":
                return httpx2.Response(
                    200,
                    json={
                        "cache_id": CACHE_ID,
                        "encrypted": False,
                        "items": [
                            {
                                "id": "id-2",
                                "bundle_id": "b1",
                                "bundle_version": "v1",
                                "question": "Q2?",
                                "answer": "A2",
                                "answer_bytes": 2,
                                "etag": "22" * 32,
                                "created_at": "2026-01-01T00:00:00Z",
                                "updated_at": "2026-01-01T00:00:00Z",
                            }
                        ],
                        "next_cursor": "p2",  # Repeated cursor must stop pagination!
                    },
                )
            raise AssertionError(f"unexpected cursor {cur}")

        if op == "bundles":
            calls["bundles"] += 1
            if cur is None:
                return httpx2.Response(
                    200,
                    json={
                        "items": [
                            {
                                "bundle_id": "b1",
                                "created_at": "2026-01-01T00:00:00Z",
                                "version_count": 1,
                                "entry_count": 1,
                            }
                        ],
                        "next_cursor": "",  # Empty cursor must stop pagination!
                    },
                )
            raise AssertionError("must not fetch after empty cursor")

        if op == "versions":
            calls["versions"] += 1
            if cur is None:
                return httpx2.Response(
                    200,
                    json={
                        "items": [
                            {"bundle_version": "v2", "first_seen_at": "2026-02-01T00:00:00Z"}
                        ],
                        "next_cursor": "vcur-1",
                    },
                )
            if cur == "vcur-1":
                return httpx2.Response(
                    200,
                    json={
                        "items": [
                            {"bundle_version": "v1", "first_seen_at": "2026-01-01T00:00:00Z"}
                        ],
                        "next_cursor": None,
                    },
                )
            raise AssertionError(f"unexpected version cursor {cur}")

        return httpx2.Response(404)

    with Client(
        "http://localhost:8080",
        "semc_test",
        transport=httpx2.MockTransport(handler),
    ) as client:
        # Early break must be lazy (only 1 page fetched).
        for entry in client.iter_entries(CACHE_ID, page_size=1):
            assert entry.id == "id-1"
            break
        assert calls["entries"] == 1

        # Full iteration stops safely on repeated cursor "p2".
        calls["entries"] = 0
        all_entries = list(client.iter_entries(CACHE_ID, page_size=1))
        assert [e.id for e in all_entries] == ["id-1", "id-2"]
        assert calls["entries"] == 2

        # Empty cursor stops after page 1.
        all_bundles = list(client.iter_bundles(CACHE_ID, page_size=1))
        assert [b.bundle_id for b in all_bundles] == ["b1"]
        assert calls["bundles"] == 1

        # Two-page versions iteration.
        all_versions = list(client.iter_bundle_versions(CACHE_ID, bundle_id="b1", page_size=1))
        assert [v.bundle_version for v in all_versions] == ["v2", "v1"]
        assert calls["versions"] == 2

    # Async equivalents
    calls = {"entries": 0, "bundles": 0, "versions": 0}
    async with AsyncClient(
        "http://localhost:8080",
        "semc_test",
        transport=httpx2.MockTransport(handler),
    ) as aclient:
        a_entries = [e.id async for e in aclient.iter_entries(CACHE_ID, page_size=1)]
        assert a_entries == ["id-1", "id-2"]
        assert calls["entries"] == 2

        a_bundles = [b.bundle_id async for b in aclient.iter_bundles(CACHE_ID, page_size=1)]
        assert a_bundles == ["b1"]
        assert calls["bundles"] == 1

        a_versions = [
            v.bundle_version
            async for v in aclient.iter_bundle_versions(CACHE_ID, bundle_id="b1", page_size=1)
        ]
        assert a_versions == ["v2", "v1"]
        assert calls["versions"] == 2


async def test_should_handle_async_retries_421_wrong_region_and_no_redirects() -> None:
    attempts = {"get": 0, "redirect": 0}
    seen_urls: list[str] = []

    async def handler(req: httpx2.Request) -> httpx2.Response:
        seen_urls.append(str(req.url))
        body = json.loads(req.content.decode("utf-8"))
        q = body["question"]
        if q == "wrong-region?":
            return httpx2.Response(
                421,
                headers={"content-type": "application/problem+json"},
                json={
                    "status": 421,
                    "kind": "wrong_region",
                    "detail": "Wrong region",
                    "region": "eu-central-1",
                    "endpoint": "https://eu-central-1.api.semcache.io",
                },
            )
        if q == "redirect?":
            attempts["redirect"] += 1
            return httpx2.Response(302, headers={"location": "https://evil.example.com"})
        if q == "huge-retry-after?":
            return httpx2.Response(
                429,
                headers={"retry-after": "60", "content-type": "application/problem+json"},
                json={"kind": "rate_limited", "detail": "wait a minute"},
            )
        attempts["get"] += 1
        if attempts["get"] == 1:
            raise httpx2.ConnectError("transient")
        if attempts["get"] == 2:
            return httpx2.Response(
                503,
                headers={"content-type": "application/problem+json"},
                json={"kind": "unavailable", "detail": "restarting"},
            )
        return httpx2.Response(
            200,
            json={
                "cache_id": CACHE_ID,
                "encrypted": False,
                "candidates": [],
                "reason": "no_entries",
            },
        )

    with pytest.raises(ValueError, match="call_timeout"):
        AsyncClient("http://localhost:8080", "semc_test", call_timeout=0)
    with pytest.raises(ValueError, match="get_timeout"):
        AsyncClient("http://localhost:8080", "semc_test", get_timeout=0)

    async with AsyncClient(
        region="us-east-1",
        api_key="semc_test",
        call_timeout=0.5,
        retry=RetryPolicy(max_attempts=3, initial_backoff=0.002, max_backoff=0.005),
        transport=httpx2.MockTransport(handler),
    ) as client:
        res = await client.get(CACHE_ID, bundle_id="b1", question="ok?")
        assert res.reason == "no_entries"
        assert attempts["get"] == 3

        with pytest.raises(SemcacheError) as exc_421:
            await client.get(CACHE_ID, bundle_id="b1", question="wrong-region?")
        assert exc_421.value.kind == "wrong_region"
        assert exc_421.value.endpoint == "https://eu-central-1.api.semcache.io"

        with pytest.raises(SemcacheError) as exc_redir:
            await client.get(CACHE_ID, bundle_id="b1", question="redirect?")
        assert exc_redir.value.status == 302
        assert attempts["redirect"] == 1

        # Retry-After exceeding remaining deadline raises immediately instead of sleeping.
        started = time.monotonic()
        with pytest.raises(SemcacheError) as exc_429:
            await client.get(CACHE_ID, bundle_id="b1", question="huge-retry-after?")
        elapsed = time.monotonic() - started
        assert exc_429.value.kind == "rate_limited"
        assert elapsed < 0.25


def test_should_bind_omitted_bundle_version_to_default_and_handle_corrupt_responses() -> None:
    ring = Keyring(current=Keyring.generate_key())
    stored_wire: dict[str, Any] = {}
    seen_bodies: list[dict[str, Any]] = []

    def handler(req: httpx2.Request) -> httpx2.Response:
        op = req.url.path.rsplit("/", 1)[-1]
        body = json.loads(req.content.decode("utf-8"))
        seen_bodies.append(body)
        if op == "set":
            stored_wire["answer"] = body["answer"]
            return httpx2.Response(
                200, json={"cache_id": CACHE_ID, "stored": True, "etag": "aa" * 32, "revision": 1}
            )
        if op == "get":
            if body["question"] == "bad-json?":
                return httpx2.Response(200, content=b"{corrupt", headers={"x-request-id": "r-bad"})
            if body["question"] == "array-json?":
                return httpx2.Response(200, json=[1, 2, 3], headers={"x-request-id": "r-arr"})
            if body["question"] == "undecryptable?":
                return httpx2.Response(
                    200,
                    json={
                        "cache_id": CACHE_ID,
                        "encrypted": True,
                        "candidates": [
                            {
                                "question": "undecryptable?",
                                "answer": "!!!not-valid-base64!!!",
                                "etag": "aa" * 32,
                                "probability": 1.0,
                                "matched_by": "exact_text",
                            }
                        ],
                    },
                )
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "encrypted": True,
                    "candidates": [
                        {
                            "question": "Secret?",
                            "answer": stored_wire["answer"],
                            "etag": "aa" * 32,
                            "probability": 1.0,
                            "matched_by": "exact_text",
                            "revision": 1,
                        }
                    ],
                },
            )
        return httpx2.Response(404)

    with Client(
        "http://localhost:8080",
        "semc_test",
        keyring=ring,
        retry=RetryPolicy(max_attempts=1),
        transport=httpx2.MockTransport(handler),
    ) as client:
        client.set(CACHE_ID, bundle_id="b1", question="Secret?", answer="hidden")
        assert "bundle_version" not in seen_bodies[-1]

        # Readable both with omitted bundle_version and explicit DEFAULT_BUNDLE_VERSION.
        g1 = client.get(CACHE_ID, bundle_id="b1", question="Secret?")
        assert "bundle_version" not in seen_bodies[-1]
        assert g1.candidates[0].answer == "hidden"

        g2 = client.get(
            CACHE_ID,
            bundle_id="b1",
            bundle_version=DEFAULT_BUNDLE_VERSION,
            question="Secret?",
        )
        assert g2.candidates[0].answer == "hidden"

        # Undecryptable candidate is safely dropped.
        g3 = client.get(CACHE_ID, bundle_id="b1", question="undecryptable?")
        assert g3.candidates == ()

        # Corrupt 200 JSON raises SemcacheError cleanly.
        with pytest.raises(SemcacheError) as bad_json_exc:
            client.get(CACHE_ID, bundle_id="b1", question="bad-json?")
        assert bad_json_exc.value.kind == "internal"
        assert bad_json_exc.value.request_id == "r-bad"

        with pytest.raises(SemcacheError) as arr_json_exc:
            client.get(CACHE_ID, bundle_id="b1", question="array-json?")
        assert arr_json_exc.value.kind == "internal"
        assert arr_json_exc.value.request_id == "r-arr"


def test_should_guard_cursor_cycles_and_empty_starting_cursor() -> None:
    calls = 0

    def handler(req: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        body = json.loads(req.content.decode("utf-8"))
        cur = body.get("cursor")
        if cur is None:
            return httpx2.Response(
                200,
                json={
                    "items": [
                        {
                            "bundle_id": "b1",
                            "created_at": "2026-01-01T00:00:00Z",
                            "version_count": 1,
                            "entry_count": 1,
                        }
                    ],
                    "next_cursor": "c1",
                },
            )
        if cur == "c1":
            return httpx2.Response(
                200,
                json={
                    "items": [
                        {
                            "bundle_id": "b2",
                            "created_at": "2026-01-02T00:00:00Z",
                            "version_count": 1,
                            "entry_count": 1,
                        }
                    ],
                    "next_cursor": "c2",
                },
            )
        if cur == "c2":
            return httpx2.Response(
                200,
                json={
                    "items": [
                        {
                            "bundle_id": "b3",
                            "created_at": "2026-01-03T00:00:00Z",
                            "version_count": 1,
                            "entry_count": 1,
                        }
                    ],
                    "next_cursor": "c1",  # Cycle back to c1 must terminate!
                },
            )
        raise AssertionError(f"unexpected cursor {cur}")

    with Client(
        "http://localhost:8080",
        "semc_test",
        transport=httpx2.MockTransport(handler),
    ) as client:
        assert list(client.iter_bundles(CACHE_ID, cursor="")) == []
        assert calls == 0

        items = [b.bundle_id for b in client.iter_bundles(CACHE_ID)]
        assert items == ["b1", "b2", "b3"]
        assert calls == 3


def test_should_follow_verified_421_region_redirects_and_cache_per_cache_id() -> None:
    seen_urls: list[str] = []

    def handler(req: httpx2.Request) -> httpx2.Response:
        seen_urls.append(str(req.url))
        if req.url.host == "api.semcache.io":
            return httpx2.Response(
                421,
                headers={"content-type": "application/problem+json"},
                json={
                    "status": 421,
                    "kind": "wrong_region",
                    "detail": "Hosted in eu-central-1",
                    "region": "eu-central-1",
                    "endpoint": "https://eu-central-1.api.semcache.io/",
                },
            )
        if req.url.path.endswith("/set"):
            return httpx2.Response(
                200,
                json={"cache_id": CACHE_ID, "stored": True, "etag": "ee" * 32, "revision": 1},
            )
        return httpx2.Response(
            200,
            json={
                "cache_id": CACHE_ID,
                "encrypted": False,
                "candidates": [],
                "reason": "no_entries",
            },
        )

    with Client(
        endpoint="https://api.semcache.io",
        api_key="semc_test",
        follow_region_redirects=True,
        retry=RetryPolicy(max_attempts=1),
        transport=httpx2.MockTransport(handler),
    ) as client:
        res = client.get(CACHE_ID, bundle_id="b1", question="Q?")
        assert res.candidates == ()
        set_res = client.set(
            CACHE_ID, bundle_id="b1", question="Q?", answer="A", only_if_new=True
        )
        assert set_res.stored is True

    assert seen_urls == [
        f"https://api.semcache.io/v1/caches/{CACHE_ID}/get",
        f"https://eu-central-1.api.semcache.io/v1/caches/{CACHE_ID}/get",
        f"https://eu-central-1.api.semcache.io/v1/caches/{CACHE_ID}/set",
    ]


async def test_should_reject_untrusted_421_redirect_targets_and_prevent_loops() -> None:
    untrusted = [
        "https://evil.example.com",
        "https://api.semcache.io.evil.com",
        "http://eu-central-1.api.semcache.io",
        "https://user:pass@eu-central-1.api.semcache.io",
        "https://eu-central-1.api.semcache.io:8443",
        "https://eu-central-1.api.semcache.io/extra",
        "https://eu-central-1.api.staging.semcache.io",
    ]
    for bad in untrusted:
        calls = 0

        def bad_handler(req: httpx2.Request, target: str = bad) -> httpx2.Response:
            nonlocal calls
            calls += 1
            return httpx2.Response(
                421,
                headers={"content-type": "application/problem+json"},
                json={"status": 421, "kind": "wrong_region", "detail": "bad", "endpoint": target},
            )

        async with AsyncClient(
            endpoint="https://api.semcache.io",
            api_key="semc_test",
            follow_region_redirects=True,
            transport=httpx2.MockTransport(bad_handler),
        ) as client:
            with pytest.raises(SemcacheError) as exc:
                await client.get(CACHE_ID, bundle_id="b1", question="Q?")
            assert exc.value.kind == "wrong_region"
        assert calls == 1

    # Single-hop loop guard + async sticky redirect
    async_urls: list[str] = []

    def loop_handler(req: httpx2.Request) -> httpx2.Response:
        async_urls.append(str(req.url))
        nxt = (
            "https://us-east-1.api.semcache.io"
            if req.url.host == "eu-central-1.api.semcache.io"
            else "https://eu-central-1.api.semcache.io"
        )
        return httpx2.Response(
            421,
            headers={"content-type": "application/problem+json"},
            json={"status": 421, "kind": "wrong_region", "detail": "loop", "endpoint": nxt},
        )

    async with AsyncClient(
        endpoint="https://api.semcache.io",
        api_key="semc_test",
        follow_region_redirects=True,
        transport=httpx2.MockTransport(loop_handler),
    ) as client:
        with pytest.raises(SemcacheError) as exc:
            await client.set(
                CACHE_ID, bundle_id="b1", question="Q?", answer="A", only_if_new=True
            )
        assert exc.value.kind == "wrong_region"

    assert async_urls == [
        f"https://api.semcache.io/v1/caches/{CACHE_ID}/set",
        f"https://eu-central-1.api.semcache.io/v1/caches/{CACHE_ID}/set",
    ]


async def test_should_send_stable_idempotency_key_and_align_408_422_504_sync_and_async() -> None:
    seen_keys: dict[str, list[str]] = {"set": [], "delete": [], "delete-bundle": []}
    fail_first = True

    def handler(req: httpx2.Request) -> httpx2.Response:
        nonlocal fail_first
        op = req.url.path.rsplit("/", 1)[-1]
        key = req.headers.get("Idempotency-Key")
        if op in seen_keys:
            assert key is not None and len(key) > 0
            seen_keys[op].append(key)
        if fail_first:
            fail_first = False
            return httpx2.Response(
                503,
                headers={"content-type": "application/problem+json"},
                json={"kind": "unavailable", "detail": "try again"},
            )
        if op == "set":
            return httpx2.Response(
                200,
                json={"cache_id": CACHE_ID, "stored": True, "etag": "aa" * 32, "revision": 1},
            )
        return httpx2.Response(200, json={"cache_id": CACHE_ID, "deleted": True})

    policy = RetryPolicy(max_attempts=3, initial_backoff=0.001, max_backoff=0.005)
    with Client(
        "http://localhost:8080",
        "semc_test",
        retry=policy,
        transport=httpx2.MockTransport(handler),
    ) as client:
        fail_first = True
        client.set(CACHE_ID, bundle_id="b1", question="Q?", answer="A")
        fail_first = False
        client.set(CACHE_ID, bundle_id="b1", question="Q2?", answer="A2")
        fail_first = True
        assert client.delete(CACHE_ID, bundle_id="b1", question="Q?") is True
        fail_first = True
        assert client.delete_bundle(CACHE_ID, bundle_id="b1") is True

    assert len(seen_keys["set"]) == 3
    assert seen_keys["set"][0] == seen_keys["set"][1]
    assert seen_keys["set"][2] != seen_keys["set"][0]
    assert len(seen_keys["delete"]) == 2 and seen_keys["delete"][0] == seen_keys["delete"][1]
    assert (
        len(seen_keys["delete-bundle"]) == 2
        and seen_keys["delete-bundle"][0] == seen_keys["delete-bundle"][1]
    )

    seen_async_set: list[str] = []
    async_attempts = 0

    def async_handler(req: httpx2.Request) -> httpx2.Response:
        nonlocal async_attempts
        async_attempts += 1
        key = req.headers.get("Idempotency-Key")
        assert key is not None and len(key) > 0
        seen_async_set.append(key)
        if async_attempts == 1:
            return httpx2.Response(503, text="retry")
        return httpx2.Response(
            200,
            json={"cache_id": CACHE_ID, "stored": True, "etag": "bb" * 32, "revision": 2},
        )

    async with AsyncClient(
        "http://localhost:8080",
        "semc_test",
        retry=policy,
        transport=httpx2.MockTransport(async_handler),
    ) as aclient:
        await aclient.set(CACHE_ID, bundle_id="b1", question="Q?", answer="A")

    assert len(seen_async_set) == 2 and seen_async_set[0] == seen_async_set[1]

    for status, expected_kind, degradable in (
        (408, "deadline_exceeded", True),
        (504, "deadline_exceeded", True),
        (422, "invalid_input", False),
    ):
        calls = 0

        def status_handler(_req: httpx2.Request, code: int = status) -> httpx2.Response:
            nonlocal calls
            calls += 1
            return httpx2.Response(code, text="err")

        with Client(
            "http://localhost:8080",
            "semc_test",
            retry=policy,
            transport=httpx2.MockTransport(status_handler),
        ) as client:
            with pytest.raises(SemcacheError) as exc:
                client.get(CACHE_ID, bundle_id="b1", question="Q?")
            assert exc.value.kind == expected_kind
            assert exc.value.status == status
            assert exc.value.is_retryable() is False
            assert exc.value.is_degradable() is degradable
            assert calls == 1


def test_should_wrap_malformed_2xx_payloads_as_internal_semcache_error() -> None:
    payloads: list[bytes] = [b"{broken", b"[]", b'{"wrong": 1}']
    for raw in payloads:
        calls = 0

        def bad_handler(_req: httpx2.Request, body: bytes = raw) -> httpx2.Response:
            nonlocal calls
            calls += 1
            return httpx2.Response(
                200,
                headers={"content-type": "application/json", "x-request-id": "req-malformed"},
                content=body,
            )

        with Client(
            "http://localhost:8080",
            "semc_test",
            retry=RetryPolicy(max_attempts=3, initial_backoff=0.001, max_backoff=0.005),
            transport=httpx2.MockTransport(bad_handler),
        ) as client:
            for call_fn in (
                lambda c=client: c.get(CACHE_ID, bundle_id="b1", question="Q?"),
                lambda c=client: c.set(CACHE_ID, bundle_id="b1", question="Q?", answer="A"),
                lambda c=client: c.delete(CACHE_ID, bundle_id="b1", question="Q?"),
                lambda c=client: c.list_regions(),
                lambda c=client: c.list_bundles(CACHE_ID),
                lambda c=client: c.bundle_versions(CACHE_ID, bundle_id="b1"),
            ):
                before = calls
                with pytest.raises(SemcacheError) as exc:
                    call_fn()
                assert exc.value.kind == "internal"
                assert exc.value.status == 500
                if raw != b'{"wrong": 1}':
                    assert exc.value.request_id == "req-malformed"
                assert calls - before == 1

    # get_or_set preserves produced answer when /set returns malformed 2xx JSON.
    def gos_handler(req: httpx2.Request) -> httpx2.Response:
        if req.url.path.endswith("/get"):
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "encrypted": False,
                    "candidates": [],
                    "reason": "no_match",
                },
            )
        return httpx2.Response(
            200,
            headers={"content-type": "application/json", "x-request-id": "req-bad-set"},
            content=b'{"not_valid": true}',
        )

    with Client(
        "http://localhost:8080",
        "semc_test",
        retry=RetryPolicy(max_attempts=1),
        transport=httpx2.MockTransport(gos_handler),
    ) as client:
        res = client.get_or_set(
            CACHE_ID,
            bundle_id="b1",
            question="Q?",
            produce=lambda: ProducedAnswer("kept-answer"),
        )
        assert isinstance(res, GetOrSetMiss)
        assert res.answer == "kept-answer"
        assert res.stored is False
        assert res.store_error is not None
        assert res.store_error.kind == "internal"
        assert res.store_error.status == 500


async def test_should_enforce_wall_clock_deadline_on_slow_drip_sync_and_async_streams() -> None:
    import socket

    # Sync real-socket slow-drip server: sends 1 byte every 30ms (never idle for 200ms).
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    stop_evt = threading.Event()

    def serve_drip() -> None:
        srv.settimeout(2.0)
        try:
            conn, _ = srv.accept()
        except OSError:
            return
        with conn:
            conn.settimeout(2.0)
            try:
                _ = conn.recv(4096)
                header = (
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Content-Length: 200\r\n"
                    b"Connection: close\r\n\r\n"
                )
                conn.sendall(header)
                for _ in range(200):
                    if stop_evt.is_set():
                        break
                    conn.sendall(b" ")
                    time.sleep(0.03)
            except OSError:
                pass

    thread = threading.Thread(target=serve_drip, daemon=True)
    thread.start()
    try:
        t0 = time.monotonic()
        with (
            Client(
                f"http://127.0.0.1:{port}",
                "semc_test",
                call_timeout=0.2,
                get_timeout=0.2,
                retry=RetryPolicy(max_attempts=1),
            ) as client,
            pytest.raises(SemcacheError) as exc,
        ):
            client.get(CACHE_ID, bundle_id="b1", question="Q?")
        elapsed = time.monotonic() - t0
        assert exc.value.kind == "deadline_exceeded"
        assert elapsed < 0.8
    finally:
        stop_evt.set()
        srv.close()
        thread.join(timeout=1.0)

    # Async slow-drip stream must hit asyncio.timeout total wall-clock budget.
    class _SlowAsyncStream(httpx2.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            for _ in range(100):
                yield b" "
                await asyncio.sleep(0.03)

    async def slow_async_handler(_req: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            headers={"content-type": "application/json"},
            stream=_SlowAsyncStream(),
        )

    t1 = time.monotonic()
    async with AsyncClient(
        "http://localhost:8080",
        "semc_test",
        call_timeout=0.15,
        get_timeout=0.15,
        retry=RetryPolicy(max_attempts=1),
        transport=httpx2.MockTransport(slow_async_handler),
    ) as aclient:
        with pytest.raises(SemcacheError) as aexc:
            await aclient.get(CACHE_ID, bundle_id="b1", question="Q?")
    assert aexc.value.kind == "deadline_exceeded"
    assert (time.monotonic() - t1) < 0.6


async def test_should_sanitize_control_chars_and_skip_oversized_questions() -> None:
    assert sanitize_question("Hello\x00\x07\x7f\x85\n\r\tWorld 🚀") == "Hello\n\r\tWorld 🚀"
    assert MAX_QUESTION_CHARS == 4096

    ring = Keyring(current=Keyring.generate_key())
    seen_ops: list[tuple[str, dict[str, Any]]] = []
    stored: dict[str, str] = {}

    def handler(req: httpx2.Request) -> httpx2.Response:
        op = req.url.path.rsplit("/", 1)[-1]
        body = json.loads(req.content.decode("utf-8"))
        seen_ops.append((op, body))
        if op == "set":
            stored[body["question"]] = body["answer"]
            return httpx2.Response(
                200,
                json={"cache_id": CACHE_ID, "stored": True, "etag": "aa" * 32, "revision": 1},
            )
        if op == "get":
            ans = stored.get(body["question"])
            if ans is None:
                return httpx2.Response(
                    200,
                    json={
                        "cache_id": CACHE_ID,
                        "encrypted": True,
                        "candidates": [],
                        "reason": "no_entries",
                    },
                )
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "encrypted": True,
                    "candidates": [
                        {
                            "question": body["question"],
                            "answer": ans,
                            "etag": "aa" * 32,
                            "probability": 1.0,
                            "matched_by": "exact_text",
                            "revision": 1,
                        }
                    ],
                },
            )
        return httpx2.Response(404)

    with Client(
        "http://localhost:8080",
        "semc_test",
        keyring=ring,
        retry=RetryPolicy(max_attempts=1),
        transport=httpx2.MockTransport(handler),
    ) as client:
        # Control chars stripped BEFORE AAD binding so encrypted round-trip succeeds.
        client.set(CACHE_ID, bundle_id="b1", question="Refund\x00 policy?\x07", answer="30 days")
        assert seen_ops[-1][1]["question"] == "Refund policy?"
        got = client.get(CACHE_ID, bundle_id="b1", question="Refund\x00 policy?\x7f")
        assert len(got.candidates) == 1
        assert got.candidates[0].answer == "30 days"

        # 4097 code points skips /get and /set completely and invokes produce directly.
        before = len(seen_ops)
        oversized = "a" * (MAX_QUESTION_CHARS + 1)
        out = client.get_or_set(
            CACHE_ID,
            bundle_id="b1",
            question=oversized,
            produce=lambda: ProducedAnswer("live-oversized"),
        )
        assert isinstance(out, GetOrSetMiss)
        assert out.answer == "live-oversized"
        assert out.stored is False
        assert out.degraded is False
        assert len(seen_ops) == before

        # 4096 multi-byte emoji code points (> 4096 UTF-8 bytes) IS allowed.
        emoji_4096 = "🚀" * MAX_QUESTION_CHARS
        out_emoji = client.get_or_set(
            CACHE_ID,
            bundle_id="b1",
            question=emoji_4096,
            produce=lambda: ProducedAnswer("emoji-ok"),
        )
        assert isinstance(out_emoji, GetOrSetMiss)
        assert out_emoji.stored is True
        assert seen_ops[-2][0] == "get"
        assert seen_ops[-1][0] == "set"

    async with AsyncClient(
        "http://localhost:8080",
        "semc_test",
        keyring=ring,
        retry=RetryPolicy(max_attempts=1),
        transport=httpx2.MockTransport(handler),
    ) as aclient:
        before = len(seen_ops)

        async def _prod_big() -> ProducedAnswer:
            return ProducedAnswer("async-oversized")

        aout = await aclient.get_or_set(
            CACHE_ID,
            bundle_id="b1",
            question="🚀" * (MAX_QUESTION_CHARS + 1),
            produce=_prod_big,
        )
        assert isinstance(aout, GetOrSetMiss)
        assert aout.answer == "async-oversized"
        assert aout.stored is False
        assert len(seen_ops) == before


async def test_should_fail_closed_on_encryption_contract_mismatch() -> None:
    ring = Keyring(current=Keyring.generate_key())
    resp_encrypted = True

    def handler(req: httpx2.Request) -> httpx2.Response:
        op = req.url.path.rsplit("/", 1)[-1]
        if op == "get":
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "encrypted": resp_encrypted,
                    "candidates": [
                        {
                            "question": "Q?",
                            "answer": "c2VjcmV0LWNpcGhlcnRleHQ=",
                            "etag": "aa" * 32,
                            "probability": 1.0,
                            "matched_by": "exact_text",
                            "revision": 1,
                        }
                    ],
                },
            )
        if op == "diff":
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "encrypted": resp_encrypted,
                    "question": "Q?",
                    "from": {
                        "bundle_version": "v1",
                        "candidate": {
                            "question": "Q?",
                            "answer": "c2VjcmV0",
                            "etag": "11" * 32,
                            "probability": 1.0,
                            "matched_by": "exact_text",
                            "revision": 1,
                        },
                    },
                    "to": {"bundle_version": "v2", "candidate": None, "reason": "no_entries"},
                    "answer_changed": None,
                },
            )
        if op == "entries":
            body = json.loads(req.content.decode("utf-8"))
            inc = bool(body.get("include_answers"))
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "encrypted": resp_encrypted,
                    "items": [
                        {
                            "id": "e1",
                            "bundle_id": "b1",
                            "bundle_version": "v1",
                            "question": "Q?",
                            "answer": "c2VjcmV0" if inc else None,
                            "answer_bytes": 6,
                            "etag": "aa" * 32,
                            "created_at": "2026-01-01T00:00:00Z",
                            "updated_at": "2026-01-01T00:00:00Z",
                        }
                    ],
                    "next_cursor": None,
                },
            )
        return httpx2.Response(404)

    # Encrypted response without keyring fails closed on get, diff, and entries(include_answers).
    resp_encrypted = True
    with Client(
        "http://localhost:8080",
        "semc_test",
        retry=RetryPolicy(max_attempts=1),
        transport=httpx2.MockTransport(handler),
    ) as client:
        with pytest.raises(SemcacheError) as exc_get:
            client.get(CACHE_ID, bundle_id="b1", question="Q?")
        assert exc_get.value.kind == "invalid_input"

        with pytest.raises(SemcacheError) as exc_diff:
            client.diff(CACHE_ID, bundle_id="b1", from_version="v1", to_version="v2", question="Q?")
        assert exc_diff.value.kind == "invalid_input"

        with pytest.raises(SemcacheError) as exc_entries:
            client.list_entries(CACHE_ID, include_answers=True)
        assert exc_entries.value.kind == "invalid_input"

        # Metadata-only listing without answers still works without a keyring.
        meta = client.list_entries(CACHE_ID, include_answers=False)
        assert len(meta.items) == 1
        assert meta.items[0].answer is None

    # Plaintext response with keyring fails closed on get, diff, list_entries(include_answers=True).
    resp_encrypted = False
    async with AsyncClient(
        "http://localhost:8080",
        "semc_test",
        keyring=ring,
        retry=RetryPolicy(max_attempts=1),
        transport=httpx2.MockTransport(handler),
    ) as aclient:
        with pytest.raises(SemcacheError) as exc_aget:
            await aclient.get(CACHE_ID, bundle_id="b1", question="Q?")
        assert exc_aget.value.kind == "invalid_input"

        with pytest.raises(SemcacheError) as exc_adiff:
            await aclient.diff(
                CACHE_ID, bundle_id="b1", from_version="v1", to_version="v2", question="Q?"
            )
        assert exc_adiff.value.kind == "invalid_input"

        with pytest.raises(SemcacheError) as exc_aentries:
            await aclient.list_entries(CACHE_ID, include_answers=True)
        assert exc_aentries.value.kind == "invalid_input"


async def test_should_degrade_on_500_internal_and_malformed_200_in_get_or_set() -> None:
    mode = "500"

    def handler(req: httpx2.Request) -> httpx2.Response:
        if mode == "500":
            return httpx2.Response(
                500,
                headers={"content-type": "application/problem+json"},
                json={"kind": "internal", "detail": "upstream panic"},
            )
        return httpx2.Response(200, content=b"{corrupt-json")

    with Client(
        "http://localhost:8080",
        "semc_test",
        retry=RetryPolicy(max_attempts=1),
        transport=httpx2.MockTransport(handler),
    ) as client:
        out_500 = client.get_or_set(
            CACHE_ID,
            bundle_id="b1",
            question="Q?",
            produce=lambda: ProducedAnswer("live-500"),
        )
        assert isinstance(out_500, GetOrSetMiss)
        assert out_500.answer == "live-500"
        assert out_500.degraded is True
        assert out_500.degrade_error is not None
        assert out_500.degrade_error.kind == "internal"

        mode = "bad-200"
        out_bad = client.get_or_set(
            CACHE_ID,
            bundle_id="b1",
            question="Q?",
            produce=lambda: ProducedAnswer("live-bad-200"),
        )
        assert isinstance(out_bad, GetOrSetMiss)
        assert out_bad.answer == "live-bad-200"
        assert out_bad.degraded is True
        assert out_bad.degrade_error is not None
        assert out_bad.degrade_error.kind == "internal"

    async with AsyncClient(
        "http://localhost:8080",
        "semc_test",
        retry=RetryPolicy(max_attempts=1),
        transport=httpx2.MockTransport(handler),
    ) as aclient:
        mode = "500"

        async def _prod() -> ProducedAnswer:
            return ProducedAnswer("async-live-500")

        aout = await aclient.get_or_set(CACHE_ID, bundle_id="b1", question="Q?", produce=_prod)
        assert isinstance(aout, GetOrSetMiss)
        assert aout.answer == "async-live-500"
        assert aout.degraded is True
        assert aout.degrade_error is not None
        assert aout.degrade_error.kind == "internal"


async def test_should_preserve_produced_answer_on_surrogate_and_post_produce_errors() -> None:
    calls = 0

    def handler(req: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        if req.url.path.endswith("/get"):
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "encrypted": False,
                    "candidates": [],
                    "reason": "no_entries",
                },
            )
        raise AssertionError("set must not hit network for unencodable JSON")

    with Client(
        "http://localhost:8080",
        "semc_test",
        retry=RetryPolicy(max_attempts=3, initial_backoff=0.001, max_backoff=0.002),
        transport=httpx2.MockTransport(handler),
    ) as client:
        # Direct set with lone surrogate fails fast as non-retryable invalid_input without retries.
        with pytest.raises(SemcacheError) as exc_surr:
            client.set(CACHE_ID, bundle_id="b1", question="Q?", answer="bad\ud800surrogate")
        assert exc_surr.value.kind == "invalid_input"
        assert exc_surr.value.status == 400
        assert calls == 0

        # get_or_set preserves live answer even when produced answer contains a lone surrogate.
        surr_out = client.get_or_set(
            CACHE_ID,
            bundle_id="b1",
            question="Q?",
            produce=lambda: ProducedAnswer("live\ud800answer"),
        )
        assert isinstance(surr_out, GetOrSetMiss)
        assert surr_out.answer == "live\ud800answer"
        assert surr_out.stored is False
        assert surr_out.store_error is not None
        assert surr_out.store_error.kind == "invalid_input"

        # Upfront invalid default_expire_in_seconds fails fast before produce().
        with pytest.raises(ValueError, match="default_expire_in_seconds"):
            client.get_or_set(
                CACHE_ID,
                bundle_id="b1",
                question="Q?",
                produce=lambda: (_ for _ in ()).throw(AssertionError("must not run")),
                default_expire_in_seconds=0,
            )

        # Post-produce validation errors preserve live answer as store_error.
        bad_produced = ProducedAnswer("live-valid")
        object.__setattr__(bad_produced, "expire_in_seconds", 0)
        bad_ttl_out = client.get_or_set(
            CACHE_ID,
            bundle_id="b1",
            question="Q?",
            produce=lambda: bad_produced,
        )
        assert isinstance(bad_ttl_out, GetOrSetMiss)
        assert bad_ttl_out.answer == "live-valid"
        assert bad_ttl_out.stored is False
        assert bad_ttl_out.store_error is not None
        assert bad_ttl_out.store_error.kind == "invalid_input"

    async with AsyncClient(
        "http://localhost:8080",
        "semc_test",
        retry=RetryPolicy(max_attempts=3, initial_backoff=0.001, max_backoff=0.002),
        transport=httpx2.MockTransport(handler),
    ) as aclient:

        async def _prod_surr() -> ProducedAnswer:
            return ProducedAnswer("async\ud800answer")

        asurr = await aclient.get_or_set(
            CACHE_ID, bundle_id="b1", question="Q?", produce=_prod_surr
        )
        assert isinstance(asurr, GetOrSetMiss)
        assert asurr.answer == "async\ud800answer"
        assert asurr.stored is False
        assert asurr.store_error is not None
        assert asurr.store_error.kind == "invalid_input"


async def test_should_skip_blank_answers_and_reject_non_string_answers() -> None:
    set_calls = 0

    def handler(req: httpx2.Request) -> httpx2.Response:
        nonlocal set_calls
        if req.url.path.endswith("/set"):
            set_calls += 1
        return httpx2.Response(
            200,
            json={
                "cache_id": CACHE_ID,
                "encrypted": False,
                "candidates": [],
                "reason": "no_entries",
            },
        )

    with Client(
        "http://localhost:8080",
        "semc_test",
        retry=RetryPolicy(max_attempts=1),
        transport=httpx2.MockTransport(handler),
    ) as client:
        with pytest.raises(SemcacheError) as exc_non_str:
            client.set(
                CACHE_ID,
                bundle_id="b1",
                question="Q?",
                answer=123,  # type: ignore[arg-type]
            )
        assert exc_non_str.value.kind == "invalid_input"
        assert set_calls == 0

        blank_out = client.get_or_set(
            CACHE_ID,
            bundle_id="b1",
            question="Q?",
            produce=lambda: ProducedAnswer("   \n\t  "),
        )
        assert isinstance(blank_out, GetOrSetMiss)
        assert blank_out.answer == "   \n\t  "
        assert blank_out.stored is False
        assert blank_out.store_error is None
        assert set_calls == 0

    async with AsyncClient(
        "http://localhost:8080",
        "semc_test",
        retry=RetryPolicy(max_attempts=1),
        transport=httpx2.MockTransport(handler),
    ) as aclient:

        async def _prod_empty() -> ProducedAnswer:
            return ProducedAnswer("")

        ablank = await aclient.get_or_set(
            CACHE_ID, bundle_id="b1", question="Q?", produce=_prod_empty
        )
        assert isinstance(ablank, GetOrSetMiss)
        assert ablank.stored is False
        assert ablank.store_error is None
        assert set_calls == 0


async def test_should_bound_best_effort_set_to_get_timeout_without_retries() -> None:
    set_attempts = 0

    def handler(req: httpx2.Request) -> httpx2.Response:
        nonlocal set_attempts
        if req.url.path.endswith("/get"):
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "encrypted": False,
                    "candidates": [],
                    "reason": "no_entries",
                },
            )
        set_attempts += 1
        return httpx2.Response(
            503,
            headers={"content-type": "application/problem+json"},
            json={"kind": "unavailable", "detail": "temporary"},
        )

    policy = RetryPolicy(max_attempts=3, initial_backoff=0.05, max_backoff=0.1)
    with Client(
        "http://localhost:8080",
        "semc_test",
        call_timeout=5.0,
        get_timeout=0.15,
        retry=policy,
        transport=httpx2.MockTransport(handler),
    ) as client:
        out = client.get_or_set(
            CACHE_ID,
            bundle_id="b1",
            question="Q?",
            produce=lambda: ProducedAnswer("fresh"),
        )
        assert isinstance(out, GetOrSetMiss)
        assert out.answer == "fresh"
        assert out.stored is False
        assert out.store_error is not None
        assert out.store_error.kind == "unavailable"
        assert set_attempts == 1

    set_attempts = 0
    async with AsyncClient(
        "http://localhost:8080",
        "semc_test",
        call_timeout=5.0,
        get_timeout=0.15,
        retry=policy,
        transport=httpx2.MockTransport(handler),
    ) as aclient:

        async def _prod() -> ProducedAnswer:
            return ProducedAnswer("fresh-async")

        aout = await aclient.get_or_set(CACHE_ID, bundle_id="b1", question="Q?", produce=_prod)
        assert isinstance(aout, GetOrSetMiss)
        assert aout.stored is False
        assert aout.store_error is not None
        assert aout.store_error.kind == "unavailable"
        assert set_attempts == 1


def test_should_support_exception_args_hashing_pickle_and_copy_on_semcache_error() -> None:
    err = SemcacheError(
        kind="rate_limited",
        status=429,
        detail="slow down",
        fields={"question": "too fast"},
        request_id="req-99",
        retry_after_ms=500,
        region="us-east-1",
        endpoint="https://us-east-1.api.semcache.io",
    )
    assert err.args == ("slow down",)
    assert hash(err) is not None
    assert err in {err}

    unpickled = pickle.loads(pickle.dumps(err))
    assert unpickled.kind == err.kind
    assert unpickled.status == err.status
    assert unpickled.detail == err.detail
    assert unpickled.fields == err.fields
    assert unpickled.request_id == err.request_id
    assert unpickled.retry_after_ms == err.retry_after_ms
    assert unpickled.region == err.region
    assert unpickled.endpoint == err.endpoint
    assert unpickled.args == ("slow down",)

    copied = copy.deepcopy(err)
    assert copied.detail == "slow down"
    assert copied.fields == {"question": "too fast"}


def test_should_reject_naive_datetime_expire_at_and_send_sdk_user_agent() -> None:
    naive = datetime(2027, 1, 1, 12, 0, 0)
    with pytest.raises(ValueError, match="timezone-aware"):
        ProducedAnswer("A", expire_at=naive)

    seen_ua: list[str | None] = []

    def handler(req: httpx2.Request) -> httpx2.Response:
        seen_ua.append(req.headers.get("user-agent"))
        return httpx2.Response(
            200,
            json={"global_endpoint": "https://api.semcache.io", "regions": []},
        )

    with Client(
        "http://localhost:8080",
        "semc_test",
        transport=httpx2.MockTransport(handler),
    ) as client:
        with pytest.raises(ValueError, match="timezone-aware"):
            client.set(CACHE_ID, bundle_id="b1", question="Q?", answer="A", expire_at=naive)
        client.list_regions()

    assert len(seen_ua) == 1
    assert seen_ua[0] is not None
    assert seen_ua[0].startswith("semcache-python/")


async def test_should_decode_unavailable_miss_reason_for_sync_and_async_get_and_diff() -> None:
    def handler(req: httpx2.Request) -> httpx2.Response:
        if req.url.path.endswith("/diff"):
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "encrypted": False,
                    "question": "Q?",
                    "from": {"bundle_version": "v1", "reason": "unavailable"},
                    "to": {"bundle_version": "v2", "reason": "no_match"},
                },
            )
        return httpx2.Response(
            200,
            json={
                "cache_id": CACHE_ID,
                "encrypted": False,
                "candidates": [],
                "reason": "unavailable",
            },
        )

    with Client(
        "http://localhost:8080",
        "semc_test",
        transport=httpx2.MockTransport(handler),
    ) as client:
        got = client.get(CACHE_ID, bundle_id="b1", question="Q?")
        assert got.candidates == ()
        assert got.reason == "unavailable"

        diff = client.diff(
            CACHE_ID,
            bundle_id="b1",
            from_version="v1",
            to_version="v2",
            question="Q?",
        )
        assert diff.from_side.reason == "unavailable"
        assert diff.to_side.reason == "no_match"
        assert diff.answer_changed is None

    async with AsyncClient(
        "http://localhost:8080",
        "semc_test",
        transport=httpx2.MockTransport(handler),
    ) as aclient:
        agot = await aclient.get(CACHE_ID, bundle_id="b1", question="Q?")
        assert agot.candidates == ()
        assert agot.reason == "unavailable"


async def test_should_support_guarded_delete_and_preserve_unguarded_callers() -> None:
    captured: list[tuple[dict[str, Any], str | None]] = []
    return_503 = False

    def handler(req: httpx2.Request) -> httpx2.Response:
        body: dict[str, Any] = json.loads(req.content.decode("utf-8"))
        captured.append((body, req.headers.get("idempotency-key")))
        if return_503:
            return httpx2.Response(
                503,
                headers={"content-type": "application/problem+json"},
                json={"kind": "unavailable", "detail": "temporary"},
            )
        deleted = body.get("if_revision") != 99
        return httpx2.Response(200, json={"cache_id": CACHE_ID, "deleted": deleted})

    retry = RetryPolicy(max_attempts=3, initial_backoff=0.005, max_backoff=0.01)
    bad_revisions: list[Any] = [0, -1, True, False, 1.5, "2", 1 << 64]

    with Client(
        "http://localhost:8080",
        "semc_test",
        retry=retry,
        transport=httpx2.MockTransport(handler),
    ) as client:
        for bad in bad_revisions:
            with pytest.raises(ValueError, match="if_revision"):
                client.delete(CACHE_ID, bundle_id="b1", question="Q?", if_revision=bad)
        assert captured == []

        assert (
            client.delete(
                CACHE_ID,
                bundle_id="  café / policy  ",
                bundle_version=" v1 / α ",
                question="  What is the SLA?  ",
            )
            is True
        )
        assert captured[-1][0] == {
            "bundle_id": "  café / policy  ",
            "bundle_version": " v1 / α ",
            "question": "  What is the SLA?  ",
        }
        assert "if_revision" not in captured[-1][0]
        assert captured[-1][1] is not None

        assert (
            client.delete(
                CACHE_ID,
                bundle_id="  café / policy  ",
                bundle_version=" v1 / α ",
                question="  What is the SLA?  ",
                if_revision=99,
            )
            is False
        )
        assert len(captured) == 2
        assert captured[-1][0]["if_revision"] == 99

        max_u64 = (1 << 64) - 1
        assert client.delete(CACHE_ID, bundle_id="b1", question="Q?", if_revision=max_u64) is True
        assert captured[-1][0]["if_revision"] == max_u64

        return_503 = True
        with pytest.raises(SemcacheError) as exc:
            client.delete(CACHE_ID, bundle_id="b1", question="Q?", if_revision=3)
        assert exc.value.kind == "unavailable"
        assert len(captured) == 4

    return_503 = False
    async with AsyncClient(
        "http://localhost:8080",
        "semc_test",
        retry=retry,
        transport=httpx2.MockTransport(handler),
    ) as aclient:
        with pytest.raises(ValueError, match="if_revision"):
            await aclient.delete(CACHE_ID, bundle_id="b1", question="Q?", if_revision=0)
        assert len(captured) == 4

        assert (
            await aclient.delete(
                CACHE_ID,
                bundle_id="  café / policy  ",
                bundle_version=" v1 / α ",
                question="  What is the SLA?  ",
                if_revision=99,
            )
            is False
        )
        assert len(captured) == 5
        assert captured[-1][0]["if_revision"] == 99


def test_should_reject_invalid_api_key_without_echoing_secret_and_classify_local_errors() -> None:
    from semcache_sdk._http import map_transport_error

    secret = "semc_secret_value_999"
    for bad_key in (
        f"{secret}\n",
        f"{secret}\r\n",
        f"{secret} ",
        f" {secret}",
        f"{secret}\tfoo",
        f"{secret}\x00",
    ):
        with pytest.raises(ValueError) as exc_info:
            Client("http://localhost:8080", bad_key)
        assert secret not in str(exc_info.value)

        with pytest.raises(ValueError) as async_exc:
            AsyncClient("http://localhost:8080", bad_key)
        assert secret not in str(async_exc.value)

    proto_err = map_transport_error(
        httpx2.LocalProtocolError(f"Illegal header value b'Bearer {secret}\\n'")
    )
    assert proto_err.kind == "invalid_input"
    assert proto_err.status == 400
    assert proto_err.is_degradable() is False
    assert secret not in proto_err.detail

    closed_err = map_transport_error(RuntimeError(f"Cannot send with Bearer {secret}"))
    assert closed_err.kind == "invalid_input"
    assert closed_err.status == 400
    assert closed_err.is_degradable() is False
    assert secret not in closed_err.detail

    net_err = map_transport_error(httpx2.ConnectError(f"refused with {secret}"))
    assert net_err.kind == "unavailable"
    assert net_err.status == 503
    assert net_err.is_degradable() is True
    assert secret not in net_err.detail
