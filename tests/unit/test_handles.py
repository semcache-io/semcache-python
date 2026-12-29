from __future__ import annotations

import base64
import json
from datetime import UTC, datetime
from typing import Any

import httpx2
import pytest

from semcache_sdk import (
    AsyncBundleHandle,
    AsyncCacheHandle,
    AsyncClient,
    BundleHandle,
    CacheHandle,
    Client,
    GetOrSetHit,
    GetOrSetMiss,
    Keyring,
    ProducedAnswer,
    RetryPolicy,
    decrypt_envelope,
    encrypt_envelope,
)

CACHE_ID = "01960000-0000-7000-8000-000000000001"


def _encrypted_mock_handler(
    *,
    expected_keyring: Keyring,
    recorded: list[tuple[str, dict[str, Any]]],
    store: dict[tuple[str, str, str], str],
) -> Any:
    def handler(req: httpx2.Request) -> httpx2.Response:
        op = req.url.path.rsplit("/", 1)[-1]
        body = json.loads(req.content.decode("utf-8"))
        recorded.append((op, body))

        if op == "set":
            bid = body["bundle_id"]
            bver = body.get("bundle_version", "default")
            q = body["question"]
            store[(bid, bver, q)] = body["answer"]
            return httpx2.Response(
                200,
                json={"cache_id": CACHE_ID, "stored": True, "etag": "aa" * 32, "revision": 1},
            )

        if op == "get":
            bid = body["bundle_id"]
            bver = body.get("bundle_version", "default")
            q = body["question"]
            wire_ans = store.get((bid, bver, q))
            if wire_ans is None:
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
                            "question": q,
                            "answer": wire_ans,
                            "etag": "aa" * 32,
                            "probability": 1.0,
                            "matched_by": "exact_text",
                            "revision": 1,
                        }
                    ],
                },
            )

        if op == "delete":
            bid = body["bundle_id"]
            bver = body.get("bundle_version", "default")
            q = body["question"]
            existed = store.pop((bid, bver, q), None) is not None
            return httpx2.Response(200, json={"cache_id": CACHE_ID, "deleted": existed})

        if op == "delete-bundle":
            bid = body["bundle_id"]
            removed = [k for k in store if k[0] == bid]
            for k in removed:
                del store[k]
            return httpx2.Response(200, json={"cache_id": CACHE_ID, "deleted": bool(removed)})

        if op == "diff":
            bid = body["bundle_id"]
            fv = body["from_version"]
            tv = body["to_version"]
            q = body["question"]
            from_env = base64.b64encode(
                encrypt_envelope(expected_keyring, CACHE_ID, bid, fv, q, "old-secret")
            ).decode("ascii")
            to_env = base64.b64encode(
                encrypt_envelope(expected_keyring, CACHE_ID, bid, tv, q, "new-secret")
            ).decode("ascii")
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "encrypted": True,
                    "question": q,
                    "from": {
                        "bundle_version": fv,
                        "candidate": {
                            "question": q,
                            "answer": from_env,
                            "etag": "11" * 32,
                            "probability": 1.0,
                            "matched_by": "exact_text",
                            "revision": 1,
                        },
                    },
                    "to": {
                        "bundle_version": tv,
                        "candidate": {
                            "question": q,
                            "answer": to_env,
                            "etag": "22" * 32,
                            "probability": 1.0,
                            "matched_by": "exact_text",
                            "revision": 2,
                        },
                    },
                    "answer_changed": None,
                },
            )

        if op == "entries":
            cur = body.get("cursor")
            bver = body.get("bundle_version") or "v1"
            bid = body.get("bundle_id") or "docs"
            if cur is None:
                ans = (
                    base64.b64encode(
                        encrypt_envelope(expected_keyring, CACHE_ID, bid, bver, "Q1?", "S1")
                    ).decode("ascii")
                    if body.get("include_answers")
                    else None
                )
                return httpx2.Response(
                    200,
                    json={
                        "cache_id": CACHE_ID,
                        "encrypted": True,
                        "items": [
                            {
                                "id": "e1",
                                "bundle_id": bid,
                                "bundle_version": bver,
                                "question": "Q1?",
                                "answer": ans,
                                "answer_bytes": 2,
                                "etag": "11" * 32,
                                "created_at": "2026-01-01T00:00:00Z",
                                "updated_at": "2026-01-01T00:00:00Z",
                            }
                        ],
                        "next_cursor": "c2",
                    },
                )
            ans2 = (
                base64.b64encode(
                    encrypt_envelope(expected_keyring, CACHE_ID, bid, bver, "Q2?", "S2")
                ).decode("ascii")
                if body.get("include_answers")
                else None
            )
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "encrypted": True,
                    "items": [
                        {
                            "id": "e2",
                            "bundle_id": bid,
                            "bundle_version": bver,
                            "question": "Q2?",
                            "answer": ans2,
                            "answer_bytes": 2,
                            "etag": "22" * 32,
                            "created_at": "2026-01-01T00:00:00Z",
                            "updated_at": "2026-01-01T00:00:00Z",
                        }
                    ],
                    "next_cursor": None,
                },
            )

        if op == "bundles":
            cur = body.get("cursor")
            if cur is None:
                return httpx2.Response(
                    200,
                    json={
                        "items": [
                            {
                                "bundle_id": "docs",
                                "created_at": "2026-01-01T00:00:00Z",
                                "version_count": 2,
                                "entry_count": 2,
                            }
                        ],
                        "next_cursor": "bc2",
                    },
                )
            return httpx2.Response(
                200,
                json={
                    "items": [
                        {
                            "bundle_id": "faq",
                            "created_at": "2026-01-02T00:00:00Z",
                            "version_count": 1,
                            "entry_count": 1,
                        }
                    ],
                    "next_cursor": None,
                },
            )

        if op == "versions":
            cur = body.get("cursor")
            if cur is None:
                return httpx2.Response(
                    200,
                    json={
                        "items": [
                            {
                                "bundle_version": "v2",
                                "first_seen_at": "2026-02-01T00:00:00Z",
                            }
                        ],
                        "next_cursor": "vc2",
                    },
                )
            return httpx2.Response(
                200,
                json={
                    "items": [{"bundle_version": "v1", "first_seen_at": "2026-01-01T00:00:00Z"}],
                    "next_cursor": None,
                },
            )

        return httpx2.Response(404)

    return handler


def test_should_support_sync_cache_and_bundle_handles_with_keyring_and_default_ttl() -> None:
    client_ring = Keyring(current=Keyring.generate_key())
    cache_ring = Keyring(current=Keyring.generate_key())
    recorded: list[tuple[str, dict[str, Any]]] = []
    store: dict[tuple[str, str, str], str] = {}

    with Client(
        "http://localhost:8080",
        "semc_test",
        keyring=client_ring,
        retry=RetryPolicy(max_attempts=1),
        transport=httpx2.MockTransport(
            _encrypted_mock_handler(expected_keyring=cache_ring, recorded=recorded, store=store)
        ),
    ) as client:
        with pytest.raises(ValueError, match="default_expire_in_seconds"):
            client.cache(CACHE_ID, default_expire_in_seconds=0)
        with pytest.raises(ValueError, match="default_expire_in_seconds"):
            client.cache(CACHE_ID, default_expire_in_seconds=True)  # type: ignore[arg-type]

        inherited = client.cache(CACHE_ID)
        assert inherited.keyring is client_ring
        assert inherited.default_expire_in_seconds is None

        cache = client.cache(CACHE_ID, keyring=cache_ring, default_expire_in_seconds=3600)
        assert isinstance(cache, CacheHandle)
        assert cache.cache_id == CACHE_ID
        assert cache.keyring is cache_ring
        assert cache.default_expire_in_seconds == 3600

        # set uses cache_ring and default_expire_in_seconds=3600
        cache.set("docs", "Q?", "top-secret", bundle_version="v1")
        op, body = recorded[-1]
        assert op == "set"
        assert body["expire_in_seconds"] == 3600
        assert body["answer_encrypted"] is True
        decrypted = decrypt_envelope(
            cache_ring, CACHE_ID, "docs", "v1", "Q?", base64.b64decode(body["answer"])
        )
        assert decrypted == "top-secret"

        # Explicit expire_in_seconds overrides default
        cache.set("docs", "Q?", "override-ttl", bundle_version="v1", expire_in_seconds=120)
        assert recorded[-1][1]["expire_in_seconds"] == 120

        # Explicit expire_at suppresses default_expire_in_seconds
        exp_dt = datetime(2027, 5, 1, tzinfo=UTC)
        cache.set("docs", "Q?", "override-at", bundle_version="v1", expire_at=exp_dt)
        assert "expire_in_seconds" not in recorded[-1][1]
        assert recorded[-1][1]["expire_at"].startswith("2027-05-01")

        # get decrypts with cache_ring
        got = cache.get("docs", "Q?", bundle_version="v1")
        assert got.candidates[0].answer == "override-at"

        # BundleHandle inherits cache_ring and default_expire_in_seconds
        b_v1 = cache.bundle("docs", "v1")
        assert isinstance(b_v1, BundleHandle)
        assert b_v1.cache_id == CACHE_ID
        assert b_v1.bundle_id == "docs"
        assert b_v1.bundle_version == "v1"

        b_v2 = b_v1.version("v2")
        assert b_v1.bundle_version == "v1"  # immutable
        assert b_v2.bundle_version == "v2"

        # get_or_set miss applies cache default TTL and encrypts with cache_ring
        miss = b_v2.get_or_set("New Q?", lambda: ProducedAnswer("brand-new"))
        assert isinstance(miss, GetOrSetMiss)
        assert miss.stored is True
        assert recorded[-1][0] == "set"
        assert recorded[-1][1]["bundle_version"] == "v2"
        assert recorded[-1][1]["expire_in_seconds"] == 3600

        # Subsequent get_or_set hits and decrypts cleanly
        hit = b_v2.get_or_set(
            "New Q?",
            lambda: (_ for _ in ()).throw(AssertionError("produce must not run on hit")),
        )
        assert isinstance(hit, GetOrSetHit)
        assert hit.answer == "brand-new"

        # Encrypted diff computes answer_changed locally after decryption
        diff_res = b_v2.diff("v1", "v2", "Q?")
        assert diff_res.answer_changed is True
        assert diff_res.from_side.candidate is not None
        assert diff_res.from_side.candidate.answer == "old-secret"
        assert diff_res.to_side.candidate is not None
        assert diff_res.to_side.candidate.answer == "new-secret"

        # list_entries / iter_entries on bundle (scoped to v2 vs all_versions=True)
        page = b_v2.list_entries(include_answers=True)
        assert recorded[-1][1]["bundle_version"] == "v2"
        assert page.items[0].answer == "S1"

        all_ver_page = b_v2.list_entries(all_versions=True)
        assert "bundle_version" not in recorded[-1][1]
        assert recorded[-1][1]["all_versions"] is True
        assert len(all_ver_page.items) == 1

        iter_ans = [e.answer for e in b_v2.iter_entries(include_answers=True, page_size=1)]
        assert iter_ans == ["S1", "S2"]

        # versions & iter_versions on bundle + list_bundles / iter_bundles on cache
        assert b_v2.versions().items[0].bundle_version == "v2"
        assert [v.bundle_version for v in b_v2.iter_versions(page_size=1)] == ["v2", "v1"]
        assert [b.bundle_id for b in cache.iter_bundles(page_size=1)] == ["docs", "faq"]
        assert cache.list_bundles().items[0].bundle_id == "docs"
        assert cache.bundle_versions("docs").items[0].bundle_version == "v2"
        assert [v.bundle_version for v in cache.iter_bundle_versions("docs")] == ["v2", "v1"]
        assert [e.id for e in cache.iter_entries(bundle_id="docs")] == ["e1", "e2"]

        # delete, delete_all, delete_bundle, delete_bundles
        assert b_v2.delete("New Q?") is True
        assert b_v1.delete_all() is True
        cache.set("other", "Q?", "A")
        assert cache.delete("other", "Q?") is True
        cache.set("batch-1", "Q?", "A")
        cache.set("batch-2", "Q?", "A")
        batch_res = cache.delete_bundles(["batch-1", "batch-2"], concurrency=2)
        assert batch_res == {"batch-1": True, "batch-2": True}

        get_and_diff_bodies = [b for op, b in recorded if op in ("get", "diff")]
        assert len(get_and_diff_bodies) >= 4
        assert all("threshold" not in b for b in get_and_diff_bodies)


async def test_should_support_async_cache_and_bundle_handles() -> None:
    cache_ring = Keyring(current=Keyring.generate_key())
    recorded: list[tuple[str, dict[str, Any]]] = []
    store: dict[tuple[str, str, str], str] = {}

    async with AsyncClient(
        "http://localhost:8080",
        "semc_test",
        retry=RetryPolicy(max_attempts=1),
        transport=httpx2.MockTransport(
            _encrypted_mock_handler(expected_keyring=cache_ring, recorded=recorded, store=store)
        ),
    ) as client:
        cache = client.cache(CACHE_ID, keyring=cache_ring, default_expire_in_seconds=1800)
        assert isinstance(cache, AsyncCacheHandle)
        assert cache.cache_id == CACHE_ID
        assert cache.keyring is cache_ring
        assert cache.default_expire_in_seconds == 1800

        bundle = cache.bundle("docs", "v1")
        assert isinstance(bundle, AsyncBundleHandle)
        assert bundle.cache_id == CACHE_ID
        assert bundle.bundle_id == "docs"
        assert bundle.bundle_version == "v1"

        v2 = bundle.version("v2")
        assert bundle.bundle_version == "v1"
        assert v2.bundle_version == "v2"

        await v2.set("Q?", "encrypted-async")
        assert recorded[-1][1]["expire_in_seconds"] == 1800
        assert recorded[-1][1]["answer_encrypted"] is True

        got = await v2.get("Q?")
        assert got.candidates[0].answer == "encrypted-async"

        async def prod() -> ProducedAnswer:
            return ProducedAnswer("async-miss-val", expire_at="2027-07-01T00:00:00Z")

        miss = await v2.get_or_set("Q-miss?", prod)
        assert isinstance(miss, GetOrSetMiss)
        assert miss.stored is True
        assert recorded[-1][1]["expire_at"] == "2027-07-01T00:00:00Z"
        assert "expire_in_seconds" not in recorded[-1][1]

        diff = await v2.diff("v1", "v2", "Q?")
        assert diff.answer_changed is True
        assert diff.to_side.candidate is not None
        assert diff.to_side.candidate.answer == "new-secret"

        assert (await v2.list_entries(include_answers=True)).items[0].answer == "S1"
        assert [e.answer async for e in v2.iter_entries(include_answers=True, page_size=1)] == [
            "S1",
            "S2",
        ]
        assert (await v2.versions()).items[0].bundle_version == "v2"
        assert [v.bundle_version async for v in v2.iter_versions(page_size=1)] == ["v2", "v1"]
        assert (await cache.list_bundles()).items[0].bundle_id == "docs"
        assert [b.bundle_id async for b in cache.iter_bundles(page_size=1)] == ["docs", "faq"]
        assert (await cache.bundle_versions("docs")).items[0].bundle_version == "v2"
        assert [v.bundle_version async for v in cache.iter_bundle_versions("docs")] == ["v2", "v1"]
        assert [e.id async for e in cache.iter_entries(bundle_id="docs")] == ["e1", "e2"]

        assert await v2.delete("Q?") is True
        assert await v2.delete_all() is True
        await cache.set("b-a", "Q?", "A")
        await cache.set("b-b", "Q?", "A")
        assert await cache.delete_bundles(["b-a", "b-b"], concurrency=2) == {
            "b-a": True,
            "b-b": True,
        }

        get_and_diff_bodies = [b for op, b in recorded if op in ("get", "diff")]
        assert len(get_and_diff_bodies) >= 3
        assert all("threshold" not in b for b in get_and_diff_bodies)


async def test_should_allow_explicit_keyring_none_opt_out_for_plaintext_cache() -> None:
    client_ring = Keyring(current=Keyring.generate_key())
    recorded: list[tuple[str, dict[str, Any]]] = []
    store: dict[tuple[str, str, str], str] = {}

    def plaintext_handler(req: httpx2.Request) -> httpx2.Response:
        op = req.url.path.rsplit("/", 1)[-1]
        body = json.loads(req.content.decode("utf-8"))
        recorded.append((op, body))
        if op == "set":
            store[(body["bundle_id"], body.get("bundle_version", "default"), body["question"])] = (
                body["answer"]
            )
            return httpx2.Response(
                200,
                json={"cache_id": CACHE_ID, "stored": True, "etag": "aa" * 32, "revision": 1},
            )
        if op == "get":
            key = (body["bundle_id"], body.get("bundle_version", "default"), body["question"])
            ans = store[key]
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "encrypted": False,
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
        keyring=client_ring,
        retry=RetryPolicy(max_attempts=1),
        transport=httpx2.MockTransport(plaintext_handler),
    ) as client:
        plain = client.cache(CACHE_ID, keyring=None)
        assert plain.keyring is None
        plain.set("docs", "Q?", "plain-sync")
        assert "answer_encrypted" not in recorded[-1][1]
        assert recorded[-1][1]["answer"] == "plain-sync"
        got = plain.get("docs", "Q?")
        assert got.candidates[0].answer == "plain-sync"

        # Direct client call with keyring=None also opts out of client_ring.
        client.set(CACHE_ID, bundle_id="docs", question="Q2?", answer="plain-direct", keyring=None)
        assert "answer_encrypted" not in recorded[-1][1]
        got2 = client.get(CACHE_ID, bundle_id="docs", question="Q2?", keyring=None)
        assert got2.candidates[0].answer == "plain-direct"

    async with AsyncClient(
        "http://localhost:8080",
        "semc_test",
        keyring=client_ring,
        retry=RetryPolicy(max_attempts=1),
        transport=httpx2.MockTransport(plaintext_handler),
    ) as aclient:
        aplain = aclient.cache(CACHE_ID, keyring=None)
        assert aplain.keyring is None
        await aplain.set("docs", "Q-async?", "plain-async")
        assert "answer_encrypted" not in recorded[-1][1]
        agot = await aplain.get("docs", "Q-async?")
        assert agot.candidates[0].answer == "plain-async"


async def test_should_forward_if_revision_on_sync_and_async_handles() -> None:
    sent: list[dict[str, Any]] = []

    def handler(req: httpx2.Request) -> httpx2.Response:
        body: dict[str, Any] = json.loads(req.content.decode("utf-8"))
        sent.append(body)
        return httpx2.Response(
            200,
            json={"cache_id": CACHE_ID, "deleted": body.get("if_revision") != 7},
        )

    with Client(
        "http://localhost:8080",
        "semc_test",
        retry=RetryPolicy(max_attempts=1),
        transport=httpx2.MockTransport(handler),
    ) as client:
        cache = client.cache(CACHE_ID)
        bundle = cache.bundle("  policy / α  ", " v2 ")

        assert bundle.delete("  Refund window?  ") is True
        assert sent[-1] == {
            "bundle_id": "  policy / α  ",
            "bundle_version": " v2 ",
            "question": "  Refund window?  ",
        }
        assert "if_revision" not in sent[-1]

        assert bundle.delete("  Refund window?  ", if_revision=7) is False
        assert sent[-1]["if_revision"] == 7

        assert (
            cache.delete(
                "  policy / α  ",
                "  Refund window?  ",
                bundle_version=" v2 ",
                if_revision=8,
            )
            is True
        )
        assert sent[-1]["if_revision"] == 8

    async with AsyncClient(
        "http://localhost:8080",
        "semc_test",
        retry=RetryPolicy(max_attempts=1),
        transport=httpx2.MockTransport(handler),
    ) as aclient:
        acache = aclient.cache(CACHE_ID)
        abundle = acache.bundle("  policy / α  ", " v2 ")

        assert await abundle.delete("  Refund window?  ", if_revision=7) is False
        assert sent[-1]["if_revision"] == 7
        assert (
            await acache.delete(
                "  policy / α  ",
                "  Refund window?  ",
                bundle_version=" v2 ",
                if_revision=8,
            )
            is True
        )
        assert sent[-1]["if_revision"] == 8
