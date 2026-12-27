from __future__ import annotations

import asyncio
import base64
import copy
import json
import pickle
import threading
import time
from typing import Any

import httpx2
import pytest

import semcache_sdk
from semcache_sdk import (
    DEFAULT_BUNDLE_VERSION,
    AsyncClient,
    BundleMetadataResponse,
    Client,
    DocumentDiffItem,
    DocumentManifestEntry,
    EntryProvenance,
    GetOrSetHit,
    GetOrSetMiss,
    GoldenApproveResponse,
    GoldenCopyVersionResponse,
    GoldenFreezeResponse,
    GoldenHistoryPage,
    GoldenListPage,
    GoldenLockMeta,
    GoldenLockRecord,
    GoldenReviewResponse,
    GoldenStatusResponse,
    Keyring,
    ObserveEvent,
    ProducedAnswer,
    RetryPolicy,
    SemcacheError,
    SourceCitation,
    StageCandidateHint,
    decrypt_envelope,
    encrypt_envelope,
)
from semcache_sdk._http import decode_error_response

CACHE_ID = "01960000-0000-7000-8000-000000000001"


def _make_answer_store_handler(
    captured: list[tuple[str, str, dict[str, Any], str | None]],
    *,
    keyring: Keyring | None = None,
) -> Any:
    prefix = f"/v1/caches/{CACHE_ID}/"

    def handler(req: httpx2.Request) -> httpx2.Response:
        op = req.url.path.removeprefix(prefix)
        body: dict[str, Any] = json.loads(req.content.decode("utf-8")) if req.content else {}
        captured.append((req.method, op, body, req.headers.get("Idempotency-Key")))

        if op == "delete-version":
            return httpx2.Response(200, json={"cache_id": CACHE_ID, "deleted": True})

        if op == "bundles/metadata":
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "bundle_id": body["bundle_id"],
                    "bundle_version": body.get("bundle_version"),
                    "updated": True,
                },
            )

        if op == "golden-lock/lock":
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "bundle_id": body["bundle_id"],
                    "locked": True,
                    "golden_version": body["bundle_version"],
                    "version_hash": "sha256:v1hash",
                    "lock_revision": 1,
                    "entry_count": 3,
                    "locked_at": "2026-03-01T00:00:00Z",
                    "locked_by": {"kind": "user", "id": "usr-1", "label": "alice@acme.com"},
                    "reason": body.get("reason"),
                },
            )

        if op in ("golden-lock/freeze", "golden-lock/unfreeze"):
            is_freeze = op.endswith("/freeze")
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "bundle_id": body["bundle_id"],
                    "bundle_version": body["bundle_version"],
                    "frozen_for_review": is_freeze,
                    "version_hash": "sha256:v2hash",
                    "entry_count": 3,
                    "frozen_at": "2026-03-02T00:00:00Z" if is_freeze else None,
                },
            )

        if op == "golden-lock/review":
            bid = body["bundle_id"]
            cand_ver = body["candidate_version"]
            inc = bool(body.get("include_answers", True))
            q = "What is the refund window?"
            if keyring is not None:
                g_ans = (
                    base64.b64encode(
                        encrypt_envelope(keyring, CACHE_ID, bid, "v1", q, "30 days locked")
                    ).decode("ascii")
                    if inc
                    else None
                )
                c_ans = (
                    base64.b64encode(
                        encrypt_envelope(keyring, CACHE_ID, bid, cand_ver, q, "14 days staged")
                    ).decode("ascii")
                    if inc
                    else None
                )
            else:
                g_ans = "30 days locked" if inc else None
                c_ans = "14 days staged" if inc else None
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "encrypted": keyring is not None,
                    "bundle_id": bid,
                    "summary": {
                        "golden_version": "v1",
                        "golden_version_hash": "sha256:v1hash",
                        "candidate_version": cand_ver,
                        "candidate_version_hash": "sha256:v2hash",
                        "candidate_frozen_for_review": True,
                        "golden_entry_count": 3,
                        "candidate_entry_count": 3,
                        "unchanged_count": 2,
                        "changed_count": 1,
                        "missing_in_candidate_count": 0,
                        "added_in_candidate_count": 0,
                        "ready_to_approve": True,
                    },
                    "document_diffs": [
                        {
                            "doc_key": "policy",
                            "status": "modified",
                            "from": {
                                "doc_id": "policy",
                                "filename": "refunds.pdf",
                                "hash": "sha256:old",
                                "size_bytes": 1000,
                                "title": "Refund Policy v1",
                            },
                            "to": {
                                "doc_id": "policy",
                                "filename": "refunds.pdf",
                                "hash": "sha256:new",
                                "size_bytes": 1050,
                                "title": "Refund Policy v2",
                            },
                        }
                    ],
                    "items": [
                        {
                            "question": q,
                            "status": "changed",
                            "golden": {
                                "answer": g_ans,
                                "answer_digest": "sha256:g1",
                                "answer_bytes": 14,
                                "etag": "11" * 32,
                                "revision": 2,
                                "trust_status": "human_verified",
                                "updated_at": "2026-03-01T00:00:00Z",
                            },
                            "candidate": {
                                "answer": c_ans,
                                "answer_digest": "sha256:c2",
                                "answer_bytes": 14,
                                "etag": "22" * 32,
                                "revision": 1,
                                "trust_status": "auto_cached",
                                "updated_at": "2026-03-02T00:00:00Z",
                            },
                            "text_diff": {
                                "changed": True,
                                "granularity": "word",
                                "segments": [
                                    {"op": "delete", "text": "30"},
                                    {"op": "insert", "text": "14"},
                                    {"op": "equal", "text": " days"},
                                ],
                                "inserted_chars": 2,
                                "deleted_chars": 2,
                            },
                        }
                    ],
                    "next_cursor": "rev-next",
                },
            )

        if op == "golden-lock/copy-version":
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "bundle_id": body["bundle_id"],
                    "from_version": body["from_version"],
                    "to_version": body["to_version"],
                    "copied_count": 2,
                    "skipped_count": 1,
                    "to_version_hash": "sha256:v2copied",
                },
            )

        if op == "golden-lock/approve":
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "bundle_id": body["bundle_id"],
                    "locked": True,
                    "golden_version": body["bundle_version"],
                    "version_hash": body["expected_version_hash"],
                    "lock_revision": 2,
                    "entry_count": 3,
                    "locked_at": "2026-03-03T00:00:00Z",
                    "locked_by": {"kind": "api_key", "id": "key-42"},
                    "reason": body.get("reason"),
                    "previous_golden_version": "v1",
                    "action": "approved",
                    "missing_keys_count": 0,
                },
            )

        if op == "golden-lock/unlock":
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "bundle_id": body["bundle_id"],
                    "locked": False,
                    "golden_version": None,
                    "version_hash": None,
                    "lock_revision": 3,
                    "entry_count": 0,
                    "reason": body.get("reason"),
                },
            )

        if op == "golden-lock/status":
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "bundle_id": body["bundle_id"],
                    "locked": True,
                    "golden_version": "v1",
                    "version_hash": "sha256:v1hash",
                    "lock_revision": 1,
                    "entry_count": 3,
                    "locked_at": "2026-03-01T00:00:00Z",
                    "locked_by": {"kind": "user", "id": "u1", "label": "bob@acme.com"},
                    "pending_versions": [
                        {
                            "bundle_version": "v2",
                            "entry_count": 2,
                            "first_seen_at": "2026-03-02T00:00:00Z",
                            "frozen_for_review": True,
                            "version_hash": "sha256:v2hash",
                            "version_label": "Q2 Update",
                            "change_note": "Adjusted refund days",
                        }
                    ],
                },
            )

        if op == "golden-lock/list":
            return httpx2.Response(
                200,
                json={
                    "items": [
                        {
                            "bundle_id": "sop/refund-policy",
                            "title": "Refund Policy",
                            "golden_version": "v1",
                            "lock_revision": 1,
                            "entry_count": 3,
                            "locked_at": "2026-03-01T00:00:00Z",
                            "pending_version_count": 1,
                            "newest_pending_version": {
                                "bundle_version": "v2",
                                "entry_count": 2,
                                "first_seen_at": "2026-03-02T00:00:00Z",
                                "frozen_for_review": False,
                                "version_hash": "sha256:v2hash",
                            },
                        }
                    ],
                    "next_cursor": "gl-next",
                },
            )

        if op == "golden-lock/history":
            return httpx2.Response(
                200,
                json={
                    "items": [
                        {
                            "id": "01960000-0000-7000-8000-000000000777",
                            "action": "approved",
                            "from_version": "v1",
                            "to_version": "v2",
                            "version_hash": "sha256:v2hash",
                            "lock_revision": 2,
                            "actor": {"kind": "user", "id": "u1", "label": "alice@acme.com"},
                            "reason": "sign-off",
                            "created_at": "2026-03-03T00:00:00Z",
                        },
                        {
                            "id": "01960000-0000-7000-8000-000000000776",
                            "action": "locked",
                            "to_version": "v1",
                            "version_hash": "sha256:v1hash",
                            "lock_revision": 1,
                            "actor": {"kind": "system"},
                            "created_at": "2026-03-01T00:00:00Z",
                        },
                    ],
                    "next_cursor": None,
                },
            )

        return httpx2.Response(404)

    return handler


async def test_should_decrypt_golden_locked_and_aliased_reads_with_served_aad_sync_and_async() -> (
    None
):
    ring = Keyring(current=bytes([0x5A]) * 32)
    canonical_bid = "sop/refund-policy"
    alias_bid = "legacy/returns"
    q = "What is the refund window?"
    v1_ciphertext = base64.b64encode(
        encrypt_envelope(ring, CACHE_ID, canonical_bid, "v1", q, "30 days locked")
    ).decode("ascii")
    v1_direct_ct = base64.b64encode(
        encrypt_envelope(ring, CACHE_ID, canonical_bid, "v1", q, "30 days direct")
    ).decode("ascii")
    default_ct = base64.b64encode(
        encrypt_envelope(ring, CACHE_ID, "plain-bundle", DEFAULT_BUNDLE_VERSION, q, "default ver")
    ).decode("ascii")
    seen_bodies: list[dict[str, Any]] = []

    def handler(req: httpx2.Request) -> httpx2.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_bodies.append(body)
        if body["bundle_id"] == alias_bid:
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "encrypted": True,
                    "served_bundle_version": "v1",
                    "served_bundle_id": canonical_bid,
                    "golden_lock": {"golden_version": "v1", "bypassed": False},
                    "stage_candidate": {
                        "bundle_version": "v2",
                        "canonical_question": q,
                        "needed": True,
                    },
                    "candidates": [
                        {
                            "question": q,
                            "answer": v1_ciphertext,
                            "etag": "aa" * 32,
                            "revision": 4,
                            "probability": 0.99,
                            "matched_by": "meaning",
                            "trust_status": "human_verified",
                            "provenance": {
                                "agent": "support-bot",
                                "model": "gpt-4.1",
                                "prompt_version": "2026-03",
                                "citations": [
                                    {"doc": "refunds.pdf", "section": "2.1", "page": "4"}
                                ],
                                "trace_id": "tr-1",
                                "custom": {"region": "eu"},
                            },
                        }
                    ],
                },
            )
        if body["bundle_id"] == canonical_bid:
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "encrypted": True,
                    "served_bundle_version": "v1",
                    "golden_lock": {"golden_version": "v1", "bypassed": False},
                    "candidates": [
                        {
                            "question": q,
                            "answer": v1_direct_ct,
                            "etag": "bb" * 32,
                            "revision": 2,
                            "probability": 1.0,
                            "matched_by": "exact_text",
                            "trust_status": "human_edited",
                        }
                    ],
                },
            )
        return httpx2.Response(
            200,
            json={
                "cache_id": CACHE_ID,
                "encrypted": True,
                "served_bundle_version": "",
                "candidates": [
                    {
                        "question": q,
                        "answer": default_ct,
                        "etag": "cc" * 32,
                        "revision": 1,
                        "probability": 1.0,
                        "matched_by": "exact_text",
                    }
                ],
            },
        )

    with Client(
        "http://localhost:8080",
        "semc_test",
        keyring=ring,
        transport=httpx2.MockTransport(handler),
    ) as client:
        # Caller queries merged alias @ v2, server serves canonical @ v1 -> AAD uses served IDs!
        aliased = client.get(
            CACHE_ID,
            bundle_id=alias_bid,
            bundle_version="v2",
            question="Refund period?",
            bypass_golden_lock=False,
        )
        assert "bypass_golden_lock" not in seen_bodies[-1]
        assert aliased.served_bundle_id == canonical_bid
        assert aliased.served_bundle_version == "v1"
        assert aliased.golden_lock == GoldenLockMeta(golden_version="v1", bypassed=False)
        assert aliased.stage_candidate == StageCandidateHint(
            bundle_version="v2",
            canonical_question=q,
            needed=True,
        )
        assert len(aliased.candidates) == 1
        cand = aliased.candidates[0]
        assert cand.answer == "30 days locked"
        assert cand.trust_status == "human_verified"
        assert cand.provenance == EntryProvenance(
            agent="support-bot",
            model="gpt-4.1",
            prompt_version="2026-03",
            citations=(SourceCitation(doc="refunds.pdf", section="2.1", page="4"),),
            trace_id="tr-1",
            custom={"region": "eu"},
        )

        # Direct bundle locked at v1, queried as v2 -> AAD uses served_bundle_version="v1".
        direct = client.get(
            CACHE_ID,
            bundle_id=canonical_bid,
            bundle_version="v2",
            question=q,
            bypass_golden_lock=True,
        )
        assert seen_bodies[-1]["bypass_golden_lock"] is True
        assert direct.served_bundle_id is None
        assert direct.served_bundle_version == "v1"
        assert direct.candidates[0].answer == "30 days direct"
        assert direct.candidates[0].trust_status == "human_edited"

        # Empty served_bundle_version falls back to caller default ("default").
        fallback = client.get(CACHE_ID, bundle_id="plain-bundle", question=q)
        assert fallback.served_bundle_version == DEFAULT_BUNDLE_VERSION
        assert fallback.candidates[0].answer == "default ver"

    async with AsyncClient(
        "http://localhost:8080",
        "semc_test",
        keyring=ring,
        transport=httpx2.MockTransport(handler),
    ) as aclient:
        a_res = await aclient.get(
            CACHE_ID,
            bundle_id=alias_bid,
            bundle_version="v2",
            question="Refund period?",
            bypass_golden_lock=True,
        )
        assert seen_bodies[-1]["bypass_golden_lock"] is True
        assert a_res.served_bundle_id == canonical_bid
        assert a_res.served_bundle_version == "v1"
        assert a_res.candidates[0].answer == "30 days locked"


async def test_should_support_all_answer_store_and_golden_lock_methods_sync_and_async() -> None:
    ring = Keyring(current=Keyring.generate_key())
    doc = DocumentManifestEntry(
        doc_id="policy",
        filename="refunds.pdf",
        hash="sha256:abcd",
        size_bytes=2048,
        title="Refund Policy",
        description="Official terms",
        mime_type="application/pdf",
        source_url="https://docs.example.com/refunds.pdf",
    )
    doc_dict = {"filename": "faq.md", "hash": "sha256:ef01", "size_bytes": 512}

    captured_sync: list[tuple[str, str, dict[str, Any], str | None]] = []
    with Client(
        "http://localhost:8080",
        "semc_test",
        keyring=ring,
        transport=httpx2.MockTransport(_make_answer_store_handler(captured_sync, keyring=ring)),
    ) as client:
        assert client.delete_version(CACHE_ID, bundle_id="sop/refund", bundle_version="v0") is True

        meta = client.upsert_bundle_metadata(
            CACHE_ID,
            bundle_id="sop/refund",
            title="Refund Policy",
            description="Official policy",
            tags=["legal", "billing"],
            owner_team="Compliance",
            bundle_version="v1",
            version_label="Q1",
            change_note="Initial release",
            documents=[doc, doc_dict],
        )
        assert meta == BundleMetadataResponse(
            cache_id=CACHE_ID,
            bundle_id="sop/refund",
            updated=True,
            bundle_version="v1",
        )

        locked = client.golden_lock(
            CACHE_ID,
            bundle_id="sop/refund",
            bundle_version="v1",
            expected_version_hash="sha256:v1hash",
            reason="initial lock",
        )
        assert isinstance(locked, GoldenLockRecord)
        assert locked.locked is True
        assert locked.golden_version == "v1"
        assert locked.locked_by == "alice@acme.com"

        frozen = client.golden_freeze(
            CACHE_ID, bundle_id="sop/refund", bundle_version="v2", reason="review"
        )
        assert isinstance(frozen, GoldenFreezeResponse)
        assert frozen.frozen_for_review is True
        assert frozen.frozen_at == "2026-03-02T00:00:00Z"

        unfrozen = client.golden_unfreeze(
            CACHE_ID, bundle_id="sop/refund", bundle_version="v2", reason="more edits"
        )
        assert unfrozen.frozen_for_review is False
        assert unfrozen.frozen_at is None

        review = client.golden_review(
            CACHE_ID,
            bundle_id="sop/refund",
            candidate_version="v2",
            include_answers=True,
            status_filter=["changed"],
            match="*refund*",
            limit=25,
            cursor="c0",
            consistent=True,
        )
        assert isinstance(review, GoldenReviewResponse)
        assert review.encrypted is True
        assert review.summary.ready_to_approve is True
        assert review.next_cursor == "rev-next"
        assert len(review.document_diffs) == 1
        assert review.document_diffs[0] == DocumentDiffItem(
            doc_key="policy",
            status="modified",
            from_doc=DocumentManifestEntry(
                doc_id="policy",
                filename="refunds.pdf",
                hash="sha256:old",
                size_bytes=1000,
                title="Refund Policy v1",
            ),
            to_doc=DocumentManifestEntry(
                doc_id="policy",
                filename="refunds.pdf",
                hash="sha256:new",
                size_bytes=1050,
                title="Refund Policy v2",
            ),
        )
        assert review.items[0].golden is not None
        assert review.items[0].golden.answer == "30 days locked"
        assert review.items[0].candidate is not None
        assert review.items[0].candidate.answer == "14 days staged"
        assert review.items[0].text_diff is not None
        assert review.items[0].text_diff.granularity == "word"
        assert len(review.items[0].text_diff.segments) == 3

        copied = client.golden_copy_version(
            CACHE_ID,
            bundle_id="sop/refund",
            from_version="v1",
            to_version="v2",
            questions=["Q1?"],
            overwrite=True,
        )
        assert copied == GoldenCopyVersionResponse(
            cache_id=CACHE_ID,
            bundle_id="sop/refund",
            from_version="v1",
            to_version="v2",
            copied_count=2,
            skipped_count=1,
            to_version_hash="sha256:v2copied",
        )

        approved = client.golden_approve(
            CACHE_ID,
            bundle_id="sop/refund",
            bundle_version="v2",
            expected_version_hash="sha256:v2hash",
            expected_golden_version="v1",
            expected_lock_revision=1,
            allow_missing_keys=True,
            reason="approved",
        )
        assert isinstance(approved, GoldenApproveResponse)
        assert approved.action == "approved"
        assert approved.previous_golden_version == "v1"
        assert approved.lock.golden_version == "v2"
        assert approved.lock.locked_by == "api_key:key-42"

        status = client.golden_status(CACHE_ID, bundle_id="sop/refund", consistent=True)
        assert isinstance(status, GoldenStatusResponse)
        assert status.lock.locked_by == "bob@acme.com"
        assert len(status.pending_versions) == 1
        assert status.pending_versions[0].version_label == "Q2 Update"

        listed = client.golden_list(
            CACHE_ID,
            match="sop/*",
            pending_only=True,
            limit=20,
            cursor="p0",
            consistent=True,
        )
        assert isinstance(listed, GoldenListPage)
        assert listed.next_cursor == "gl-next"
        assert listed.items[0].bundle_id == "sop/refund-policy"
        assert listed.items[0].newest_pending_version is not None
        assert listed.items[0].newest_pending_version.bundle_version == "v2"

        history = client.golden_history(
            CACHE_ID,
            bundle_id="sop/refund",
            limit=10,
            cursor="h0",
            consistent=True,
        )
        assert isinstance(history, GoldenHistoryPage)
        assert len(history.items) == 2
        assert history.items[0].actor == "alice@acme.com"
        assert history.items[1].actor == "system"

        unlocked = client.golden_unlock(
            CACHE_ID,
            bundle_id="sop/refund",
            expected_golden_version="v2",
            expected_lock_revision=2,
            reason="done",
        )
        assert unlocked.locked is False
        assert unlocked.golden_version is None

    assert [op for _, op, _, _ in captured_sync] == [
        "delete-version",
        "bundles/metadata",
        "golden-lock/lock",
        "golden-lock/freeze",
        "golden-lock/unfreeze",
        "golden-lock/review",
        "golden-lock/copy-version",
        "golden-lock/approve",
        "golden-lock/status",
        "golden-lock/list",
        "golden-lock/history",
        "golden-lock/unlock",
    ]
    # delete-version sends an Idempotency-Key header.
    assert captured_sync[0][3] is not None and len(captured_sync[0][3]) > 0

    # Async verification across all 12 methods + plaintext golden_review
    captured_async: list[tuple[str, str, dict[str, Any], str | None]] = []
    async with AsyncClient(
        "http://localhost:8080",
        "semc_test",
        transport=httpx2.MockTransport(_make_answer_store_handler(captured_async, keyring=None)),
    ) as aclient:
        assert await aclient.delete_version(CACHE_ID, bundle_id="b1", bundle_version="v0") is True
        assert (
            await aclient.upsert_bundle_metadata(
                CACHE_ID,
                bundle_id="b1",
                title="Title",
                bundle_version="v1",
                documents=[doc],
            )
        ).updated is True
        assert (await aclient.golden_lock(CACHE_ID, bundle_id="b1", bundle_version="v1")).locked
        assert (
            await aclient.golden_freeze(CACHE_ID, bundle_id="b1", bundle_version="v2")
        ).frozen_for_review is True
        assert (
            await aclient.golden_unfreeze(CACHE_ID, bundle_id="b1", bundle_version="v2")
        ).frozen_for_review is False
        arev = await aclient.golden_review(
            CACHE_ID, bundle_id="b1", candidate_version="v2", include_answers=True
        )
        assert arev.items[0].golden is not None
        assert arev.items[0].golden.answer == "30 days locked"
        assert (
            await aclient.golden_copy_version(
                CACHE_ID, bundle_id="b1", from_version="v1", to_version="v2"
            )
        ).copied_count == 2
        assert (
            await aclient.golden_approve(
                CACHE_ID,
                bundle_id="b1",
                bundle_version="v2",
                expected_version_hash="sha256:v2hash",
            )
        ).action == "approved"
        assert (await aclient.golden_status(CACHE_ID, bundle_id="b1")).lock.locked is True
        assert len((await aclient.golden_list(CACHE_ID)).items) == 1
        assert len((await aclient.golden_history(CACHE_ID, bundle_id="b1")).items) == 2
        assert (await aclient.golden_unlock(CACHE_ID, bundle_id="b1")).locked is False

    assert len(captured_async) == 12


async def test_should_enforce_golden_review_encryption_contract_and_allow_metadata_only() -> None:
    ring = Keyring(current=Keyring.generate_key())
    captured: list[tuple[str, str, dict[str, Any], str | None]] = []

    # Encrypted review with include_answers=True without keyring MUST fail closed.
    with Client(
        "http://localhost:8080",
        "semc_test",
        transport=httpx2.MockTransport(_make_answer_store_handler(captured, keyring=ring)),
    ) as plain_client:
        with pytest.raises(SemcacheError) as exc_missing:
            plain_client.golden_review(
                CACHE_ID, bundle_id="b1", candidate_version="v2", include_answers=True
            )
        assert exc_missing.value.kind == "invalid_input"

        # Metadata-only review (include_answers=False) succeeds without keyring.
        meta_rev = plain_client.golden_review(
            CACHE_ID, bundle_id="b1", candidate_version="v2", include_answers=False
        )
        assert meta_rev.encrypted is True
        assert meta_rev.items[0].golden is not None
        assert meta_rev.items[0].golden.answer is None

    # Plaintext review with include_answers=True while keyring configured MUST fail closed.
    async with AsyncClient(
        "http://localhost:8080",
        "semc_test",
        keyring=ring,
        transport=httpx2.MockTransport(_make_answer_store_handler(captured, keyring=None)),
    ) as enc_client:
        with pytest.raises(SemcacheError) as exc_mismatch:
            await enc_client.golden_review(
                CACHE_ID, bundle_id="b1", candidate_version="v2", include_answers=True
            )
        assert exc_mismatch.value.kind == "invalid_input"

        # Explicit keyring=None opts out cleanly.
        opted_out = await enc_client.golden_review(
            CACHE_ID,
            bundle_id="b1",
            candidate_version="v2",
            include_answers=True,
            keyring=None,
        )
        assert opted_out.items[0].golden is not None
        assert opted_out.items[0].golden.answer == "30 days locked"


def test_should_decode_additive_fields_on_set_entries_bundles_and_versions() -> None:
    seen_set_payloads: list[dict[str, Any]] = []

    def handler(req: httpx2.Request) -> httpx2.Response:
        op = req.url.path.rsplit("/", 1)[-1]
        body = json.loads(req.content.decode("utf-8"))
        if op == "set":
            seen_set_payloads.append(body)
            return httpx2.Response(
                200,
                json={"cache_id": CACHE_ID, "stored": True, "etag": "aa" * 32, "revision": 1},
            )
        if op == "entries":
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "encrypted": False,
                    "items": [
                        {
                            "id": "e-1",
                            "bundle_id": "b1",
                            "bundle_version": "v1",
                            "question": "Q1?",
                            "answer": "A1",
                            "answer_bytes": 2,
                            "etag": "11" * 32,
                            "revision": 2,
                            "created_at": "2026-01-01T00:00:00Z",
                            "updated_at": "2026-01-02T00:00:00Z",
                            "trust_status": "human_verified",
                            "verified_at": "2026-01-03T00:00:00Z",
                            "verified_by": {"kind": "user", "id": "u1", "label": "carol@acme.com"},
                            "verification_reason": "legal check",
                            "provenance": {
                                "agent": "rag-v2",
                                "citations": [{"doc": "tos.pdf", "page": "3"}],
                            },
                            "hits_30d": 42,
                            "pending_v2_update": True,
                        },
                        {
                            "id": "e-2",
                            "bundle_id": "b1",
                            "bundle_version": "v1",
                            "question": "Q2?",
                            "answer": "A2",
                            "answer_bytes": 2,
                            "etag": "22" * 32,
                            "revision": None,
                            "created_at": "2026-01-01T00:00:00Z",
                            "updated_at": "2026-01-02T00:00:00Z",
                            "hits_30d": None,
                            "pending_v2_update": None,
                        },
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
                            "entry_count": 5,
                            "title": "Terms of Service",
                            "description": "Public terms",
                            "owner_team": "Legal",
                            "tags": ["legal", "public"],
                            "golden_version": "v1",
                            "pending_version_count": 1,
                            "verified_entry_count": 4,
                            "documents": [
                                {
                                    "doc_id": "tos",
                                    "filename": "tos.pdf",
                                    "hash": "sha256:123",
                                    "size_bytes": 999,
                                }
                            ],
                        }
                    ],
                    "next_cursor": None,
                },
            )
        if op == "versions":
            return httpx2.Response(
                200,
                json={
                    "items": [
                        {
                            "bundle_version": "v2",
                            "first_seen_at": "2026-02-01T00:00:00Z",
                            "previous_version": "v1",
                            "version_label": "Feb Release",
                            "change_note": "Updated SLA",
                            "frozen_for_review": True,
                            "is_golden": False,
                            "entry_count": 5,
                            "version_hash": "sha256:ver2",
                            "documents": [
                                {
                                    "filename": "sla.pdf",
                                    "hash": "sha256:sla2",
                                    "size_bytes": 2048,
                                }
                            ],
                        }
                    ],
                    "next_cursor": None,
                },
            )
        return httpx2.Response(404)

    prov = EntryProvenance(
        agent="rag-v2",
        model="gpt-4.1",
        prompt_version="p1",
        citations=(SourceCitation(doc="tos.pdf", section="4", page="12"),),
        trace_id="trace-99",
        custom={"env": "prod"},
    )
    doc = DocumentManifestEntry(
        doc_id="tos",
        filename="tos.pdf",
        hash="sha256:123",
        size_bytes=999,
        title="ToS",
    )

    with Client(
        "http://localhost:8080",
        "semc_test",
        transport=httpx2.MockTransport(handler),
    ) as client:
        client.set(
            CACHE_ID,
            bundle_id="b1",
            bundle_version="v1",
            question="Q1?",
            answer="A1",
            provenance=prov,
            documents=[doc],
        )
        assert seen_set_payloads[0]["provenance"] == {
            "agent": "rag-v2",
            "model": "gpt-4.1",
            "prompt_version": "p1",
            "citations": [{"doc": "tos.pdf", "section": "4", "page": "12"}],
            "trace_id": "trace-99",
            "custom": {"env": "prod"},
        }
        assert seen_set_payloads[0]["documents"] == [
            {
                "filename": "tos.pdf",
                "hash": "sha256:123",
                "size_bytes": 999,
                "doc_id": "tos",
                "title": "ToS",
            }
        ]

        entries = client.list_entries(CACHE_ID, include_answers=True)
        e1, e2 = entries.items
        assert e1.trust_status == "human_verified"
        assert e1.verified_at == "2026-01-03T00:00:00Z"
        assert e1.verified_by == "carol@acme.com"
        assert e1.verification_reason == "legal check"
        assert e1.provenance is not None and e1.provenance.agent == "rag-v2"
        assert e1.hits_30d == 42
        assert e1.pending_v2_update is True
        # Nullable fields degrade safely to defaults.
        assert e2.revision == 1
        assert e2.trust_status == "auto_cached"
        assert e2.hits_30d == 0
        assert e2.pending_v2_update is False

        bundles = client.list_bundles(CACHE_ID)
        b = bundles.items[0]
        assert b.title == "Terms of Service"
        assert b.description == "Public terms"
        assert b.owner_team == "Legal"
        assert b.tags == ("legal", "public")
        assert b.golden_version == "v1"
        assert b.pending_version_count == 1
        assert b.verified_entry_count == 4
        assert len(b.documents) == 1 and b.documents[0].doc_id == "tos"

        versions = client.bundle_versions(CACHE_ID, bundle_id="b1")
        v = versions.items[0]
        assert v.version_label == "Feb Release"
        assert v.change_note == "Updated SLA"
        assert v.frozen_for_review is True
        assert v.is_golden is False
        assert v.entry_count == 5
        assert v.version_hash == "sha256:ver2"
        assert len(v.documents) == 1 and v.documents[0].filename == "sla.pdf"


def test_should_decode_and_pickle_semcache_error_code() -> None:
    resp = httpx2.Response(
        409,
        headers={"content-type": "application/problem+json", "x-request-id": "req-409"},
        json={
            "type": "https://semcache.io/problems/conflict",
            "title": "Conflict",
            "status": 409,
            "kind": "conflict",
            "code": "version_frozen",
            "detail": "version_frozen: candidate version is frozen for review",
            "request_id": "req-409",
        },
    )
    err = decode_error_response(resp)
    assert err.kind == "conflict"
    assert err.status == 409
    assert err.code == "version_frozen"
    assert err.request_id == "req-409"
    assert err.is_retryable() is False
    assert err.is_degradable() is False

    unpickled = pickle.loads(pickle.dumps(err))
    assert unpickled.code == "version_frozen"
    assert unpickled.detail == err.detail

    copied = copy.deepcopy(err)
    assert copied.code == "version_frozen"

    # Legacy 8-argument pickle reconstruction keeps code=None cleanly.
    reconstruct, args = err.__reduce__()
    assert len(args) == 9
    legacy = reconstruct(*args[:8])
    assert legacy.code is None

    # Non-string or missing code resolves to None.
    no_code = decode_error_response(
        httpx2.Response(
            409,
            headers={"content-type": "application/problem+json"},
            json={"kind": "conflict", "detail": "generic", "code": 123},
        )
    )
    assert no_code.code is None


async def test_should_handle_stage_candidate_produce_sync_async_and_encrypted_handles() -> None:
    ring = Keyring(current=Keyring.generate_key())
    canonical_bid = "sop/refund-policy"
    alias_bid = "legacy/returns"
    canon_q = "What is the refund window?"
    v1_enc = base64.b64encode(
        encrypt_envelope(ring, CACHE_ID, canonical_bid, "v1", canon_q, "30 days locked")
    ).decode("ascii")
    staged_requests: list[dict[str, Any]] = []
    staged_evt = threading.Event()
    hint_needed = True
    return_409 = False

    def handler(req: httpx2.Request) -> httpx2.Response:
        if req.url.path.endswith("/get"):
            return httpx2.Response(
                200,
                json={
                    "cache_id": CACHE_ID,
                    "encrypted": True,
                    "served_bundle_version": "v1",
                    "served_bundle_id": canonical_bid,
                    "golden_lock": {"golden_version": "v1", "bypassed": False},
                    "stage_candidate": {
                        "bundle_version": "v2",
                        "canonical_question": canon_q,
                        "needed": hint_needed,
                    },
                    "candidates": [
                        {
                            "question": canon_q,
                            "answer": v1_enc,
                            "etag": "aa" * 32,
                            "revision": 2,
                            "probability": 0.99,
                            "matched_by": "meaning",
                        }
                    ],
                },
            )
        if req.url.path.endswith("/set"):
            body = json.loads(req.content.decode("utf-8"))
            staged_requests.append(body)
            staged_evt.set()
            if return_409:
                return httpx2.Response(
                    409,
                    headers={"content-type": "application/problem+json"},
                    json={
                        "kind": "conflict",
                        "code": "version_frozen",
                        "detail": "version_frozen: frozen",
                    },
                )
            return httpx2.Response(
                200, json={"cache_id": CACHE_ID, "stored": True, "etag": "bb" * 32, "revision": 1}
            )
        return httpx2.Response(404)

    doc_v2 = DocumentManifestEntry(filename="refunds.pdf", hash="sha256:v2doc", size_bytes=1024)

    # 1. Sync client with per-handle keyring override + default TTL
    with Client(
        "http://localhost:8080",
        "semc_test",
        retry=RetryPolicy(max_attempts=1),
        transport=httpx2.MockTransport(handler),
    ) as client:
        bundle = client.cache(CACHE_ID, keyring=ring, default_expire_in_seconds=7200).bundle(
            alias_bid, "v2"
        )

        # Omitting stage_candidate_produce MUST be a strict silent no-op.
        out_noop = bundle.get_or_set(
            "Refund window?",
            lambda: (_ for _ in ()).throw(AssertionError("produce must not run on hit")),
        )
        assert isinstance(out_noop, GetOrSetHit)
        assert out_noop.answer == "30 days locked"
        time.sleep(0.05)
        assert staged_requests == []

        # hint.needed=False MUST also be a no-op even when hook is supplied.
        hint_needed = False
        out_not_needed = bundle.get_or_set(
            "Refund window?",
            lambda: (_ for _ in ()).throw(AssertionError("produce must not run on hit")),
            stage_candidate_produce=lambda _q, _p: (_ for _ in ()).throw(
                AssertionError("hook must not run when needed=False")
            ),
        )
        assert isinstance(out_not_needed, GetOrSetHit)
        time.sleep(0.03)
        assert staged_requests == []

        # Active staging: encrypts with per-handle keyring bound to served_bundle_id @ v2!
        hint_needed = True
        seen_hook_args: list[tuple[str, str | None]] = []

        def stage_sync(q_arg: str, prev_arg: str | None) -> ProducedAnswer:
            seen_hook_args.append((q_arg, prev_arg))
            return ProducedAnswer(
                answer="14 days v2 staged",
                provenance=EntryProvenance(agent="stager"),
            )

        out_active = bundle.get_or_set(
            "Refund window?",
            lambda: (_ for _ in ()).throw(AssertionError("produce must not run on hit")),
            documents=[doc_v2],
            stage_candidate_produce=stage_sync,
        )
        assert isinstance(out_active, GetOrSetHit)
        assert staged_evt.wait(timeout=2.0)
        assert seen_hook_args == [(canon_q, "30 days locked")]
        req_body = staged_requests[0]
        assert req_body["bundle_id"] == canonical_bid
        assert req_body["bundle_version"] == "v2"
        assert req_body["question"] == canon_q
        assert req_body["only_if_new"] is True
        assert req_body["expire_in_seconds"] == 7200
        assert req_body["provenance"] == {"agent": "stager"}
        assert req_body["documents"] == [
            {"filename": "refunds.pdf", "hash": "sha256:v2doc", "size_bytes": 1024}
        ]
        assert req_body["answer_encrypted"] is True
        plain_staged = decrypt_envelope(
            ring, CACHE_ID, canonical_bid, "v2", canon_q, base64.b64decode(req_body["answer"])
        )
        assert plain_staged == "14 days v2 staged"

    # 2. AsyncClient: silent no-op, active staging + clean 409 swallow, uncacheable skip,
    #    and task cancellation on aclose().
    staged_requests.clear()
    async_done = asyncio.Event()

    async def async_handler(req: httpx2.Request) -> httpx2.Response:
        resp = handler(req)
        if req.url.path.endswith("/set"):
            async_done.set()
        return resp

    async with AsyncClient(
        "http://localhost:8080",
        "semc_test",
        keyring=ring,
        retry=RetryPolicy(max_attempts=1),
        transport=httpx2.MockTransport(async_handler),
    ) as aclient:
        abundle = aclient.cache(CACHE_ID).bundle(alias_bid, "v2")

        async def never_produce() -> ProducedAnswer:
            raise AssertionError("produce must not run on hit")

        a_noop = await abundle.get_or_set("Refund window?", never_produce)
        assert isinstance(a_noop, GetOrSetHit)
        await asyncio.sleep(0.05)
        assert staged_requests == []

        # Uncacheable staged result skips /set cleanly.
        async def stage_uncacheable(q_arg: str, prev_arg: str | None) -> ProducedAnswer:
            assert q_arg == canon_q and prev_arg == "30 days locked"
            return ProducedAnswer(answer="skip me", cacheable=False)

        await abundle.get_or_set(
            "Refund window?", never_produce, stage_candidate_produce=stage_uncacheable
        )
        await asyncio.sleep(0.05)
        assert staged_requests == []

        # 409 version_frozen is swallowed cleanly.
        return_409 = True

        async def stage_409(q_arg: str, prev_arg: str | None) -> ProducedAnswer:
            return ProducedAnswer(answer="frozen attempt", cacheable=True)

        a_409 = await abundle.get_or_set(
            "Refund window?", never_produce, stage_candidate_produce=stage_409
        )
        assert isinstance(a_409, GetOrSetHit)
        await asyncio.wait_for(async_done.wait(), timeout=2.0)
        await asyncio.sleep(0.02)
        assert len(staged_requests) == 1
        assert staged_requests[0]["bundle_version"] == "v2"

        # Hook exception never breaks the returned GetOrSetHit.
        async def stage_boom(_q: str, _p: str | None) -> ProducedAnswer:
            raise RuntimeError("staging llm crashed")

        a_boom = await abundle.get_or_set(
            "Refund window?", never_produce, stage_candidate_produce=stage_boom
        )
        assert isinstance(a_boom, GetOrSetHit)
        await asyncio.sleep(0.03)

        # Slow in-flight staging task is cancelled cleanly by aclose().
        cancelled = False

        async def stage_slow(_q: str, _p: str | None) -> ProducedAnswer:
            nonlocal cancelled
            try:
                await asyncio.sleep(10.0)
            except asyncio.CancelledError:
                cancelled = True
                raise
            return ProducedAnswer("too late")

        await abundle.get_or_set(
            "Refund window?", never_produce, stage_candidate_produce=stage_slow
        )
        await asyncio.sleep(0.02)
    assert cancelled is True


async def test_should_forward_provenance_and_documents_on_get_or_set_miss_and_observe() -> None:
    seen_sets: list[dict[str, Any]] = []

    def handler(req: httpx2.Request) -> httpx2.Response:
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
        if req.url.path.endswith("/set"):
            body = json.loads(req.content.decode("utf-8"))
            seen_sets.append(body)
            return httpx2.Response(
                200,
                json={"cache_id": CACHE_ID, "stored": True, "etag": "aa" * 32, "revision": 1},
            )
        return httpx2.Response(404)

    docs = [DocumentManifestEntry(filename="guide.md", hash="sha256:g1", size_bytes=128)]
    prov = EntryProvenance(agent="helper", model="gpt-4.1")
    events: list[ObserveEvent] = []

    with Client(
        "http://localhost:8080", "semc_test", transport=httpx2.MockTransport(handler)
    ) as client:
        miss = client.get_or_set(
            CACHE_ID,
            bundle_id="docs",
            bundle_version="v1",
            question="Q1?",
            produce=lambda: ProducedAnswer("A1", provenance=prov),
            documents=docs,
        )
        assert isinstance(miss, GetOrSetMiss) and miss.stored is True

        obs = client.get_or_set(
            CACHE_ID,
            bundle_id="docs",
            bundle_version="v1",
            question="Q2?",
            produce=lambda: ProducedAnswer("A2", provenance=prov),
            documents=docs,
            mode="observe",
            on_observe=events.append,
        )
        assert isinstance(obs, GetOrSetMiss) and obs.stored is True

    async with AsyncClient(
        "http://localhost:8080", "semc_test", transport=httpx2.MockTransport(handler)
    ) as aclient:

        async def _prod() -> ProducedAnswer:
            return ProducedAnswer("A3", provenance=prov)

        amiss = await aclient.get_or_set(
            CACHE_ID,
            bundle_id="docs",
            bundle_version="v1",
            question="Q3?",
            produce=_prod,
            documents=docs,
        )
        assert isinstance(amiss, GetOrSetMiss) and amiss.stored is True

    assert len(seen_sets) == 3
    for payload in seen_sets:
        assert payload["provenance"] == {"agent": "helper", "model": "gpt-4.1"}
        assert payload["documents"] == [
            {"filename": "guide.md", "hash": "sha256:g1", "size_bytes": 128}
        ]
    assert len(events) == 1


async def test_should_expose_answer_store_and_golden_lock_methods_on_handles() -> None:
    ring = Keyring(current=Keyring.generate_key())
    captured_sync: list[tuple[str, str, dict[str, Any], str | None]] = []

    with Client(
        "http://localhost:8080",
        "semc_test",
        transport=httpx2.MockTransport(_make_answer_store_handler(captured_sync, keyring=ring)),
    ) as client:
        cache = client.cache(CACHE_ID, keyring=ring)
        unversioned = cache.bundle("sop/refund")
        v2 = unversioned.version("v2")

        # Unversioned handle rejects version-required calls without explicit version.
        with pytest.raises(ValueError, match="bundle_version"):
            unversioned.delete_version()
        with pytest.raises(ValueError, match="bundle_version"):
            unversioned.golden_lock()
        with pytest.raises(ValueError, match="bundle_version"):
            unversioned.golden_freeze()
        with pytest.raises(ValueError, match="bundle_version"):
            unversioned.golden_unfreeze()
        with pytest.raises(ValueError, match="candidate_version"):
            unversioned.golden_review()
        with pytest.raises(ValueError, match="to_version"):
            unversioned.golden_copy_version("v1")
        with pytest.raises(ValueError, match="bundle_version"):
            unversioned.golden_approve(expected_version_hash="sha256:v2hash")

        # Version-bound handle exercises every new method seamlessly.
        assert v2.delete_version() is True
        assert v2.upsert_bundle_metadata(title="Refunds").bundle_version == "v2"
        assert v2.golden_lock(reason="lock").golden_version == "v2"
        assert v2.golden_freeze().frozen_for_review is True
        assert v2.golden_unfreeze().frozen_for_review is False
        rev = v2.golden_review()
        assert rev.items[0].golden is not None
        assert rev.items[0].golden.answer == "30 days locked"
        assert v2.golden_copy_version("v1").to_version == "v2"
        assert v2.golden_approve(expected_version_hash="sha256:v2hash").action == "approved"
        assert v2.golden_status().lock.locked is True
        assert len(v2.golden_history().items) == 2
        assert v2.golden_unlock().locked is False
        assert len(cache.golden_list().items) == 1

    assert len(captured_sync) == 12

    captured_async: list[tuple[str, str, dict[str, Any], str | None]] = []
    async with AsyncClient(
        "http://localhost:8080",
        "semc_test",
        transport=httpx2.MockTransport(_make_answer_store_handler(captured_async, keyring=ring)),
    ) as aclient:
        acache = aclient.cache(CACHE_ID, keyring=ring)
        a_unver = acache.bundle("sop/refund")
        a_v2 = a_unver.version("v2")

        with pytest.raises(ValueError, match="bundle_version"):
            await a_unver.delete_version()
        with pytest.raises(ValueError, match="candidate_version"):
            await a_unver.golden_review()

        assert await a_v2.delete_version() is True
        assert (await a_v2.upsert_bundle_metadata(title="Refunds")).bundle_version == "v2"
        assert (await a_v2.golden_lock(reason="lock")).golden_version == "v2"
        assert (await a_v2.golden_freeze()).frozen_for_review is True
        assert (await a_v2.golden_unfreeze()).frozen_for_review is False
        arev = await a_v2.golden_review()
        assert arev.items[0].candidate is not None
        assert arev.items[0].candidate.answer == "14 days staged"
        assert (await a_v2.golden_copy_version("v1")).to_version == "v2"
        assert (
            await a_v2.golden_approve(expected_version_hash="sha256:v2hash")
        ).action == "approved"
        assert (await a_v2.golden_status()).lock.locked is True
        assert len((await a_v2.golden_history()).items) == 2
        assert (await a_v2.golden_unlock()).locked is False
        assert len((await acache.golden_list()).items) == 1

    assert len(captured_async) == 12


def test_should_follow_421_region_redirects_and_retry_delete_version_with_stable_idempotency() -> (
    None
):
    seen_urls: list[str] = []
    seen_idem_keys: list[str] = []
    fail_delete_once = True

    def handler(req: httpx2.Request) -> httpx2.Response:
        nonlocal fail_delete_once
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
                    "endpoint": "https://eu-central-1.api.semcache.io",
                },
            )
        if req.url.path.endswith("/delete-version"):
            key = req.headers.get("Idempotency-Key")
            assert key is not None and len(key) > 0
            seen_idem_keys.append(key)
            if fail_delete_once:
                fail_delete_once = False
                return httpx2.Response(
                    503,
                    headers={"content-type": "application/problem+json"},
                    json={"kind": "unavailable", "detail": "try again"},
                )
            return httpx2.Response(200, json={"cache_id": CACHE_ID, "deleted": True})
        return httpx2.Response(
            200,
            json={
                "cache_id": CACHE_ID,
                "bundle_id": "b1",
                "locked": False,
                "lock_revision": 0,
                "entry_count": 0,
                "pending_versions": [],
            },
        )

    with Client(
        endpoint="https://api.semcache.io",
        api_key="semc_test",
        follow_region_redirects=True,
        retry=RetryPolicy(max_attempts=3, initial_backoff=0.001, max_backoff=0.002),
        transport=httpx2.MockTransport(handler),
    ) as client:
        st = client.golden_status(CACHE_ID, bundle_id="b1")
        assert st.lock.locked is False
        assert client.delete_version(CACHE_ID, bundle_id="b1", bundle_version="v1") is True

    assert seen_urls == [
        f"https://api.semcache.io/v1/caches/{CACHE_ID}/golden-lock/status",
        f"https://eu-central-1.api.semcache.io/v1/caches/{CACHE_ID}/golden-lock/status",
        f"https://eu-central-1.api.semcache.io/v1/caches/{CACHE_ID}/delete-version",
        f"https://eu-central-1.api.semcache.io/v1/caches/{CACHE_ID}/delete-version",
    ]
    assert len(seen_idem_keys) == 2 and seen_idem_keys[0] == seen_idem_keys[1]


def test_should_export_all_new_public_symbols_from_top_level_package() -> None:
    expected_new_exports = {
        "BundleMetadataResponse",
        "DocumentDiffItem",
        "DocumentDiffStatus",
        "DocumentManifestEntry",
        "EntryProvenance",
        "GoldenApproveResponse",
        "GoldenCopyVersionResponse",
        "GoldenFreezeResponse",
        "GoldenHistoryPage",
        "GoldenListPage",
        "GoldenLockAction",
        "GoldenLockHistoryRecord",
        "GoldenLockMeta",
        "GoldenLockRecord",
        "GoldenLockStatusSummary",
        "GoldenReviewItem",
        "GoldenReviewResponse",
        "GoldenReviewSide",
        "GoldenReviewStatus",
        "GoldenReviewSummary",
        "GoldenStatusResponse",
        "PendingVersionSummary",
        "SourceCitation",
        "StageCandidateHint",
        "TextDiffGranularity",
        "TextDiffOp",
        "TextDiffPayload",
        "TextDiffSegment",
        "TrustStatus",
        "bundle_version_from_manifest",
    }
    exported = set(semcache_sdk.__all__)
    assert expected_new_exports <= exported
    for sym in expected_new_exports:
        assert hasattr(semcache_sdk, sym)


def test_should_wrap_malformed_2xx_payloads_on_new_endpoints_as_internal_errors() -> None:
    def bad_handler(_req: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            headers={"content-type": "application/json"},
            content=b'{"unexpected": true}',
        )

    with Client(
        "http://localhost:8080",
        "semc_test",
        retry=RetryPolicy(max_attempts=1),
        transport=httpx2.MockTransport(bad_handler),
    ) as client:
        for fn in (
            lambda: client.delete_version(CACHE_ID, bundle_id="b1", bundle_version="v1"),
            lambda: client.upsert_bundle_metadata(CACHE_ID, bundle_id="b1", title="T"),
            lambda: client.golden_lock(CACHE_ID, bundle_id="b1", bundle_version="v1"),
            lambda: client.golden_freeze(CACHE_ID, bundle_id="b1", bundle_version="v1"),
            lambda: client.golden_unfreeze(CACHE_ID, bundle_id="b1", bundle_version="v1"),
            lambda: client.golden_review(CACHE_ID, bundle_id="b1", candidate_version="v2"),
            lambda: client.golden_copy_version(
                CACHE_ID, bundle_id="b1", from_version="v1", to_version="v2"
            ),
            lambda: client.golden_approve(
                CACHE_ID,
                bundle_id="b1",
                bundle_version="v2",
                expected_version_hash="sha256:abc",
            ),
            lambda: client.golden_unlock(CACHE_ID, bundle_id="b1"),
            lambda: client.golden_status(CACHE_ID, bundle_id="b1"),
            lambda: client.golden_list(CACHE_ID),
            lambda: client.golden_history(CACHE_ID, bundle_id="b1"),
        ):
            with pytest.raises(SemcacheError) as exc:
                fn()
            assert exc.value.kind == "internal"
            assert exc.value.status == 500
