from __future__ import annotations

import asyncio
import importlib.metadata
import inspect
import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from datetime import datetime
from typing import Any, Literal

import httpx2

from semcache_sdk._http import (
    SYNC_DEADLINE,
    RegionEndpointCache,
    build_delete_payload,
    build_get_payload,
    build_golden_approve_payload,
    build_golden_copy_version_payload,
    build_golden_freeze_payload,
    build_golden_history_payload,
    build_golden_list_payload,
    build_golden_lock_payload,
    build_golden_review_payload,
    build_golden_status_payload,
    build_golden_unlock_payload,
    build_list_bundles_payload,
    build_list_entries_payload,
    build_set_payload,
    build_upsert_bundle_metadata_payload,
    compute_backoff,
    decode_bundle_metadata_response,
    decode_delete_response,
    decode_diff_response,
    decode_error_response,
    decode_get_response,
    decode_golden_approve_response,
    decode_golden_copy_version_response,
    decode_golden_freeze_response,
    decode_golden_history_response,
    decode_golden_list_response,
    decode_golden_lock_record,
    decode_golden_review_response,
    decode_golden_status_response,
    decode_json_object,
    decode_list_bundles_response,
    decode_list_entries_response,
    decode_regions_response,
    decode_set_response,
    decode_versions_response,
    encode_json_payload,
    install_sync_deadline_backend,
    map_transport_error,
    normalize_cache_id,
    paginate_async,
    paginate_sync,
    parse_json_bytes,
    require_str_sequence,
    resolve_endpoint,
    resolve_trusted_redirect_endpoint,
    validate_concurrency,
    validate_page_size,
)
from semcache_sdk.crypto import Keyring
from semcache_sdk.handles import AsyncCacheHandle, CacheHandle
from semcache_sdk.models import (
    DEFAULT_BUNDLE_VERSION,
    INHERIT,
    MAX_QUESTION_CHARS,
    AsyncOnObserveCallback,
    BundleMetadataResponse,
    BundleSummaryRecord,
    BundleVersionRecord,
    BundleVersionsPage,
    CacheMode,
    Candidate,
    DiffResult,
    DocumentManifestEntry,
    EntryProvenance,
    EntryRecord,
    GetOrSetHit,
    GetOrSetMiss,
    GetOrSetOutcome,
    GetResult,
    GoldenApproveResponse,
    GoldenCopyVersionResponse,
    GoldenFreezeResponse,
    GoldenHistoryPage,
    GoldenListPage,
    GoldenLockRecord,
    GoldenReviewResponse,
    GoldenReviewStatus,
    GoldenStatusResponse,
    InheritType,
    ListBundlesPage,
    ListEntriesResult,
    ObserveEvent,
    OnObserveCallback,
    ProducedAnswer,
    RegionsResult,
    RetryPolicy,
    SemcacheError,
    SetResult,
    resolve_expiry,
    sanitize_question,
    validate_cache_mode,
    validate_positive_seconds,
)

logger = logging.getLogger("semcache_sdk")


def _sdk_version() -> str:
    try:
        return importlib.metadata.version("semcache-sdk")
    except importlib.metadata.PackageNotFoundError:
        return "0.4.0"


_USER_AGENT = f"semcache-python/{_sdk_version()}"


def _to_store_error(exc: Exception) -> SemcacheError:
    if isinstance(exc, SemcacheError):
        return exc
    return SemcacheError(kind="invalid_input", status=400, detail=str(exc))


def _is_blank_answer(answer: Any) -> bool:
    return not isinstance(answer, str) or not answer.strip()


def _safe_invoke_sync_observe(callback: OnObserveCallback | None, event: ObserveEvent) -> None:
    if callback is None:
        return
    try:
        callback(event)
    except Exception:
        logger.warning("on_observe callback raised an exception", exc_info=True)


async def _safe_invoke_async_observe(
    callback: AsyncOnObserveCallback | None,
    event: ObserveEvent,
) -> None:
    if callback is None:
        return
    try:
        res = callback(event)
        if inspect.isawaitable(res):
            await res
    except Exception:
        logger.warning("on_observe callback raised an exception", exc_info=True)


def _validate_api_key(api_key: str) -> None:
    # BB-056: reject whitespace/control/non-ASCII chars upfront without echoing the key value.
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) >= 0x7F for ch in api_key):
        raise ValueError(
            "api_key must contain only visible ASCII characters without whitespace or line breaks "
            "(hint: strip trailing newlines when reading keys from files)"
        )


def _default_headers(api_key: str | None) -> dict[str, str]:
    headers = {
        "accept": "application/json",
        "user-agent": _USER_AGENT,
    }
    if api_key:
        _validate_api_key(api_key)
        headers["authorization"] = f"Bearer {api_key}"
    return headers


class Client:
    """Synchronous Semcache Python client with optional client-side AES-256-GCM encryption."""

    def __init__(
        self,
        endpoint: str | None = None,
        api_key: str | None = None,
        *,
        region: str | None = None,
        keyring: Keyring | None = None,
        call_timeout: float = 10.0,
        get_timeout: float = 1.5,
        retry: RetryPolicy | None = None,
        follow_region_redirects: bool = False,
        transport: httpx2.BaseTransport | None = None,
    ) -> None:
        base_url, is_loopback = resolve_endpoint(endpoint, region)
        if call_timeout <= 0:
            raise ValueError("call_timeout must be > 0")
        if get_timeout <= 0:
            raise ValueError("get_timeout must be > 0")
        policy = RetryPolicy() if retry is None else retry
        policy.validate()

        self._base_url = base_url
        self._keyring = keyring
        self._call_timeout = call_timeout
        self._get_timeout = get_timeout
        self._retry = policy
        self._follow_region_redirects = follow_region_redirects
        self._region_endpoints = RegionEndpointCache()
        self._http = httpx2.Client(
            base_url=base_url,
            headers=_default_headers(api_key),
            timeout=call_timeout,
            follow_redirects=False,
            trust_env=not is_loopback,
            transport=transport,
        )
        if transport is None:
            install_sync_deadline_backend(self._http)

    @property
    def endpoint(self) -> str:
        return self._base_url

    @property
    def keyring(self) -> Keyring | None:
        return self._keyring

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Client:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def cache(
        self,
        cache_id: str | uuid.UUID,
        *,
        keyring: Keyring | None | InheritType = INHERIT,
        default_expire_in_seconds: int | None = None,
        mode: CacheMode = "active",
        on_observe: OnObserveCallback | None = None,
    ) -> CacheHandle:
        """Return a scoped handle bound to `cache_id`."""
        return CacheHandle(
            self,
            cache_id,
            keyring=keyring,
            default_expire_in_seconds=default_expire_in_seconds,
            mode=mode,
            on_observe=on_observe,
        )

    def _request_json(
        self,
        method: Literal["GET", "POST"],
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        retryable: bool,
        timeout: float,
        cache_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        body_bytes: bytes | None = (
            encode_json_payload(payload) if method == "POST" and payload is not None else None
        )
        deadline = time.monotonic() + timeout
        max_attempts = self._retry.max_attempts if retryable else 1
        active_base_url = (
            self._region_endpoints.get(cache_id, self._base_url)
            if self._follow_region_redirects and cache_id is not None
            else self._base_url
        )
        followed_region_redirect = False
        req_headers: dict[str, str] = {}
        if body_bytes is not None:
            req_headers["content-type"] = "application/json"
        if idempotency_key is not None:
            req_headers["Idempotency-Key"] = idempotency_key
        extra_headers = req_headers or None

        attempt = 1
        while attempt <= max_attempts:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SemcacheError(
                    kind="deadline_exceeded",
                    status=504,
                    detail="request deadline exceeded",
                )
            target = path if active_base_url == self._base_url else f"{active_base_url}{path}"
            token = SYNC_DEADLINE.set(deadline)
            try:
                stream_ctx = (
                    self._http.stream("GET", target, headers=extra_headers, timeout=remaining)
                    if method == "GET"
                    else self._http.stream(
                        "POST",
                        target,
                        content=body_bytes,
                        headers=extra_headers,
                        timeout=remaining,
                    )
                )
                with stream_ctx as resp:
                    chunks: list[bytes] = []
                    for chunk in resp.iter_bytes():
                        if time.monotonic() >= deadline:
                            raise TimeoutError("request deadline exceeded while reading response")
                        chunks.append(chunk)
                    if time.monotonic() >= deadline:
                        raise TimeoutError("request deadline exceeded while reading response")
                    raw_body = b"".join(chunks)
                    if 200 <= resp.status_code < 300:
                        return parse_json_bytes(
                            raw_body,
                            status=500,
                            request_id=resp.headers.get("x-request-id"),
                        )
                    err = decode_error_response(resp, content=raw_body)
            except SemcacheError:
                raise
            except Exception as exc:
                err = map_transport_error(exc)
            finally:
                SYNC_DEADLINE.reset(token)

            if (
                err.kind == "wrong_region"
                and self._follow_region_redirects
                and cache_id is not None
            ):
                if not followed_region_redirect and err.endpoint:
                    trusted = resolve_trusted_redirect_endpoint(err.endpoint, self._base_url)
                    if trusted is not None and trusted != active_base_url:
                        followed_region_redirect = True
                        active_base_url = trusted
                        self._region_endpoints.set(cache_id, trusted)
                        continue
                self._region_endpoints.delete(cache_id)
                raise err

            if attempt >= max_attempts or not err.is_retryable():
                raise err

            ra_s = (err.retry_after_ms / 1000.0) if err.retry_after_ms is not None else None
            wait = compute_backoff(attempt, self._retry, ra_s)
            remaining = deadline - time.monotonic()
            if remaining <= 0 or wait >= remaining:
                raise err
            if wait > 0:
                time.sleep(wait)
            attempt += 1

        raise SemcacheError(kind="internal", status=500, detail="retry loop exhausted")

    def list_regions(self) -> RegionsResult:
        """List available Semcache deployment regions and their API endpoints."""
        data = self._request_json(
            "GET",
            "/v1/regions",
            retryable=True,
            timeout=self._call_timeout,
        )
        return decode_regions_response(data)

    def get(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        question: str,
        bundle_version: str | None = None,
        k: int | None = 1,
        consistent: bool = False,
        bypass_golden_lock: bool = False,
        keyring: Keyring | None | InheritType = INHERIT,
        _timeout: float | None = None,
    ) -> GetResult:
        cid = normalize_cache_id(cache_id)
        effective_keyring = self._keyring if isinstance(keyring, InheritType) else keyring
        payload = build_get_payload(
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            question=question,
            k=k,
            consistent=consistent,
            bypass_golden_lock=bypass_golden_lock,
        )
        data = self._request_json(
            "POST",
            f"/v1/caches/{cid}/get",
            payload,
            retryable=True,
            timeout=self._call_timeout if _timeout is None else _timeout,
            cache_id=cid,
        )
        return decode_get_response(
            data,
            keyring=effective_keyring,
            cache_id=cid,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
        )

    def set(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        question: str,
        answer: str,
        bundle_version: str | None = None,
        only_if_new: bool = False,
        if_match: str | None = None,
        if_revision: int | None = None,
        expire_in_seconds: int | None = None,
        expire_at: datetime | str | None = None,
        provenance: EntryProvenance | Mapping[str, Any] | None = None,
        documents: Sequence[DocumentManifestEntry | Mapping[str, Any]] | None = None,
        keyring: Keyring | None | InheritType = INHERIT,
        _timeout: float | None = None,
        _allow_retry: bool = True,
    ) -> SetResult:
        cid = normalize_cache_id(cache_id)
        effective_keyring = self._keyring if isinstance(keyring, InheritType) else keyring
        payload, retryable = build_set_payload(
            cache_id=cid,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            question=question,
            answer=answer,
            keyring=effective_keyring,
            only_if_new=only_if_new,
            if_match=if_match,
            if_revision=if_revision,
            expire_in_seconds=expire_in_seconds,
            expire_at=expire_at,
            provenance=provenance,
            documents=documents,
        )
        data = self._request_json(
            "POST",
            f"/v1/caches/{cid}/set",
            payload,
            retryable=_allow_retry and retryable,
            timeout=self._call_timeout if _timeout is None else _timeout,
            cache_id=cid,
            idempotency_key=str(uuid.uuid4()),
        )
        return decode_set_response(data)

    def delete(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        question: str,
        bundle_version: str | None = None,
        if_revision: int | None = None,
    ) -> bool:
        cid = normalize_cache_id(cache_id)
        data = self._request_json(
            "POST",
            f"/v1/caches/{cid}/delete",
            build_delete_payload(
                bundle_id=bundle_id,
                bundle_version=bundle_version,
                question=question,
                if_revision=if_revision,
            ),
            retryable=(if_revision is None),
            timeout=self._call_timeout,
            cache_id=cid,
            idempotency_key=str(uuid.uuid4()),
        )
        return decode_delete_response(data)

    def delete_version(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        bundle_version: str,
    ) -> bool:
        cid = normalize_cache_id(cache_id)
        data = self._request_json(
            "POST",
            f"/v1/caches/{cid}/delete-version",
            {"bundle_id": bundle_id, "bundle_version": bundle_version},
            retryable=True,
            timeout=self._call_timeout,
            cache_id=cid,
            idempotency_key=str(uuid.uuid4()),
        )
        return decode_delete_response(data)

    def delete_bundle(self, cache_id: str | uuid.UUID, *, bundle_id: str) -> bool:
        cid = normalize_cache_id(cache_id)
        data = self._request_json(
            "POST",
            f"/v1/caches/{cid}/delete-bundle",
            {"bundle_id": bundle_id},
            retryable=True,
            timeout=self._call_timeout,
            cache_id=cid,
            idempotency_key=str(uuid.uuid4()),
        )
        return decode_delete_response(data)

    def delete_bundles(
        self,
        cache_id: str | uuid.UUID,
        bundle_ids: Sequence[str],
        *,
        concurrency: int = 8,
    ) -> dict[str, bool | SemcacheError]:
        workers = validate_concurrency(concurrency)
        cid = normalize_cache_id(cache_id)
        unique_ids = list(dict.fromkeys(require_str_sequence(bundle_ids, name="bundle_ids")))
        if not unique_ids:
            return {}

        def _one(bid: str) -> tuple[str, bool | SemcacheError]:
            try:
                return bid, self.delete_bundle(cid, bundle_id=bid)
            except SemcacheError as err:
                return bid, err

        with ThreadPoolExecutor(max_workers=min(workers, len(unique_ids))) as pool:
            return dict(pool.map(_one, unique_ids))

    def bundle_versions(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        limit: int | None = 50,
        cursor: str | None = None,
    ) -> BundleVersionsPage:
        cid = normalize_cache_id(cache_id)
        payload: dict[str, Any] = {"bundle_id": bundle_id}
        if limit is not None:
            payload["limit"] = limit
        if cursor is not None:
            payload["cursor"] = cursor
        data = self._request_json(
            "POST",
            f"/v1/caches/{cid}/versions",
            payload,
            retryable=True,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_versions_response(data)

    def iter_bundle_versions(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        page_size: int | None = None,
        cursor: str | None = None,
    ) -> Iterator[BundleVersionRecord]:
        cid = normalize_cache_id(cache_id)
        validate_page_size(page_size)
        limit = 50 if page_size is None else page_size

        def _fetch(cur: str | None) -> tuple[tuple[BundleVersionRecord, ...], str | None]:
            page = self.bundle_versions(cid, bundle_id=bundle_id, limit=limit, cursor=cur)
            return page.items, page.next_cursor

        return paginate_sync(_fetch, cursor=cursor)

    def list_entries(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str | None = None,
        bundle_version: str | None = None,
        match: str | None = None,
        include_answers: bool = False,
        all_versions: bool = False,
        limit: int | None = 50,
        cursor: str | None = None,
        consistent: bool = False,
        keyring: Keyring | None | InheritType = INHERIT,
    ) -> ListEntriesResult:
        cid = normalize_cache_id(cache_id)
        effective_keyring = self._keyring if isinstance(keyring, InheritType) else keyring
        payload = build_list_entries_payload(
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            match=match,
            include_answers=include_answers,
            all_versions=all_versions,
            limit=limit,
            cursor=cursor,
            consistent=consistent,
        )
        data = self._request_json(
            "POST",
            f"/v1/caches/{cid}/entries",
            payload,
            retryable=True,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_list_entries_response(
            data,
            keyring=effective_keyring,
            cache_id=cid,
            include_answers=include_answers,
        )

    def iter_entries(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str | None = None,
        bundle_version: str | None = None,
        match: str | None = None,
        include_answers: bool = False,
        all_versions: bool = False,
        page_size: int | None = None,
        cursor: str | None = None,
        consistent: bool = False,
        keyring: Keyring | None | InheritType = INHERIT,
    ) -> Iterator[EntryRecord]:
        cid = normalize_cache_id(cache_id)
        validate_page_size(page_size)
        limit = 50 if page_size is None else page_size

        def _fetch(cur: str | None) -> tuple[tuple[EntryRecord, ...], str | None]:
            page = self.list_entries(
                cid,
                bundle_id=bundle_id,
                bundle_version=bundle_version,
                match=match,
                include_answers=include_answers,
                all_versions=all_versions,
                limit=limit,
                cursor=cur,
                consistent=consistent,
                keyring=keyring,
            )
            return page.items, page.next_cursor

        return paginate_sync(_fetch, cursor=cursor)

    def list_bundles(
        self,
        cache_id: str | uuid.UUID,
        *,
        match: str | None = None,
        limit: int | None = 50,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> ListBundlesPage:
        cid = normalize_cache_id(cache_id)
        payload = build_list_bundles_payload(
            match=match,
            limit=limit,
            cursor=cursor,
            consistent=consistent,
        )
        data = self._request_json(
            "POST",
            f"/v1/caches/{cid}/bundles",
            payload,
            retryable=True,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_list_bundles_response(data)

    def iter_bundles(
        self,
        cache_id: str | uuid.UUID,
        *,
        match: str | None = None,
        page_size: int | None = None,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> Iterator[BundleSummaryRecord]:
        cid = normalize_cache_id(cache_id)
        validate_page_size(page_size)
        limit = 50 if page_size is None else page_size

        def _fetch(cur: str | None) -> tuple[tuple[BundleSummaryRecord, ...], str | None]:
            page = self.list_bundles(
                cid,
                match=match,
                limit=limit,
                cursor=cur,
                consistent=consistent,
            )
            return page.items, page.next_cursor

        return paginate_sync(_fetch, cursor=cursor)

    def diff(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        from_version: str,
        to_version: str,
        question: str,
        keyring: Keyring | None | InheritType = INHERIT,
    ) -> DiffResult:
        cid = normalize_cache_id(cache_id)
        effective_keyring = self._keyring if isinstance(keyring, InheritType) else keyring
        payload: dict[str, Any] = {
            "bundle_id": bundle_id,
            "from_version": from_version,
            "to_version": to_version,
            "question": sanitize_question(question),
        }
        data = self._request_json(
            "POST",
            f"/v1/caches/{cid}/diff",
            payload,
            retryable=True,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_diff_response(
            data,
            keyring=effective_keyring,
            cache_id=cid,
            bundle_id=bundle_id,
            from_version=from_version,
            to_version=to_version,
        )

    def upsert_bundle_metadata(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        title: str | None = None,
        description: str | None = None,
        tags: Sequence[str] | None = None,
        owner_team: str | None = None,
        bundle_version: str | None = None,
        version_label: str | None = None,
        change_note: str | None = None,
        documents: Sequence[DocumentManifestEntry | Mapping[str, Any]] | None = None,
    ) -> BundleMetadataResponse:
        cid = normalize_cache_id(cache_id)
        payload = build_upsert_bundle_metadata_payload(
            bundle_id=bundle_id,
            title=title,
            description=description,
            tags=tags,
            owner_team=owner_team,
            bundle_version=bundle_version,
            version_label=version_label,
            change_note=change_note,
            documents=documents,
        )
        data = self._request_json(
            "POST",
            f"/v1/caches/{cid}/bundles/metadata",
            payload,
            retryable=False,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_bundle_metadata_response(data)

    def golden_lock(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        bundle_version: str,
        expected_version_hash: str | None = None,
        reason: str | None = None,
    ) -> GoldenLockRecord:
        cid = normalize_cache_id(cache_id)
        payload = build_golden_lock_payload(
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            expected_version_hash=expected_version_hash,
            reason=reason,
        )
        data = self._request_json(
            "POST",
            f"/v1/caches/{cid}/golden-lock/lock",
            payload,
            retryable=False,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_golden_lock_record(data)

    def golden_freeze(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        bundle_version: str,
        reason: str | None = None,
    ) -> GoldenFreezeResponse:
        cid = normalize_cache_id(cache_id)
        payload = build_golden_freeze_payload(
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            reason=reason,
        )
        data = self._request_json(
            "POST",
            f"/v1/caches/{cid}/golden-lock/freeze",
            payload,
            retryable=False,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_golden_freeze_response(data)

    def golden_unfreeze(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        bundle_version: str,
        reason: str | None = None,
    ) -> GoldenFreezeResponse:
        cid = normalize_cache_id(cache_id)
        payload = build_golden_freeze_payload(
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            reason=reason,
        )
        data = self._request_json(
            "POST",
            f"/v1/caches/{cid}/golden-lock/unfreeze",
            payload,
            retryable=False,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_golden_freeze_response(data)

    def golden_review(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        candidate_version: str,
        include_answers: bool = True,
        status_filter: Sequence[GoldenReviewStatus] | None = None,
        match: str | None = None,
        limit: int | None = 50,
        cursor: str | None = None,
        consistent: bool = False,
        keyring: Keyring | None | InheritType = INHERIT,
    ) -> GoldenReviewResponse:
        cid = normalize_cache_id(cache_id)
        effective_keyring = self._keyring if isinstance(keyring, InheritType) else keyring
        payload = build_golden_review_payload(
            bundle_id=bundle_id,
            candidate_version=candidate_version,
            include_answers=include_answers,
            status_filter=status_filter,
            match=match,
            limit=limit,
            cursor=cursor,
            consistent=consistent,
        )
        data = self._request_json(
            "POST",
            f"/v1/caches/{cid}/golden-lock/review",
            payload,
            retryable=True,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_golden_review_response(
            data,
            keyring=effective_keyring,
            cache_id=cid,
            include_answers=include_answers,
        )

    def golden_copy_version(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        from_version: str,
        to_version: str,
        questions: Sequence[str] | None = None,
        overwrite: bool = False,
    ) -> GoldenCopyVersionResponse:
        cid = normalize_cache_id(cache_id)
        payload = build_golden_copy_version_payload(
            bundle_id=bundle_id,
            from_version=from_version,
            to_version=to_version,
            questions=questions,
            overwrite=overwrite,
        )
        data = self._request_json(
            "POST",
            f"/v1/caches/{cid}/golden-lock/copy-version",
            payload,
            retryable=False,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_golden_copy_version_response(data)

    def golden_approve(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        bundle_version: str,
        expected_version_hash: str,
        expected_golden_version: str | None = None,
        expected_lock_revision: int | None = None,
        allow_missing_keys: bool = False,
        reason: str | None = None,
    ) -> GoldenApproveResponse:
        cid = normalize_cache_id(cache_id)
        payload = build_golden_approve_payload(
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            expected_version_hash=expected_version_hash,
            expected_golden_version=expected_golden_version,
            expected_lock_revision=expected_lock_revision,
            allow_missing_keys=allow_missing_keys,
            reason=reason,
        )
        data = self._request_json(
            "POST",
            f"/v1/caches/{cid}/golden-lock/approve",
            payload,
            retryable=False,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_golden_approve_response(data)

    def golden_unlock(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        expected_golden_version: str | None = None,
        expected_lock_revision: int | None = None,
        reason: str | None = None,
    ) -> GoldenLockRecord:
        cid = normalize_cache_id(cache_id)
        payload = build_golden_unlock_payload(
            bundle_id=bundle_id,
            expected_golden_version=expected_golden_version,
            expected_lock_revision=expected_lock_revision,
            reason=reason,
        )
        data = self._request_json(
            "POST",
            f"/v1/caches/{cid}/golden-lock/unlock",
            payload,
            retryable=False,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_golden_lock_record(data)

    def golden_status(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        consistent: bool = False,
    ) -> GoldenStatusResponse:
        cid = normalize_cache_id(cache_id)
        payload = build_golden_status_payload(bundle_id=bundle_id, consistent=consistent)
        data = self._request_json(
            "POST",
            f"/v1/caches/{cid}/golden-lock/status",
            payload,
            retryable=True,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_golden_status_response(data)

    def golden_list(
        self,
        cache_id: str | uuid.UUID,
        *,
        match: str | None = None,
        pending_only: bool = False,
        limit: int | None = 50,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> GoldenListPage:
        cid = normalize_cache_id(cache_id)
        payload = build_golden_list_payload(
            match=match,
            pending_only=pending_only,
            limit=limit,
            cursor=cursor,
            consistent=consistent,
        )
        data = self._request_json(
            "POST",
            f"/v1/caches/{cid}/golden-lock/list",
            payload,
            retryable=True,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_golden_list_response(data)

    def golden_history(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        limit: int | None = 50,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> GoldenHistoryPage:
        cid = normalize_cache_id(cache_id)
        payload = build_golden_history_payload(
            bundle_id=bundle_id,
            limit=limit,
            cursor=cursor,
            consistent=consistent,
        )
        data = self._request_json(
            "POST",
            f"/v1/caches/{cid}/golden-lock/history",
            payload,
            retryable=True,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_golden_history_response(data)

    def get_or_set(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        question: str,
        produce: Callable[[], ProducedAnswer],
        bundle_version: str | None = None,
        consistent: bool = False,
        keyring: Keyring | None | InheritType = INHERIT,
        default_expire_in_seconds: int | None = None,
        mode: CacheMode = "active",
        on_observe: OnObserveCallback | None = None,
        bypass_golden_lock: bool = False,
        documents: Sequence[DocumentManifestEntry | Mapping[str, Any]] | None = None,
        stage_candidate_produce: Callable[[str, str | None], ProducedAnswer] | None = None,
    ) -> GetOrSetOutcome:
        validate_positive_seconds(default_expire_in_seconds, name="default_expire_in_seconds")
        effective_mode = validate_cache_mode(mode)
        clean_question = sanitize_question(question)
        if not clean_question.strip() or len(clean_question) > MAX_QUESTION_CHARS:
            produced = produce()
            if effective_mode == "observe":
                cid = normalize_cache_id(cache_id)
                effective_version = (
                    DEFAULT_BUNDLE_VERSION if bundle_version is None else bundle_version
                )
                event = ObserveEvent(
                    cache_id=cid,
                    bundle_id=bundle_id,
                    bundle_version=effective_version,
                    question=clean_question,
                    hit=False,
                    live_answer=produced.answer,
                    stored=False,
                    degraded=False,
                    lookup_latency_ms=0,
                )
                _safe_invoke_sync_observe(on_observe, event)
                return GetOrSetMiss(
                    answer=produced.answer,
                    stored=False,
                    degraded=False,
                    observed=event,
                )
            return GetOrSetMiss(answer=produced.answer, stored=False, degraded=False)

        if effective_mode == "observe":
            cid = normalize_cache_id(cache_id)
            effective_version = DEFAULT_BUNDLE_VERSION if bundle_version is None else bundle_version
            started = time.monotonic()
            shadow_candidate: Candidate | None = None
            shadow_error: SemcacheError | None = None
            shadow_undecryptable = 0
            try:
                res = self.get(
                    cid,
                    bundle_id=bundle_id,
                    bundle_version=bundle_version,
                    question=clean_question,
                    k=1,
                    consistent=consistent,
                    bypass_golden_lock=bypass_golden_lock,
                    keyring=keyring,
                    _timeout=self._get_timeout,
                )
                shadow_undecryptable = res.undecryptable_count
                if res.candidates:
                    shadow_candidate = res.candidates[0]
                elif res.undecryptable_count > 0:
                    shadow_error = SemcacheError(
                        kind="internal",
                        status=0,
                        detail=(
                            f"{res.undecryptable_count} cached answer(s) could not be decrypted "
                            "with the configured keyring; skipping cache overwrite"
                        ),
                    )
            except SemcacheError as err:
                logger.warning("observe-mode cache lookup failed: %s", err)
                shadow_error = err
            lookup_ms = max(0, int(round((time.monotonic() - started) * 1000)))

            produced = produce()
            if shadow_error is not None:
                event = ObserveEvent(
                    cache_id=cid,
                    bundle_id=bundle_id,
                    bundle_version=effective_version,
                    question=clean_question,
                    hit=False,
                    live_answer=produced.answer,
                    stored=False,
                    degraded=True,
                    lookup_latency_ms=lookup_ms,
                    degrade_error=shadow_error,
                    undecryptable_count=shadow_undecryptable,
                )
                _safe_invoke_sync_observe(on_observe, event)
                return GetOrSetMiss(
                    answer=produced.answer,
                    stored=False,
                    degraded=True,
                    degrade_error=shadow_error,
                    observed=event,
                    undecryptable_count=shadow_undecryptable,
                )

            if shadow_candidate is not None:
                event = ObserveEvent(
                    cache_id=cid,
                    bundle_id=bundle_id,
                    bundle_version=effective_version,
                    question=clean_question,
                    hit=True,
                    live_answer=produced.answer,
                    cached_answer=shadow_candidate.answer,
                    matched_question=shadow_candidate.question,
                    matched_by=shadow_candidate.matched_by,
                    probability=shadow_candidate.probability,
                    etag=shadow_candidate.etag,
                    revision=shadow_candidate.revision,
                    stored=False,
                    degraded=False,
                    lookup_latency_ms=lookup_ms,
                )
                _safe_invoke_sync_observe(on_observe, event)
                return GetOrSetMiss(
                    answer=produced.answer,
                    stored=False,
                    degraded=False,
                    observed=event,
                )

            stored = False
            revision: int | None = None
            etag: str | None = None
            store_error: SemcacheError | None = None
            if produced.cacheable and not _is_blank_answer(produced.answer):
                try:
                    expire_in_seconds, expire_at = resolve_expiry(
                        produced.expire_in_seconds,
                        produced.expire_at,
                        default_expire_in_seconds,
                    )
                    set_res = self.set(
                        cid,
                        bundle_id=bundle_id,
                        bundle_version=bundle_version,
                        question=clean_question,
                        answer=produced.answer,
                        expire_in_seconds=expire_in_seconds,
                        expire_at=expire_at,
                        provenance=produced.provenance,
                        documents=documents,
                        keyring=keyring,
                        _timeout=self._get_timeout,
                        _allow_retry=False,
                    )
                    stored = set_res.stored
                    revision = set_res.revision
                    etag = set_res.etag
                except Exception as exc:
                    logger.warning("observe-mode best-effort set failed: %s", exc)
                    store_error = _to_store_error(exc)

            event = ObserveEvent(
                cache_id=cid,
                bundle_id=bundle_id,
                bundle_version=effective_version,
                question=clean_question,
                hit=False,
                live_answer=produced.answer,
                stored=stored,
                degraded=False,
                etag=etag,
                revision=revision,
                lookup_latency_ms=lookup_ms,
                store_error=store_error,
            )
            _safe_invoke_sync_observe(on_observe, event)
            return GetOrSetMiss(
                answer=produced.answer,
                stored=stored,
                degraded=False,
                revision=revision,
                etag=etag,
                store_error=store_error,
                observed=event,
            )

        degrade_error: SemcacheError | None = None
        undecryptable_count = 0
        try:
            res = self.get(
                cache_id,
                bundle_id=bundle_id,
                bundle_version=bundle_version,
                question=clean_question,
                k=1,
                consistent=consistent,
                bypass_golden_lock=bypass_golden_lock,
                keyring=keyring,
                _timeout=self._get_timeout,
            )
            undecryptable_count = res.undecryptable_count
            if res.candidates:
                best = res.candidates[0]
                hint = res.stage_candidate
                if hint is not None and hint.needed and stage_candidate_produce is not None:
                    stage_bundle = res.served_bundle_id or bundle_id
                    stage_docs = list(documents) if documents is not None else None
                    hook = stage_candidate_produce
                    prev_answer = best.answer

                    def _stage_bg() -> None:
                        try:
                            staged = hook(hint.canonical_question, prev_answer)
                            if staged.cacheable and not _is_blank_answer(staged.answer):
                                stage_exp_in, stage_exp_at = resolve_expiry(
                                    staged.expire_in_seconds,
                                    staged.expire_at,
                                    default_expire_in_seconds,
                                )
                                self.set(
                                    cache_id,
                                    bundle_id=stage_bundle,
                                    bundle_version=hint.bundle_version,
                                    question=hint.canonical_question,
                                    answer=staged.answer,
                                    only_if_new=True,
                                    expire_in_seconds=stage_exp_in,
                                    expire_at=stage_exp_at,
                                    provenance=staged.provenance,
                                    documents=stage_docs,
                                    keyring=keyring,
                                    _allow_retry=False,
                                )
                        except SemcacheError as err:
                            if err.status == 409:
                                logger.debug("candidate version staging skipped on 409: %s", err)
                            else:
                                logger.warning("candidate version staging set failed: %s", err)
                        except Exception as err:
                            logger.warning("candidate version staging hook failed: %s", err)

                    threading.Thread(target=_stage_bg, daemon=True).start()
                return GetOrSetHit(
                    answer=best.answer,
                    matched_question=best.question,
                    etag=best.etag,
                    probability=best.probability,
                    matched_by=best.matched_by,
                    revision=best.revision,
                )
            if res.undecryptable_count > 0:
                degrade_error = SemcacheError(
                    kind="internal",
                    status=0,
                    detail=(
                        f"{res.undecryptable_count} cached answer(s) could not be decrypted "
                        "with the configured keyring; skipping cache overwrite"
                    ),
                )
        except SemcacheError as err:
            if not err.is_degradable():
                raise
            logger.warning("get_or_set degrading to produce on cache error: %s", err)
            degrade_error = err

        produced = produce()
        if (
            degrade_error is not None
            or not produced.cacheable
            or _is_blank_answer(produced.answer)
        ):
            return GetOrSetMiss(
                answer=produced.answer,
                stored=False,
                degraded=degrade_error is not None,
                degrade_error=degrade_error,
                undecryptable_count=undecryptable_count,
            )

        stored = False
        revision: int | None = None
        etag: str | None = None
        store_error: SemcacheError | None = None
        try:
            expire_in_seconds, expire_at = resolve_expiry(
                produced.expire_in_seconds,
                produced.expire_at,
                default_expire_in_seconds,
            )
            set_res = self.set(
                cache_id,
                bundle_id=bundle_id,
                bundle_version=bundle_version,
                question=clean_question,
                answer=produced.answer,
                expire_in_seconds=expire_in_seconds,
                expire_at=expire_at,
                provenance=produced.provenance,
                documents=documents,
                keyring=keyring,
                _timeout=self._get_timeout,
                _allow_retry=False,
            )
            stored = set_res.stored
            revision = set_res.revision
            etag = set_res.etag
        except Exception as exc:
            logger.warning("get_or_set best-effort set failed: %s", exc)
            store_error = _to_store_error(exc)
        return GetOrSetMiss(
            answer=produced.answer,
            stored=stored,
            degraded=False,
            revision=revision,
            etag=etag,
            store_error=store_error,
        )


class AsyncClient:
    """Asynchronous Semcache Python client with optional client-side AES-256-GCM encryption."""

    def __init__(
        self,
        endpoint: str | None = None,
        api_key: str | None = None,
        *,
        region: str | None = None,
        keyring: Keyring | None = None,
        call_timeout: float = 10.0,
        get_timeout: float = 1.5,
        retry: RetryPolicy | None = None,
        follow_region_redirects: bool = False,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        base_url, is_loopback = resolve_endpoint(endpoint, region)
        if call_timeout <= 0:
            raise ValueError("call_timeout must be > 0")
        if get_timeout <= 0:
            raise ValueError("get_timeout must be > 0")
        policy = RetryPolicy() if retry is None else retry
        policy.validate()

        self._base_url = base_url
        self._keyring = keyring
        self._call_timeout = call_timeout
        self._get_timeout = get_timeout
        self._retry = policy
        self._follow_region_redirects = follow_region_redirects
        self._region_endpoints = RegionEndpointCache()
        self._bg_tasks: set[asyncio.Task[None]] = set()
        self._http = httpx2.AsyncClient(
            base_url=base_url,
            headers=_default_headers(api_key),
            timeout=call_timeout,
            follow_redirects=False,
            trust_env=not is_loopback,
            transport=transport,
        )

    @property
    def endpoint(self) -> str:
        return self._base_url

    @property
    def keyring(self) -> Keyring | None:
        return self._keyring

    async def aclose(self) -> None:
        if self._bg_tasks:
            pending = list(self._bg_tasks)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            self._bg_tasks.clear()
        await self._http.aclose()

    async def __aenter__(self) -> AsyncClient:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    def cache(
        self,
        cache_id: str | uuid.UUID,
        *,
        keyring: Keyring | None | InheritType = INHERIT,
        default_expire_in_seconds: int | None = None,
        mode: CacheMode = "active",
        on_observe: AsyncOnObserveCallback | None = None,
    ) -> AsyncCacheHandle:
        """Return a scoped async handle bound to `cache_id`."""
        return AsyncCacheHandle(
            self,
            cache_id,
            keyring=keyring,
            default_expire_in_seconds=default_expire_in_seconds,
            mode=mode,
            on_observe=on_observe,
        )

    async def _request_json(
        self,
        method: Literal["GET", "POST"],
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        retryable: bool,
        timeout: float,
        cache_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        body_bytes: bytes | None = (
            encode_json_payload(payload) if method == "POST" and payload is not None else None
        )
        deadline = time.monotonic() + timeout
        max_attempts = self._retry.max_attempts if retryable else 1
        active_base_url = (
            self._region_endpoints.get(cache_id, self._base_url)
            if self._follow_region_redirects and cache_id is not None
            else self._base_url
        )
        followed_region_redirect = False
        req_headers: dict[str, str] = {}
        if body_bytes is not None:
            req_headers["content-type"] = "application/json"
        if idempotency_key is not None:
            req_headers["Idempotency-Key"] = idempotency_key
        extra_headers = req_headers or None

        attempt = 1
        while attempt <= max_attempts:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SemcacheError(
                    kind="deadline_exceeded",
                    status=504,
                    detail="request deadline exceeded",
                )
            target = path if active_base_url == self._base_url else f"{active_base_url}{path}"
            try:
                async with asyncio.timeout(remaining):
                    if method == "GET":
                        resp = await self._http.get(
                            target, headers=extra_headers, timeout=remaining
                        )
                    else:
                        resp = await self._http.post(
                            target,
                            content=body_bytes,
                            headers=extra_headers,
                            timeout=remaining,
                        )
            except Exception as exc:
                err = map_transport_error(exc)
            else:
                if 200 <= resp.status_code < 300:
                    return decode_json_object(resp)
                err = decode_error_response(resp)

            if (
                err.kind == "wrong_region"
                and self._follow_region_redirects
                and cache_id is not None
            ):
                if not followed_region_redirect and err.endpoint:
                    trusted = resolve_trusted_redirect_endpoint(err.endpoint, self._base_url)
                    if trusted is not None and trusted != active_base_url:
                        followed_region_redirect = True
                        active_base_url = trusted
                        self._region_endpoints.set(cache_id, trusted)
                        continue
                self._region_endpoints.delete(cache_id)
                raise err

            if attempt >= max_attempts or not err.is_retryable():
                raise err

            ra_s = (err.retry_after_ms / 1000.0) if err.retry_after_ms is not None else None
            wait = compute_backoff(attempt, self._retry, ra_s)
            remaining = deadline - time.monotonic()
            if remaining <= 0 or wait >= remaining:
                raise err
            if wait > 0:
                await asyncio.sleep(wait)
            attempt += 1

        raise SemcacheError(kind="internal", status=500, detail="retry loop exhausted")

    async def list_regions(self) -> RegionsResult:
        """List available Semcache deployment regions and their API endpoints."""
        data = await self._request_json(
            "GET",
            "/v1/regions",
            retryable=True,
            timeout=self._call_timeout,
        )
        return decode_regions_response(data)

    async def get(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        question: str,
        bundle_version: str | None = None,
        k: int | None = 1,
        consistent: bool = False,
        bypass_golden_lock: bool = False,
        keyring: Keyring | None | InheritType = INHERIT,
        _timeout: float | None = None,
    ) -> GetResult:
        cid = normalize_cache_id(cache_id)
        effective_keyring = self._keyring if isinstance(keyring, InheritType) else keyring
        payload = build_get_payload(
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            question=question,
            k=k,
            consistent=consistent,
            bypass_golden_lock=bypass_golden_lock,
        )
        data = await self._request_json(
            "POST",
            f"/v1/caches/{cid}/get",
            payload,
            retryable=True,
            timeout=self._call_timeout if _timeout is None else _timeout,
            cache_id=cid,
        )
        return decode_get_response(
            data,
            keyring=effective_keyring,
            cache_id=cid,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
        )

    async def set(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        question: str,
        answer: str,
        bundle_version: str | None = None,
        only_if_new: bool = False,
        if_match: str | None = None,
        if_revision: int | None = None,
        expire_in_seconds: int | None = None,
        expire_at: datetime | str | None = None,
        provenance: EntryProvenance | Mapping[str, Any] | None = None,
        documents: Sequence[DocumentManifestEntry | Mapping[str, Any]] | None = None,
        keyring: Keyring | None | InheritType = INHERIT,
        _timeout: float | None = None,
        _allow_retry: bool = True,
    ) -> SetResult:
        cid = normalize_cache_id(cache_id)
        effective_keyring = self._keyring if isinstance(keyring, InheritType) else keyring
        payload, retryable = build_set_payload(
            cache_id=cid,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            question=question,
            answer=answer,
            keyring=effective_keyring,
            only_if_new=only_if_new,
            if_match=if_match,
            if_revision=if_revision,
            expire_in_seconds=expire_in_seconds,
            expire_at=expire_at,
            provenance=provenance,
            documents=documents,
        )
        data = await self._request_json(
            "POST",
            f"/v1/caches/{cid}/set",
            payload,
            retryable=_allow_retry and retryable,
            timeout=self._call_timeout if _timeout is None else _timeout,
            cache_id=cid,
            idempotency_key=str(uuid.uuid4()),
        )
        return decode_set_response(data)

    async def delete(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        question: str,
        bundle_version: str | None = None,
        if_revision: int | None = None,
    ) -> bool:
        cid = normalize_cache_id(cache_id)
        data = await self._request_json(
            "POST",
            f"/v1/caches/{cid}/delete",
            build_delete_payload(
                bundle_id=bundle_id,
                bundle_version=bundle_version,
                question=question,
                if_revision=if_revision,
            ),
            retryable=(if_revision is None),
            timeout=self._call_timeout,
            cache_id=cid,
            idempotency_key=str(uuid.uuid4()),
        )
        return decode_delete_response(data)

    async def delete_version(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        bundle_version: str,
    ) -> bool:
        cid = normalize_cache_id(cache_id)
        data = await self._request_json(
            "POST",
            f"/v1/caches/{cid}/delete-version",
            {"bundle_id": bundle_id, "bundle_version": bundle_version},
            retryable=True,
            timeout=self._call_timeout,
            cache_id=cid,
            idempotency_key=str(uuid.uuid4()),
        )
        return decode_delete_response(data)

    async def delete_bundle(self, cache_id: str | uuid.UUID, *, bundle_id: str) -> bool:
        cid = normalize_cache_id(cache_id)
        data = await self._request_json(
            "POST",
            f"/v1/caches/{cid}/delete-bundle",
            {"bundle_id": bundle_id},
            retryable=True,
            timeout=self._call_timeout,
            cache_id=cid,
            idempotency_key=str(uuid.uuid4()),
        )
        return decode_delete_response(data)

    async def delete_bundles(
        self,
        cache_id: str | uuid.UUID,
        bundle_ids: Sequence[str],
        *,
        concurrency: int = 8,
    ) -> dict[str, bool | SemcacheError]:
        workers = validate_concurrency(concurrency)
        cid = normalize_cache_id(cache_id)
        unique_ids = list(dict.fromkeys(require_str_sequence(bundle_ids, name="bundle_ids")))
        if not unique_ids:
            return {}
        sem = asyncio.Semaphore(min(workers, len(unique_ids)))

        async def _one(bid: str) -> tuple[str, bool | SemcacheError]:
            async with sem:
                try:
                    return bid, await self.delete_bundle(cid, bundle_id=bid)
                except SemcacheError as err:
                    return bid, err

        pairs = await asyncio.gather(*(_one(b) for b in unique_ids))
        return dict(pairs)

    async def bundle_versions(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        limit: int | None = 50,
        cursor: str | None = None,
    ) -> BundleVersionsPage:
        cid = normalize_cache_id(cache_id)
        payload: dict[str, Any] = {"bundle_id": bundle_id}
        if limit is not None:
            payload["limit"] = limit
        if cursor is not None:
            payload["cursor"] = cursor
        data = await self._request_json(
            "POST",
            f"/v1/caches/{cid}/versions",
            payload,
            retryable=True,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_versions_response(data)

    def iter_bundle_versions(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        page_size: int | None = None,
        cursor: str | None = None,
    ) -> AsyncIterator[BundleVersionRecord]:
        cid = normalize_cache_id(cache_id)
        validate_page_size(page_size)
        limit = 50 if page_size is None else page_size

        async def _fetch(cur: str | None) -> tuple[tuple[BundleVersionRecord, ...], str | None]:
            page = await self.bundle_versions(cid, bundle_id=bundle_id, limit=limit, cursor=cur)
            return page.items, page.next_cursor

        return paginate_async(_fetch, cursor=cursor)

    async def list_entries(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str | None = None,
        bundle_version: str | None = None,
        match: str | None = None,
        include_answers: bool = False,
        all_versions: bool = False,
        limit: int | None = 50,
        cursor: str | None = None,
        consistent: bool = False,
        keyring: Keyring | None | InheritType = INHERIT,
    ) -> ListEntriesResult:
        cid = normalize_cache_id(cache_id)
        effective_keyring = self._keyring if isinstance(keyring, InheritType) else keyring
        payload = build_list_entries_payload(
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            match=match,
            include_answers=include_answers,
            all_versions=all_versions,
            limit=limit,
            cursor=cursor,
            consistent=consistent,
        )
        data = await self._request_json(
            "POST",
            f"/v1/caches/{cid}/entries",
            payload,
            retryable=True,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_list_entries_response(
            data,
            keyring=effective_keyring,
            cache_id=cid,
            include_answers=include_answers,
        )

    def iter_entries(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str | None = None,
        bundle_version: str | None = None,
        match: str | None = None,
        include_answers: bool = False,
        all_versions: bool = False,
        page_size: int | None = None,
        cursor: str | None = None,
        consistent: bool = False,
        keyring: Keyring | None | InheritType = INHERIT,
    ) -> AsyncIterator[EntryRecord]:
        cid = normalize_cache_id(cache_id)
        validate_page_size(page_size)
        limit = 50 if page_size is None else page_size

        async def _fetch(cur: str | None) -> tuple[tuple[EntryRecord, ...], str | None]:
            page = await self.list_entries(
                cid,
                bundle_id=bundle_id,
                bundle_version=bundle_version,
                match=match,
                include_answers=include_answers,
                all_versions=all_versions,
                limit=limit,
                cursor=cur,
                consistent=consistent,
                keyring=keyring,
            )
            return page.items, page.next_cursor

        return paginate_async(_fetch, cursor=cursor)

    async def list_bundles(
        self,
        cache_id: str | uuid.UUID,
        *,
        match: str | None = None,
        limit: int | None = 50,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> ListBundlesPage:
        cid = normalize_cache_id(cache_id)
        payload = build_list_bundles_payload(
            match=match,
            limit=limit,
            cursor=cursor,
            consistent=consistent,
        )
        data = await self._request_json(
            "POST",
            f"/v1/caches/{cid}/bundles",
            payload,
            retryable=True,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_list_bundles_response(data)

    def iter_bundles(
        self,
        cache_id: str | uuid.UUID,
        *,
        match: str | None = None,
        page_size: int | None = None,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> AsyncIterator[BundleSummaryRecord]:
        cid = normalize_cache_id(cache_id)
        validate_page_size(page_size)
        limit = 50 if page_size is None else page_size

        async def _fetch(cur: str | None) -> tuple[tuple[BundleSummaryRecord, ...], str | None]:
            page = await self.list_bundles(
                cid,
                match=match,
                limit=limit,
                cursor=cur,
                consistent=consistent,
            )
            return page.items, page.next_cursor

        return paginate_async(_fetch, cursor=cursor)

    async def diff(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        from_version: str,
        to_version: str,
        question: str,
        keyring: Keyring | None | InheritType = INHERIT,
    ) -> DiffResult:
        cid = normalize_cache_id(cache_id)
        effective_keyring = self._keyring if isinstance(keyring, InheritType) else keyring
        payload: dict[str, Any] = {
            "bundle_id": bundle_id,
            "from_version": from_version,
            "to_version": to_version,
            "question": sanitize_question(question),
        }
        data = await self._request_json(
            "POST",
            f"/v1/caches/{cid}/diff",
            payload,
            retryable=True,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_diff_response(
            data,
            keyring=effective_keyring,
            cache_id=cid,
            bundle_id=bundle_id,
            from_version=from_version,
            to_version=to_version,
        )

    async def upsert_bundle_metadata(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        title: str | None = None,
        description: str | None = None,
        tags: Sequence[str] | None = None,
        owner_team: str | None = None,
        bundle_version: str | None = None,
        version_label: str | None = None,
        change_note: str | None = None,
        documents: Sequence[DocumentManifestEntry | Mapping[str, Any]] | None = None,
    ) -> BundleMetadataResponse:
        cid = normalize_cache_id(cache_id)
        payload = build_upsert_bundle_metadata_payload(
            bundle_id=bundle_id,
            title=title,
            description=description,
            tags=tags,
            owner_team=owner_team,
            bundle_version=bundle_version,
            version_label=version_label,
            change_note=change_note,
            documents=documents,
        )
        data = await self._request_json(
            "POST",
            f"/v1/caches/{cid}/bundles/metadata",
            payload,
            retryable=False,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_bundle_metadata_response(data)

    async def golden_lock(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        bundle_version: str,
        expected_version_hash: str | None = None,
        reason: str | None = None,
    ) -> GoldenLockRecord:
        cid = normalize_cache_id(cache_id)
        payload = build_golden_lock_payload(
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            expected_version_hash=expected_version_hash,
            reason=reason,
        )
        data = await self._request_json(
            "POST",
            f"/v1/caches/{cid}/golden-lock/lock",
            payload,
            retryable=False,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_golden_lock_record(data)

    async def golden_freeze(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        bundle_version: str,
        reason: str | None = None,
    ) -> GoldenFreezeResponse:
        cid = normalize_cache_id(cache_id)
        payload = build_golden_freeze_payload(
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            reason=reason,
        )
        data = await self._request_json(
            "POST",
            f"/v1/caches/{cid}/golden-lock/freeze",
            payload,
            retryable=False,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_golden_freeze_response(data)

    async def golden_unfreeze(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        bundle_version: str,
        reason: str | None = None,
    ) -> GoldenFreezeResponse:
        cid = normalize_cache_id(cache_id)
        payload = build_golden_freeze_payload(
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            reason=reason,
        )
        data = await self._request_json(
            "POST",
            f"/v1/caches/{cid}/golden-lock/unfreeze",
            payload,
            retryable=False,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_golden_freeze_response(data)

    async def golden_review(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        candidate_version: str,
        include_answers: bool = True,
        status_filter: Sequence[GoldenReviewStatus] | None = None,
        match: str | None = None,
        limit: int | None = 50,
        cursor: str | None = None,
        consistent: bool = False,
        keyring: Keyring | None | InheritType = INHERIT,
    ) -> GoldenReviewResponse:
        cid = normalize_cache_id(cache_id)
        effective_keyring = self._keyring if isinstance(keyring, InheritType) else keyring
        payload = build_golden_review_payload(
            bundle_id=bundle_id,
            candidate_version=candidate_version,
            include_answers=include_answers,
            status_filter=status_filter,
            match=match,
            limit=limit,
            cursor=cursor,
            consistent=consistent,
        )
        data = await self._request_json(
            "POST",
            f"/v1/caches/{cid}/golden-lock/review",
            payload,
            retryable=True,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_golden_review_response(
            data,
            keyring=effective_keyring,
            cache_id=cid,
            include_answers=include_answers,
        )

    async def golden_copy_version(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        from_version: str,
        to_version: str,
        questions: Sequence[str] | None = None,
        overwrite: bool = False,
    ) -> GoldenCopyVersionResponse:
        cid = normalize_cache_id(cache_id)
        payload = build_golden_copy_version_payload(
            bundle_id=bundle_id,
            from_version=from_version,
            to_version=to_version,
            questions=questions,
            overwrite=overwrite,
        )
        data = await self._request_json(
            "POST",
            f"/v1/caches/{cid}/golden-lock/copy-version",
            payload,
            retryable=False,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_golden_copy_version_response(data)

    async def golden_approve(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        bundle_version: str,
        expected_version_hash: str,
        expected_golden_version: str | None = None,
        expected_lock_revision: int | None = None,
        allow_missing_keys: bool = False,
        reason: str | None = None,
    ) -> GoldenApproveResponse:
        cid = normalize_cache_id(cache_id)
        payload = build_golden_approve_payload(
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            expected_version_hash=expected_version_hash,
            expected_golden_version=expected_golden_version,
            expected_lock_revision=expected_lock_revision,
            allow_missing_keys=allow_missing_keys,
            reason=reason,
        )
        data = await self._request_json(
            "POST",
            f"/v1/caches/{cid}/golden-lock/approve",
            payload,
            retryable=False,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_golden_approve_response(data)

    async def golden_unlock(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        expected_golden_version: str | None = None,
        expected_lock_revision: int | None = None,
        reason: str | None = None,
    ) -> GoldenLockRecord:
        cid = normalize_cache_id(cache_id)
        payload = build_golden_unlock_payload(
            bundle_id=bundle_id,
            expected_golden_version=expected_golden_version,
            expected_lock_revision=expected_lock_revision,
            reason=reason,
        )
        data = await self._request_json(
            "POST",
            f"/v1/caches/{cid}/golden-lock/unlock",
            payload,
            retryable=False,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_golden_lock_record(data)

    async def golden_status(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        consistent: bool = False,
    ) -> GoldenStatusResponse:
        cid = normalize_cache_id(cache_id)
        payload = build_golden_status_payload(bundle_id=bundle_id, consistent=consistent)
        data = await self._request_json(
            "POST",
            f"/v1/caches/{cid}/golden-lock/status",
            payload,
            retryable=True,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_golden_status_response(data)

    async def golden_list(
        self,
        cache_id: str | uuid.UUID,
        *,
        match: str | None = None,
        pending_only: bool = False,
        limit: int | None = 50,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> GoldenListPage:
        cid = normalize_cache_id(cache_id)
        payload = build_golden_list_payload(
            match=match,
            pending_only=pending_only,
            limit=limit,
            cursor=cursor,
            consistent=consistent,
        )
        data = await self._request_json(
            "POST",
            f"/v1/caches/{cid}/golden-lock/list",
            payload,
            retryable=True,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_golden_list_response(data)

    async def golden_history(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        limit: int | None = 50,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> GoldenHistoryPage:
        cid = normalize_cache_id(cache_id)
        payload = build_golden_history_payload(
            bundle_id=bundle_id,
            limit=limit,
            cursor=cursor,
            consistent=consistent,
        )
        data = await self._request_json(
            "POST",
            f"/v1/caches/{cid}/golden-lock/history",
            payload,
            retryable=True,
            timeout=self._call_timeout,
            cache_id=cid,
        )
        return decode_golden_history_response(data)

    async def get_or_set(
        self,
        cache_id: str | uuid.UUID,
        *,
        bundle_id: str,
        question: str,
        produce: Callable[[], Awaitable[ProducedAnswer]],
        bundle_version: str | None = None,
        consistent: bool = False,
        keyring: Keyring | None | InheritType = INHERIT,
        default_expire_in_seconds: int | None = None,
        mode: CacheMode = "active",
        on_observe: AsyncOnObserveCallback | None = None,
        bypass_golden_lock: bool = False,
        documents: Sequence[DocumentManifestEntry | Mapping[str, Any]] | None = None,
        stage_candidate_produce: Callable[[str, str | None], Awaitable[ProducedAnswer]]
        | None = None,
    ) -> GetOrSetOutcome:
        validate_positive_seconds(default_expire_in_seconds, name="default_expire_in_seconds")
        effective_mode = validate_cache_mode(mode)
        clean_question = sanitize_question(question)
        if not clean_question.strip() or len(clean_question) > MAX_QUESTION_CHARS:
            produced = await produce()
            if effective_mode == "observe":
                cid = normalize_cache_id(cache_id)
                effective_version = (
                    DEFAULT_BUNDLE_VERSION if bundle_version is None else bundle_version
                )
                event = ObserveEvent(
                    cache_id=cid,
                    bundle_id=bundle_id,
                    bundle_version=effective_version,
                    question=clean_question,
                    hit=False,
                    live_answer=produced.answer,
                    stored=False,
                    degraded=False,
                    lookup_latency_ms=0,
                )
                await _safe_invoke_async_observe(on_observe, event)
                return GetOrSetMiss(
                    answer=produced.answer,
                    stored=False,
                    degraded=False,
                    observed=event,
                )
            return GetOrSetMiss(answer=produced.answer, stored=False, degraded=False)

        if effective_mode == "observe":
            cid = normalize_cache_id(cache_id)
            effective_version = DEFAULT_BUNDLE_VERSION if bundle_version is None else bundle_version

            async def _shadow_lookup() -> tuple[
                Candidate | None, SemcacheError | None, int, int
            ]:
                started = time.monotonic()
                try:
                    res = await self.get(
                        cid,
                        bundle_id=bundle_id,
                        bundle_version=bundle_version,
                        question=clean_question,
                        k=1,
                        consistent=consistent,
                        bypass_golden_lock=bypass_golden_lock,
                        keyring=keyring,
                        _timeout=self._get_timeout,
                    )
                    cand = res.candidates[0] if res.candidates else None
                    elapsed = max(0, int(round((time.monotonic() - started) * 1000)))
                    if cand is None and res.undecryptable_count > 0:
                        undec_err = SemcacheError(
                            kind="internal",
                            status=0,
                            detail=(
                                f"{res.undecryptable_count} cached answer(s) could not be "
                                "decrypted with the configured keyring; skipping cache overwrite"
                            ),
                        )
                        return None, undec_err, elapsed, res.undecryptable_count
                    return cand, None, elapsed, res.undecryptable_count
                except SemcacheError as err:
                    logger.warning("observe-mode async cache lookup failed: %s", err)
                    elapsed = max(0, int(round((time.monotonic() - started) * 1000)))
                    return None, err, elapsed, 0

            lookup_task = asyncio.create_task(_shadow_lookup())
            try:
                produced = await produce()
            except BaseException:
                lookup_task.cancel()
                with suppress(BaseException):
                    await lookup_task
                raise

            shadow_candidate, shadow_error, lookup_ms, shadow_undecryptable = await lookup_task
            if shadow_error is not None:
                event = ObserveEvent(
                    cache_id=cid,
                    bundle_id=bundle_id,
                    bundle_version=effective_version,
                    question=clean_question,
                    hit=False,
                    live_answer=produced.answer,
                    stored=False,
                    degraded=True,
                    lookup_latency_ms=lookup_ms,
                    degrade_error=shadow_error,
                    undecryptable_count=shadow_undecryptable,
                )
                await _safe_invoke_async_observe(on_observe, event)
                return GetOrSetMiss(
                    answer=produced.answer,
                    stored=False,
                    degraded=True,
                    degrade_error=shadow_error,
                    observed=event,
                    undecryptable_count=shadow_undecryptable,
                )

            if shadow_candidate is not None:
                event = ObserveEvent(
                    cache_id=cid,
                    bundle_id=bundle_id,
                    bundle_version=effective_version,
                    question=clean_question,
                    hit=True,
                    live_answer=produced.answer,
                    cached_answer=shadow_candidate.answer,
                    matched_question=shadow_candidate.question,
                    matched_by=shadow_candidate.matched_by,
                    probability=shadow_candidate.probability,
                    etag=shadow_candidate.etag,
                    revision=shadow_candidate.revision,
                    stored=False,
                    degraded=False,
                    lookup_latency_ms=lookup_ms,
                )
                await _safe_invoke_async_observe(on_observe, event)
                return GetOrSetMiss(
                    answer=produced.answer,
                    stored=False,
                    degraded=False,
                    observed=event,
                )

            stored = False
            revision: int | None = None
            etag: str | None = None
            store_error: SemcacheError | None = None
            if produced.cacheable and not _is_blank_answer(produced.answer):
                try:
                    expire_in_seconds, expire_at = resolve_expiry(
                        produced.expire_in_seconds,
                        produced.expire_at,
                        default_expire_in_seconds,
                    )
                    set_res = await self.set(
                        cid,
                        bundle_id=bundle_id,
                        bundle_version=bundle_version,
                        question=clean_question,
                        answer=produced.answer,
                        expire_in_seconds=expire_in_seconds,
                        expire_at=expire_at,
                        provenance=produced.provenance,
                        documents=documents,
                        keyring=keyring,
                        _timeout=self._get_timeout,
                        _allow_retry=False,
                    )
                    stored = set_res.stored
                    revision = set_res.revision
                    etag = set_res.etag
                except Exception as exc:
                    logger.warning("observe-mode best-effort async set failed: %s", exc)
                    store_error = _to_store_error(exc)

            event = ObserveEvent(
                cache_id=cid,
                bundle_id=bundle_id,
                bundle_version=effective_version,
                question=clean_question,
                hit=False,
                live_answer=produced.answer,
                stored=stored,
                degraded=False,
                etag=etag,
                revision=revision,
                lookup_latency_ms=lookup_ms,
                store_error=store_error,
            )
            await _safe_invoke_async_observe(on_observe, event)
            return GetOrSetMiss(
                answer=produced.answer,
                stored=stored,
                degraded=False,
                revision=revision,
                etag=etag,
                store_error=store_error,
                observed=event,
            )

        degrade_error: SemcacheError | None = None
        undecryptable_count = 0
        try:
            res = await self.get(
                cache_id,
                bundle_id=bundle_id,
                bundle_version=bundle_version,
                question=clean_question,
                k=1,
                consistent=consistent,
                bypass_golden_lock=bypass_golden_lock,
                keyring=keyring,
                _timeout=self._get_timeout,
            )
            undecryptable_count = res.undecryptable_count
            if res.candidates:
                best = res.candidates[0]
                hint = res.stage_candidate
                if hint is not None and hint.needed and stage_candidate_produce is not None:
                    stage_bundle = res.served_bundle_id or bundle_id
                    stage_docs = list(documents) if documents is not None else None
                    hook = stage_candidate_produce
                    prev_answer = best.answer

                    async def _stage_bg() -> None:
                        try:
                            staged = await hook(hint.canonical_question, prev_answer)
                            if staged.cacheable and not _is_blank_answer(staged.answer):
                                stage_exp_in, stage_exp_at = resolve_expiry(
                                    staged.expire_in_seconds,
                                    staged.expire_at,
                                    default_expire_in_seconds,
                                )
                                await self.set(
                                    cache_id,
                                    bundle_id=stage_bundle,
                                    bundle_version=hint.bundle_version,
                                    question=hint.canonical_question,
                                    answer=staged.answer,
                                    only_if_new=True,
                                    expire_in_seconds=stage_exp_in,
                                    expire_at=stage_exp_at,
                                    provenance=staged.provenance,
                                    documents=stage_docs,
                                    keyring=keyring,
                                    _allow_retry=False,
                                )
                        except SemcacheError as err:
                            if err.status == 409:
                                logger.debug("candidate version staging skipped on 409: %s", err)
                            else:
                                logger.warning("candidate version staging set failed: %s", err)
                        except Exception as err:
                            logger.warning("candidate version staging hook failed: %s", err)

                    task = asyncio.create_task(_stage_bg())
                    self._bg_tasks.add(task)
                    task.add_done_callback(self._bg_tasks.discard)
                return GetOrSetHit(
                    answer=best.answer,
                    matched_question=best.question,
                    etag=best.etag,
                    probability=best.probability,
                    matched_by=best.matched_by,
                    revision=best.revision,
                )
            if res.undecryptable_count > 0:
                degrade_error = SemcacheError(
                    kind="internal",
                    status=0,
                    detail=(
                        f"{res.undecryptable_count} cached answer(s) could not be decrypted "
                        "with the configured keyring; skipping cache overwrite"
                    ),
                )
        except SemcacheError as err:
            if not err.is_degradable():
                raise
            logger.warning("get_or_set degrading to produce on cache error: %s", err)
            degrade_error = err

        produced = await produce()
        if (
            degrade_error is not None
            or not produced.cacheable
            or _is_blank_answer(produced.answer)
        ):
            return GetOrSetMiss(
                answer=produced.answer,
                stored=False,
                degraded=degrade_error is not None,
                degrade_error=degrade_error,
                undecryptable_count=undecryptable_count,
            )

        stored = False
        revision: int | None = None
        etag: str | None = None
        store_error: SemcacheError | None = None
        try:
            expire_in_seconds, expire_at = resolve_expiry(
                produced.expire_in_seconds,
                produced.expire_at,
                default_expire_in_seconds,
            )
            set_res = await self.set(
                cache_id,
                bundle_id=bundle_id,
                bundle_version=bundle_version,
                question=clean_question,
                answer=produced.answer,
                expire_in_seconds=expire_in_seconds,
                expire_at=expire_at,
                provenance=produced.provenance,
                documents=documents,
                keyring=keyring,
                _timeout=self._get_timeout,
                _allow_retry=False,
            )
            stored = set_res.stored
            revision = set_res.revision
            etag = set_res.etag
        except Exception as exc:
            logger.warning("get_or_set best-effort set failed: %s", exc)
            store_error = _to_store_error(exc)
        return GetOrSetMiss(
            answer=produced.answer,
            stored=stored,
            degraded=False,
            revision=revision,
            etag=etag,
            store_error=store_error,
        )
