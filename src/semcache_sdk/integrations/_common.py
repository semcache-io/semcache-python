from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any

from semcache_sdk.handles import (
    AsyncBundleHandle,
    AsyncCacheHandle,
    BundleHandle,
    CacheHandle,
)
from semcache_sdk.models import (
    AsyncOnObserveCallback,
    CacheMode,
    GetOrSetHit,
    GetOrSetOutcome,
    MatchedBy,
    ObserveEvent,
    OnObserveCallback,
    ProducedAnswer,
    SemcacheError,
    validate_expiry_options,
)


@dataclass(frozen=True, slots=True)
class CachedAnswer:
    """Unified return shape from `semcache_sdk.integrations` helpers."""

    answer: str
    hit: bool
    degraded: bool
    stored: bool
    matched_by: MatchedBy | None = None
    matched_question: str | None = None
    probability: float | None = None
    etag: str | None = None
    revision: int | None = None
    observed: ObserveEvent | None = None
    degrade_error: SemcacheError | None = None
    store_error: SemcacheError | None = None
    raw_response: Any = None


def outcome_to_cached_answer(outcome: GetOrSetOutcome) -> CachedAnswer:
    if isinstance(outcome, GetOrSetHit):
        return CachedAnswer(
            answer=outcome.answer,
            hit=True,
            degraded=False,
            stored=False,
            matched_by=outcome.matched_by,
            matched_question=outcome.matched_question,
            probability=outcome.probability,
            etag=outcome.etag,
            revision=outcome.revision,
        )
    return CachedAnswer(
        answer=outcome.answer,
        hit=False,
        degraded=outcome.degraded,
        stored=outcome.stored,
        etag=outcome.etag,
        revision=outcome.revision,
        observed=outcome.observed,
        degrade_error=outcome.degrade_error,
        store_error=outcome.store_error,
    )


def resolve_sync_bundle(
    target: CacheHandle | BundleHandle,
    *,
    bundle_id: str | None = None,
    bundle_version: str | None = None,
) -> BundleHandle:
    if isinstance(target, BundleHandle):
        resolved_id = bundle_id if bundle_id is not None else target.bundle_id
        inherited_ver = target.bundle_version if resolved_id == target.bundle_id else None
        resolved_ver = bundle_version if bundle_version is not None else inherited_ver
        if resolved_id == target.bundle_id and resolved_ver == target.bundle_version:
            return target
        return target.cache_handle.bundle(resolved_id, resolved_ver)
    if not bundle_id or not bundle_id.strip():
        raise ValueError("bundle_id is required when passing a CacheHandle")
    return target.bundle(bundle_id, bundle_version)


def resolve_async_bundle(
    target: AsyncCacheHandle | AsyncBundleHandle,
    *,
    bundle_id: str | None = None,
    bundle_version: str | None = None,
) -> AsyncBundleHandle:
    if isinstance(target, AsyncBundleHandle):
        resolved_id = bundle_id if bundle_id is not None else target.bundle_id
        inherited_ver = target.bundle_version if resolved_id == target.bundle_id else None
        resolved_ver = bundle_version if bundle_version is not None else inherited_ver
        if resolved_id == target.bundle_id and resolved_ver == target.bundle_version:
            return target
        return target.cache_handle.bundle(resolved_id, resolved_ver)
    if not bundle_id or not bundle_id.strip():
        raise ValueError("bundle_id is required when passing an AsyncCacheHandle")
    return target.bundle(bundle_id, bundle_version)


def _normalize_produced(
    raw: str | ProducedAnswer,
    *,
    expire_in_seconds: int | None,
    expire_at: datetime | str | None,
) -> ProducedAnswer:
    if isinstance(raw, ProducedAnswer):
        ans_val: Any = raw.answer
        is_blank = not isinstance(ans_val, str) or not ans_val.strip()
        updates: dict[str, Any] = {}
        if is_blank and raw.cacheable:
            updates["cacheable"] = False
        if raw.expire_in_seconds is None and raw.expire_at is None:
            if expire_in_seconds is not None:
                updates["expire_in_seconds"] = expire_in_seconds
            elif expire_at is not None:
                updates["expire_at"] = expire_at
        return replace(raw, **updates) if updates else raw
    ans_raw: Any = raw
    is_non_blank = isinstance(ans_raw, str) and bool(ans_raw.strip())
    return ProducedAnswer(
        answer=raw,
        cacheable=is_non_blank,
        expire_in_seconds=expire_in_seconds,
        expire_at=expire_at,
    )


def cached_qa(
    target: CacheHandle | BundleHandle,
    *,
    question: str,
    produce: Callable[[], str | ProducedAnswer],
    bundle_id: str | None = None,
    bundle_version: str | None = None,
    cacheable: bool = True,
    expire_in_seconds: int | None = None,
    expire_at: datetime | str | None = None,
    consistent: bool = False,
    mode: CacheMode | None = None,
    on_observe: OnObserveCallback | None = None,
) -> CachedAnswer:
    """Wrap any synchronous LLM or RAG callable with bundle-scoped Semcache caching."""
    validate_expiry_options(expire_in_seconds, expire_at)
    if not cacheable:
        raw = produce()
        ans = raw.answer if isinstance(raw, ProducedAnswer) else raw
        return CachedAnswer(answer=ans, hit=False, degraded=False, stored=False)

    bundle = resolve_sync_bundle(target, bundle_id=bundle_id, bundle_version=bundle_version)

    def _produce() -> ProducedAnswer:
        return _normalize_produced(
            produce(),
            expire_in_seconds=expire_in_seconds,
            expire_at=expire_at,
        )

    outcome = bundle.get_or_set(
        question,
        _produce,
        consistent=consistent,
        mode=mode,
        on_observe=on_observe,
    )
    return outcome_to_cached_answer(outcome)


async def async_cached_qa(
    target: AsyncCacheHandle | AsyncBundleHandle,
    *,
    question: str,
    produce: Callable[[], Awaitable[str | ProducedAnswer]],
    bundle_id: str | None = None,
    bundle_version: str | None = None,
    cacheable: bool = True,
    expire_in_seconds: int | None = None,
    expire_at: datetime | str | None = None,
    consistent: bool = False,
    mode: CacheMode | None = None,
    on_observe: AsyncOnObserveCallback | None = None,
) -> CachedAnswer:
    """Wrap any asynchronous LLM or RAG callable with bundle-scoped Semcache caching."""
    validate_expiry_options(expire_in_seconds, expire_at)
    if not cacheable:
        raw = await produce()
        ans = raw.answer if isinstance(raw, ProducedAnswer) else raw
        return CachedAnswer(answer=ans, hit=False, degraded=False, stored=False)

    bundle = resolve_async_bundle(target, bundle_id=bundle_id, bundle_version=bundle_version)

    async def _produce() -> ProducedAnswer:
        return _normalize_produced(
            await produce(),
            expire_in_seconds=expire_in_seconds,
            expire_at=expire_at,
        )

    outcome = await bundle.get_or_set(
        question,
        _produce,
        consistent=consistent,
        mode=mode,
        on_observe=on_observe,
    )
    return outcome_to_cached_answer(outcome)
