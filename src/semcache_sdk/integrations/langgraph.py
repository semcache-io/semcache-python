from __future__ import annotations

import functools
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime
from typing import Any, cast

from semcache_sdk.handles import (
    AsyncBundleHandle,
    AsyncCacheHandle,
    BundleHandle,
    CacheHandle,
)
from semcache_sdk.integrations._common import (
    CachedAnswer,
    async_cached_qa,
    cached_qa,
    outcome_to_cached_answer,
)
from semcache_sdk.models import (
    AsyncOnObserveCallback,
    CacheMode,
    GetOrSetHit,
    OnObserveCallback,
    ProducedAnswer,
    validate_expiry_options,
)


def _metadata_dict(cached: CachedAnswer) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "hit": cached.hit,
        "degraded": cached.degraded,
        "stored": cached.stored,
    }
    if cached.matched_by is not None:
        meta["matched_by"] = cached.matched_by
    if cached.matched_question is not None:
        meta["matched_question"] = cached.matched_question
    if cached.probability is not None:
        meta["probability"] = cached.probability
    if cached.etag is not None:
        meta["etag"] = cached.etag
    if cached.revision is not None:
        meta["revision"] = cached.revision
    if cached.observed is not None:
        meta["observed_hit"] = cached.observed.hit
    return meta


def _extract_optional_str(state: Mapping[str, Any], key: str | None) -> str | None:
    if not key:
        return None
    val = state.get(key)
    if isinstance(val, str) and val.strip():
        return val.strip()
    return None


def semcache_node(
    target: CacheHandle | BundleHandle,
    fn: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    question_key: str = "question",
    answer_key: str = "answer",
    bundle_id_key: str | None = "bundle_id",
    bundle_version_key: str | None = "bundle_version",
    cacheable_key: str | None = "cacheable",
    bundle_id: str | None = None,
    bundle_version: str | None = None,
    expire_in_seconds: int | None = None,
    expire_at: datetime | str | None = None,
    consistent: bool = False,
    mode: CacheMode | None = None,
    on_observe: OnObserveCallback | None = None,
    metadata_key: str | None = "semcache",
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Wrap a synchronous LangGraph node function with bundle-scoped Semcache lookup & write.

    Passes through untouched when `question` or `bundle_id` is absent or `state[cacheable_key]`
    is `False`. Preserves all extra keys returned by `fn(state)` on cache misses and in
    `"observe"` mode.
    """
    validate_expiry_options(expire_in_seconds, expire_at)

    @functools.wraps(fn)
    def _wrapped(state: dict[str, Any]) -> dict[str, Any]:
        if cacheable_key and state.get(cacheable_key) is False:
            return fn(state)

        question = _extract_optional_str(state, question_key)
        resolved_bundle_id = _extract_optional_str(state, bundle_id_key) or (
            bundle_id
            if bundle_id is not None
            else (target.bundle_id if isinstance(target, BundleHandle) else None)
        )
        if not question or not resolved_bundle_id:
            return fn(state)

        resolved_version = _extract_optional_str(state, bundle_version_key) or (
            bundle_version
            if bundle_version is not None
            else (target.bundle_version if isinstance(target, BundleHandle) else None)
        )

        cache_handle = target.cache_handle if isinstance(target, BundleHandle) else target
        bundle = cache_handle.bundle(resolved_bundle_id, resolved_version)
        produced_state: dict[str, Any] | None = None
        raw_non_mapping: Any = None
        saw_non_mapping = False

        def _produce() -> ProducedAnswer:
            nonlocal produced_state, raw_non_mapping, saw_non_mapping
            raw_out: Any = fn(state)
            if not isinstance(raw_out, Mapping):
                saw_non_mapping = True
                raw_non_mapping = raw_out
                return ProducedAnswer(answer="", cacheable=False)
            produced_state = dict(cast(Mapping[str, Any], raw_out))
            raw_ans = produced_state.get(answer_key)
            if isinstance(raw_ans, str) and raw_ans.strip():
                return ProducedAnswer(
                    answer=raw_ans,
                    cacheable=True,
                    expire_in_seconds=expire_in_seconds,
                    expire_at=expire_at,
                )
            return ProducedAnswer(
                answer=raw_ans if isinstance(raw_ans, str) else "",
                cacheable=False,
            )

        outcome = bundle.get_or_set(
            question,
            _produce,
            consistent=consistent,
            mode=mode,
            on_observe=on_observe,
        )
        cached = outcome_to_cached_answer(outcome)
        if isinstance(outcome, GetOrSetHit):
            out: dict[str, Any] = {answer_key: outcome.answer}
            if metadata_key:
                out[metadata_key] = _metadata_dict(cached)
            return out

        if saw_non_mapping:
            return cast(dict[str, Any], raw_non_mapping)

        result: dict[str, Any] = (
            produced_state if produced_state is not None else {answer_key: outcome.answer}
        )
        if metadata_key:
            result[metadata_key] = _metadata_dict(cached)
        return result

    return _wrapped


def async_semcache_node(
    target: AsyncCacheHandle | AsyncBundleHandle,
    fn: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    *,
    question_key: str = "question",
    answer_key: str = "answer",
    bundle_id_key: str | None = "bundle_id",
    bundle_version_key: str | None = "bundle_version",
    cacheable_key: str | None = "cacheable",
    bundle_id: str | None = None,
    bundle_version: str | None = None,
    expire_in_seconds: int | None = None,
    expire_at: datetime | str | None = None,
    consistent: bool = False,
    mode: CacheMode | None = None,
    on_observe: AsyncOnObserveCallback | None = None,
    metadata_key: str | None = "semcache",
) -> Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]:
    """Async counterpart to `semcache_node` for async LangGraph nodes."""
    validate_expiry_options(expire_in_seconds, expire_at)

    @functools.wraps(fn)
    async def _wrapped(state: dict[str, Any]) -> dict[str, Any]:
        if cacheable_key and state.get(cacheable_key) is False:
            return await fn(state)

        question = _extract_optional_str(state, question_key)
        resolved_bundle_id = _extract_optional_str(state, bundle_id_key) or (
            bundle_id
            if bundle_id is not None
            else (target.bundle_id if isinstance(target, AsyncBundleHandle) else None)
        )
        if not question or not resolved_bundle_id:
            return await fn(state)

        resolved_version = _extract_optional_str(state, bundle_version_key) or (
            bundle_version
            if bundle_version is not None
            else (target.bundle_version if isinstance(target, AsyncBundleHandle) else None)
        )

        cache_handle = target.cache_handle if isinstance(target, AsyncBundleHandle) else target
        bundle = cache_handle.bundle(resolved_bundle_id, resolved_version)
        produced_state: dict[str, Any] | None = None
        raw_non_mapping: Any = None
        saw_non_mapping = False

        async def _produce() -> ProducedAnswer:
            nonlocal produced_state, raw_non_mapping, saw_non_mapping
            raw_out: Any = await fn(state)
            if not isinstance(raw_out, Mapping):
                saw_non_mapping = True
                raw_non_mapping = raw_out
                return ProducedAnswer(answer="", cacheable=False)
            produced_state = dict(cast(Mapping[str, Any], raw_out))
            raw_ans = produced_state.get(answer_key)
            if isinstance(raw_ans, str) and raw_ans.strip():
                return ProducedAnswer(
                    answer=raw_ans,
                    cacheable=True,
                    expire_in_seconds=expire_in_seconds,
                    expire_at=expire_at,
                )
            return ProducedAnswer(
                answer=raw_ans if isinstance(raw_ans, str) else "",
                cacheable=False,
            )

        outcome = await bundle.get_or_set(
            question,
            _produce,
            consistent=consistent,
            mode=mode,
            on_observe=on_observe,
        )
        cached = outcome_to_cached_answer(outcome)
        if isinstance(outcome, GetOrSetHit):
            out: dict[str, Any] = {answer_key: outcome.answer}
            if metadata_key:
                out[metadata_key] = _metadata_dict(cached)
            return out

        if saw_non_mapping:
            return cast(dict[str, Any], raw_non_mapping)

        result: dict[str, Any] = (
            produced_state if produced_state is not None else {answer_key: outcome.answer}
        )
        if metadata_key:
            result[metadata_key] = _metadata_dict(cached)
        return result

    return _wrapped


def semcache_tool(
    target: CacheHandle | BundleHandle,
    fn: Callable[[str], str | ProducedAnswer],
    *,
    bundle_id: str | None = None,
    bundle_version: str | None = None,
    expire_in_seconds: int | None = None,
    expire_at: datetime | str | None = None,
    consistent: bool = False,
    mode: CacheMode | None = None,
    on_observe: OnObserveCallback | None = None,
) -> Callable[[str], str]:
    """Wrap a read-only `(question: str) -> str` agent tool with Semcache caching.

    Works with LangChain `@tool`, LangGraph tools, PydanticAI, OpenAI Agents SDK, and CrewAI.
    """
    validate_expiry_options(expire_in_seconds, expire_at)

    @functools.wraps(fn)
    def _wrapped(question: str) -> str:
        res = cached_qa(
            target,
            question=question,
            produce=lambda: fn(question),
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            expire_in_seconds=expire_in_seconds,
            expire_at=expire_at,
            consistent=consistent,
            mode=mode,
            on_observe=on_observe,
        )
        return res.answer

    return _wrapped


def async_semcache_tool(
    target: AsyncCacheHandle | AsyncBundleHandle,
    fn: Callable[[str], Awaitable[str | ProducedAnswer]],
    *,
    bundle_id: str | None = None,
    bundle_version: str | None = None,
    expire_in_seconds: int | None = None,
    expire_at: datetime | str | None = None,
    consistent: bool = False,
    mode: CacheMode | None = None,
    on_observe: AsyncOnObserveCallback | None = None,
) -> Callable[[str], Awaitable[str]]:
    """Async counterpart to `semcache_tool` for async agent tools."""
    validate_expiry_options(expire_in_seconds, expire_at)

    @functools.wraps(fn)
    async def _wrapped(question: str) -> str:
        res = await async_cached_qa(
            target,
            question=question,
            produce=lambda: fn(question),
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            expire_in_seconds=expire_in_seconds,
            expire_at=expire_at,
            consistent=consistent,
            mode=mode,
            on_observe=on_observe,
        )
        return res.answer

    return _wrapped
