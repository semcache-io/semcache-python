from __future__ import annotations

import functools
import inspect
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime
from typing import Any, ParamSpec, cast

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

_P = ParamSpec("_P")


def _bind_state_arg(
    sig: inspect.Signature, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Any:
    """Bind LangGraph node `(state, config, ...)` args and return state."""
    bound = sig.bind(*args, **kwargs)
    bound.apply_defaults()
    if "state" in bound.arguments:
        return bound.arguments["state"]
    for val in bound.arguments.values():
        return val
    return None


def _state_get(state: Any, key: str) -> Any:
    if isinstance(state, Mapping):
        return cast(Mapping[str, Any], state).get(key)
    return getattr(state, key, None)


def _bind_tool_question(
    sig: inspect.Signature, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> str | None:
    """Bind arbitrary tool `(query=..., ...)` args and extract the question string."""
    bound = sig.bind(*args, **kwargs)
    bound.apply_defaults()
    for preferred in ("question", "query", "q", "prompt", "input"):
        val = bound.arguments.get(preferred)
        if isinstance(val, str):
            return val
    for val in bound.arguments.values():
        if isinstance(val, str):
            return val
    return None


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


def _extract_optional_str(state: Any, key: str | None) -> str | None:
    if not key:
        return None
    val = _state_get(state, key)
    if isinstance(val, str) and val.strip():
        return val.strip()
    return None


def semcache_node(
    target: CacheHandle | BundleHandle,
    fn: Callable[_P, dict[str, Any]],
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
) -> Callable[_P, dict[str, Any]]:
    """Wrap a synchronous LangGraph node function with bundle-scoped Semcache lookup & write.

    Passes through untouched when `question` or `bundle_id` is absent or `state[cacheable_key]`
    is `False`. Preserves all extra keys returned by `fn(state, ...)` on cache misses and in
    `"observe"` mode, and forwards extra LangGraph arguments such as `config` or `store`.
    """
    validate_expiry_options(expire_in_seconds, expire_at)
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any) -> dict[str, Any]:
        state = _bind_state_arg(sig, args, kwargs)
        if state is None:
            return fn(*args, **kwargs)
        if cacheable_key and _state_get(state, cacheable_key) is False:
            return fn(*args, **kwargs)

        question = _extract_optional_str(state, question_key)
        resolved_bundle_id = _extract_optional_str(state, bundle_id_key) or (
            bundle_id
            if bundle_id is not None
            else (target.bundle_id if isinstance(target, BundleHandle) else None)
        )
        if not question or not resolved_bundle_id:
            return fn(*args, **kwargs)

        inherited_version = (
            target.bundle_version
            if isinstance(target, BundleHandle) and resolved_bundle_id == target.bundle_id
            else None
        )
        resolved_version = _extract_optional_str(state, bundle_version_key) or (
            bundle_version if bundle_version is not None else inherited_version
        )

        cache_handle = target.cache_handle if isinstance(target, BundleHandle) else target
        bundle = cache_handle.bundle(resolved_bundle_id, resolved_version)
        produced_state: dict[str, Any] | None = None
        raw_non_mapping: Any = None
        saw_non_mapping = False

        def _produce() -> ProducedAnswer:
            nonlocal produced_state, raw_non_mapping, saw_non_mapping
            raw_out: Any = fn(*args, **kwargs)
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

    return cast(Callable[_P, dict[str, Any]], _wrapped)


def async_semcache_node(
    target: AsyncCacheHandle | AsyncBundleHandle,
    fn: Callable[_P, Awaitable[dict[str, Any]]],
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
) -> Callable[_P, Awaitable[dict[str, Any]]]:
    """Async counterpart to `semcache_node` for async LangGraph nodes."""
    validate_expiry_options(expire_in_seconds, expire_at)
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    async def _wrapped(*args: Any, **kwargs: Any) -> dict[str, Any]:
        state = _bind_state_arg(sig, args, kwargs)
        if state is None:
            return await fn(*args, **kwargs)
        if cacheable_key and _state_get(state, cacheable_key) is False:
            return await fn(*args, **kwargs)

        question = _extract_optional_str(state, question_key)
        resolved_bundle_id = _extract_optional_str(state, bundle_id_key) or (
            bundle_id
            if bundle_id is not None
            else (target.bundle_id if isinstance(target, AsyncBundleHandle) else None)
        )
        if not question or not resolved_bundle_id:
            return await fn(*args, **kwargs)

        inherited_version = (
            target.bundle_version
            if isinstance(target, AsyncBundleHandle) and resolved_bundle_id == target.bundle_id
            else None
        )
        resolved_version = _extract_optional_str(state, bundle_version_key) or (
            bundle_version if bundle_version is not None else inherited_version
        )

        cache_handle = target.cache_handle if isinstance(target, AsyncBundleHandle) else target
        bundle = cache_handle.bundle(resolved_bundle_id, resolved_version)
        produced_state: dict[str, Any] | None = None
        raw_non_mapping: Any = None
        saw_non_mapping = False

        async def _produce() -> ProducedAnswer:
            nonlocal produced_state, raw_non_mapping, saw_non_mapping
            raw_out: Any = await fn(*args, **kwargs)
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

    return cast(Callable[_P, Awaitable[dict[str, Any]]], _wrapped)


def semcache_tool(
    target: CacheHandle | BundleHandle,
    fn: Callable[_P, str | ProducedAnswer],
    *,
    bundle_id: str | None = None,
    bundle_version: str | None = None,
    expire_in_seconds: int | None = None,
    expire_at: datetime | str | None = None,
    consistent: bool = False,
    mode: CacheMode | None = None,
    on_observe: OnObserveCallback | None = None,
) -> Callable[_P, str]:
    """Wrap a read-only agent tool with Semcache caching.

    Works with LangChain `@tool`, LangGraph tools, PydanticAI, OpenAI Agents SDK, and CrewAI
    regardless of the wrapped function's parameter names (BB-057).
    """
    validate_expiry_options(expire_in_seconds, expire_at)
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any) -> str:
        question = _bind_tool_question(sig, args, kwargs)
        if question is None:
            raw = fn(*args, **kwargs)
            return raw.answer if isinstance(raw, ProducedAnswer) else raw
        res = cached_qa(
            target,
            question=question,
            produce=lambda: fn(*args, **kwargs),
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            expire_in_seconds=expire_in_seconds,
            expire_at=expire_at,
            consistent=consistent,
            mode=mode,
            on_observe=on_observe,
        )
        return res.answer

    return cast(Callable[_P, str], _wrapped)


def async_semcache_tool(
    target: AsyncCacheHandle | AsyncBundleHandle,
    fn: Callable[_P, Awaitable[str | ProducedAnswer]],
    *,
    bundle_id: str | None = None,
    bundle_version: str | None = None,
    expire_in_seconds: int | None = None,
    expire_at: datetime | str | None = None,
    consistent: bool = False,
    mode: CacheMode | None = None,
    on_observe: AsyncOnObserveCallback | None = None,
) -> Callable[_P, Awaitable[str]]:
    """Async counterpart to `semcache_tool` for async agent tools."""
    validate_expiry_options(expire_in_seconds, expire_at)
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    async def _wrapped(*args: Any, **kwargs: Any) -> str:
        question = _bind_tool_question(sig, args, kwargs)
        if question is None:
            raw = await fn(*args, **kwargs)
            return raw.answer if isinstance(raw, ProducedAnswer) else raw
        res = await async_cached_qa(
            target,
            question=question,
            produce=lambda: fn(*args, **kwargs),
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            expire_in_seconds=expire_in_seconds,
            expire_at=expire_at,
            consistent=consistent,
            mode=mode,
            on_observe=on_observe,
        )
        return res.answer

    return cast(Callable[_P, Awaitable[str]], _wrapped)
