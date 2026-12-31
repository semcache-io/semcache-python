from __future__ import annotations

from collections.abc import Awaitable, Sequence
from dataclasses import replace
from datetime import datetime
from typing import Any, Protocol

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
)
from semcache_sdk.models import (
    AsyncOnObserveCallback,
    CacheMode,
    OnObserveCallback,
    ProducedAnswer,
    validate_expiry_options,
)

_CACHEABLE_STOP_REASONS = frozenset({"end_turn", "stop_sequence"})
_IGNORED_THINKING_BLOCK_TYPES = frozenset({"thinking", "redacted_thinking"})


class _SyncMessagesAPI(Protocol):
    def create(self, **kwargs: Any) -> Any: ...


class _AsyncMessagesAPI(Protocol):
    def create(self, **kwargs: Any) -> Awaitable[Any]: ...


class _SyncAnthropicClient(Protocol):
    @property
    def messages(self) -> _SyncMessagesAPI: ...


class _AsyncAnthropicClient(Protocol):
    @property
    def messages(self) -> _AsyncMessagesAPI: ...


def _extract_anthropic_answer(
    message: Any,
    *,
    expire_in_seconds: int | None,
    expire_at: datetime | str | None,
) -> ProducedAnswer:
    blocks: Sequence[Any] = getattr(message, "content", ()) or ()
    stop_reason = getattr(message, "stop_reason", None)
    text_parts: list[str] = []
    has_non_text = False
    for block in blocks:
        block_type = getattr(block, "type", None)
        if block_type == "text":
            block_text = getattr(block, "text", None)
            if isinstance(block_text, str):
                text_parts.append(block_text)
        elif block_type in _IGNORED_THINKING_BLOCK_TYPES:
            continue
        elif block_type is not None:
            has_non_text = True
    combined = "".join(text_parts)
    ok_stop = stop_reason is None or stop_reason in _CACHEABLE_STOP_REASONS
    is_cacheable = ok_stop and not has_non_text and bool(combined.strip())
    return ProducedAnswer(
        answer=combined,
        cacheable=is_cacheable,
        expire_in_seconds=expire_in_seconds,
        expire_at=expire_at,
    )


def cached_anthropic_message(
    target: CacheHandle | BundleHandle,
    anthropic_client: _SyncAnthropicClient,
    *,
    question: str,
    bundle_id: str | None = None,
    bundle_version: str | None = None,
    cacheable: bool = True,
    expire_in_seconds: int | None = None,
    expire_at: datetime | str | None = None,
    consistent: bool = False,
    mode: CacheMode | None = None,
    on_observe: OnObserveCallback | None = None,
    **create_kwargs: Any,
) -> CachedAnswer:
    """Cache an Anthropic Messages API call (`client.messages.create(...)`) by bundle & version."""
    validate_expiry_options(expire_in_seconds, expire_at)
    if create_kwargs.get("stream") is True:
        raise ValueError(
            "stream=True is not supported by cached_anthropic_message; "
            "use non-streaming calls or bundle.get_or_set directly."
        )

    raw_holder: list[Any] = []

    def _produce() -> ProducedAnswer:
        msg = anthropic_client.messages.create(**create_kwargs)
        raw_holder.append(msg)
        return _extract_anthropic_answer(
            msg,
            expire_in_seconds=expire_in_seconds,
            expire_at=expire_at,
        )

    res = cached_qa(
        target,
        question=question,
        produce=_produce,
        bundle_id=bundle_id,
        bundle_version=bundle_version,
        cacheable=cacheable,
        consistent=consistent,
        mode=mode,
        on_observe=on_observe,
    )
    return replace(res, raw_response=raw_holder[0]) if raw_holder else res


async def async_cached_anthropic_message(
    target: AsyncCacheHandle | AsyncBundleHandle,
    anthropic_client: _AsyncAnthropicClient,
    *,
    question: str,
    bundle_id: str | None = None,
    bundle_version: str | None = None,
    cacheable: bool = True,
    expire_in_seconds: int | None = None,
    expire_at: datetime | str | None = None,
    consistent: bool = False,
    mode: CacheMode | None = None,
    on_observe: AsyncOnObserveCallback | None = None,
    **create_kwargs: Any,
) -> CachedAnswer:
    """Async counterpart to `cached_anthropic_message` for `AsyncAnthropic`."""
    validate_expiry_options(expire_in_seconds, expire_at)
    if create_kwargs.get("stream") is True:
        raise ValueError(
            "stream=True is not supported by async_cached_anthropic_message; "
            "use non-streaming calls or bundle.get_or_set directly."
        )
    raw_holder: list[Any] = []

    async def _produce() -> ProducedAnswer:
        msg = await anthropic_client.messages.create(**create_kwargs)
        raw_holder.append(msg)
        return _extract_anthropic_answer(
            msg,
            expire_in_seconds=expire_in_seconds,
            expire_at=expire_at,
        )

    res = await async_cached_qa(
        target,
        question=question,
        produce=_produce,
        bundle_id=bundle_id,
        bundle_version=bundle_version,
        cacheable=cacheable,
        consistent=consistent,
        mode=mode,
        on_observe=on_observe,
    )
    return replace(res, raw_response=raw_holder[0]) if raw_holder else res
