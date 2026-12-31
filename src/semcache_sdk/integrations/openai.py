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


class _SyncResponsesAPI(Protocol):
    def create(self, **kwargs: Any) -> Any: ...


class _AsyncResponsesAPI(Protocol):
    def create(self, **kwargs: Any) -> Awaitable[Any]: ...


class _SyncOpenAIResponsesClient(Protocol):
    @property
    def responses(self) -> _SyncResponsesAPI: ...


class _AsyncOpenAIResponsesClient(Protocol):
    @property
    def responses(self) -> _AsyncResponsesAPI: ...


class _SyncCompletionsAPI(Protocol):
    def create(self, **kwargs: Any) -> Any: ...


class _AsyncCompletionsAPI(Protocol):
    def create(self, **kwargs: Any) -> Awaitable[Any]: ...


class _SyncChatAPI(Protocol):
    @property
    def completions(self) -> _SyncCompletionsAPI: ...


class _AsyncChatAPI(Protocol):
    @property
    def completions(self) -> _AsyncCompletionsAPI: ...


class _SyncOpenAIChatClient(Protocol):
    @property
    def chat(self) -> _SyncChatAPI: ...


class _AsyncOpenAIChatClient(Protocol):
    @property
    def chat(self) -> _AsyncChatAPI: ...


def _reject_streaming(kwargs: dict[str, Any]) -> None:
    if kwargs.get("stream") is True:
        raise ValueError(
            "stream=True is not supported by cached_openai_* helpers; "
            "use non-streaming calls or bundle.get_or_set directly."
        )


_CACHEABLE_RESPONSE_ITEM_TYPES = frozenset({"message", "reasoning"})
_CACHEABLE_MESSAGE_PART_TYPES = frozenset({"output_text", "text"})


def _is_cacheable_response_item(item: Any) -> bool:
    item_type = getattr(item, "type", None)
    if item_type not in _CACHEABLE_RESPONSE_ITEM_TYPES:
        return False
    if item_type == "message":
        parts = getattr(item, "content", None)
        if parts:
            for part in parts:
                part_type = getattr(part, "type", None)
                if part_type is not None and part_type not in _CACHEABLE_MESSAGE_PART_TYPES:
                    return False
    return True


def _extract_responses_answer(
    resp: Any,
    *,
    expire_in_seconds: int | None,
    expire_at: datetime | str | None,
) -> ProducedAnswer:
    text = getattr(resp, "output_text", None)
    if not isinstance(text, str):
        text = ""
    status = getattr(resp, "status", None)
    output_items: Sequence[Any] = getattr(resp, "output", ()) or ()
    all_items_safe = all(_is_cacheable_response_item(item) for item in output_items)
    ok_status = status is None or status == "completed"
    is_cacheable = ok_status and all_items_safe and bool(text.strip())
    return ProducedAnswer(
        answer=text,
        cacheable=is_cacheable,
        expire_in_seconds=expire_in_seconds,
        expire_at=expire_at,
    )


def _extract_chat_answer(
    resp: Any,
    *,
    expire_in_seconds: int | None,
    expire_at: datetime | str | None,
) -> ProducedAnswer:
    choices: Sequence[Any] = getattr(resp, "choices", ()) or ()
    if not choices:
        return ProducedAnswer(answer="", cacheable=False)
    first = choices[0]
    finish_reason = getattr(first, "finish_reason", None)
    message = getattr(first, "message", None)
    tool_calls = getattr(message, "tool_calls", None)
    content = getattr(message, "content", None)
    text = content if isinstance(content, str) else ""
    ok_finish = finish_reason is None or finish_reason == "stop"
    is_cacheable = ok_finish and not tool_calls and bool(text.strip())
    return ProducedAnswer(
        answer=text,
        cacheable=is_cacheable,
        expire_in_seconds=expire_in_seconds,
        expire_at=expire_at,
    )


def cached_openai_response(
    target: CacheHandle | BundleHandle,
    openai_client: _SyncOpenAIResponsesClient,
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
    """Cache an OpenAI Responses API call (`client.responses.create(...)`) by bundle & version."""
    validate_expiry_options(expire_in_seconds, expire_at)
    _reject_streaming(create_kwargs)

    raw_holder: list[Any] = []

    def _produce() -> ProducedAnswer:
        resp = openai_client.responses.create(**create_kwargs)
        raw_holder.append(resp)
        return _extract_responses_answer(
            resp,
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


async def async_cached_openai_response(
    target: AsyncCacheHandle | AsyncBundleHandle,
    openai_client: _AsyncOpenAIResponsesClient,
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
    """Async counterpart to `cached_openai_response` for `AsyncOpenAI`."""
    validate_expiry_options(expire_in_seconds, expire_at)
    _reject_streaming(create_kwargs)
    raw_holder: list[Any] = []

    async def _produce() -> ProducedAnswer:
        resp = await openai_client.responses.create(**create_kwargs)
        raw_holder.append(resp)
        return _extract_responses_answer(
            resp,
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


def cached_openai_chat(
    target: CacheHandle | BundleHandle,
    openai_client: _SyncOpenAIChatClient,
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
    """Cache an OpenAI Chat Completions call (`client.chat.completions.create(...)`)."""
    validate_expiry_options(expire_in_seconds, expire_at)
    _reject_streaming(create_kwargs)
    raw_holder: list[Any] = []

    def _produce() -> ProducedAnswer:
        resp = openai_client.chat.completions.create(**create_kwargs)
        raw_holder.append(resp)
        return _extract_chat_answer(
            resp,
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


async def async_cached_openai_chat(
    target: AsyncCacheHandle | AsyncBundleHandle,
    openai_client: _AsyncOpenAIChatClient,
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
    """Async counterpart to `cached_openai_chat` for `AsyncOpenAI`."""
    validate_expiry_options(expire_in_seconds, expire_at)
    _reject_streaming(create_kwargs)
    raw_holder: list[Any] = []

    async def _produce() -> ProducedAnswer:
        resp = await openai_client.chat.completions.create(**create_kwargs)
        raw_holder.append(resp)
        return _extract_chat_answer(
            resp,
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
