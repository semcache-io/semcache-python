from __future__ import annotations

from collections.abc import Awaitable, Sized
from dataclasses import dataclass, field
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
    outcome_to_cached_answer,
    resolve_async_bundle,
    resolve_sync_bundle,
)
from semcache_sdk.models import (
    AsyncOnObserveCallback,
    CacheMode,
    GetOrSetHit,
    OnObserveCallback,
    ProducedAnswer,
    validate_expiry_options,
)


class _SyncQueryEngine(Protocol):
    def query(self, str_or_query_bundle: Any) -> Any: ...


class _AsyncQueryEngine(Protocol):
    def aquery(self, str_or_query_bundle: Any) -> Awaitable[Any]: ...


def _extract_query_text(query_or_bundle: Any) -> str:
    if isinstance(query_or_bundle, str):
        return query_or_bundle
    query_str = getattr(query_or_bundle, "query_str", None)
    if isinstance(query_str, str):
        return query_str
    return str(query_or_bundle)


def _is_streaming_response(raw: Any) -> bool:
    return hasattr(raw, "response_gen") or hasattr(raw, "async_response_gen")


def _extract_response_text(resp: Any) -> tuple[str, bool]:
    """Return `(display_text, is_plain_text)` from a LlamaIndex response.

    Raises `ValueError` for streaming responses (`streaming=True`) so callers fail loudly
    rather than receiving empty strings, and preserves `str(val)` without caching for
    structured non-string responses such as `PydanticResponse`.
    """
    if _is_streaming_response(resp):
        raise ValueError(
            "SemcacheQueryEngine does not support streaming LlamaIndex responses "
            "(streaming=True); call the underlying query engine directly for streams."
        )
    if resp is None:
        return "", False
    if isinstance(resp, str):
        return resp, True
    if hasattr(resp, "response"):
        val = getattr(resp, "response", None)
        if isinstance(val, str):
            return val, True
        if val is not None:
            return str(val), False
        return "", False
    return str(resp), False


def _is_cacheable_llamaindex_response(
    raw: Any, text: str, *, is_plain_text: bool = True
) -> bool:
    """Skip non-string, blank, 'Empty Response', and zero-source LlamaIndex outputs."""
    if not is_plain_text:
        return False
    trimmed = text.strip()
    if not trimmed or trimmed == "Empty Response":
        return False
    source_nodes = getattr(raw, "source_nodes", None)
    return not (isinstance(source_nodes, Sized) and len(source_nodes) == 0)


def _empty_nodes() -> list[Any]:
    return []


def _empty_meta() -> dict[str, Any]:
    return {}


@dataclass(slots=True)
class CachedQueryResponse:
    """LlamaIndex-compatible query response carrying Semcache metadata."""

    response: str
    cached: CachedAnswer
    source_nodes: list[Any] = field(default_factory=_empty_nodes)
    metadata: dict[str, Any] = field(default_factory=_empty_meta)
    raw_response: Any = None

    def __str__(self) -> str:
        return self.response


class SemcacheQueryEngine:
    """Wrap any synchronous LlamaIndex `BaseQueryEngine` with versioned Semcache caching."""

    def __init__(
        self,
        query_engine: _SyncQueryEngine,
        target: CacheHandle | BundleHandle,
        *,
        bundle_id: str | None = None,
        bundle_version: str | None = None,
        expire_in_seconds: int | None = None,
        expire_at: datetime | str | None = None,
        consistent: bool = False,
        mode: CacheMode | None = None,
        on_observe: OnObserveCallback | None = None,
    ) -> None:
        validate_expiry_options(expire_in_seconds, expire_at)
        self._engine = query_engine
        self._bundle = resolve_sync_bundle(
            target,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
        )
        self._expire_in_seconds = expire_in_seconds
        self._expire_at = expire_at
        self._consistent = consistent
        self._mode: CacheMode | None = mode
        self._on_observe = on_observe

    @property
    def bundle(self) -> BundleHandle:
        return self._bundle

    def with_version(self, next_version: str) -> SemcacheQueryEngine:
        """Return a new query engine wrapper pinned to `next_version`."""
        return SemcacheQueryEngine(
            self._engine,
            self._bundle.version(next_version),
            expire_in_seconds=self._expire_in_seconds,
            expire_at=self._expire_at,
            consistent=self._consistent,
            mode=self._mode,
            on_observe=self._on_observe,
        )

    def query(
        self,
        str_or_query_bundle: Any,
        *,
        cacheable: bool = True,
        mode: CacheMode | None = None,
    ) -> CachedQueryResponse:
        question = _extract_query_text(str_or_query_bundle).strip()
        if not cacheable or not question:
            raw = self._engine.query(str_or_query_bundle)
            text, _is_plain = _extract_response_text(raw)
            return CachedQueryResponse(
                response=text,
                cached=CachedAnswer(answer=text, hit=False, degraded=False, stored=False),
                source_nodes=list(getattr(raw, "source_nodes", ()) or ()),
                metadata=dict(getattr(raw, "metadata", {}) or {}),
                raw_response=raw,
            )

        raw_holder: list[Any] = []

        def _produce() -> ProducedAnswer:
            raw = self._engine.query(str_or_query_bundle)
            raw_holder.append(raw)
            text, is_plain = _extract_response_text(raw)
            return ProducedAnswer(
                answer=text,
                cacheable=_is_cacheable_llamaindex_response(raw, text, is_plain_text=is_plain),
                expire_in_seconds=self._expire_in_seconds,
                expire_at=self._expire_at,
            )

        outcome = self._bundle.get_or_set(
            question,
            _produce,
            consistent=self._consistent,
            mode=self._mode if mode is None else mode,
            on_observe=self._on_observe,
        )
        cached = outcome_to_cached_answer(outcome)
        if isinstance(outcome, GetOrSetHit):
            return CachedQueryResponse(
                response=outcome.answer,
                cached=cached,
                metadata={
                    "semcache": {
                        "hit": True,
                        "matched_by": outcome.matched_by,
                        "probability": outcome.probability,
                        "etag": outcome.etag,
                    }
                },
            )

        raw = raw_holder[0] if raw_holder else None
        meta = dict(getattr(raw, "metadata", {}) or {}) if raw is not None else {}
        meta["semcache"] = {
            "hit": False,
            "stored": cached.stored,
            "degraded": cached.degraded,
        }
        return CachedQueryResponse(
            response=outcome.answer,
            cached=cached,
            source_nodes=list(getattr(raw, "source_nodes", ()) or ()) if raw is not None else [],
            metadata=meta,
            raw_response=raw,
        )


class AsyncSemcacheQueryEngine:
    """Wrap any asynchronous LlamaIndex `BaseQueryEngine` (`aquery`) with Semcache caching."""

    def __init__(
        self,
        query_engine: _AsyncQueryEngine,
        target: AsyncCacheHandle | AsyncBundleHandle,
        *,
        bundle_id: str | None = None,
        bundle_version: str | None = None,
        expire_in_seconds: int | None = None,
        expire_at: datetime | str | None = None,
        consistent: bool = False,
        mode: CacheMode | None = None,
        on_observe: AsyncOnObserveCallback | None = None,
    ) -> None:
        validate_expiry_options(expire_in_seconds, expire_at)
        self._engine = query_engine
        self._bundle = resolve_async_bundle(
            target,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
        )
        self._expire_in_seconds = expire_in_seconds
        self._expire_at = expire_at
        self._consistent = consistent
        self._mode: CacheMode | None = mode
        self._on_observe = on_observe

    @property
    def bundle(self) -> AsyncBundleHandle:
        return self._bundle

    def with_version(self, next_version: str) -> AsyncSemcacheQueryEngine:
        """Return a new async query engine wrapper pinned to `next_version`."""
        return AsyncSemcacheQueryEngine(
            self._engine,
            self._bundle.version(next_version),
            expire_in_seconds=self._expire_in_seconds,
            expire_at=self._expire_at,
            consistent=self._consistent,
            mode=self._mode,
            on_observe=self._on_observe,
        )

    async def aquery(
        self,
        str_or_query_bundle: Any,
        *,
        cacheable: bool = True,
        mode: CacheMode | None = None,
    ) -> CachedQueryResponse:
        question = _extract_query_text(str_or_query_bundle).strip()
        if not cacheable or not question:
            raw = await self._engine.aquery(str_or_query_bundle)
            text, _is_plain = _extract_response_text(raw)
            return CachedQueryResponse(
                response=text,
                cached=CachedAnswer(answer=text, hit=False, degraded=False, stored=False),
                source_nodes=list(getattr(raw, "source_nodes", ()) or ()),
                metadata=dict(getattr(raw, "metadata", {}) or {}),
                raw_response=raw,
            )

        raw_holder: list[Any] = []

        async def _produce() -> ProducedAnswer:
            raw = await self._engine.aquery(str_or_query_bundle)
            raw_holder.append(raw)
            text, is_plain = _extract_response_text(raw)
            return ProducedAnswer(
                answer=text,
                cacheable=_is_cacheable_llamaindex_response(raw, text, is_plain_text=is_plain),
                expire_in_seconds=self._expire_in_seconds,
                expire_at=self._expire_at,
            )

        outcome = await self._bundle.get_or_set(
            question,
            _produce,
            consistent=self._consistent,
            mode=self._mode if mode is None else mode,
            on_observe=self._on_observe,
        )
        cached = outcome_to_cached_answer(outcome)
        if isinstance(outcome, GetOrSetHit):
            return CachedQueryResponse(
                response=outcome.answer,
                cached=cached,
                metadata={
                    "semcache": {
                        "hit": True,
                        "matched_by": outcome.matched_by,
                        "probability": outcome.probability,
                        "etag": outcome.etag,
                    }
                },
            )

        raw = raw_holder[0] if raw_holder else None
        meta = dict(getattr(raw, "metadata", {}) or {}) if raw is not None else {}
        meta["semcache"] = {
            "hit": False,
            "stored": cached.stored,
            "degraded": cached.degraded,
        }
        return CachedQueryResponse(
            response=outcome.answer,
            cached=cached,
            source_nodes=list(getattr(raw, "source_nodes", ()) or ()) if raw is not None else [],
            metadata=meta,
            raw_response=raw,
        )
