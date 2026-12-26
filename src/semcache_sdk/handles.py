from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
from datetime import datetime
from typing import TYPE_CHECKING

from semcache_sdk._http import normalize_cache_id
from semcache_sdk.crypto import Keyring
from semcache_sdk.models import (
    INHERIT,
    AsyncOnObserveCallback,
    BundleSummaryRecord,
    BundleVersionRecord,
    BundleVersionsPage,
    CacheMode,
    DiffResult,
    EntryRecord,
    GetOrSetOutcome,
    GetResult,
    InheritType,
    ListBundlesPage,
    ListEntriesResult,
    OnObserveCallback,
    ProducedAnswer,
    SemcacheError,
    SetResult,
    resolve_expiry,
    validate_cache_mode,
    validate_positive_seconds,
)

if TYPE_CHECKING:
    from semcache_sdk.client import AsyncClient, Client


class CacheHandle:
    """Scoped synchronous handle bound to a single Semcache cache.

    Supports a per-cache client-side encryption keyring override and an optional
    default TTL applied to writes when neither `expire_in_seconds` nor `expire_at` is set.
    """

    __slots__ = (
        "_client",
        "_cache_id",
        "_keyring",
        "_default_expire_in_seconds",
        "_mode",
        "_on_observe",
    )

    def __init__(
        self,
        client: Client,
        cache_id: str | uuid.UUID,
        *,
        keyring: Keyring | None | InheritType = INHERIT,
        default_expire_in_seconds: int | None = None,
        mode: CacheMode = "active",
        on_observe: OnObserveCallback | None = None,
    ) -> None:
        validate_positive_seconds(default_expire_in_seconds, name="default_expire_in_seconds")
        self._client = client
        self._cache_id = normalize_cache_id(cache_id)
        self._keyring = client.keyring if isinstance(keyring, InheritType) else keyring
        self._default_expire_in_seconds = default_expire_in_seconds
        self._mode: CacheMode = validate_cache_mode(mode)
        self._on_observe = on_observe

    @property
    def cache_id(self) -> str:
        return self._cache_id

    @property
    def keyring(self) -> Keyring | None:
        return self._keyring

    @property
    def default_expire_in_seconds(self) -> int | None:
        return self._default_expire_in_seconds

    @property
    def mode(self) -> CacheMode:
        return self._mode

    @property
    def on_observe(self) -> OnObserveCallback | None:
        return self._on_observe

    def bundle(self, bundle_id: str, bundle_version: str | None = None) -> BundleHandle:
        """Return a scoped handle bound to `bundle_id` and an optional `bundle_version`."""
        return BundleHandle(self, bundle_id, bundle_version)

    def get(
        self,
        bundle_id: str,
        question: str,
        *,
        bundle_version: str | None = None,
        k: int | None = 1,
        consistent: bool = False,
    ) -> GetResult:
        return self._client.get(
            self._cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            question=question,
            k=k,
            consistent=consistent,
            keyring=self._keyring,
        )

    def set(
        self,
        bundle_id: str,
        question: str,
        answer: str,
        *,
        bundle_version: str | None = None,
        only_if_new: bool = False,
        if_match: str | None = None,
        if_revision: int | None = None,
        expire_in_seconds: int | None = None,
        expire_at: datetime | str | None = None,
    ) -> SetResult:
        eff_expire_in, eff_expire_at = resolve_expiry(
            expire_in_seconds,
            expire_at,
            self._default_expire_in_seconds,
        )
        return self._client.set(
            self._cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            question=question,
            answer=answer,
            only_if_new=only_if_new,
            if_match=if_match,
            if_revision=if_revision,
            expire_in_seconds=eff_expire_in,
            expire_at=eff_expire_at,
            keyring=self._keyring,
        )

    def get_or_set(
        self,
        bundle_id: str,
        question: str,
        produce: Callable[[], ProducedAnswer],
        *,
        bundle_version: str | None = None,
        consistent: bool = False,
        mode: CacheMode | None = None,
        on_observe: OnObserveCallback | None = None,
    ) -> GetOrSetOutcome:
        return self._client.get_or_set(
            self._cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            question=question,
            produce=produce,
            consistent=consistent,
            keyring=self._keyring,
            default_expire_in_seconds=self._default_expire_in_seconds,
            mode=self._mode if mode is None else mode,
            on_observe=self._on_observe if on_observe is None else on_observe,
        )

    def delete(
        self,
        bundle_id: str,
        question: str,
        *,
        bundle_version: str | None = None,
    ) -> bool:
        return self._client.delete(
            self._cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            question=question,
        )

    def delete_bundle(self, bundle_id: str) -> bool:
        return self._client.delete_bundle(self._cache_id, bundle_id=bundle_id)

    def delete_bundles(
        self,
        bundle_ids: Sequence[str],
        *,
        concurrency: int = 8,
    ) -> dict[str, bool | SemcacheError]:
        return self._client.delete_bundles(self._cache_id, bundle_ids, concurrency=concurrency)

    def diff(
        self,
        bundle_id: str,
        from_version: str,
        to_version: str,
        question: str,
    ) -> DiffResult:
        return self._client.diff(
            self._cache_id,
            bundle_id=bundle_id,
            from_version=from_version,
            to_version=to_version,
            question=question,
            keyring=self._keyring,
        )

    def list_entries(
        self,
        *,
        bundle_id: str | None = None,
        bundle_version: str | None = None,
        match: str | None = None,
        include_answers: bool = False,
        all_versions: bool = False,
        limit: int | None = 50,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> ListEntriesResult:
        return self._client.list_entries(
            self._cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            match=match,
            include_answers=include_answers,
            all_versions=all_versions,
            limit=limit,
            cursor=cursor,
            consistent=consistent,
            keyring=self._keyring,
        )

    def iter_entries(
        self,
        *,
        bundle_id: str | None = None,
        bundle_version: str | None = None,
        match: str | None = None,
        include_answers: bool = False,
        all_versions: bool = False,
        page_size: int | None = None,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> Iterator[EntryRecord]:
        return self._client.iter_entries(
            self._cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            match=match,
            include_answers=include_answers,
            all_versions=all_versions,
            page_size=page_size,
            cursor=cursor,
            consistent=consistent,
            keyring=self._keyring,
        )

    def list_bundles(
        self,
        *,
        match: str | None = None,
        limit: int | None = 50,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> ListBundlesPage:
        return self._client.list_bundles(
            self._cache_id,
            match=match,
            limit=limit,
            cursor=cursor,
            consistent=consistent,
        )

    def iter_bundles(
        self,
        *,
        match: str | None = None,
        page_size: int | None = None,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> Iterator[BundleSummaryRecord]:
        return self._client.iter_bundles(
            self._cache_id,
            match=match,
            page_size=page_size,
            cursor=cursor,
            consistent=consistent,
        )

    def bundle_versions(
        self,
        bundle_id: str,
        *,
        limit: int | None = 50,
        cursor: str | None = None,
    ) -> BundleVersionsPage:
        return self._client.bundle_versions(
            self._cache_id,
            bundle_id=bundle_id,
            limit=limit,
            cursor=cursor,
        )

    def iter_bundle_versions(
        self,
        bundle_id: str,
        *,
        page_size: int | None = None,
        cursor: str | None = None,
    ) -> Iterator[BundleVersionRecord]:
        return self._client.iter_bundle_versions(
            self._cache_id,
            bundle_id=bundle_id,
            page_size=page_size,
            cursor=cursor,
        )


class BundleHandle:
    """Scoped synchronous handle bound to one `(cache_id, bundle_id, bundle_version)`."""

    __slots__ = ("_cache", "_bundle_id", "_bundle_version")

    def __init__(
        self,
        cache: CacheHandle,
        bundle_id: str,
        bundle_version: str | None = None,
    ) -> None:
        self._cache = cache
        self._bundle_id = bundle_id
        self._bundle_version = bundle_version

    @property
    def cache_id(self) -> str:
        return self._cache.cache_id

    @property
    def cache_handle(self) -> CacheHandle:
        return self._cache

    @property
    def mode(self) -> CacheMode:
        return self._cache.mode

    @property
    def bundle_id(self) -> str:
        return self._bundle_id

    @property
    def bundle_version(self) -> str | None:
        return self._bundle_version

    def version(self, next_version: str) -> BundleHandle:
        """Return a new handle bound to the same bundle at `next_version`."""
        return BundleHandle(self._cache, self._bundle_id, next_version)

    def get(
        self,
        question: str,
        *,
        k: int | None = 1,
        consistent: bool = False,
    ) -> GetResult:
        return self._cache.get(
            self._bundle_id,
            question,
            bundle_version=self._bundle_version,
            k=k,
            consistent=consistent,
        )

    def set(
        self,
        question: str,
        answer: str,
        *,
        only_if_new: bool = False,
        if_match: str | None = None,
        if_revision: int | None = None,
        expire_in_seconds: int | None = None,
        expire_at: datetime | str | None = None,
    ) -> SetResult:
        return self._cache.set(
            self._bundle_id,
            question,
            answer,
            bundle_version=self._bundle_version,
            only_if_new=only_if_new,
            if_match=if_match,
            if_revision=if_revision,
            expire_in_seconds=expire_in_seconds,
            expire_at=expire_at,
        )

    def get_or_set(
        self,
        question: str,
        produce: Callable[[], ProducedAnswer],
        *,
        consistent: bool = False,
        mode: CacheMode | None = None,
        on_observe: OnObserveCallback | None = None,
    ) -> GetOrSetOutcome:
        return self._cache.get_or_set(
            self._bundle_id,
            question,
            produce,
            bundle_version=self._bundle_version,
            consistent=consistent,
            mode=mode,
            on_observe=on_observe,
        )

    def delete(self, question: str) -> bool:
        return self._cache.delete(
            self._bundle_id,
            question,
            bundle_version=self._bundle_version,
        )

    def delete_all(self) -> bool:
        """Delete all entries across every version of this bundle."""
        return self._cache.delete_bundle(self._bundle_id)

    def diff(
        self,
        from_version: str,
        to_version: str,
        question: str,
    ) -> DiffResult:
        return self._cache.diff(
            self._bundle_id,
            from_version,
            to_version,
            question,
        )

    def list_entries(
        self,
        *,
        match: str | None = None,
        include_answers: bool = False,
        all_versions: bool = False,
        limit: int | None = 50,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> ListEntriesResult:
        return self._cache.list_entries(
            bundle_id=self._bundle_id,
            bundle_version=None if all_versions else self._bundle_version,
            match=match,
            include_answers=include_answers,
            all_versions=all_versions,
            limit=limit,
            cursor=cursor,
            consistent=consistent,
        )

    def iter_entries(
        self,
        *,
        match: str | None = None,
        include_answers: bool = False,
        all_versions: bool = False,
        page_size: int | None = None,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> Iterator[EntryRecord]:
        return self._cache.iter_entries(
            bundle_id=self._bundle_id,
            bundle_version=None if all_versions else self._bundle_version,
            match=match,
            include_answers=include_answers,
            all_versions=all_versions,
            page_size=page_size,
            cursor=cursor,
            consistent=consistent,
        )

    def versions(
        self,
        *,
        limit: int | None = 50,
        cursor: str | None = None,
    ) -> BundleVersionsPage:
        return self._cache.bundle_versions(self._bundle_id, limit=limit, cursor=cursor)

    def iter_versions(
        self,
        *,
        page_size: int | None = None,
        cursor: str | None = None,
    ) -> Iterator[BundleVersionRecord]:
        return self._cache.iter_bundle_versions(
            self._bundle_id,
            page_size=page_size,
            cursor=cursor,
        )


class AsyncCacheHandle:
    """Scoped asynchronous handle bound to a single Semcache cache.

    Supports a per-cache client-side encryption keyring override and an optional
    default TTL applied to writes when neither `expire_in_seconds` nor `expire_at` is set.
    """

    __slots__ = (
        "_client",
        "_cache_id",
        "_keyring",
        "_default_expire_in_seconds",
        "_mode",
        "_on_observe",
    )

    def __init__(
        self,
        client: AsyncClient,
        cache_id: str | uuid.UUID,
        *,
        keyring: Keyring | None | InheritType = INHERIT,
        default_expire_in_seconds: int | None = None,
        mode: CacheMode = "active",
        on_observe: AsyncOnObserveCallback | None = None,
    ) -> None:
        validate_positive_seconds(default_expire_in_seconds, name="default_expire_in_seconds")
        self._client = client
        self._cache_id = normalize_cache_id(cache_id)
        self._keyring = client.keyring if isinstance(keyring, InheritType) else keyring
        self._default_expire_in_seconds = default_expire_in_seconds
        self._mode: CacheMode = validate_cache_mode(mode)
        self._on_observe = on_observe

    @property
    def cache_id(self) -> str:
        return self._cache_id

    @property
    def keyring(self) -> Keyring | None:
        return self._keyring

    @property
    def default_expire_in_seconds(self) -> int | None:
        return self._default_expire_in_seconds

    @property
    def mode(self) -> CacheMode:
        return self._mode

    @property
    def on_observe(self) -> AsyncOnObserveCallback | None:
        return self._on_observe

    def bundle(self, bundle_id: str, bundle_version: str | None = None) -> AsyncBundleHandle:
        """Return a scoped async handle bound to `bundle_id` and an optional `bundle_version`."""
        return AsyncBundleHandle(self, bundle_id, bundle_version)

    async def get(
        self,
        bundle_id: str,
        question: str,
        *,
        bundle_version: str | None = None,
        k: int | None = 1,
        consistent: bool = False,
    ) -> GetResult:
        return await self._client.get(
            self._cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            question=question,
            k=k,
            consistent=consistent,
            keyring=self._keyring,
        )

    async def set(
        self,
        bundle_id: str,
        question: str,
        answer: str,
        *,
        bundle_version: str | None = None,
        only_if_new: bool = False,
        if_match: str | None = None,
        if_revision: int | None = None,
        expire_in_seconds: int | None = None,
        expire_at: datetime | str | None = None,
    ) -> SetResult:
        eff_expire_in, eff_expire_at = resolve_expiry(
            expire_in_seconds,
            expire_at,
            self._default_expire_in_seconds,
        )
        return await self._client.set(
            self._cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            question=question,
            answer=answer,
            only_if_new=only_if_new,
            if_match=if_match,
            if_revision=if_revision,
            expire_in_seconds=eff_expire_in,
            expire_at=eff_expire_at,
            keyring=self._keyring,
        )

    async def get_or_set(
        self,
        bundle_id: str,
        question: str,
        produce: Callable[[], Awaitable[ProducedAnswer]],
        *,
        bundle_version: str | None = None,
        consistent: bool = False,
        mode: CacheMode | None = None,
        on_observe: AsyncOnObserveCallback | None = None,
    ) -> GetOrSetOutcome:
        return await self._client.get_or_set(
            self._cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            question=question,
            produce=produce,
            consistent=consistent,
            keyring=self._keyring,
            default_expire_in_seconds=self._default_expire_in_seconds,
            mode=self._mode if mode is None else mode,
            on_observe=self._on_observe if on_observe is None else on_observe,
        )

    async def delete(
        self,
        bundle_id: str,
        question: str,
        *,
        bundle_version: str | None = None,
    ) -> bool:
        return await self._client.delete(
            self._cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            question=question,
        )

    async def delete_bundle(self, bundle_id: str) -> bool:
        return await self._client.delete_bundle(self._cache_id, bundle_id=bundle_id)

    async def delete_bundles(
        self,
        bundle_ids: Sequence[str],
        *,
        concurrency: int = 8,
    ) -> dict[str, bool | SemcacheError]:
        return await self._client.delete_bundles(
            self._cache_id,
            bundle_ids,
            concurrency=concurrency,
        )

    async def diff(
        self,
        bundle_id: str,
        from_version: str,
        to_version: str,
        question: str,
    ) -> DiffResult:
        return await self._client.diff(
            self._cache_id,
            bundle_id=bundle_id,
            from_version=from_version,
            to_version=to_version,
            question=question,
            keyring=self._keyring,
        )

    async def list_entries(
        self,
        *,
        bundle_id: str | None = None,
        bundle_version: str | None = None,
        match: str | None = None,
        include_answers: bool = False,
        all_versions: bool = False,
        limit: int | None = 50,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> ListEntriesResult:
        return await self._client.list_entries(
            self._cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            match=match,
            include_answers=include_answers,
            all_versions=all_versions,
            limit=limit,
            cursor=cursor,
            consistent=consistent,
            keyring=self._keyring,
        )

    def iter_entries(
        self,
        *,
        bundle_id: str | None = None,
        bundle_version: str | None = None,
        match: str | None = None,
        include_answers: bool = False,
        all_versions: bool = False,
        page_size: int | None = None,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> AsyncIterator[EntryRecord]:
        return self._client.iter_entries(
            self._cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            match=match,
            include_answers=include_answers,
            all_versions=all_versions,
            page_size=page_size,
            cursor=cursor,
            consistent=consistent,
            keyring=self._keyring,
        )

    async def list_bundles(
        self,
        *,
        match: str | None = None,
        limit: int | None = 50,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> ListBundlesPage:
        return await self._client.list_bundles(
            self._cache_id,
            match=match,
            limit=limit,
            cursor=cursor,
            consistent=consistent,
        )

    def iter_bundles(
        self,
        *,
        match: str | None = None,
        page_size: int | None = None,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> AsyncIterator[BundleSummaryRecord]:
        return self._client.iter_bundles(
            self._cache_id,
            match=match,
            page_size=page_size,
            cursor=cursor,
            consistent=consistent,
        )

    async def bundle_versions(
        self,
        bundle_id: str,
        *,
        limit: int | None = 50,
        cursor: str | None = None,
    ) -> BundleVersionsPage:
        return await self._client.bundle_versions(
            self._cache_id,
            bundle_id=bundle_id,
            limit=limit,
            cursor=cursor,
        )

    def iter_bundle_versions(
        self,
        bundle_id: str,
        *,
        page_size: int | None = None,
        cursor: str | None = None,
    ) -> AsyncIterator[BundleVersionRecord]:
        return self._client.iter_bundle_versions(
            self._cache_id,
            bundle_id=bundle_id,
            page_size=page_size,
            cursor=cursor,
        )


class AsyncBundleHandle:
    """Scoped asynchronous handle bound to one `(cache_id, bundle_id, bundle_version)`."""

    __slots__ = ("_cache", "_bundle_id", "_bundle_version")

    def __init__(
        self,
        cache: AsyncCacheHandle,
        bundle_id: str,
        bundle_version: str | None = None,
    ) -> None:
        self._cache = cache
        self._bundle_id = bundle_id
        self._bundle_version = bundle_version

    @property
    def cache_id(self) -> str:
        return self._cache.cache_id

    @property
    def cache_handle(self) -> AsyncCacheHandle:
        return self._cache

    @property
    def mode(self) -> CacheMode:
        return self._cache.mode

    @property
    def bundle_id(self) -> str:
        return self._bundle_id

    @property
    def bundle_version(self) -> str | None:
        return self._bundle_version

    def version(self, next_version: str) -> AsyncBundleHandle:
        """Return a new async handle bound to the same bundle at `next_version`."""
        return AsyncBundleHandle(self._cache, self._bundle_id, next_version)

    async def get(
        self,
        question: str,
        *,
        k: int | None = 1,
        consistent: bool = False,
    ) -> GetResult:
        return await self._cache.get(
            self._bundle_id,
            question,
            bundle_version=self._bundle_version,
            k=k,
            consistent=consistent,
        )

    async def set(
        self,
        question: str,
        answer: str,
        *,
        only_if_new: bool = False,
        if_match: str | None = None,
        if_revision: int | None = None,
        expire_in_seconds: int | None = None,
        expire_at: datetime | str | None = None,
    ) -> SetResult:
        return await self._cache.set(
            self._bundle_id,
            question,
            answer,
            bundle_version=self._bundle_version,
            only_if_new=only_if_new,
            if_match=if_match,
            if_revision=if_revision,
            expire_in_seconds=expire_in_seconds,
            expire_at=expire_at,
        )

    async def get_or_set(
        self,
        question: str,
        produce: Callable[[], Awaitable[ProducedAnswer]],
        *,
        consistent: bool = False,
        mode: CacheMode | None = None,
        on_observe: AsyncOnObserveCallback | None = None,
    ) -> GetOrSetOutcome:
        return await self._cache.get_or_set(
            self._bundle_id,
            question,
            produce,
            bundle_version=self._bundle_version,
            consistent=consistent,
            mode=mode,
            on_observe=on_observe,
        )

    async def delete(self, question: str) -> bool:
        return await self._cache.delete(
            self._bundle_id,
            question,
            bundle_version=self._bundle_version,
        )

    async def delete_all(self) -> bool:
        """Delete all entries across every version of this bundle."""
        return await self._cache.delete_bundle(self._bundle_id)

    async def diff(
        self,
        from_version: str,
        to_version: str,
        question: str,
    ) -> DiffResult:
        return await self._cache.diff(
            self._bundle_id,
            from_version,
            to_version,
            question,
        )

    async def list_entries(
        self,
        *,
        match: str | None = None,
        include_answers: bool = False,
        all_versions: bool = False,
        limit: int | None = 50,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> ListEntriesResult:
        return await self._cache.list_entries(
            bundle_id=self._bundle_id,
            bundle_version=None if all_versions else self._bundle_version,
            match=match,
            include_answers=include_answers,
            all_versions=all_versions,
            limit=limit,
            cursor=cursor,
            consistent=consistent,
        )

    def iter_entries(
        self,
        *,
        match: str | None = None,
        include_answers: bool = False,
        all_versions: bool = False,
        page_size: int | None = None,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> AsyncIterator[EntryRecord]:
        return self._cache.iter_entries(
            bundle_id=self._bundle_id,
            bundle_version=None if all_versions else self._bundle_version,
            match=match,
            include_answers=include_answers,
            all_versions=all_versions,
            page_size=page_size,
            cursor=cursor,
            consistent=consistent,
        )

    async def versions(
        self,
        *,
        limit: int | None = 50,
        cursor: str | None = None,
    ) -> BundleVersionsPage:
        return await self._cache.bundle_versions(self._bundle_id, limit=limit, cursor=cursor)

    def iter_versions(
        self,
        *,
        page_size: int | None = None,
        cursor: str | None = None,
    ) -> AsyncIterator[BundleVersionRecord]:
        return self._cache.iter_bundle_versions(
            self._bundle_id,
            page_size=page_size,
            cursor=cursor,
        )
