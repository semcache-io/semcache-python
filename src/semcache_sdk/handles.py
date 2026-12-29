from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any

from semcache_sdk._http import normalize_cache_id
from semcache_sdk.crypto import Keyring
from semcache_sdk.models import (
    INHERIT,
    AsyncOnObserveCallback,
    BundleMetadataResponse,
    BundleSummaryRecord,
    BundleVersionRecord,
    BundleVersionsPage,
    CacheMode,
    DiffResult,
    DocumentManifestEntry,
    EntryProvenance,
    EntryRecord,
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


def _resolve_required_version(
    explicit: str | None,
    bound: str | None,
    *,
    param_name: str = "bundle_version",
) -> str:
    resolved = bound if explicit is None else explicit
    if resolved is None:
        raise ValueError(
            f"{param_name} is required when the bundle handle is not bound to a version"
        )
    return resolved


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
        bypass_golden_lock: bool = False,
    ) -> GetResult:
        return self._client.get(
            self._cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            question=question,
            k=k,
            consistent=consistent,
            bypass_golden_lock=bypass_golden_lock,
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
        provenance: EntryProvenance | Mapping[str, Any] | None = None,
        documents: Sequence[DocumentManifestEntry | Mapping[str, Any]] | None = None,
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
            provenance=provenance,
            documents=documents,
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
        bypass_golden_lock: bool = False,
        documents: Sequence[DocumentManifestEntry | Mapping[str, Any]] | None = None,
        stage_candidate_produce: Callable[[str, str | None], ProducedAnswer] | None = None,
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
            bypass_golden_lock=bypass_golden_lock,
            documents=documents,
            stage_candidate_produce=stage_candidate_produce,
        )

    def delete(
        self,
        bundle_id: str,
        question: str,
        *,
        bundle_version: str | None = None,
        if_revision: int | None = None,
    ) -> bool:
        return self._client.delete(
            self._cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            question=question,
            if_revision=if_revision,
        )

    def delete_version(self, bundle_id: str, bundle_version: str) -> bool:
        return self._client.delete_version(
            self._cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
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

    def upsert_bundle_metadata(
        self,
        bundle_id: str,
        *,
        title: str | None = None,
        description: str | None = None,
        tags: Sequence[str] | None = None,
        owner_team: str | None = None,
        bundle_version: str | None = None,
        version_label: str | None = None,
        change_note: str | None = None,
        documents: Sequence[DocumentManifestEntry | Mapping[str, Any]] | None = None,
    ) -> BundleMetadataResponse:
        return self._client.upsert_bundle_metadata(
            self._cache_id,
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

    def golden_lock(
        self,
        bundle_id: str,
        bundle_version: str,
        *,
        expected_version_hash: str | None = None,
        reason: str | None = None,
    ) -> GoldenLockRecord:
        return self._client.golden_lock(
            self._cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            expected_version_hash=expected_version_hash,
            reason=reason,
        )

    def golden_freeze(
        self,
        bundle_id: str,
        bundle_version: str,
        *,
        reason: str | None = None,
    ) -> GoldenFreezeResponse:
        return self._client.golden_freeze(
            self._cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            reason=reason,
        )

    def golden_unfreeze(
        self,
        bundle_id: str,
        bundle_version: str,
        *,
        reason: str | None = None,
    ) -> GoldenFreezeResponse:
        return self._client.golden_unfreeze(
            self._cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            reason=reason,
        )

    def golden_review(
        self,
        bundle_id: str,
        candidate_version: str,
        *,
        include_answers: bool = True,
        status_filter: Sequence[GoldenReviewStatus] | None = None,
        match: str | None = None,
        limit: int | None = 50,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> GoldenReviewResponse:
        return self._client.golden_review(
            self._cache_id,
            bundle_id=bundle_id,
            candidate_version=candidate_version,
            include_answers=include_answers,
            status_filter=status_filter,
            match=match,
            limit=limit,
            cursor=cursor,
            consistent=consistent,
            keyring=self._keyring,
        )

    def golden_copy_version(
        self,
        bundle_id: str,
        from_version: str,
        to_version: str,
        *,
        questions: Sequence[str] | None = None,
        overwrite: bool = False,
    ) -> GoldenCopyVersionResponse:
        return self._client.golden_copy_version(
            self._cache_id,
            bundle_id=bundle_id,
            from_version=from_version,
            to_version=to_version,
            questions=questions,
            overwrite=overwrite,
        )

    def golden_approve(
        self,
        bundle_id: str,
        bundle_version: str,
        *,
        expected_version_hash: str,
        expected_golden_version: str | None = None,
        expected_lock_revision: int | None = None,
        allow_missing_keys: bool = False,
        reason: str | None = None,
    ) -> GoldenApproveResponse:
        return self._client.golden_approve(
            self._cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            expected_version_hash=expected_version_hash,
            expected_golden_version=expected_golden_version,
            expected_lock_revision=expected_lock_revision,
            allow_missing_keys=allow_missing_keys,
            reason=reason,
        )

    def golden_unlock(
        self,
        bundle_id: str,
        *,
        expected_golden_version: str | None = None,
        expected_lock_revision: int | None = None,
        reason: str | None = None,
    ) -> GoldenLockRecord:
        return self._client.golden_unlock(
            self._cache_id,
            bundle_id=bundle_id,
            expected_golden_version=expected_golden_version,
            expected_lock_revision=expected_lock_revision,
            reason=reason,
        )

    def golden_status(
        self,
        bundle_id: str,
        *,
        consistent: bool = False,
    ) -> GoldenStatusResponse:
        return self._client.golden_status(
            self._cache_id,
            bundle_id=bundle_id,
            consistent=consistent,
        )

    def golden_list(
        self,
        *,
        match: str | None = None,
        pending_only: bool = False,
        limit: int | None = 50,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> GoldenListPage:
        return self._client.golden_list(
            self._cache_id,
            match=match,
            pending_only=pending_only,
            limit=limit,
            cursor=cursor,
            consistent=consistent,
        )

    def golden_history(
        self,
        bundle_id: str,
        *,
        limit: int | None = 50,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> GoldenHistoryPage:
        return self._client.golden_history(
            self._cache_id,
            bundle_id=bundle_id,
            limit=limit,
            cursor=cursor,
            consistent=consistent,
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
        bypass_golden_lock: bool = False,
    ) -> GetResult:
        return self._cache.get(
            self._bundle_id,
            question,
            bundle_version=self._bundle_version,
            k=k,
            consistent=consistent,
            bypass_golden_lock=bypass_golden_lock,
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
        provenance: EntryProvenance | Mapping[str, Any] | None = None,
        documents: Sequence[DocumentManifestEntry | Mapping[str, Any]] | None = None,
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
            provenance=provenance,
            documents=documents,
        )

    def get_or_set(
        self,
        question: str,
        produce: Callable[[], ProducedAnswer],
        *,
        consistent: bool = False,
        mode: CacheMode | None = None,
        on_observe: OnObserveCallback | None = None,
        bypass_golden_lock: bool = False,
        documents: Sequence[DocumentManifestEntry | Mapping[str, Any]] | None = None,
        stage_candidate_produce: Callable[[str, str | None], ProducedAnswer] | None = None,
    ) -> GetOrSetOutcome:
        return self._cache.get_or_set(
            self._bundle_id,
            question,
            produce,
            bundle_version=self._bundle_version,
            consistent=consistent,
            mode=mode,
            on_observe=on_observe,
            bypass_golden_lock=bypass_golden_lock,
            documents=documents,
            stage_candidate_produce=stage_candidate_produce,
        )

    def delete(self, question: str, *, if_revision: int | None = None) -> bool:
        return self._cache.delete(
            self._bundle_id,
            question,
            bundle_version=self._bundle_version,
            if_revision=if_revision,
        )

    def delete_version(self, bundle_version: str | None = None) -> bool:
        ver = _resolve_required_version(bundle_version, self._bundle_version)
        return self._cache.delete_version(self._bundle_id, ver)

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

    def upsert_bundle_metadata(
        self,
        *,
        title: str | None = None,
        description: str | None = None,
        tags: Sequence[str] | None = None,
        owner_team: str | None = None,
        bundle_version: str | None = None,
        version_label: str | None = None,
        change_note: str | None = None,
        documents: Sequence[DocumentManifestEntry | Mapping[str, Any]] | None = None,
    ) -> BundleMetadataResponse:
        return self._cache.upsert_bundle_metadata(
            self._bundle_id,
            title=title,
            description=description,
            tags=tags,
            owner_team=owner_team,
            bundle_version=self._bundle_version if bundle_version is None else bundle_version,
            version_label=version_label,
            change_note=change_note,
            documents=documents,
        )

    def golden_lock(
        self,
        bundle_version: str | None = None,
        *,
        expected_version_hash: str | None = None,
        reason: str | None = None,
    ) -> GoldenLockRecord:
        ver = _resolve_required_version(bundle_version, self._bundle_version)
        return self._cache.golden_lock(
            self._bundle_id,
            ver,
            expected_version_hash=expected_version_hash,
            reason=reason,
        )

    def golden_freeze(
        self,
        bundle_version: str | None = None,
        *,
        reason: str | None = None,
    ) -> GoldenFreezeResponse:
        ver = _resolve_required_version(bundle_version, self._bundle_version)
        return self._cache.golden_freeze(self._bundle_id, ver, reason=reason)

    def golden_unfreeze(
        self,
        bundle_version: str | None = None,
        *,
        reason: str | None = None,
    ) -> GoldenFreezeResponse:
        ver = _resolve_required_version(bundle_version, self._bundle_version)
        return self._cache.golden_unfreeze(self._bundle_id, ver, reason=reason)

    def golden_review(
        self,
        candidate_version: str | None = None,
        *,
        include_answers: bool = True,
        status_filter: Sequence[GoldenReviewStatus] | None = None,
        match: str | None = None,
        limit: int | None = 50,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> GoldenReviewResponse:
        ver = _resolve_required_version(
            candidate_version,
            self._bundle_version,
            param_name="candidate_version",
        )
        return self._cache.golden_review(
            self._bundle_id,
            ver,
            include_answers=include_answers,
            status_filter=status_filter,
            match=match,
            limit=limit,
            cursor=cursor,
            consistent=consistent,
        )

    def golden_copy_version(
        self,
        from_version: str,
        to_version: str | None = None,
        *,
        questions: Sequence[str] | None = None,
        overwrite: bool = False,
    ) -> GoldenCopyVersionResponse:
        target_ver = _resolve_required_version(
            to_version,
            self._bundle_version,
            param_name="to_version",
        )
        return self._cache.golden_copy_version(
            self._bundle_id,
            from_version,
            target_ver,
            questions=questions,
            overwrite=overwrite,
        )

    def golden_approve(
        self,
        bundle_version: str | None = None,
        *,
        expected_version_hash: str,
        expected_golden_version: str | None = None,
        expected_lock_revision: int | None = None,
        allow_missing_keys: bool = False,
        reason: str | None = None,
    ) -> GoldenApproveResponse:
        ver = _resolve_required_version(bundle_version, self._bundle_version)
        return self._cache.golden_approve(
            self._bundle_id,
            ver,
            expected_version_hash=expected_version_hash,
            expected_golden_version=expected_golden_version,
            expected_lock_revision=expected_lock_revision,
            allow_missing_keys=allow_missing_keys,
            reason=reason,
        )

    def golden_unlock(
        self,
        *,
        expected_golden_version: str | None = None,
        expected_lock_revision: int | None = None,
        reason: str | None = None,
    ) -> GoldenLockRecord:
        return self._cache.golden_unlock(
            self._bundle_id,
            expected_golden_version=expected_golden_version,
            expected_lock_revision=expected_lock_revision,
            reason=reason,
        )

    def golden_status(self, *, consistent: bool = False) -> GoldenStatusResponse:
        return self._cache.golden_status(self._bundle_id, consistent=consistent)

    def golden_history(
        self,
        *,
        limit: int | None = 50,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> GoldenHistoryPage:
        return self._cache.golden_history(
            self._bundle_id,
            limit=limit,
            cursor=cursor,
            consistent=consistent,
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
        bypass_golden_lock: bool = False,
    ) -> GetResult:
        return await self._client.get(
            self._cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            question=question,
            k=k,
            consistent=consistent,
            bypass_golden_lock=bypass_golden_lock,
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
        provenance: EntryProvenance | Mapping[str, Any] | None = None,
        documents: Sequence[DocumentManifestEntry | Mapping[str, Any]] | None = None,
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
            provenance=provenance,
            documents=documents,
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
        bypass_golden_lock: bool = False,
        documents: Sequence[DocumentManifestEntry | Mapping[str, Any]] | None = None,
        stage_candidate_produce: Callable[[str, str | None], Awaitable[ProducedAnswer]]
        | None = None,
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
            bypass_golden_lock=bypass_golden_lock,
            documents=documents,
            stage_candidate_produce=stage_candidate_produce,
        )

    async def delete(
        self,
        bundle_id: str,
        question: str,
        *,
        bundle_version: str | None = None,
        if_revision: int | None = None,
    ) -> bool:
        return await self._client.delete(
            self._cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            question=question,
            if_revision=if_revision,
        )

    async def delete_version(self, bundle_id: str, bundle_version: str) -> bool:
        return await self._client.delete_version(
            self._cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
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

    async def upsert_bundle_metadata(
        self,
        bundle_id: str,
        *,
        title: str | None = None,
        description: str | None = None,
        tags: Sequence[str] | None = None,
        owner_team: str | None = None,
        bundle_version: str | None = None,
        version_label: str | None = None,
        change_note: str | None = None,
        documents: Sequence[DocumentManifestEntry | Mapping[str, Any]] | None = None,
    ) -> BundleMetadataResponse:
        return await self._client.upsert_bundle_metadata(
            self._cache_id,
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

    async def golden_lock(
        self,
        bundle_id: str,
        bundle_version: str,
        *,
        expected_version_hash: str | None = None,
        reason: str | None = None,
    ) -> GoldenLockRecord:
        return await self._client.golden_lock(
            self._cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            expected_version_hash=expected_version_hash,
            reason=reason,
        )

    async def golden_freeze(
        self,
        bundle_id: str,
        bundle_version: str,
        *,
        reason: str | None = None,
    ) -> GoldenFreezeResponse:
        return await self._client.golden_freeze(
            self._cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            reason=reason,
        )

    async def golden_unfreeze(
        self,
        bundle_id: str,
        bundle_version: str,
        *,
        reason: str | None = None,
    ) -> GoldenFreezeResponse:
        return await self._client.golden_unfreeze(
            self._cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            reason=reason,
        )

    async def golden_review(
        self,
        bundle_id: str,
        candidate_version: str,
        *,
        include_answers: bool = True,
        status_filter: Sequence[GoldenReviewStatus] | None = None,
        match: str | None = None,
        limit: int | None = 50,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> GoldenReviewResponse:
        return await self._client.golden_review(
            self._cache_id,
            bundle_id=bundle_id,
            candidate_version=candidate_version,
            include_answers=include_answers,
            status_filter=status_filter,
            match=match,
            limit=limit,
            cursor=cursor,
            consistent=consistent,
            keyring=self._keyring,
        )

    async def golden_copy_version(
        self,
        bundle_id: str,
        from_version: str,
        to_version: str,
        *,
        questions: Sequence[str] | None = None,
        overwrite: bool = False,
    ) -> GoldenCopyVersionResponse:
        return await self._client.golden_copy_version(
            self._cache_id,
            bundle_id=bundle_id,
            from_version=from_version,
            to_version=to_version,
            questions=questions,
            overwrite=overwrite,
        )

    async def golden_approve(
        self,
        bundle_id: str,
        bundle_version: str,
        *,
        expected_version_hash: str,
        expected_golden_version: str | None = None,
        expected_lock_revision: int | None = None,
        allow_missing_keys: bool = False,
        reason: str | None = None,
    ) -> GoldenApproveResponse:
        return await self._client.golden_approve(
            self._cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            expected_version_hash=expected_version_hash,
            expected_golden_version=expected_golden_version,
            expected_lock_revision=expected_lock_revision,
            allow_missing_keys=allow_missing_keys,
            reason=reason,
        )

    async def golden_unlock(
        self,
        bundle_id: str,
        *,
        expected_golden_version: str | None = None,
        expected_lock_revision: int | None = None,
        reason: str | None = None,
    ) -> GoldenLockRecord:
        return await self._client.golden_unlock(
            self._cache_id,
            bundle_id=bundle_id,
            expected_golden_version=expected_golden_version,
            expected_lock_revision=expected_lock_revision,
            reason=reason,
        )

    async def golden_status(
        self,
        bundle_id: str,
        *,
        consistent: bool = False,
    ) -> GoldenStatusResponse:
        return await self._client.golden_status(
            self._cache_id,
            bundle_id=bundle_id,
            consistent=consistent,
        )

    async def golden_list(
        self,
        *,
        match: str | None = None,
        pending_only: bool = False,
        limit: int | None = 50,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> GoldenListPage:
        return await self._client.golden_list(
            self._cache_id,
            match=match,
            pending_only=pending_only,
            limit=limit,
            cursor=cursor,
            consistent=consistent,
        )

    async def golden_history(
        self,
        bundle_id: str,
        *,
        limit: int | None = 50,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> GoldenHistoryPage:
        return await self._client.golden_history(
            self._cache_id,
            bundle_id=bundle_id,
            limit=limit,
            cursor=cursor,
            consistent=consistent,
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
        bypass_golden_lock: bool = False,
    ) -> GetResult:
        return await self._cache.get(
            self._bundle_id,
            question,
            bundle_version=self._bundle_version,
            k=k,
            consistent=consistent,
            bypass_golden_lock=bypass_golden_lock,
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
        provenance: EntryProvenance | Mapping[str, Any] | None = None,
        documents: Sequence[DocumentManifestEntry | Mapping[str, Any]] | None = None,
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
            provenance=provenance,
            documents=documents,
        )

    async def get_or_set(
        self,
        question: str,
        produce: Callable[[], Awaitable[ProducedAnswer]],
        *,
        consistent: bool = False,
        mode: CacheMode | None = None,
        on_observe: AsyncOnObserveCallback | None = None,
        bypass_golden_lock: bool = False,
        documents: Sequence[DocumentManifestEntry | Mapping[str, Any]] | None = None,
        stage_candidate_produce: Callable[[str, str | None], Awaitable[ProducedAnswer]]
        | None = None,
    ) -> GetOrSetOutcome:
        return await self._cache.get_or_set(
            self._bundle_id,
            question,
            produce,
            bundle_version=self._bundle_version,
            consistent=consistent,
            mode=mode,
            on_observe=on_observe,
            bypass_golden_lock=bypass_golden_lock,
            documents=documents,
            stage_candidate_produce=stage_candidate_produce,
        )

    async def delete(self, question: str, *, if_revision: int | None = None) -> bool:
        return await self._cache.delete(
            self._bundle_id,
            question,
            bundle_version=self._bundle_version,
            if_revision=if_revision,
        )

    async def delete_version(self, bundle_version: str | None = None) -> bool:
        ver = _resolve_required_version(bundle_version, self._bundle_version)
        return await self._cache.delete_version(self._bundle_id, ver)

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

    async def upsert_bundle_metadata(
        self,
        *,
        title: str | None = None,
        description: str | None = None,
        tags: Sequence[str] | None = None,
        owner_team: str | None = None,
        bundle_version: str | None = None,
        version_label: str | None = None,
        change_note: str | None = None,
        documents: Sequence[DocumentManifestEntry | Mapping[str, Any]] | None = None,
    ) -> BundleMetadataResponse:
        return await self._cache.upsert_bundle_metadata(
            self._bundle_id,
            title=title,
            description=description,
            tags=tags,
            owner_team=owner_team,
            bundle_version=self._bundle_version if bundle_version is None else bundle_version,
            version_label=version_label,
            change_note=change_note,
            documents=documents,
        )

    async def golden_lock(
        self,
        bundle_version: str | None = None,
        *,
        expected_version_hash: str | None = None,
        reason: str | None = None,
    ) -> GoldenLockRecord:
        ver = _resolve_required_version(bundle_version, self._bundle_version)
        return await self._cache.golden_lock(
            self._bundle_id,
            ver,
            expected_version_hash=expected_version_hash,
            reason=reason,
        )

    async def golden_freeze(
        self,
        bundle_version: str | None = None,
        *,
        reason: str | None = None,
    ) -> GoldenFreezeResponse:
        ver = _resolve_required_version(bundle_version, self._bundle_version)
        return await self._cache.golden_freeze(self._bundle_id, ver, reason=reason)

    async def golden_unfreeze(
        self,
        bundle_version: str | None = None,
        *,
        reason: str | None = None,
    ) -> GoldenFreezeResponse:
        ver = _resolve_required_version(bundle_version, self._bundle_version)
        return await self._cache.golden_unfreeze(self._bundle_id, ver, reason=reason)

    async def golden_review(
        self,
        candidate_version: str | None = None,
        *,
        include_answers: bool = True,
        status_filter: Sequence[GoldenReviewStatus] | None = None,
        match: str | None = None,
        limit: int | None = 50,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> GoldenReviewResponse:
        ver = _resolve_required_version(
            candidate_version,
            self._bundle_version,
            param_name="candidate_version",
        )
        return await self._cache.golden_review(
            self._bundle_id,
            ver,
            include_answers=include_answers,
            status_filter=status_filter,
            match=match,
            limit=limit,
            cursor=cursor,
            consistent=consistent,
        )

    async def golden_copy_version(
        self,
        from_version: str,
        to_version: str | None = None,
        *,
        questions: Sequence[str] | None = None,
        overwrite: bool = False,
    ) -> GoldenCopyVersionResponse:
        target_ver = _resolve_required_version(
            to_version,
            self._bundle_version,
            param_name="to_version",
        )
        return await self._cache.golden_copy_version(
            self._bundle_id,
            from_version,
            target_ver,
            questions=questions,
            overwrite=overwrite,
        )

    async def golden_approve(
        self,
        bundle_version: str | None = None,
        *,
        expected_version_hash: str,
        expected_golden_version: str | None = None,
        expected_lock_revision: int | None = None,
        allow_missing_keys: bool = False,
        reason: str | None = None,
    ) -> GoldenApproveResponse:
        ver = _resolve_required_version(bundle_version, self._bundle_version)
        return await self._cache.golden_approve(
            self._bundle_id,
            ver,
            expected_version_hash=expected_version_hash,
            expected_golden_version=expected_golden_version,
            expected_lock_revision=expected_lock_revision,
            allow_missing_keys=allow_missing_keys,
            reason=reason,
        )

    async def golden_unlock(
        self,
        *,
        expected_golden_version: str | None = None,
        expected_lock_revision: int | None = None,
        reason: str | None = None,
    ) -> GoldenLockRecord:
        return await self._cache.golden_unlock(
            self._bundle_id,
            expected_golden_version=expected_golden_version,
            expected_lock_revision=expected_lock_revision,
            reason=reason,
        )

    async def golden_status(self, *, consistent: bool = False) -> GoldenStatusResponse:
        return await self._cache.golden_status(self._bundle_id, consistent=consistent)

    async def golden_history(
        self,
        *,
        limit: int | None = 50,
        cursor: str | None = None,
        consistent: bool = False,
    ) -> GoldenHistoryPage:
        return await self._cache.golden_history(
            self._bundle_id,
            limit=limit,
            cursor=cursor,
            consistent=consistent,
        )
