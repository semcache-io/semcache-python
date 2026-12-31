from __future__ import annotations

import unicodedata
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

DEFAULT_BUNDLE_VERSION = "default"
DEFAULT_ENDPOINT = "https://api.semcache.io"
MAX_QUESTION_CHARS = 4096


class InheritType:
    """Sentinel indicating a parameter inherits the parent client's setting."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "<INHERIT>"


INHERIT = InheritType()


def sanitize_question(raw: str) -> str:
    """Remove invisible Unicode control characters (category Cc) while keeping \\n, \\r, and \\t."""
    if not any(unicodedata.category(ch) == "Cc" and ch not in ("\n", "\r", "\t") for ch in raw):
        return raw
    return "".join(
        ch for ch in raw if unicodedata.category(ch) != "Cc" or ch in ("\n", "\r", "\t")
    )


CacheMode = Literal["active", "observe"]
MatchedBy = Literal["exact_text", "meaning"]
NoCandidatesReason = Literal["no_entries", "no_match", "unavailable"]
TrustStatus = Literal["auto_cached", "human_verified", "human_edited"]
GoldenLockAction = Literal[
    "locked",
    "frozen",
    "unfrozen",
    "approved",
    "rolled_back",
    "unlocked",
]
GoldenReviewStatus = Literal[
    "unchanged",
    "changed",
    "missing_in_candidate",
    "added_in_candidate",
]
TextDiffOp = Literal["equal", "delete", "insert"]
TextDiffGranularity = Literal["word", "line", "summary_only"]
DocumentDiffStatus = Literal["modified", "added", "removed", "unchanged"]

_RETRYABLE_KINDS = frozenset({"unavailable", "rate_limited"})
_DEGRADABLE_KINDS = frozenset({"unavailable", "rate_limited", "deadline_exceeded", "internal"})


def validate_cache_mode(mode: CacheMode) -> CacheMode:
    if mode not in ("active", "observe"):
        raise ValueError("mode must be 'active' or 'observe'")
    return mode


def validate_positive_seconds(value: int | None, *, name: str) -> None:
    if value is None:
        return
    raw: Any = value
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise ValueError(f"{name} must be a positive integer")


def validate_expiry_options(
    expire_in_seconds: int | None,
    expire_at: datetime | str | None,
) -> None:
    if expire_in_seconds is not None and expire_at is not None:
        raise ValueError("specify either 'expire_in_seconds' or 'expire_at', not both")
    validate_positive_seconds(expire_in_seconds, name="expire_in_seconds")
    if isinstance(expire_at, datetime) and (
        expire_at.tzinfo is None or expire_at.utcoffset() is None
    ):
        raise ValueError(
            "expire_at datetime must be timezone-aware (e.g. datetime(..., tzinfo=UTC))"
        )


def resolve_expiry(
    expire_in_seconds: int | None,
    expire_at: datetime | str | None,
    default_expire_in_seconds: int | None,
) -> tuple[int | None, datetime | str | None]:
    validate_expiry_options(expire_in_seconds, expire_at)
    validate_positive_seconds(default_expire_in_seconds, name="default_expire_in_seconds")
    if expire_in_seconds is None and expire_at is None:
        return default_expire_in_seconds, None
    return expire_in_seconds, expire_at


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 3
    initial_backoff: float = 0.1
    max_backoff: float = 1.0

    def validate(self) -> None:
        if isinstance(self.max_attempts, bool) or self.max_attempts < 1:
            raise ValueError("retry.max_attempts must be >= 1")
        if self.initial_backoff < 0:
            raise ValueError("retry.initial_backoff must be >= 0")
        if self.max_backoff < self.initial_backoff:
            raise ValueError("retry.max_backoff must be >= initial_backoff")


@dataclass(frozen=True, slots=True)
class RegionInfo:
    id: str
    label: str
    short_label: str
    endpoint: str
    accepts_new_caches: bool


@dataclass(frozen=True, slots=True)
class RegionsResult:
    global_endpoint: str
    regions: tuple[RegionInfo, ...]


@dataclass(frozen=True, slots=True)
class SourceCitation:
    doc: str
    section: str | None = None
    page: str | None = None


@dataclass(frozen=True, slots=True)
class EntryProvenance:
    agent: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    citations: tuple[SourceCitation, ...] = ()
    trace_id: str | None = None
    custom: Any | None = None


@dataclass(frozen=True, slots=True)
class DocumentManifestEntry:
    filename: str
    hash: str
    size_bytes: int
    doc_id: str | None = None
    title: str | None = None
    description: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    mime_type: str | None = None
    source_url: str | None = None


@dataclass(frozen=True, slots=True)
class GoldenLockMeta:
    golden_version: str
    bypassed: bool


@dataclass(frozen=True, slots=True)
class StageCandidateHint:
    bundle_version: str
    canonical_question: str
    needed: bool


@dataclass(frozen=True, slots=True)
class Candidate:
    question: str
    answer: str
    etag: str
    probability: float
    matched_by: MatchedBy
    revision: int = 1
    trust_status: TrustStatus = "auto_cached"
    provenance: EntryProvenance | None = None


@dataclass(frozen=True, slots=True)
class GetResult:
    cache_id: str
    encrypted: bool
    candidates: tuple[Candidate, ...]
    reason: NoCandidatesReason | None = None
    served_bundle_version: str = DEFAULT_BUNDLE_VERSION
    served_bundle_id: str | None = None
    golden_lock: GoldenLockMeta | None = None
    stage_candidate: StageCandidateHint | None = None
    undecryptable_count: int = 0


@dataclass(frozen=True, slots=True)
class SetResult:
    cache_id: str
    stored: bool
    etag: str | None = None
    revision: int | None = None
    bundle_version: str | None = None


@dataclass(frozen=True, slots=True)
class BundleVersionRecord:
    bundle_version: str
    first_seen_at: str
    previous_version: str | None = None
    version_label: str | None = None
    change_note: str | None = None
    frozen_for_review: bool = False
    is_golden: bool = False
    entry_count: int = 0
    version_hash: str | None = None
    documents: tuple[DocumentManifestEntry, ...] = ()


@dataclass(frozen=True, slots=True)
class BundleVersionsPage:
    items: tuple[BundleVersionRecord, ...]
    next_cursor: str | None = None


@dataclass(frozen=True, slots=True)
class EntryRecord:
    id: str
    bundle_id: str
    bundle_version: str
    question: str
    answer_bytes: int
    etag: str
    created_at: str
    updated_at: str
    answer: str | None = None
    expires_at: str | None = None
    revision: int = 1
    trust_status: TrustStatus = "auto_cached"
    verified_at: str | None = None
    verified_by: str | None = None
    verification_reason: str | None = None
    provenance: EntryProvenance | None = None
    hits_30d: int = 0
    pending_v2_update: bool = False


@dataclass(frozen=True, slots=True)
class ListEntriesResult:
    cache_id: str
    encrypted: bool
    items: tuple[EntryRecord, ...]
    next_cursor: str | None = None
    undecryptable_count: int = 0


@dataclass(frozen=True, slots=True)
class BundleSummaryRecord:
    bundle_id: str
    created_at: str
    version_count: int
    entry_count: int
    title: str | None = None
    description: str | None = None
    owner_team: str | None = None
    tags: tuple[str, ...] = ()
    golden_version: str | None = None
    pending_version_count: int = 0
    verified_entry_count: int = 0
    documents: tuple[DocumentManifestEntry, ...] = ()
    metadata_revision: str = ""


@dataclass(frozen=True, slots=True)
class ListBundlesPage:
    items: tuple[BundleSummaryRecord, ...]
    next_cursor: str | None = None


@dataclass(frozen=True, slots=True)
class DiffSide:
    bundle_version: str
    candidate: Candidate | None
    answer_digest: str | None = None
    reason: NoCandidatesReason | None = None


@dataclass(frozen=True, slots=True)
class DiffResult:
    cache_id: str
    encrypted: bool
    question: str
    from_side: DiffSide
    to_side: DiffSide
    answer_changed: bool | None


@dataclass(frozen=True, slots=True)
class BundleMetadataResponse:
    cache_id: str
    bundle_id: str
    updated: bool
    bundle_version: str | None = None


@dataclass(frozen=True, slots=True)
class GoldenLockRecord:
    cache_id: str
    bundle_id: str
    locked: bool
    lock_revision: int
    entry_count: int
    golden_version: str | None = None
    version_hash: str | None = None
    locked_at: str | None = None
    locked_by: str | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class GoldenFreezeResponse:
    cache_id: str
    bundle_id: str
    bundle_version: str
    frozen_for_review: bool
    version_hash: str
    entry_count: int
    frozen_at: str | None = None


@dataclass(frozen=True, slots=True)
class GoldenReviewSummary:
    golden_version: str
    golden_version_hash: str
    candidate_version: str
    candidate_version_hash: str
    candidate_frozen_for_review: bool
    golden_entry_count: int
    candidate_entry_count: int
    unchanged_count: int
    changed_count: int
    missing_in_candidate_count: int
    added_in_candidate_count: int
    ready_to_approve: bool


@dataclass(frozen=True, slots=True)
class GoldenReviewSide:
    answer_digest: str
    answer_bytes: int
    etag: str
    revision: int
    trust_status: TrustStatus
    updated_at: str
    answer: str | None = None


@dataclass(frozen=True, slots=True)
class TextDiffSegment:
    op: TextDiffOp
    text: str


@dataclass(frozen=True, slots=True)
class TextDiffPayload:
    changed: bool
    granularity: TextDiffGranularity
    segments: tuple[TextDiffSegment, ...]
    inserted_chars: int
    deleted_chars: int


@dataclass(frozen=True, slots=True)
class GoldenReviewItem:
    question: str
    status: GoldenReviewStatus
    golden: GoldenReviewSide | None = None
    candidate: GoldenReviewSide | None = None
    text_diff: TextDiffPayload | None = None


@dataclass(frozen=True, slots=True)
class DocumentDiffItem:
    doc_key: str
    status: DocumentDiffStatus
    from_doc: DocumentManifestEntry | None = None
    to_doc: DocumentManifestEntry | None = None


@dataclass(frozen=True, slots=True)
class GoldenReviewResponse:
    cache_id: str
    encrypted: bool
    bundle_id: str
    summary: GoldenReviewSummary
    document_diffs: tuple[DocumentDiffItem, ...]
    items: tuple[GoldenReviewItem, ...]
    next_cursor: str | None = None


@dataclass(frozen=True, slots=True)
class GoldenCopyVersionResponse:
    cache_id: str
    bundle_id: str
    from_version: str
    to_version: str
    copied_count: int
    skipped_count: int
    to_version_hash: str


@dataclass(frozen=True, slots=True)
class GoldenApproveResponse:
    lock: GoldenLockRecord
    previous_golden_version: str
    action: GoldenLockAction
    missing_keys_count: int


@dataclass(frozen=True, slots=True)
class PendingVersionSummary:
    bundle_version: str
    entry_count: int
    first_seen_at: str
    frozen_for_review: bool
    version_hash: str
    version_label: str | None = None
    change_note: str | None = None


@dataclass(frozen=True, slots=True)
class GoldenStatusResponse:
    lock: GoldenLockRecord
    pending_versions: tuple[PendingVersionSummary, ...] = ()
    rollback_versions: tuple[PendingVersionSummary, ...] = ()


@dataclass(frozen=True, slots=True)
class GoldenLockStatusSummary:
    bundle_id: str
    golden_version: str
    lock_revision: int
    entry_count: int
    locked_at: str
    pending_version_count: int
    title: str | None = None
    newest_pending_version: PendingVersionSummary | None = None


@dataclass(frozen=True, slots=True)
class GoldenListPage:
    items: tuple[GoldenLockStatusSummary, ...]
    next_cursor: str | None = None


@dataclass(frozen=True, slots=True)
class GoldenLockHistoryRecord:
    id: str
    action: GoldenLockAction
    lock_revision: int
    created_at: str
    from_version: str | None = None
    to_version: str | None = None
    version_hash: str | None = None
    actor: str | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class GoldenHistoryPage:
    items: tuple[GoldenLockHistoryRecord, ...]
    next_cursor: str | None = None


def _empty_fields() -> dict[str, str]:
    return {}


def _reconstruct_semcache_error(
    kind: str,
    status: int,
    detail: str,
    fields: dict[str, str],
    request_id: str | None,
    retry_after_ms: int | None,
    region: str | None,
    endpoint: str | None,
    code: str | None = None,
) -> SemcacheError:
    return SemcacheError(
        kind=kind,
        status=status,
        detail=detail,
        fields=fields,
        request_id=request_id,
        retry_after_ms=retry_after_ms,
        region=region,
        endpoint=endpoint,
        code=code,
    )


@dataclass(eq=False, slots=True)
class SemcacheError(Exception):
    kind: str
    status: int
    detail: str
    fields: dict[str, str] = field(default_factory=_empty_fields)
    request_id: str | None = None
    retry_after_ms: int | None = None
    region: str | None = None
    endpoint: str | None = None
    code: str | None = None

    def __post_init__(self) -> None:
        Exception.__init__(self, self.detail)

    def __reduce__(self) -> tuple[Callable[..., SemcacheError], tuple[Any, ...]]:
        return (
            _reconstruct_semcache_error,
            (
                self.kind,
                self.status,
                self.detail,
                dict(self.fields),
                self.request_id,
                self.retry_after_ms,
                self.region,
                self.endpoint,
                self.code,
            ),
        )

    def is_retryable(self) -> bool:
        """Return True when this error represents a transient condition safe to retry."""
        return self.kind in _RETRYABLE_KINDS

    def is_degradable(self) -> bool:
        """Return True when get_or_set should fall back to producing a fresh answer."""
        return self.kind in _DEGRADABLE_KINDS

    def __str__(self) -> str:
        base = f"SemcacheError({self.kind}, status={self.status}): {self.detail}"
        if self.request_id:
            return f"{base} [request_id={self.request_id}]"
        return base


@dataclass(frozen=True, slots=True)
class ProducedAnswer:
    answer: str
    cacheable: bool = True
    expire_in_seconds: int | None = None
    expire_at: datetime | str | None = None
    provenance: EntryProvenance | Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        validate_expiry_options(self.expire_in_seconds, self.expire_at)


@dataclass(frozen=True, slots=True)
class ObserveEvent:
    """Shadow-mode comparison record emitted when `mode="observe"`."""

    cache_id: str
    bundle_id: str
    bundle_version: str
    question: str
    hit: bool
    live_answer: str
    stored: bool
    degraded: bool
    cached_answer: str | None = None
    matched_question: str | None = None
    matched_by: MatchedBy | None = None
    probability: float | None = None
    etag: str | None = None
    revision: int | None = None
    lookup_latency_ms: int | None = None
    degrade_error: SemcacheError | None = None
    store_error: SemcacheError | None = None
    undecryptable_count: int = 0


OnObserveCallback = Callable[[ObserveEvent], None]
AsyncOnObserveCallback = Callable[[ObserveEvent], None | Awaitable[None]]


@dataclass(frozen=True, slots=True)
class GetOrSetHit:
    answer: str
    matched_question: str
    etag: str
    probability: float
    matched_by: MatchedBy
    hit: Literal[True] = True
    degraded: Literal[False] = False
    revision: int = 1


@dataclass(frozen=True, slots=True)
class GetOrSetMiss:
    answer: str
    stored: bool
    degraded: bool
    hit: Literal[False] = False
    revision: int | None = None
    etag: str | None = None
    degrade_error: SemcacheError | None = None
    store_error: SemcacheError | None = None
    observed: ObserveEvent | None = None
    undecryptable_count: int = 0


GetOrSetOutcome = GetOrSetHit | GetOrSetMiss
