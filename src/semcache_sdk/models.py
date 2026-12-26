from __future__ import annotations

import unicodedata
from collections.abc import Awaitable, Callable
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

_RETRYABLE_KINDS = frozenset({"unavailable", "rate_limited"})
_DEGRADABLE_KINDS = frozenset({"unavailable", "rate_limited", "deadline_exceeded", "internal"})


def validate_cache_mode(mode: CacheMode) -> CacheMode:
    if mode not in ("active", "observe"):
        raise ValueError("mode must be 'active' or 'observe'")
    return mode


def validate_positive_seconds(value: int | None, *, name: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be > 0")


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
class Candidate:
    question: str
    answer: str
    etag: str
    probability: float
    matched_by: MatchedBy
    revision: int = 1


@dataclass(frozen=True, slots=True)
class GetResult:
    cache_id: str
    encrypted: bool
    candidates: tuple[Candidate, ...]
    reason: NoCandidatesReason | None = None


@dataclass(frozen=True, slots=True)
class SetResult:
    cache_id: str
    stored: bool
    etag: str | None = None
    revision: int | None = None


@dataclass(frozen=True, slots=True)
class BundleVersionRecord:
    bundle_version: str
    first_seen_at: str
    previous_version: str | None = None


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


@dataclass(frozen=True, slots=True)
class ListEntriesResult:
    cache_id: str
    encrypted: bool
    items: tuple[EntryRecord, ...]
    next_cursor: str | None = None


@dataclass(frozen=True, slots=True)
class BundleSummaryRecord:
    bundle_id: str
    created_at: str
    version_count: int
    entry_count: int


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


GetOrSetOutcome = GetOrSetHit | GetOrSetMiss
