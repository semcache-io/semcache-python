from __future__ import annotations

import base64
import email.utils
import ipaddress
import json
import logging
import random
import ssl
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any, TypeVar, cast
from urllib.parse import urlparse

import httpcore2
import httpx2

from semcache_sdk.crypto import Keyring, decrypt_envelope, encrypt_envelope
from semcache_sdk.models import (
    DEFAULT_BUNDLE_VERSION,
    DEFAULT_ENDPOINT,
    BundleSummaryRecord,
    BundleVersionRecord,
    BundleVersionsPage,
    Candidate,
    DiffResult,
    DiffSide,
    EntryRecord,
    GetResult,
    ListBundlesPage,
    ListEntriesResult,
    MatchedBy,
    NoCandidatesReason,
    RegionInfo,
    RegionsResult,
    RetryPolicy,
    SemcacheError,
    SetResult,
    sanitize_question,
    validate_expiry_options,
)

logger = logging.getLogger("semcache_sdk")

_T = TypeVar("_T")

_STATUS_TO_KIND: dict[int, str] = {
    400: "invalid_input",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    408: "deadline_exceeded",
    409: "conflict",
    413: "payload_too_large",
    421: "wrong_region",
    422: "invalid_input",
    429: "rate_limited",
    502: "unavailable",
    503: "unavailable",
    504: "deadline_exceeded",
}

SYNC_DEADLINE: ContextVar[float | None] = ContextVar("semcache_sync_deadline", default=None)


def _clamp_sync_timeout(timeout: float | None, *, err_cls: type[Exception]) -> float | None:
    deadline = SYNC_DEADLINE.get()
    if deadline is None:
        return timeout
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise err_cls("request deadline exceeded")
    if timeout is None:
        return remaining
    return min(timeout, remaining)


class _DeadlineNetworkStream(httpcore2.NetworkStream):
    def __init__(self, inner: httpcore2.NetworkStream) -> None:
        self._inner = inner

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        clamped = _clamp_sync_timeout(timeout, err_cls=httpcore2.ReadTimeout)
        return self._inner.read(max_bytes, timeout=clamped)

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        clamped = _clamp_sync_timeout(timeout, err_cls=httpcore2.WriteTimeout)
        self._inner.write(buffer, timeout=clamped)

    def close(self) -> None:
        self._inner.close()

    def start_tls(
        self,
        ssl_context: ssl.SSLContext,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> httpcore2.NetworkStream:
        clamped = _clamp_sync_timeout(timeout, err_cls=httpcore2.ConnectTimeout)
        tls_stream = self._inner.start_tls(
            ssl_context,
            server_hostname=server_hostname,
            timeout=clamped,
        )
        return _DeadlineNetworkStream(tls_stream)

    def get_extra_info(self, info: str) -> Any:
        return self._inner.get_extra_info(info)


class _DeadlineSyncBackend(httpcore2.NetworkBackend):
    def __init__(self, inner: httpcore2.NetworkBackend) -> None:
        self._inner = inner

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore2.NetworkStream:
        clamped = _clamp_sync_timeout(timeout, err_cls=httpcore2.ConnectTimeout)
        stream = self._inner.connect_tcp(
            host,
            port,
            timeout=clamped,
            local_address=local_address,
            socket_options=cast(Any, socket_options),
        )
        return _DeadlineNetworkStream(stream)

    def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore2.NetworkStream:
        clamped = _clamp_sync_timeout(timeout, err_cls=httpcore2.ConnectTimeout)
        stream = self._inner.connect_unix_socket(
            path,
            timeout=clamped,
            socket_options=cast(Any, socket_options),
        )
        return _DeadlineNetworkStream(stream)

    def sleep(self, seconds: float) -> None:
        clamped = _clamp_sync_timeout(seconds, err_cls=TimeoutError)
        self._inner.sleep(seconds if clamped is None else clamped)


def _wrap_transport_pool(transport: Any) -> None:
    if not isinstance(transport, httpx2.HTTPTransport):
        return
    pool = getattr(transport, "_pool", None)
    if pool is None:
        return
    backend = getattr(pool, "_network_backend", None)
    if isinstance(backend, httpcore2.NetworkBackend) and not isinstance(
        backend, _DeadlineSyncBackend
    ):
        pool._network_backend = _DeadlineSyncBackend(backend)


def install_sync_deadline_backend(http_client: httpx2.Client) -> None:
    """Wrap default sync HTTPTransport pools so every socket syscall respects `SYNC_DEADLINE`."""
    _wrap_transport_pool(getattr(http_client, "_transport", None))
    mounts = getattr(http_client, "_mounts", None)
    if isinstance(mounts, dict):
        for mounted in cast(dict[Any, Any], mounts).values():
            _wrap_transport_pool(mounted)


def _is_loopback_host(hostname: str | None) -> bool:
    if not hostname:
        return False
    lower = hostname.lower()
    if lower == "localhost":
        return True
    try:
        return ipaddress.ip_address(lower).is_loopback
    except ValueError:
        return False


def validate_endpoint(endpoint: str) -> tuple[str, bool]:
    trimmed = endpoint.strip().rstrip("/")
    parsed = urlparse(trimmed)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"invalid endpoint '{endpoint}': expected http:// or https:// URL")
    is_loopback = _is_loopback_host(parsed.hostname)
    return trimmed, is_loopback


_TRUSTED_REGION_APEXES = ("api.semcache.io", "api.staging.semcache.io")
_MAX_REGION_CACHE_ENTRIES = 1024


def _is_valid_region_slug(slug: str) -> bool:
    return (
        2 <= len(slug) <= 32
        and slug[0].isascii()
        and slug[0].islower()
        and slug[-1].isascii()
        and (slug[-1].islower() or slug[-1].isdigit())
        and all(ch.isascii() and (ch.islower() or ch.isdigit() or ch == "-") for ch in slug)
        and "--" not in slug
    )


def _trusted_region_apex(hostname: str | None) -> str | None:
    lower = (hostname or "").lower()
    for apex in _TRUSTED_REGION_APEXES:
        if lower == apex:
            return apex
        suffix = f".{apex}"
        if lower.endswith(suffix):
            prefix = lower[: -len(suffix)]
            if _is_valid_region_slug(prefix):
                return apex
    return None


def resolve_trusted_redirect_endpoint(candidate: str, configured_base_url: str) -> str | None:
    """Validate an HTTP 421 target endpoint before forwarding bearer credentials."""
    target = urlparse(candidate.strip())
    configured = urlparse(configured_base_url.strip())
    if not target.scheme or not target.hostname or not configured.hostname:
        return None
    if target.username or target.password or target.query or target.fragment:
        return None
    if target.path not in ("", "/"):
        return None
    if _is_loopback_host(configured.hostname):
        if target.scheme != configured.scheme or not _is_loopback_host(target.hostname):
            return None
        return f"{target.scheme}://{target.netloc}".rstrip("/")
    if target.scheme != "https" or target.port is not None:
        return None
    configured_apex = _trusted_region_apex(configured.hostname)
    target_apex = _trusted_region_apex(target.hostname)
    if configured_apex is None or configured_apex != target_apex:
        return None
    return f"https://{target.hostname.lower()}"


class RegionEndpointCache:
    """Bounded thread-safe per-cacheId regional endpoint cache."""

    def __init__(self, max_entries: int = _MAX_REGION_CACHE_ENTRIES) -> None:
        self._max_entries = max_entries
        self._lock = threading.Lock()
        self._entries: dict[str, str] = {}

    def get(self, cache_id: str, default: str) -> str:
        with self._lock:
            return self._entries.get(cache_id, default)

    def set(self, cache_id: str, endpoint: str) -> None:
        with self._lock:
            if cache_id in self._entries:
                del self._entries[cache_id]
            elif len(self._entries) >= self._max_entries:
                oldest = next(iter(self._entries))
                del self._entries[oldest]
            self._entries[cache_id] = endpoint

    def delete(self, cache_id: str) -> None:
        with self._lock:
            self._entries.pop(cache_id, None)


def regional_endpoint(region: str) -> str:
    """Build the regional API endpoint URL for a Semcache region identifier."""
    trimmed = region.strip()
    if trimmed != region or not _is_valid_region_slug(trimmed):
        raise ValueError(
            f"invalid region '{region}': expected lowercase region identifier like 'eu-central-1'"
        )
    return f"https://{trimmed}.api.semcache.io"


def resolve_endpoint(endpoint: str | None, region: str | None) -> tuple[str, bool]:
    if endpoint is not None and region is not None:
        raise ValueError("specify either 'endpoint' or 'region', not both")
    if endpoint is not None:
        return validate_endpoint(endpoint)
    if region is not None:
        return validate_endpoint(regional_endpoint(region))
    return validate_endpoint(DEFAULT_ENDPOINT)


def normalize_cache_id(cache_id: str | uuid.UUID) -> str:
    return str(cache_id if isinstance(cache_id, uuid.UUID) else uuid.UUID(str(cache_id)))


def validate_page_size(page_size: int | None) -> None:
    if page_size is None:
        return
    if isinstance(page_size, bool) or page_size <= 0:
        raise ValueError("page_size must be > 0")


def validate_concurrency(concurrency: int) -> int:
    if isinstance(concurrency, bool) or concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    return concurrency


def validate_set_options(
    *,
    only_if_new: bool,
    if_match: str | None,
    if_revision: int | None,
    expire_in_seconds: int | None,
    expire_at: datetime | str | None,
) -> None:
    validate_expiry_options(expire_in_seconds, expire_at)
    if if_revision is not None and (isinstance(if_revision, bool) or if_revision < 1):
        raise ValueError("if_revision must be >= 1")
    preconditions = (
        int(bool(only_if_new)) + int(if_match is not None) + int(if_revision is not None)
    )
    if preconditions > 1:
        raise ValueError("specify at most one of 'only_if_new', 'if_match', or 'if_revision'")


def parse_retry_after(raw: str | None, now: float | None = None) -> float | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    if s.isdigit():
        return float(int(s))
    try:
        dt = email.utils.parsedate_to_datetime(s)
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    ref = time.time() if now is None else now
    return max(0.0, dt.timestamp() - ref)


def compute_backoff(attempt: int, policy: RetryPolicy, retry_after_s: float | None) -> float:
    if retry_after_s is not None:
        return max(0.0, retry_after_s)
    cap = min(policy.max_backoff, policy.initial_backoff * (2 ** max(0, attempt - 1)))
    if cap <= 0:
        return 0.0
    return random.uniform(0.0, cap)


def is_retryable(err: SemcacheError) -> bool:
    return err.is_retryable()


def is_degradable(err: SemcacheError) -> bool:
    return err.is_degradable()


def decode_error_response(
    resp: httpx2.Response, *, content: bytes | None = None
) -> SemcacheError:
    status = resp.status_code
    retry_after_s = parse_retry_after(resp.headers.get("retry-after"))
    retry_after_ms = int(round(retry_after_s * 1000)) if retry_after_s is not None else None
    request_id = resp.headers.get("x-request-id")

    content_type = resp.headers.get("content-type", "")
    if "json" in content_type:
        try:
            body: Any = json.loads(content) if content is not None else resp.json()
            if isinstance(body, dict):
                body_dict = cast(dict[str, Any], body)
                kind = str(body_dict.get("kind") or _STATUS_TO_KIND.get(status, "internal"))
                detail = str(body_dict.get("detail") or body_dict.get("title") or f"HTTP {status}")
                raw_fields = body_dict.get("fields")
                fields: dict[str, str] = {}
                if isinstance(raw_fields, list):
                    for entry in cast(list[Any], raw_fields):
                        if isinstance(entry, dict):
                            entry_dict = cast(dict[str, Any], entry)
                            field_name = entry_dict.get("field")
                            field_msg = entry_dict.get("message")
                            if isinstance(field_name, str) and field_msg is not None:
                                fields[field_name] = str(field_msg)
                elif isinstance(raw_fields, dict):
                    raw_fields_dict = cast(dict[Any, Any], raw_fields)
                    for k, v in raw_fields_dict.items():
                        fields[str(k)] = str(v)
                req_id = body_dict.get("request_id") or request_id
                ra_ms = body_dict.get("retry_after_ms")
                if isinstance(ra_ms, int) and not isinstance(ra_ms, bool):
                    retry_after_ms = ra_ms
                raw_region = body_dict.get("region")
                raw_endpoint = body_dict.get("endpoint")
                return SemcacheError(
                    kind=kind,
                    status=status,
                    detail=detail,
                    fields=fields,
                    request_id=str(req_id) if req_id is not None else None,
                    retry_after_ms=retry_after_ms,
                    region=str(raw_region) if isinstance(raw_region, str) else None,
                    endpoint=str(raw_endpoint) if isinstance(raw_endpoint, str) else None,
                )
        except Exception:
            pass

    return SemcacheError(
        kind=_STATUS_TO_KIND.get(status, "internal"),
        status=status,
        detail=f"HTTP {status} error",
        request_id=request_id,
        retry_after_ms=retry_after_ms,
    )


def map_transport_error(exc: Exception) -> SemcacheError:
    if isinstance(exc, (httpx2.TimeoutException, httpcore2.TimeoutException, TimeoutError)):
        return SemcacheError(
            kind="deadline_exceeded",
            status=504,
            detail=f"request timed out: {exc}",
        )
    return SemcacheError(
        kind="unavailable",
        status=503,
        detail=f"HTTP transport error: {exc}",
    )


def parse_json_bytes(
    raw: bytes, *, status: int = 500, request_id: str | None = None
) -> dict[str, Any]:
    try:
        body: Any = json.loads(raw)
    except Exception as exc:
        raise SemcacheError(
            kind="internal",
            status=status,
            detail=f"invalid JSON response from server: {exc}",
            request_id=request_id,
        ) from exc
    if not isinstance(body, dict):
        raise SemcacheError(
            kind="internal",
            status=status,
            detail="expected JSON object response from server",
            request_id=request_id,
        )
    return cast(dict[str, Any], body)


def decode_json_object(resp: httpx2.Response) -> dict[str, Any]:
    return parse_json_bytes(
        resp.content,
        status=500,
        request_id=resp.headers.get("x-request-id"),
    )


def _require_dict(val: Any, name: str) -> dict[str, Any]:
    if not isinstance(val, dict):
        raise TypeError(f"expected object for '{name}'")
    return cast(dict[str, Any], val)


def _require_list(val: Any, name: str) -> list[Any]:
    if not isinstance(val, list):
        raise TypeError(f"expected array for '{name}'")
    return cast(list[Any], val)


def _decode_error(op: str, exc: Exception) -> SemcacheError:
    return SemcacheError(
        kind="internal",
        status=500,
        detail=f"invalid {op} response payload from server: {exc}",
    )


def decode_regions_response(data: dict[str, Any]) -> RegionsResult:
    try:
        items: list[RegionInfo] = []
        for raw_item in _require_list(data["regions"], "regions"):
            raw = _require_dict(raw_item, "regions[]")
            items.append(
                RegionInfo(
                    id=str(raw["id"]),
                    label=str(raw["label"]),
                    short_label=str(raw["short_label"]),
                    endpoint=str(raw["endpoint"]),
                    accepts_new_caches=bool(raw["accepts_new_caches"]),
                )
            )
        return RegionsResult(
            global_endpoint=str(data["global_endpoint"]),
            regions=tuple(items),
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise _decode_error("regions", exc) from exc


def encode_json_payload(payload: dict[str, Any]) -> bytes:
    """Serialize a JSON request body to UTF-8 bytes, failing fast on unencodable input."""
    try:
        return json.dumps(payload, ensure_ascii=False).encode("utf-8")
    except (UnicodeEncodeError, TypeError, ValueError) as exc:
        raise SemcacheError(
            kind="invalid_input",
            status=400,
            detail=f"invalid JSON request payload: {exc}",
        ) from exc


def _check_encryption_contract(*, resp_encrypted: bool, has_keyring: bool) -> None:
    if resp_encrypted and not has_keyring:
        raise SemcacheError(
            kind="invalid_input",
            status=400,
            detail="cache is encrypted, but no encryption keyring is configured",
        )
    if not resp_encrypted and has_keyring:
        raise SemcacheError(
            kind="invalid_input",
            status=400,
            detail=(
                "encryption keyring is configured, but server returned a plaintext response; "
                "pass keyring=None to opt out for plaintext caches"
            ),
        )


def build_get_payload(
    *,
    bundle_id: str,
    bundle_version: str | None,
    question: str,
    k: int | None,
    consistent: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "bundle_id": bundle_id,
        "question": sanitize_question(question),
    }
    if bundle_version is not None:
        payload["bundle_version"] = bundle_version
    if k is not None:
        payload["k"] = k
    if consistent:
        payload["consistent"] = True
    return payload


def build_set_payload(
    *,
    cache_id: str,
    bundle_id: str,
    bundle_version: str | None,
    question: str,
    answer: str,
    keyring: Keyring | None,
    only_if_new: bool,
    if_match: str | None,
    if_revision: int | None,
    expire_in_seconds: int | None,
    expire_at: datetime | str | None,
) -> tuple[dict[str, Any], bool]:
    raw_answer: Any = answer
    if not isinstance(raw_answer, str):
        raise SemcacheError(
            kind="invalid_input",
            status=400,
            detail="answer must be a string",
            fields={"answer": "must be a string"},
        )
    validate_set_options(
        only_if_new=only_if_new,
        if_match=if_match,
        if_revision=if_revision,
        expire_in_seconds=expire_in_seconds,
        expire_at=expire_at,
    )

    clean_question = sanitize_question(question)
    wire_answer = raw_answer
    answer_encrypted: bool | None = None
    effective_version = DEFAULT_BUNDLE_VERSION if bundle_version is None else bundle_version
    if keyring is not None:
        encrypted_payload = encrypt_envelope(
            keyring,
            cache_id,
            bundle_id,
            effective_version,
            clean_question,
            raw_answer,
        )
        wire_answer = base64.b64encode(encrypted_payload).decode("ascii")
        answer_encrypted = True

    payload: dict[str, Any] = {
        "bundle_id": bundle_id,
        "question": clean_question,
        "answer": wire_answer,
    }
    if bundle_version is not None:
        payload["bundle_version"] = bundle_version
    if answer_encrypted is not None:
        payload["answer_encrypted"] = answer_encrypted
    if only_if_new:
        payload["only_if_new"] = True
    if if_match is not None:
        payload["if_match"] = if_match
    if if_revision is not None:
        payload["if_revision"] = if_revision
    if expire_in_seconds is not None:
        payload["expire_in_seconds"] = expire_in_seconds
    if expire_at is not None:
        payload["expire_at"] = (
            expire_at.isoformat() if isinstance(expire_at, datetime) else expire_at
        )

    is_conditional = only_if_new or (if_match is not None) or (if_revision is not None)
    return payload, (not is_conditional)


def build_delete_payload(
    *,
    bundle_id: str,
    bundle_version: str | None,
    question: str,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "bundle_id": bundle_id,
        "question": sanitize_question(question),
    }
    if bundle_version is not None:
        payload["bundle_version"] = bundle_version
    return payload


def _decrypt_answer_b64(
    encoded: str,
    *,
    keyring: Keyring,
    cache_id: str,
    bundle_id: str,
    bundle_version: str,
    question: str,
) -> str | None:
    try:
        env_bytes = base64.b64decode(encoded.strip(), validate=True)
        return decrypt_envelope(
            keyring,
            cache_id,
            bundle_id,
            bundle_version,
            question,
            env_bytes,
        )
    except Exception as exc:
        logger.warning(
            "skipping answer that failed keyring decryption (cache_id=%s): %s",
            cache_id,
            exc,
        )
        return None


def _parse_candidate(
    raw: dict[str, Any],
    *,
    encrypted: bool,
    keyring: Keyring | None,
    cache_id: str,
    bundle_id: str,
    bundle_version: str,
) -> Candidate | None:
    question = str(raw["question"])
    answer = str(raw["answer"])
    if encrypted and keyring is not None:
        decrypted = _decrypt_answer_b64(
            answer,
            keyring=keyring,
            cache_id=cache_id,
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            question=question,
        )
        if decrypted is None:
            return None
        answer = decrypted

    return Candidate(
        question=question,
        answer=answer,
        etag=str(raw["etag"]),
        probability=float(raw["probability"]),
        matched_by=cast(MatchedBy, str(raw["matched_by"])),
        revision=int(raw.get("revision", 1)),
    )


def decode_get_response(
    data: dict[str, Any],
    *,
    keyring: Keyring | None,
    cache_id: str,
    bundle_id: str,
    bundle_version: str | None,
) -> GetResult:
    try:
        encrypted = bool(data["encrypted"])
        _check_encryption_contract(resp_encrypted=encrypted, has_keyring=keyring is not None)
        effective_version = DEFAULT_BUNDLE_VERSION if bundle_version is None else bundle_version
        candidates: list[Candidate] = []
        for raw_cand in _require_list(data["candidates"], "candidates"):
            parsed = _parse_candidate(
                _require_dict(raw_cand, "candidates[]"),
                encrypted=encrypted,
                keyring=keyring,
                cache_id=cache_id,
                bundle_id=bundle_id,
                bundle_version=effective_version,
            )
            if parsed is not None:
                candidates.append(parsed)
        reason_raw = data.get("reason")
        return GetResult(
            cache_id=str(data["cache_id"]),
            encrypted=encrypted,
            candidates=tuple(candidates),
            reason=cast(NoCandidatesReason, str(reason_raw)) if reason_raw is not None else None,
        )
    except SemcacheError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise _decode_error("get", exc) from exc


def decode_set_response(data: dict[str, Any]) -> SetResult:
    try:
        etag_raw = data.get("etag")
        rev_raw = data.get("revision")
        return SetResult(
            cache_id=str(data["cache_id"]),
            stored=bool(data["stored"]),
            etag=str(etag_raw) if etag_raw is not None else None,
            revision=int(rev_raw) if rev_raw is not None else None,
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise _decode_error("set", exc) from exc


def decode_delete_response(data: dict[str, Any]) -> bool:
    try:
        if "deleted" not in data or not isinstance(data["deleted"], bool):
            raise TypeError("expected boolean field 'deleted'")
        return data["deleted"]
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise _decode_error("delete", exc) from exc


def decode_versions_response(data: dict[str, Any]) -> BundleVersionsPage:
    try:
        items: list[BundleVersionRecord] = []
        for raw_item in _require_list(data["items"], "items"):
            raw = _require_dict(raw_item, "items[]")
            prev = raw.get("previous_version")
            items.append(
                BundleVersionRecord(
                    bundle_version=str(raw["bundle_version"]),
                    first_seen_at=str(raw["first_seen_at"]),
                    previous_version=str(prev) if prev is not None else None,
                )
            )
        nc = data.get("next_cursor")
        return BundleVersionsPage(
            items=tuple(items),
            next_cursor=str(nc) if nc is not None else None,
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise _decode_error("versions", exc) from exc


def decode_diff_response(
    data: dict[str, Any],
    *,
    keyring: Keyring | None,
    cache_id: str,
    bundle_id: str,
    from_version: str,
    to_version: str,
) -> DiffResult:
    try:
        encrypted = bool(data["encrypted"])
        _check_encryption_contract(resp_encrypted=encrypted, has_keyring=keyring is not None)

        def _side(raw_side: dict[str, Any], ver: str) -> DiffSide:
            raw_cand = raw_side.get("candidate")
            if raw_cand is not None and not isinstance(raw_cand, dict):
                raise TypeError("expected object or null for 'candidate'")
            cand = (
                _parse_candidate(
                    cast(dict[str, Any], raw_cand),
                    encrypted=encrypted,
                    keyring=keyring,
                    cache_id=cache_id,
                    bundle_id=bundle_id,
                    bundle_version=ver,
                )
                if isinstance(raw_cand, dict)
                else None
            )
            digest_raw = raw_side.get("answer_digest")
            reason_raw = raw_side.get("reason")
            return DiffSide(
                bundle_version=str(raw_side["bundle_version"]),
                candidate=cand,
                answer_digest=str(digest_raw) if digest_raw is not None else None,
                reason=cast(NoCandidatesReason, str(reason_raw))
                if reason_raw is not None
                else None,
            )

        from_side = _side(_require_dict(data["from"], "from"), from_version)
        to_side = _side(_require_dict(data["to"], "to"), to_version)

        raw_changed = data.get("answer_changed")
        answer_changed: bool | None = bool(raw_changed) if raw_changed is not None else None
        if encrypted and keyring is not None:
            if from_side.candidate is not None and to_side.candidate is not None:
                answer_changed = from_side.candidate.answer != to_side.candidate.answer
            else:
                answer_changed = None

        return DiffResult(
            cache_id=str(data["cache_id"]),
            encrypted=encrypted,
            question=str(data["question"]),
            from_side=from_side,
            to_side=to_side,
            answer_changed=answer_changed,
        )
    except SemcacheError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise _decode_error("diff", exc) from exc


def build_list_entries_payload(
    *,
    bundle_id: str | None,
    bundle_version: str | None,
    match: str | None,
    include_answers: bool,
    all_versions: bool,
    limit: int | None,
    cursor: str | None,
    consistent: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    if bundle_id is not None:
        payload["bundle_id"] = bundle_id
    if bundle_version is not None:
        payload["bundle_version"] = bundle_version
    if match is not None:
        payload["match"] = match
    if include_answers:
        payload["include_answers"] = True
    if all_versions:
        payload["all_versions"] = True
    if limit is not None:
        payload["limit"] = limit
    if cursor is not None:
        payload["cursor"] = cursor
    if consistent:
        payload["consistent"] = True
    return payload


def decode_list_entries_response(
    data: dict[str, Any],
    *,
    keyring: Keyring | None,
    cache_id: str,
    include_answers: bool = False,
) -> ListEntriesResult:
    try:
        encrypted = bool(data["encrypted"])
        raw_items = _require_list(data["items"], "items")
        has_answer = include_answers or any(
            isinstance(raw_item, dict) and cast(dict[str, Any], raw_item).get("answer") is not None
            for raw_item in raw_items
        )
        if has_answer:
            _check_encryption_contract(resp_encrypted=encrypted, has_keyring=keyring is not None)
        items: list[EntryRecord] = []
        for raw_item in raw_items:
            raw = _require_dict(raw_item, "items[]")
            bid = str(raw["bundle_id"])
            bver = str(raw["bundle_version"])
            question = str(raw["question"])
            raw_ans = raw.get("answer")
            answer: str | None = str(raw_ans) if raw_ans is not None else None
            if encrypted and keyring is not None and answer is not None:
                answer = _decrypt_answer_b64(
                    answer,
                    keyring=keyring,
                    cache_id=cache_id,
                    bundle_id=bid,
                    bundle_version=bver,
                    question=question,
                )
            exp = raw.get("expires_at")
            items.append(
                EntryRecord(
                    id=str(raw["id"]),
                    bundle_id=bid,
                    bundle_version=bver,
                    question=question,
                    answer=answer,
                    answer_bytes=int(raw["answer_bytes"]),
                    etag=str(raw["etag"]),
                    created_at=str(raw["created_at"]),
                    updated_at=str(raw["updated_at"]),
                    expires_at=str(exp) if exp is not None else None,
                    revision=int(raw.get("revision", 1)),
                )
            )
        nc = data.get("next_cursor")
        return ListEntriesResult(
            cache_id=str(data["cache_id"]),
            encrypted=encrypted,
            items=tuple(items),
            next_cursor=str(nc) if nc is not None else None,
        )
    except SemcacheError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise _decode_error("entries", exc) from exc


def build_list_bundles_payload(
    *,
    match: str | None,
    limit: int | None,
    cursor: str | None,
    consistent: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    if match is not None:
        payload["match"] = match
    if limit is not None:
        payload["limit"] = limit
    if cursor is not None:
        payload["cursor"] = cursor
    if consistent:
        payload["consistent"] = True
    return payload


def decode_list_bundles_response(data: dict[str, Any]) -> ListBundlesPage:
    try:
        items: list[BundleSummaryRecord] = []
        for raw_item in _require_list(data["items"], "items"):
            raw = _require_dict(raw_item, "items[]")
            items.append(
                BundleSummaryRecord(
                    bundle_id=str(raw["bundle_id"]),
                    created_at=str(raw["created_at"]),
                    version_count=int(raw["version_count"]),
                    entry_count=int(raw["entry_count"]),
                )
            )
        nc = data.get("next_cursor")
        return ListBundlesPage(
            items=tuple(items),
            next_cursor=str(nc) if nc is not None else None,
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise _decode_error("bundles", exc) from exc


def paginate_sync(
    fetch_page: Callable[[str | None], tuple[tuple[_T, ...], str | None]],
    *,
    cursor: str | None = None,
) -> Iterator[_T]:
    """Iterate across cursor-paginated pages while guarding against empty or repeated cursors."""
    seen_cursors: set[str] = set()
    next_cursor = cursor
    if next_cursor is not None:
        if not next_cursor:
            return
        seen_cursors.add(next_cursor)

    while True:
        items, nc = fetch_page(next_cursor)
        yield from items
        if not nc or nc in seen_cursors:
            return
        seen_cursors.add(nc)
        next_cursor = nc


async def paginate_async(
    fetch_page: Callable[[str | None], Awaitable[tuple[tuple[_T, ...], str | None]]],
    *,
    cursor: str | None = None,
) -> AsyncIterator[_T]:
    """Asynchronously iterate across cursor-paginated pages with empty/repeated cursor guards."""
    seen_cursors: set[str] = set()
    next_cursor = cursor
    if next_cursor is not None:
        if not next_cursor:
            return
        seen_cursors.add(next_cursor)

    while True:
        items, nc = await fetch_page(next_cursor)
        for item in items:
            yield item
        if not nc or nc in seen_cursors:
            return
        seen_cursors.add(nc)
        next_cursor = nc
