from __future__ import annotations

import base64
import hashlib
import hmac
import os
import struct
import uuid
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, cast

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

ENVELOPE_VERSION = 1
KEY_LEN = 32
KEY_ID_LEN = 8
SALT_LEN = 32
NONCE_LEN = 12
DIGEST_LEN = 32
TAG_LEN = 16
HEADER_LEN = 1 + KEY_ID_LEN + SALT_LEN + NONCE_LEN + DIGEST_LEN  # 85
MIN_ENVELOPE_LEN = HEADER_LEN + TAG_LEN  # 101

_KID_PREFIX = b"semcache.kid.v1\x00"
_ANSWER_KEY_INFO = b"semcache.answer.v1"
_DIGEST_KEY_INFO = b"semcache.digest.v1"


def _coerce_key_bytes(raw: bytes | str) -> bytes:
    if isinstance(raw, str):
        try:
            decoded = base64.b64decode(raw.strip(), validate=True)
        except Exception as exc:
            raise ValueError("base64 encryption key is invalid") from exc
        raw_bytes = decoded
    else:
        raw_bytes = bytes(raw)
    if len(raw_bytes) != KEY_LEN:
        raise ValueError(f"encryption key must be exactly {KEY_LEN} bytes (got {len(raw_bytes)})")
    return raw_bytes


def derive_key_id(key_bytes: bytes) -> bytes:
    """Derive the 8-byte key identifier for a 32-byte AES-256 key."""
    if len(key_bytes) != KEY_LEN:
        raise ValueError(f"encryption key must be exactly {KEY_LEN} bytes (got {len(key_bytes)})")
    return hashlib.sha256(_KID_PREFIX + key_bytes).digest()[:KEY_ID_LEN]


class Keyring:
    """Customer keyring holding one active AES-256 key (`current`) and rotated `previous` keys."""

    __slots__ = ("_current", "_current_id", "_by_id")

    def __init__(
        self,
        current: bytes | str,
        previous: Sequence[bytes | str] = (),
    ) -> None:
        cur = _coerce_key_bytes(current)
        cur_id = derive_key_id(cur)
        by_id: dict[bytes, bytes] = {cur_id: cur}
        for prev in previous:
            p = _coerce_key_bytes(prev)
            pid = derive_key_id(p)
            if pid not in by_id:
                by_id[pid] = p
        self._current = cur
        self._current_id = cur_id
        self._by_id = by_id

    @classmethod
    def generate_key(cls) -> bytes:
        """Generate a cryptographically secure random 32-byte AES-256 key."""
        return os.urandom(KEY_LEN)

    @classmethod
    def generate_key_base64(cls) -> str:
        """Generate a cryptographically secure random AES-256 key encoded as standard Base64."""
        return base64.b64encode(cls.generate_key()).decode("ascii")

    @property
    def current_key_id(self) -> bytes:
        return self._current_id

    def find(self, key_id: bytes) -> bytes | None:
        return self._by_id.get(key_id)

    @property
    def current_bytes(self) -> bytes:
        return self._current

    def __repr__(self) -> str:
        return f"Keyring(current_key_id={self._current_id.hex()!r}, keys={len(self._by_id)})"


def _hkdf_32(ikm: bytes, salt: bytes, info: bytes) -> bytes:
    return HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        info=info,
    ).derive(ikm)


def _compute_digest(key_bytes: bytes, cache_uuid: uuid.UUID, plaintext_bytes: bytes) -> bytes:
    digest_key = _hkdf_32(key_bytes, cache_uuid.bytes, _DIGEST_KEY_INFO)
    return hmac.new(digest_key, plaintext_bytes, hashlib.sha256).digest()


def _lp32(s: str) -> bytes:
    encoded = s.encode("utf-8")
    return struct.pack(">I", len(encoded)) + encoded


def _build_aad(
    version: int,
    key_id: bytes,
    cache_uuid: uuid.UUID,
    bundle_id: str,
    bundle_version: str,
    question: str,
    digest: bytes,
) -> bytes:
    return (
        bytes([version])
        + key_id
        + cache_uuid.bytes
        + _lp32(bundle_id)
        + _lp32(bundle_version)
        + _lp32(question)
        + digest
    )


def encrypt_envelope(
    keyring: Keyring,
    cache_id: str | uuid.UUID,
    bundle_id: str,
    bundle_version: str,
    question: str,
    plaintext: str,
    *,
    _salt: bytes | None = None,
    _nonce: bytes | None = None,
) -> bytes:
    """Encrypt `plaintext` with client-side AES-256-GCM bound to cache, bundle, and question."""
    cache_uuid = cache_id if isinstance(cache_id, uuid.UUID) else uuid.UUID(str(cache_id))
    salt = os.urandom(SALT_LEN) if _salt is None else _salt
    nonce = os.urandom(NONCE_LEN) if _nonce is None else _nonce
    if len(salt) != SALT_LEN:
        raise ValueError(f"salt must be {SALT_LEN} bytes")
    if len(nonce) != NONCE_LEN:
        raise ValueError(f"nonce must be {NONCE_LEN} bytes")

    key_bytes = keyring.current_bytes
    key_id = keyring.current_key_id
    plaintext_bytes = plaintext.encode("utf-8")

    enc_key = _hkdf_32(key_bytes, salt, _ANSWER_KEY_INFO)
    digest = _compute_digest(key_bytes, cache_uuid, plaintext_bytes)
    aad = _build_aad(
        ENVELOPE_VERSION,
        key_id,
        cache_uuid,
        bundle_id,
        bundle_version,
        question,
        digest,
    )
    ciphertext = AESGCM(enc_key).encrypt(nonce, plaintext_bytes, aad)
    return bytes([ENVELOPE_VERSION]) + key_id + salt + nonce + digest + ciphertext


def decrypt_envelope(
    keyring: Keyring,
    cache_id: str | uuid.UUID,
    bundle_id: str,
    bundle_version: str,
    question: str,
    envelope: bytes,
) -> str:
    """Decrypt a client-side AES-256-GCM encrypted answer payload and verify its binding."""
    if len(envelope) < MIN_ENVELOPE_LEN:
        raise ValueError(f"encrypted answer payload too short ({len(envelope)} bytes)")
    version = envelope[0]
    if version != ENVELOPE_VERSION:
        raise ValueError(f"unsupported encrypted answer payload version {version}")

    key_id = envelope[1 : 1 + KEY_ID_LEN]
    salt_start = 1 + KEY_ID_LEN
    nonce_start = salt_start + SALT_LEN
    digest_start = nonce_start + NONCE_LEN
    ct_start = digest_start + DIGEST_LEN

    salt = envelope[salt_start:nonce_start]
    nonce = envelope[nonce_start:digest_start]
    digest = envelope[digest_start:ct_start]
    ciphertext = envelope[ct_start:]

    key_bytes = keyring.find(key_id)
    if key_bytes is None:
        raise ValueError(f"unknown encryption key_id {key_id.hex()}")

    cache_uuid = cache_id if isinstance(cache_id, uuid.UUID) else uuid.UUID(str(cache_id))
    enc_key = _hkdf_32(key_bytes, salt, _ANSWER_KEY_INFO)
    aad = _build_aad(
        version,
        key_id,
        cache_uuid,
        bundle_id,
        bundle_version,
        question,
        digest,
    )
    plaintext_bytes = AESGCM(enc_key).decrypt(nonce, ciphertext, aad)
    expected_digest = _compute_digest(key_bytes, cache_uuid, plaintext_bytes)
    if not hmac.compare_digest(expected_digest, digest):
        raise ValueError("encrypted answer payload digest mismatch")
    return plaintext_bytes.decode("utf-8")


def bundle_version(parts: Iterable[tuple[str, bytes | str]]) -> str:
    """Compute a deterministic, order-independent `sha256:<64-hex>` version for a document bundle.

    Produces the exact same digest across the Python, TypeScript, and Rust Semcache SDKs.
    """
    normalized: list[tuple[bytes, bytes]] = []
    for name, content in parts:
        name_b = name.encode("utf-8")
        content_b = content.encode("utf-8") if isinstance(content, str) else bytes(content)
        normalized.append((name_b, content_b))
    normalized.sort()

    hasher = hashlib.sha256()
    hasher.update(b"semcache.bundle_version.v1\x00")
    for name_b, content_b in normalized:
        hasher.update(struct.pack(">Q", len(name_b)))
        hasher.update(name_b)
        hasher.update(struct.pack(">Q", len(content_b)))
        hasher.update(content_b)
    return f"sha256:{hasher.hexdigest()}"


_ASCII_WHITESPACE = " \t\n\r\x0b\x0c"


def _trim_ascii_whitespace(value: str) -> str:
    """Trim strictly ASCII whitespace so manifest hashes agree across SDKs."""
    return value.strip(_ASCII_WHITESPACE)


def bundle_version_from_manifest(documents: Iterable[Any]) -> str:
    """Compute a deterministic, order-independent `sha256:<64-hex>` bundle version
    from document manifest entries (`DocumentManifestEntry` or mapping dicts).

    Produces the exact same digest across the Python, TypeScript, Go, and Rust Semcache SDKs.
    """
    keyed: list[tuple[bytes, bytes]] = []
    for idx, doc in enumerate(documents):
        if isinstance(doc, Mapping):
            doc_map = cast(Mapping[str, Any], doc)
            doc_id = doc_map.get("doc_id")
            filename = str(doc_map.get("filename", ""))
            content_hash = str(doc_map.get("hash", ""))
        else:
            doc_id = getattr(doc, "doc_id", None)
            filename = str(getattr(doc, "filename", ""))
            content_hash = str(getattr(doc, "hash", ""))
        trimmed_id = _trim_ascii_whitespace(doc_id) if isinstance(doc_id, str) else ""
        key_str = trimmed_id if trimmed_id else _trim_ascii_whitespace(filename)
        if not key_str:
            raise ValueError(f"document[{idx}] must have non-empty doc_id or filename")
        hash_str = _trim_ascii_whitespace(content_hash)
        if not hash_str:
            raise ValueError(f"document[{idx}].hash must not be empty")
        keyed.append((key_str.encode("utf-8"), hash_str.encode("utf-8")))
    keyed.sort()

    hasher = hashlib.sha256()
    hasher.update(b"semcache.bundle_manifest_version.v1\x00")
    for key_b, hash_b in keyed:
        hasher.update(struct.pack(">Q", len(key_b)))
        hasher.update(key_b)
        hasher.update(struct.pack(">Q", len(hash_b)))
        hasher.update(hash_b)
    return f"sha256:{hasher.hexdigest()}"
