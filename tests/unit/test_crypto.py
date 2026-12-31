from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest
from cryptography.exceptions import InvalidTag

from semcache_sdk import (
    DocumentManifestEntry,
    Keyring,
    bundle_version,
    bundle_version_from_manifest,
    decrypt_envelope,
    derive_key_id,
    encrypt_envelope,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
VECTORS_PATH = REPO_ROOT / "testdata" / "crypto_v1.json"


def test_should_pass_all_vendored_crypto_test_vectors_and_key_rotation() -> None:
    vectors = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))
    assert vectors["version"] == 1
    assert len(vectors["cases"]) == 5

    for case in vectors["cases"]:
        key = base64.b64decode(case["key_base64"])
        ring = Keyring(current=key)
        assert ring.current_key_id.hex() == case["key_id_hex"]
        assert derive_key_id(key).hex() == case["key_id_hex"]

        salt = bytes.fromhex(case["salt_hex"])
        nonce = bytes.fromhex(case["nonce_hex"])
        encrypted = encrypt_envelope(
            ring,
            case["cache_id"],
            case["bundle_id"],
            case["bundle_version"],
            case["question"],
            case["plaintext"],
            _salt=salt,
            _nonce=nonce,
        )
        assert base64.b64encode(encrypted).decode("ascii") == case["envelope_base64"]
        # Digest sits at bytes [1 + 8 + 32 + 12 .. +32] = [53:85]
        assert encrypted[53:85].hex() == case["digest_hex"]

        decrypted = decrypt_envelope(
            ring,
            case["cache_id"],
            case["bundle_id"],
            case["bundle_version"],
            case["question"],
            encrypted,
        )
        assert decrypted == case["plaintext"]

        # Mismatched cache_id, bundle_id, bundle_version, or question must fail AAD verification.
        with pytest.raises(InvalidTag):
            decrypt_envelope(
                ring,
                "01960000-0000-7000-8000-00000000ffff",
                case["bundle_id"],
                case["bundle_version"],
                case["question"],
                encrypted,
            )
        with pytest.raises(InvalidTag):
            decrypt_envelope(
                ring,
                case["cache_id"],
                case["bundle_id"] + "-tampered",
                case["bundle_version"],
                case["question"],
                encrypted,
            )
        with pytest.raises(InvalidTag):
            decrypt_envelope(
                ring,
                case["cache_id"],
                case["bundle_id"],
                case["bundle_version"] + "-tampered",
                case["question"],
                encrypted,
            )
        with pytest.raises(InvalidTag):
            decrypt_envelope(
                ring,
                case["cache_id"],
                case["bundle_id"],
                case["bundle_version"],
                case["question"] + "?",
                encrypted,
            )

    # Key rotation: encrypt with old key, decrypt with [new_key, previous=[old_key]].
    old_case = vectors["cases"][0]
    new_case = vectors["cases"][3]
    rotated = Keyring(
        current=base64.b64decode(new_case["key_base64"]),
        previous=[base64.b64decode(old_case["key_base64"])],
    )
    old_payload = base64.b64decode(old_case["envelope_base64"])
    assert (
        decrypt_envelope(
            rotated,
            old_case["cache_id"],
            old_case["bundle_id"],
            old_case["bundle_version"],
            old_case["question"],
            old_payload,
        )
        == old_case["plaintext"]
    )


def test_should_generate_keys_and_redact_repr() -> None:
    raw_a = Keyring.generate_key()
    raw_b = Keyring.generate_key()
    assert len(raw_a) == 32
    assert len(raw_b) == 32
    assert raw_a != raw_b

    b64_key = Keyring.generate_key_base64()
    decoded = base64.b64decode(b64_key, validate=True)
    assert len(decoded) == 32

    ring = Keyring(current=b64_key, previous=[raw_a])
    assert ring.current_bytes == decoded
    assert ring.find(derive_key_id(raw_a)) == raw_a
    assert ring.find(derive_key_id(raw_b)) is None

    rep = repr(ring)
    assert ring.current_key_id.hex() in rep
    assert "keys=2" in rep
    assert b64_key not in rep
    assert decoded.hex() not in rep


def test_should_validate_crypto_inputs_and_reject_corrupt_payloads() -> None:
    cid = "01960000-0000-7000-8000-000000000001"
    raw_key = bytes(range(32))
    ring = Keyring(current=base64.b64encode(raw_key).decode("ascii"))
    assert ring.current_bytes == raw_key

    with pytest.raises(ValueError, match="base64"):
        Keyring(current="!!!not-valid-base64!!!")
    with pytest.raises(ValueError, match="32 bytes"):
        Keyring(current=b"short")
    with pytest.raises(ValueError, match="32 bytes"):
        derive_key_id(b"short")

    with pytest.raises(ValueError, match="salt"):
        encrypt_envelope(ring, cid, "b", "v1", "Q?", "A", _salt=b"short")
    with pytest.raises(ValueError, match="nonce"):
        encrypt_envelope(ring, cid, "b", "v1", "Q?", "A", _nonce=b"short")

    payload = encrypt_envelope(ring, cid, "b", "v1", "Q?", "A")
    with pytest.raises(ValueError, match="too short"):
        decrypt_envelope(ring, cid, "b", "v1", "Q?", b"\x01" * 10)
    with pytest.raises(ValueError, match="unsupported"):
        decrypt_envelope(ring, cid, "b", "v1", "Q?", b"\x02" + payload[1:])

    other_ring = Keyring(current=bytes([0x99]) * 32)
    with pytest.raises(ValueError, match="unknown encryption key_id"):
        decrypt_envelope(other_ring, cid, "b", "v1", "Q?", payload)

    tampered_ct = bytearray(payload)
    tampered_ct[-1] ^= 0xFF
    with pytest.raises(InvalidTag):
        decrypt_envelope(ring, cid, "b", "v1", "Q?", bytes(tampered_ct))


def test_should_compute_deterministic_order_independent_bundle_version() -> None:
    expected = bundle_version([("b.txt", "beta"), ("a.txt", "alpha")])
    same_sorted = bundle_version([("a.txt", b"alpha"), ("b.txt", b"beta")])
    different_content = bundle_version([("a.txt", "alpha"), ("b.txt", "BETA")])
    different_name = bundle_version([("a.md", "alpha"), ("b.txt", "beta")])
    utf8_ver = bundle_version([("合同.txt", "条款内容"), ("café.md", "résumé")])
    utf8_reordered = bundle_version([("café.md", "résumé"), ("合同.txt", "条款内容")])

    assert expected == "sha256:f0d668531eb951b73cb938fc3b5499aa19fcf41436b8a0137a956044b2927d5e"
    assert expected == same_sorted
    assert expected != different_content
    assert expected != different_name
    assert utf8_ver == utf8_reordered


def test_should_compute_deterministic_order_independent_bundle_version_from_manifest() -> None:
    import hashlib
    import struct

    doc_a = DocumentManifestEntry(
        filename="refunds.pdf",
        hash="sha256:aaa111",
        size_bytes=2048,
        doc_id="refund-doc",
    )
    doc_b = DocumentManifestEntry(
        filename="addendum.pdf",
        hash="sha256:bbb222",
        size_bytes=512,
    )
    doc_b_blank_id = {
        "doc_id": "   ",
        "filename": " addendum.pdf ",
        "hash": " sha256:bbb222 ",
        "size_bytes": 512,
    }

    v_ab = bundle_version_from_manifest([doc_a, doc_b])
    v_ba = bundle_version_from_manifest([doc_b, doc_a])
    v_mixed_gen = bundle_version_from_manifest(d for d in (doc_b_blank_id, doc_a))
    assert v_ab == v_ba == v_mixed_gen
    assert v_ab.startswith("sha256:")
    assert len(v_ab) == 7 + 64

    # Cross-check exact wire digest formula (`semcache.bundle_manifest_version.v1\x00`).
    h = hashlib.sha256()
    h.update(b"semcache.bundle_manifest_version.v1\x00")
    for key, digest in sorted([("refund-doc", "sha256:aaa111"), ("addendum.pdf", "sha256:bbb222")]):
        kb = key.encode("utf-8")
        db = digest.encode("utf-8")
        h.update(struct.pack(">Q", len(kb)))
        h.update(kb)
        h.update(struct.pack(">Q", len(db)))
        h.update(db)
    assert v_ab == f"sha256:{h.hexdigest()}"

    # Changing a hash or doc_id produces a distinct version.
    doc_a_changed = DocumentManifestEntry(
        filename="refunds.pdf",
        hash="sha256:ccc333",
        size_bytes=2048,
        doc_id="refund-doc",
    )
    assert bundle_version_from_manifest([doc_a_changed, doc_b]) != v_ab

    # Multibyte UTF-8 keys sort deterministically regardless of input order.
    utf8_a = DocumentManifestEntry(filename="合同.pdf", hash="sha256:111", size_bytes=10)
    utf8_b = DocumentManifestEntry(filename="café.pdf", hash="sha256:222", size_bytes=20)
    assert bundle_version_from_manifest([utf8_a, utf8_b]) == bundle_version_from_manifest(
        [utf8_b, utf8_a]
    )


def test_should_trim_strictly_ascii_whitespace_and_reject_empty_manifest_fields() -> None:
    # Cross-SDK canonical vector preserving U+FEFF, U+0085, and U+001F while trimming ASCII spaces.
    digest = bundle_version_from_manifest(
        [{"filename": " \t\ufeffa.pdf\u0085\r\n ", "hash": " \x1fsha256:123\x0b\x0c "}]
    )
    assert digest == "sha256:a7857e1343569aaf98c90b9c4f51778f5906d23794cf014b5731fc80e97331be"

    with pytest.raises(ValueError, match="non-empty doc_id or filename"):
        bundle_version_from_manifest([{"doc_id": "   ", "filename": "\t\r\n", "hash": "sha256:1"}])
    with pytest.raises(ValueError, match="hash must not be empty"):
        bundle_version_from_manifest([{"filename": "a.pdf", "hash": " \x0b\x0c "}])
