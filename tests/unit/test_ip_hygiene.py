from __future__ import annotations

import re
from pathlib import Path

from semcache_sdk import AsyncClient, Client

REPO_ROOT = Path(__file__).resolve().parents[2]

# Internal implementation terms that must never appear in public SDK source, docs, or fixtures.
_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("envelope_v1", re.compile(r"envelope[\s_-]*v1", re.IGNORECASE)),
    ("uuidv7", re.compile(r"uuidv7", re.IGNORECASE)),
    ("data_plane", re.compile(r"data[-_]plane", re.IGNORECASE)),
    ("control_plane", re.compile(r"control[-_]plane", re.IGNORECASE)),
    ("cell_id", re.compile(r"\bcell_id\b", re.IGNORECASE)),
    ("internal_judge", re.compile(r"\bjev\b", re.IGNORECASE)),
    ("embeddings", re.compile(r"\bembeddings?\b", re.IGNORECASE)),
    ("pgvector", re.compile(r"pgvector", re.IGNORECASE)),
    ("onnx", re.compile(r"\bonnx\b", re.IGNORECASE)),
    ("cross_encoder", re.compile(r"cross[-_\s]?encoder", re.IGNORECASE)),
    ("cas_acronym", re.compile(r"\bCAS\b")),
    ("local_stack", re.compile(r"local[-_]stack", re.IGNORECASE)),
    ("private_repo", re.compile(r"oonga-studio/semcache", re.IGNORECASE)),
    ("server_timing", re.compile(r"server[-_]timing", re.IGNORECASE)),
    ("operator_route", re.compile(r"/v1/operator", re.IGNORECASE)),
    ("internal_domain", re.compile(r"semcache\.dev", re.IGNORECASE)),
)


def test_should_have_zero_internal_ip_leaks_in_src_readme_and_metadata() -> None:
    targets: list[Path] = sorted((REPO_ROOT / "src").rglob("*.py"))
    targets.extend(
        [
            REPO_ROOT / "README.md",
            REPO_ROOT / "pyproject.toml",
            REPO_ROOT / "testdata" / "crypto_v1.json",
        ]
    )
    assert len(targets) >= 9, "expected all SDK source modules, README, pyproject, and fixtures"

    violations: list[str] = []
    for path in targets:
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(REPO_ROOT)
        for label, pattern in _FORBIDDEN_PATTERNS:
            for match in pattern.finditer(text):
                line_no = text.count("\n", 0, match.start()) + 1
                violations.append(f"{rel}:{line_no} matched {label}: {match.group(0)!r}")

    assert violations == [], "IP-leak scan failed:\n" + "\n".join(violations)


def test_should_include_pep561_marker_and_omit_internal_timing_hooks() -> None:
    assert (REPO_ROOT / "src" / "semcache_sdk" / "py.typed").is_file()
    assert not hasattr(Client, "last_server_timing")
    assert not hasattr(AsyncClient, "last_server_timing")
