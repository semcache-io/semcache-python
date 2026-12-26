from __future__ import annotations

from pathlib import Path

from semcache_sdk import AsyncClient, Client

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_should_include_pep561_marker_and_omit_internal_timing_hooks() -> None:
    assert (REPO_ROOT / "src" / "semcache_sdk" / "py.typed").is_file()
    assert (REPO_ROOT / "README.md").is_file()
    assert (REPO_ROOT / "pyproject.toml").is_file()
    assert (REPO_ROOT / "testdata" / "crypto_v1.json").is_file()
    assert not hasattr(Client, "last_server_timing")
    assert not hasattr(AsyncClient, "last_server_timing")
