# semcache-sdk

[![CI](https://github.com/semcache-io/semcache-python/actions/workflows/ci.yml/badge.svg)](https://github.com/semcache-io/semcache-python/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/semcache-sdk.svg)](https://pypi.org/project/semcache-sdk/)
[![Python 3.11+](https://img.shields.io/pypi/pyversions/semcache-sdk.svg)](https://pypi.org/project/semcache-sdk/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Official Python SDK for [Semcache](https://semcache.io) — semantic and exact caching for LLM, RAG, and AI agent responses, with versioned knowledge bundles and optional client-side AES-256-GCM encryption.

- **Python 3.11+** with strict PEP 561 typing (`py.typed`)
- **Sync & Async** clients (`Client` and `AsyncClient`)
- **Porcelain handles** (`client.cache(...)` and `cache.bundle(...)`) with optional **observe-only shadow mode** (`mode="observe"`)
- **Zero-extra-dependency integrations (`semcache_sdk.integrations`)** for OpenAI Responses & Chat Completions, Anthropic Messages, LangGraph / agent nodes & tools, and LlamaIndex query engines
- **Graceful degradation** in `get_or_set` so cache outages never take down your LLM path
- **Client-side answer encryption** (AES-256-GCM via `Keyring` with seamless key rotation)

## Installation

```bash
pip install semcache-sdk
```

Or with [uv](https://docs.astral.sh/uv/):

```bash
uv add semcache-sdk
```

## Copyable Prompt for Your AI Coding Agent

Paste this into Claude Code, Cursor, Codex, or your coding agent to integrate `semcache-sdk` cleanly into a Python service:

```text
Integrate the official Semcache Python SDK (`semcache-sdk`, import `semcache_sdk`) to cache our repetitive LLM/RAG answers:

1. Install `semcache-sdk` (Python 3.11+, typed sync `Client` and async `AsyncClient`).
2. Read `SEMCACHE_API_KEY` and `SEMCACHE_CACHE_ID` from environment variables (plus optional `SEMCACHE_REGION` or `SEMCACHE_ENCRYPTION_KEY`); never hardcode secrets.
3. Reuse one `Client` or `AsyncClient` (as a context manager or app-lifetime resource), bind a cache handle via `client.cache(cache_id, default_expire_in_seconds=..., keyring=...)`, and scope document bundles via `cache.bundle(bundle_id, bundle_version)`.
4. Wrap our LLM call with `bundle.get_or_set(question, produce)` returning `ProducedAnswer(answer=...)` so cache hits return immediately and transient lookup errors fail open to `produce`.
5. For RAG or document Q&A, compute a deterministic `bundle_version([(name, content), ...])` whenever source documents change instead of overwriting old versions in place.
6. Return `ProducedAnswer(answer=..., cacheable=False)` for errors, fallback text, or user-private data that must not be shared.
7. Respect SDK invariants: pass either `region` or `endpoint` (never both), and either `expire_in_seconds` or `expire_at` (never both). Let `unauthorized`, `forbidden`, and `wrong_region` errors surface clearly.
8. Add tests covering hit, miss + store, `cacheable=False`, and graceful degradation, then run pytest/typechecks.
```

## Quickstart (Porcelain API)

Bind your cache and document bundle once, then wrap your LLM call with `get_or_set`. Repeated and paraphrased questions hit the cache in milliseconds instead of paying for another LLM round trip.

```python
import os
from semcache_sdk import Client, GetOrSetHit, ProducedAnswer, bundle_version

doc_version = bundle_version([
    ("handbook.md", "Refunds are available within 14 days of purchase."),
    ("faq.md", "Annual plans can be canceled any time before renewal."),
])

with Client(api_key=os.environ["SEMCACHE_API_KEY"]) as client:
    cache = client.cache(
        os.environ["SEMCACHE_CACHE_ID"],
        default_expire_in_seconds=86_400,  # 24h default TTL
    )
    docs = cache.bundle("customer-handbook", doc_version)

    outcome = docs.get_or_set(
        "How many days do I have to request a refund?",
        lambda: ProducedAnswer(
            answer="You can request a refund within 14 days of purchase.",
        ),
    )

    if isinstance(outcome, GetOrSetHit):
        print(f"Cache hit ({outcome.matched_by}, p={outcome.probability:.2f}): {outcome.answer}")
    else:
        print(f"Cache miss (stored={outcome.stored}, degraded={outcome.degraded}): {outcome.answer}")
```

When a document changes, compute a new `bundle_version(...)` and switch handles with `.version(...)`:

```python
v2 = docs.version("v2")
diff = docs.diff("v1", "v2", "How many days do I have to request a refund?")
print("Answer changed:", diff.answer_changed)
```

## Async Quickstart

`AsyncClient` mirrors the entire synchronous API with `async`/`await` and `async for` auto-pagination:

```python
import asyncio
import os
from semcache_sdk import AsyncClient, ProducedAnswer

async def main() -> None:
    async with AsyncClient(api_key=os.environ["SEMCACHE_API_KEY"]) as client:
        cache = client.cache(os.environ["SEMCACHE_CACHE_ID"])
        bundle = cache.bundle("customer-handbook", "v1")

        async def call_llm() -> ProducedAnswer:
            return ProducedAnswer("Refunds are available within 14 days.")

        outcome = await bundle.get_or_set("What is the refund policy?", call_llm)
        print(outcome.answer)

        async for entry in bundle.iter_entries(include_answers=True, page_size=100):
            print(entry.question, "->", entry.answer)

asyncio.run(main())
```

## Observe-Only (Shadow Mode) Rollout

Measure real hit rate and inspect side-by-side answer quality on live traffic before serving a single cached answer to users. Set `mode="observe"` on `client.cache(...)` or per call; your LLM always runs and its live output is always returned while Semcache shadows lookups, seeds misses, and reports `{hit, cached_answer, live_answer, lookup_latency_ms}` to `on_observe`:

```python
import os
from semcache_sdk import Client, ObserveEvent, ProducedAnswer

def log_shadow(ev: ObserveEvent) -> None:
    print({"shadow_hit": ev.hit, "matched_by": ev.matched_by, "ms": ev.lookup_latency_ms})

with Client(api_key=os.environ["SEMCACHE_API_KEY"]) as client:
    cache = client.cache(
        os.environ["SEMCACHE_CACHE_ID"],
        default_expire_in_seconds=86_400,
        mode="active" if os.getenv("SEMCACHE_MODE") == "active" else "observe",
        on_observe=log_shadow,
    )
    bundle = cache.bundle("customer-handbook", "v2026.1")
    outcome = bundle.get_or_set(
        "What is the refund policy?",
        lambda: ProducedAnswer("Refunds are available within 14 days."),
    )
```

Flip `SEMCACHE_MODE=active` when ready to serve verified hits in under 100 ms and skip repeat LLM calls.

## Framework & LLM Client Integrations (`semcache_sdk.integrations`)

All integrations are duck-typed with zero mandatory extra dependencies and work with both sync and async clients, `mode="observe"`, and client-side `Keyring` encryption:

```python
import os
from openai import OpenAI
from anthropic import Anthropic
from semcache_sdk import Client
from semcache_sdk.integrations import (
    SemcacheQueryEngine,
    cached_anthropic_message,
    cached_openai_response,
    semcache_node,
    semcache_tool,
)

semcache = Client(api_key=os.environ["SEMCACHE_API_KEY"])
bundle = semcache.cache(os.environ["SEMCACHE_CACHE_ID"], default_expire_in_seconds=86_400).bundle(
    "policy-44cfr", "v2024"
)

# 1. OpenAI Responses API (also available: cached_openai_chat & async_* variants)
res = cached_openai_response(
    bundle,
    OpenAI(),
    question="What is the flood deductible?",
    model="gpt-5-mini",
    input="Answer from the policy: What is the flood deductible?",
)

# 2. Anthropic Messages API (skips tool_use blocks automatically)
msg = cached_anthropic_message(
    bundle,
    Anthropic(),
    question="What is the flood deductible?",
    model="claude-sonnet-4-6",
    max_tokens=512,
    messages=[{"role": "user", "content": "What is the flood deductible?"}],
)

# 3. LangGraph node wrapper (preserves extra state keys on misses, skips LLM on hits)
cached_qa_node = semcache_node(bundle, my_rag_node)

# 4. Read-only agent tool wrapper (LangGraph / LangChain / PydanticAI / OpenAI Agents SDK)
cached_lookup = semcache_tool(bundle, lookup_policy_answer)

# 5. LlamaIndex query engine wrapper (with .with_version(...) on doc updates)
cached_engine = SemcacheQueryEngine(index.as_query_engine(), bundle)
response = cached_engine.query("What is the flood deductible?")
```

## TTL & Expiration

Set a default TTL on a scoped cache handle, or override it per write with `expire_in_seconds` or an explicit `expire_at` timestamp (mutually exclusive):

```python
from datetime import UTC, datetime, timedelta
from semcache_sdk import ProducedAnswer

cache = client.cache(cache_id, default_expire_in_seconds=3600)

# Uses cache default (3600s)
cache.set("handbook", "What is the SLA?", "99.9% uptime.")

# Delete only a reviewed revision (returns False if the entry changed)
cache.delete("handbook", "What is the SLA?", if_revision=1)

# Override with a shorter relative TTL
cache.set("handbook", "What is today's status?", "All systems green.", expire_in_seconds=300)

# Override with an absolute UTC expiration timestamp
cache.set(
    "handbook",
    "When does the Q1 promo end?",
    "March 31.",
    expire_at=datetime.now(UTC) + timedelta(days=7),
)

# Inside get_or_set, control cacheability and TTL per produced answer
cache.get_or_set(
    "handbook",
    "What is my account balance?",
    lambda: ProducedAnswer("Your balance is $42.00.", cacheable=False),
)
```

## Client-Side Encryption

For encrypted caches, answers are encrypted locally with client-side answer encryption (AES-256-GCM) before leaving your application and decrypted locally on reads. Your encryption keys never leave your infrastructure. Semcache still sees question text, bundle IDs, versions, encrypted answer size, and a per-cache equality digest (used to check whether two answers in the same cache match without reading them).

```python
import os
from semcache_sdk import Client, Keyring

# Generate a new 256-bit key once and store it in your secrets manager
new_key_b64 = Keyring.generate_key_base64()

# Configure active key and optional previous keys for zero-downtime key rotation
previous_key = os.getenv("SEMCACHE_PREVIOUS_KEY")
keyring = Keyring(
    current=os.environ["SEMCACHE_ENCRYPTION_KEY"],
    previous=[previous_key] if previous_key else [],
)

# Attach at the client level or override per cache handle
with Client(api_key=os.environ["SEMCACHE_API_KEY"]) as client:
    secure_cache = client.cache(os.environ["SEMCACHE_ENCRYPTED_CACHE_ID"], keyring=keyring)
    secure_cache.set("contracts/acme", "What is the termination notice?", "30 days written notice.")
    hit = secure_cache.get("contracts/acme", "How much notice to terminate?")
    if hit.candidates:
        print(hit.candidates[0].answer)
```

## Multi-Region

By default, requests target `https://api.semcache.io`. You can pin a client to a specific regional endpoint using `region` (mutually exclusive with `endpoint`) or discover available regions dynamically:

```python
from semcache_sdk import Client, SemcacheError

with Client(api_key="...", region="eu-central-1") as client:
    regions = client.list_regions()
    for r in regions.regions:
        print(r.id, r.endpoint, r.accepts_new_caches)

    try:
        client.get(cache_id, bundle_id="docs", question="What is the SLA?")
    except SemcacheError as err:
        if err.kind == "wrong_region" and err.endpoint:
            print(f"Cache is hosted in {err.region}: {err.endpoint}")
```

For multi-region apps connecting through the global endpoint (`https://api.semcache.io`), opt in to `follow_region_redirects=True` on `Client` or `AsyncClient` to automatically follow verified regional `421` redirects (at most once per call) and cache the resolved endpoint per `cache_id`:

```python
with Client(api_key="...", follow_region_redirects=True) as client:
    client.get(cache_id, bundle_id="docs", question="What is the SLA?")
```

## Graceful Degradation & Error Handling

`get_or_set` degrades gracefully on transient cache errors (`err.is_degradable()` — `unavailable`, `rate_limited`, `deadline_exceeded`, `internal`), invoking your `produce` callback and returning `GetOrSetMiss(..., degraded=True, stored=False, degrade_error=err)`. Non-degradable errors such as `401 unauthorized` or `421 wrong_region` propagate immediately.

Best-effort writes after a cache miss catch `SemcacheError` and return `GetOrSetMiss(..., stored=False, store_error=err)` so your application still returns the freshly produced answer.

## Plumbing API

For direct, explicit control over core cache, bundle metadata, and Golden Lock calls, use `Client` or `AsyncClient` directly:

| Method | Endpoint |
|---|---|
| `list_regions()` | `GET /v1/regions` |
| `get(cache_id, ...)` | `POST /v1/caches/{cache_id}/get` |
| `set(cache_id, ...)` | `POST /v1/caches/{cache_id}/set` |
| `delete(cache_id, ...)` | `POST /v1/caches/{cache_id}/delete` |
| `delete_bundle(cache_id, ...)` | `POST /v1/caches/{cache_id}/delete-bundle` |
| `delete_version(cache_id, ...)` | `POST /v1/caches/{cache_id}/delete-version` |
| `diff(cache_id, ...)` | `POST /v1/caches/{cache_id}/diff` |
| `list_entries(cache_id, ...)` | `POST /v1/caches/{cache_id}/entries` |
| `list_bundles(cache_id, ...)` | `POST /v1/caches/{cache_id}/bundles` |
| `bundle_versions(cache_id, ...)` | `POST /v1/caches/{cache_id}/versions` |
| `upsert_bundle_metadata(cache_id, ...)` | `POST /v1/caches/{cache_id}/bundles/metadata` |
| `golden_lock`, `golden_approve`, `golden_unlock`, `golden_freeze`, `golden_unfreeze`, `golden_status`, `golden_list`, `golden_review`, `golden_history`, `golden_copy_version` | `/v1/caches/{cache_id}/golden-lock/*` |

Additional helpers available on clients and handles:
- `get_or_set(...)` — read-through helper with `get_timeout`, graceful degradation, and best-effort write
- `iter_entries(...)`, `iter_bundles(...)`, `iter_bundle_versions(...)` — lazy auto-paginating iterators
- `delete_bundles(cache_id, bundle_ids, concurrency=8)` — bounded-concurrency batch deletion
- Conditional writes on `set(...)` using `only_if_new=True`, `if_match=etag`, or `if_revision=n` (never retried on transient failures)
- Custom retry policies via `RetryPolicy(max_attempts=3, initial_backoff=0.1, max_backoff=1.0)`

## Official Semcache Packages

| Package | Registry | Repo |
|---|---|---|
| TypeScript SDK (`@semcache/sdk`) | [npm](https://www.npmjs.com/package/@semcache/sdk) | [semcache-io/semcache-typescript](https://github.com/semcache-io/semcache-typescript) |
| Python SDK (`semcache-sdk`) | [PyPI](https://pypi.org/project/semcache-sdk/) | [semcache-io/semcache-python](https://github.com/semcache-io/semcache-python) |
| Rust SDK (`semcache-sdk`) | [crates.io](https://crates.io/crates/semcache-sdk) | [semcache-io/semcache-rust](https://github.com/semcache-io/semcache-rust) |
| Go SDK (`semcache-go`) | [pkg.go.dev](https://pkg.go.dev/github.com/semcache-io/semcache-go) | [semcache-io/semcache-go](https://github.com/semcache-io/semcache-go) |
| MCP Server (`@semcache/mcp`) | [npm](https://www.npmjs.com/package/@semcache/mcp) | [semcache-io/semcache-mcp](https://github.com/semcache-io/semcache-mcp) |

## Documentation & Support

- Documentation: [semcache.io/docs](https://semcache.io/docs)
- Issues: [github.com/semcache-io/semcache-python/issues](https://github.com/semcache-io/semcache-python/issues)

## License

MIT © 2026 Oonga Studio LTD. See [LICENSE](LICENSE).
