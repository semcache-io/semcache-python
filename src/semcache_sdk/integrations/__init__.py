"""Zero-extra-dependency integration wrappers for Semcache Python SDK.

Provides bundle-scoped caching and observe-only rollout wrappers for:
- OpenAI Responses & Chat Completions (`cached_openai_response`, `cached_openai_chat`)
- Anthropic Messages (`cached_anthropic_message`)
- LangGraph / LangChain / agent nodes & tools (`semcache_node`, `semcache_tool`)
- LlamaIndex query engines (`SemcacheQueryEngine`, `AsyncSemcacheQueryEngine`)
- Custom LLM / RAG callables (`cached_qa`, `async_cached_qa`)
"""

from semcache_sdk.integrations._common import (
    CachedAnswer,
    async_cached_qa,
    cached_qa,
)
from semcache_sdk.integrations.anthropic import (
    async_cached_anthropic_message,
    cached_anthropic_message,
)
from semcache_sdk.integrations.langgraph import (
    async_semcache_node,
    async_semcache_tool,
    semcache_node,
    semcache_tool,
)
from semcache_sdk.integrations.llamaindex import (
    AsyncSemcacheQueryEngine,
    CachedQueryResponse,
    SemcacheQueryEngine,
)
from semcache_sdk.integrations.openai import (
    async_cached_openai_chat,
    async_cached_openai_response,
    cached_openai_chat,
    cached_openai_response,
)

__all__ = [
    "AsyncSemcacheQueryEngine",
    "CachedAnswer",
    "CachedQueryResponse",
    "SemcacheQueryEngine",
    "async_cached_anthropic_message",
    "async_cached_openai_chat",
    "async_cached_openai_response",
    "async_cached_qa",
    "async_semcache_node",
    "async_semcache_tool",
    "cached_anthropic_message",
    "cached_openai_chat",
    "cached_openai_response",
    "cached_qa",
    "semcache_node",
    "semcache_tool",
]
