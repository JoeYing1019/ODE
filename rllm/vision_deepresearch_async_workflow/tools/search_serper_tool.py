"""Public web search tool backed by Google Search via Serper."""

from __future__ import annotations

import json
import os
import time
from urllib.parse import urlparse

from vision_deepresearch_async_workflow.tools.shared import (
    DeepResearchTool,
    get_cache_async,
    get_cache_key,
    log_search,
    log_tool_completion,
    log_tool_event,
    run_with_retries_async,
    set_cache_async,
)

_HF_SEARCH_FILTER_ENABLED = os.getenv(
    "DR_HF_SEARCH_FILTER_ENABLED", "1"
).strip().lower() not in {"0", "false", "no", "off"}
_BLOCKED_SEARCH_DOMAINS = tuple(
    domain.strip().lower()
    for domain in os.getenv(
        "DR_BLOCKED_SEARCH_DOMAINS",
        "huggingface.co,hf.co",
    ).split(",")
    if domain.strip()
)


def set_hf_search_filter_enabled(enabled: bool) -> None:
    """Enable or disable filtering of HF domains from search results."""

    global _HF_SEARCH_FILTER_ENABLED
    _HF_SEARCH_FILTER_ENABLED = bool(enabled)


def get_blocked_search_result_domains() -> tuple[str, ...]:
    """Return domains currently filtered from search results."""

    if not _HF_SEARCH_FILTER_ENABLED:
        return ()
    return _BLOCKED_SEARCH_DOMAINS


def _get_int_env(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        return int(raw_value)
    except (TypeError, ValueError):
        return default


def _domain_is_blocked(url: str) -> bool:
    if not _HF_SEARCH_FILTER_ENABLED or not url:
        return False
    netloc = urlparse(url).netloc.lower()
    if not netloc:
        return False
    return any(netloc == domain or netloc.endswith(f".{domain}") for domain in _BLOCKED_SEARCH_DOMAINS)


class SearchSerperTool(DeepResearchTool):
    """Google web search through Serper's public API."""

    MAX_RESULTS = 10
    REQUEST_TIMEOUT = 60

    def __init__(self):
        super().__init__(
            name="web_search",
            description="Search the web using Google Search. Returns titles, URLs, and snippets.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The web search query. Be specific and include key entities.",
                    },
                },
                "required": ["query"],
            },
        )
        self.serper_api_key = os.getenv("SERPER_API_KEY")
        self.search_url = os.getenv("SERPER_SEARCH_URL", "https://google.serper.dev/search")
        self.request_timeout = _get_int_env("WEB_SEARCH_REQUEST_TIMEOUT_SECONDS", self.REQUEST_TIMEOUT)
        self.max_results = max(1, _get_int_env("WEB_SEARCH_MAX_RESULTS", self.MAX_RESULTS))
        self.max_attempts = max(1, _get_int_env("WEB_SEARCH_MAX_ATTEMPTS", 3))
        self.proxies = self._get_requests_proxies()

    async def call(self, query: str, **kwargs) -> str:
        start_time = time.time()
        tool_args = {"query": query}
        try:
            query = str(query or "").strip()
            if not query:
                result = "[WebSearch] Empty query."
                log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
                return result

            if not self.serper_api_key:
                result = (
                    "[WebSearch - API Key Required]\n"
                    "Set SERPER_API_KEY to enable Google web search.\n"
                    f"Query was: '{query}'"
                )
                log_tool_event("WebSearch", "APIKeyMissing", f"query={query}", level="ERROR")
                log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
                return result

            cache_key = get_cache_key(f"web:{query}:{self.max_results}:{_HF_SEARCH_FILTER_ENABLED}")
            cached = await get_cache_async("text_search", cache_key, executor=self.executor)
            if cached:
                log_tool_completion(self.name, tool_args, result=cached, start_time=start_time)
                return cached

            try:
                import requests
            except ImportError:
                result = "[WebSearch] Please install requests: pip install requests"
                log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
                return result

            headers = {
                "X-API-KEY": self.serper_api_key,
                "Content-Type": "application/json",
            }
            payload = {"q": query, "num": self.max_results}

            def send_request():
                return requests.post(
                    self.search_url,
                    headers=headers,
                    data=json.dumps(payload),
                    timeout=self.request_timeout,
                    proxies=self.proxies,
                )

            try:
                resp = await run_with_retries_async(
                    send_request,
                    attempts=self.max_attempts,
                    delay=1,
                    executor=self.executor,
                    tool_name="WebSearch",
                    operation=f"query={query}",
                )
            except Exception as exc:
                result = f"Web search failed for '{query}': {exc}"
                log_search("Web", "Exception", query, error=result)
                log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
                return result

            if resp.status_code != 200:
                result = f"Web search returned HTTP {resp.status_code} for '{query}': {resp.text[:500]}"
                log_search("Web", "HTTPError", query, error=result)
                log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
                return result

            try:
                data = resp.json()
            except Exception:
                result = f"Web search returned invalid JSON for '{query}'"
                log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
                return result

            result = self._format_results(query, data)
            await set_cache_async("text_search", cache_key, query, result, executor=self.executor)
            log_search("Web", "Success", query, result=result)
            log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
            return result
        except Exception as exc:
            error_msg = f"Web search failed: {exc}"
            log_tool_completion(
                self.name,
                tool_args,
                error=f"{type(exc).__name__}: {exc}",
                start_time=start_time,
            )
            return error_msg

    def _format_results(self, query: str, data: dict) -> str:
        organic = data.get("organic") or []
        answer_box = data.get("answerBox") or {}
        knowledge_graph = data.get("knowledgeGraph") or {}

        parts = [f"Result from web search query: {query}"]
        if answer_box:
            answer = answer_box.get("answer") or answer_box.get("snippet") or answer_box.get("title")
            if answer:
                parts.append(f"Answer box: {answer}")
        if knowledge_graph:
            title = knowledge_graph.get("title", "")
            description = knowledge_graph.get("description", "")
            if title or description:
                parts.append(f"Knowledge graph: {title}\n{description}".strip())

        shown = 0
        for page in organic:
            link = page.get("link", "")
            if _domain_is_blocked(link):
                continue
            parts.append(
                f"<page{shown}>:\n"
                f"title:{page.get('title', '')}\n"
                f"url:{link}\n"
                f"snippet:{page.get('snippet', '')}"
            )
            shown += 1
            if shown >= self.max_results:
                break

        if shown == 0 and not answer_box and not knowledge_graph:
            parts.append("No results found.")
        return "\n".join(parts)
