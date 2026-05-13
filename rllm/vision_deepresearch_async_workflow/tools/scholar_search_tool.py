import json
import os
import time

from vision_deepresearch_async_workflow.tools.shared import (
    DeepResearchTool,
    get_cache_async,
    get_cache_key,
    log_tool_completion,
    log_search,
    log_tool_event,
    run_with_retries_async,
    set_cache_async,
)


class ScholarSearchTool(DeepResearchTool):
    """Academic literature search tool using Serper Scholar API."""

    MAX_RESULTS = 10
    REQUEST_TIMEOUT = 60

    def __init__(self):
        super().__init__(
            name="scholar_search",
            description="Search for scholarly articles, research papers, and academic publications. Use scholarly terms and keywords for best results.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The academic search query - use scholarly terms and keywords.",
                    },
                },
                "required": ["query"],
            },
        )
        self.serp_api_key = os.getenv("SERPER_API_KEY")
        self.scholar_url = os.getenv(
            "SERPER_SCHOLAR_URL", "https://google.serper.dev/scholar"
        )
        self.proxies = self._get_requests_proxies()

    async def call(self, query: str, **kwargs) -> str:
        """Execute academic search via Serper Scholar API.

        Args:
            query: Academic search query string.

        Returns:
            Formatted search results as a string.
        """
        start_time = time.time()
        tool_args = {"query": query}
        try:
            if not self.serp_api_key:
                msg = (
                    "[ScholarSearch - API Key Required]\n"
                    "Set SERPER_API_KEY environment variable to enable scholar search.\n"
                    f"Query was: '{query}'"
                )
                log_tool_event(
                    "ScholarSearch", "APIKeyMissing", f"query={query}", level="ERROR"
                )
                log_tool_completion(
                    self.name, tool_args, result=msg, start_time=start_time
                )
                return msg

            try:
                import requests
            except ImportError:
                result = "[ScholarSearch] Please install requests: pip install requests"
                log_tool_completion(
                    self.name, tool_args, result=result, start_time=start_time
                )
                return result

            cache_key = get_cache_key(f"scholar:{query}")
            cached = await get_cache_async(
                "text_search", cache_key, executor=self.executor
            )
            if cached:
                log_tool_completion(
                    self.name, tool_args, result=cached, start_time=start_time
                )
                return cached

            headers = {
                "X-API-KEY": self.serp_api_key,
                "Content-Type": "application/json",
            }
            payload = json.dumps({"q": query, "num": self.MAX_RESULTS})

            def send_request():
                return requests.post(
                    self.scholar_url,
                    headers=headers,
                    data=payload,
                    timeout=self.REQUEST_TIMEOUT,
                    proxies=self.proxies,
                )

            try:
                resp = await run_with_retries_async(
                    send_request,
                    attempts=3,
                    delay=1,
                    executor=self.executor,
                    tool_name="ScholarSearch",
                    operation=f"query={query}",
                )
            except Exception as exc:
                error_message = f"Scholar search failed for '{query}': {exc}"
                log_search("Scholar", "Exception", query, error=error_message)
                log_tool_completion(
                    self.name,
                    tool_args,
                    result=error_message,
                    start_time=start_time,
                )
                return error_message

            if resp.status_code != 200:
                error_message = f"HTTP {resp.status_code}: {resp.text}"
                log_search("Scholar", "HTTPError", query, error=error_message)
                result = f"Scholar search returned HTTP {resp.status_code} for '{query}'"
                log_tool_completion(
                    self.name, tool_args, result=result, start_time=start_time
                )
                return result

            try:
                data = resp.json()
            except Exception:
                result = f"Scholar search returned invalid JSON for '{query}'"
                log_tool_completion(
                    self.name, tool_args, result=result, start_time=start_time
                )
                return result

            items = data.get("organic", [])
            if not items:
                result = f"Result from scholar search query: {query}\nNo results found."
                log_tool_completion(
                    self.name, tool_args, result=result, start_time=start_time
                )
                return result

            parts = [f"Result from scholar search query: {query}"]
            for idx, page in enumerate(items[: self.MAX_RESULTS]):
                entry = (
                    f"<page{idx}>:\n"
                    f"title:{page.get('title', '')}\n"
                    f"url:{page.get('link', '')}\n"
                    f"snippet:{page.get('snippet', '')}\n"
                    f"publication:{page.get('publication', '')}"
                )
                parts.append(entry)

            result = "\n".join(parts)
            await set_cache_async(
                "text_search", cache_key, query, result, executor=self.executor
            )

            log_tool_completion(
                self.name, tool_args, result=result, start_time=start_time
            )
            return result
        except Exception as e:
            error_msg = f"Scholar search failed: {e}"
            log_tool_completion(
                self.name,
                tool_args,
                error=f"{type(e).__name__}: {e}",
                start_time=start_time,
            )
            return error_msg
