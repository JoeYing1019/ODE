"""Visit tool implementation using Jina Reader."""

from __future__ import annotations

import os
import re
import time
from typing import Any
from urllib.parse import quote, urljoin, urlparse

from vision_deepresearch_async_workflow.tools.image_utils import (
    UnsupportedImageSourceError,
    detect_image_format,
    download_image_as_base64,
    validate_and_filter_image,
)

from vision_deepresearch_async_workflow.tools.shared import (
    DeepResearchTool,
    get_cache_async,
    get_cache_key,
    log_tool_completion,
    log_tool_event,
    run_with_retries_async,
    set_cache_async,
)


def _get_float_env(name: str, default: float) -> float:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        return float(raw_value)
    except (TypeError, ValueError):
        return default


class VisitFetchTool(DeepResearchTool):
    """Read public web pages through Jina Reader.

    The internal Fetch service used in the research environment is intentionally
    not included in this release. Jina Reader is reproducible and works well for
    public text-heavy pages, but may be weaker on JS-heavy, anti-bot, or rich
    multimodal pages.
    """

    MAX_CONTENT_CHARS = 50000
    MODE_TEXT = "text"
    MODE_MULTIMODAL = "multimodal"

    def __init__(self):
        super().__init__(
            name="visit",
            description="Read and extract content from URLs using Jina Reader. Returns clean readable text.",
            parameters={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The URL of the webpage to visit (must start with http or https).",
                    },
                    "goal": {
                        "type": "string",
                        "description": "The specific information goal for visiting the webpage (optional).",
                    },
                },
                "required": ["url"],
            },
        )
        self.jina_api_key = os.getenv("JINA_API_KEY", "").strip()
        self.reader_base_url = os.getenv("JINA_READER_BASE_URL", "https://r.jina.ai").rstrip("/")
        self.request_timeout = max(1.0, _get_float_env("VISIT_FETCH_TIMEOUT_SECONDS", 60.0))
        self.max_content_chars = max(1000, int(_get_float_env("VISIT_MAX_CONTENT_CHARS", self.MAX_CONTENT_CHARS)))
        self.output_mode = self._normalize_output_mode(
            os.getenv("VISIT_FETCH_OUTPUT_MODE", self.MODE_TEXT)
        )
        self.max_images = max(0, int(_get_float_env("VISIT_FETCH_MAX_IMAGES", 3)))
        self.image_download_timeout = max(1.0, _get_float_env("VISIT_FETCH_IMAGE_DOWNLOAD_TIMEOUT_SECONDS", 15.0))
        self.proxies = self._get_requests_proxies()

    def _normalize_output_mode(self, mode: str | None) -> str:
        normalized = str(mode or self.MODE_TEXT).strip().lower()
        if normalized in {"mm", "image", "images"}:
            return self.MODE_MULTIMODAL
        if normalized not in {self.MODE_TEXT, self.MODE_MULTIMODAL}:
            return self.MODE_TEXT
        return normalized

    def set_output_mode(self, mode: str) -> None:
        self.output_mode = self._normalize_output_mode(mode)

    async def call(self, url: str | list = "", goal: str = "", **kwargs) -> Any:
        start_time = time.time()
        tool_args = {"url": url, "goal": goal, "output_mode": self.output_mode}
        try:
            if isinstance(url, list):
                url = url[0] if url else ""
            normalized_url = self._normalize_url(str(url or "").strip())
            if not normalized_url:
                result = "[Visit] No valid URL provided"
                log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
                return result

            cache_key = get_cache_key(f"jina:{normalized_url}")
            cached = await get_cache_async("text_visit", cache_key, executor=self.executor)
            if cached:
                result = f"Content from {normalized_url}:\n\n{cached}"
                log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
                return result

            try:
                import requests
            except ImportError:
                result = "[Visit] Please install requests: pip install requests"
                log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
                return result

            reader_url = self._build_reader_url(normalized_url)
            headers = {
                "Accept": "text/plain",
                "X-Return-Format": "markdown",
            }
            if self.jina_api_key:
                headers["Authorization"] = f"Bearer {self.jina_api_key}"

            def send_request():
                return requests.get(
                    reader_url,
                    headers=headers,
                    timeout=self.request_timeout,
                    proxies=self.proxies,
                )

            try:
                resp = await run_with_retries_async(
                    send_request,
                    attempts=3,
                    delay=1,
                    executor=self.executor,
                    tool_name="Visit",
                    operation=f"url={normalized_url}",
                )
            except Exception as exc:
                result = f"Link reading failed. URL: {normalized_url}. Error: {exc}"
                log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
                return result

            if resp.status_code != 200:
                result = (
                    f"Link reading failed. URL: {normalized_url}. "
                    f"HTTP {resp.status_code}: {resp.text[:500]}"
                )
                log_tool_event("Visit/Jina", "HTTPError", f"url={normalized_url}", error=result, level="WARNING")
                log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
                return result

            content = self._clean_content(resp.text)
            if len(content) > self.max_content_chars:
                omitted = len(content) - self.max_content_chars
                content = content[: self.max_content_chars] + f"\n...[visit content truncated, omitted {omitted} chars]..."

            await set_cache_async("text_visit", cache_key, normalized_url, content, executor=self.executor)
            result = self._format_result(normalized_url, content)
            log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
            return result
        except Exception as exc:
            error_msg = f"Visit failed: {exc}"
            log_tool_completion(
                self.name,
                tool_args,
                error=f"{type(exc).__name__}: {exc}",
                start_time=start_time,
            )
            return error_msg

    def _normalize_url(self, url: str) -> str:
        if not url:
            return ""
        parsed = urlparse(url)
        if not parsed.scheme:
            url = f"https://{url}"
            parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"}:
            return ""
        return url

    def _build_reader_url(self, url: str) -> str:
        return f"{self.reader_base_url}/{quote(url, safe=':/?&=#%')}"

    def _format_result(self, page_url: str, content: str) -> Any:
        text_result = (
            f"Content from {page_url}:\n\n{content}"
            if content.strip()
            else f"No content found at {page_url}"
        )
        if self.output_mode != self.MODE_MULTIMODAL:
            return text_result

        message_list: list[dict] = [{"type": "text", "text": text_result}]
        for image_url in self._extract_markdown_image_urls(content, page_url)[: self.max_images]:
            image_entry = self._download_visit_image_entry(image_url)
            if image_entry:
                message_list.append(image_entry)
            else:
                message_list.append({"type": "text", "text": f"![image]({image_url})"})
        return message_list

    def _extract_markdown_image_urls(self, markdown: str, page_url: str) -> list[str]:
        urls: list[str] = []
        seen: set[str] = set()
        for match in re.finditer(r"!\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)", markdown or ""):
            raw_url = match.group(1).strip("<>")
            if not raw_url or raw_url.startswith("data:"):
                continue
            image_url = urljoin(page_url, raw_url)
            if image_url not in seen:
                seen.add(image_url)
                urls.append(image_url)
        return urls

    def _download_visit_image_entry(self, url: str) -> dict | None:
        try:
            b64 = download_image_as_base64(
                url,
                timeout=int(self.image_download_timeout),
            )
            is_valid, clean_b64, err = validate_and_filter_image(b64)
            if not is_valid or not clean_b64:
                log_tool_event("Visit", "SkipInvalidImage", f"url={url}", error=err, level="WARNING")
                return None
            mime = detect_image_format(clean_b64)
            return {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{clean_b64}"},
                "source_url": url,
            }
        except UnsupportedImageSourceError as exc:
            log_tool_event("Visit", "SkipUnsupportedImageUrl", f"url={url}", error=str(exc), level="INFO")
            return None
        except Exception as exc:
            log_tool_event("Visit", "DownloadFailed", f"url={url}", error=f"{type(exc).__name__}: {exc}", level="WARNING")
            return None

    def _clean_content(self, text: str) -> str:
        text = text or ""
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"\n{4,}", "\n\n\n", text)
        return text.strip()
