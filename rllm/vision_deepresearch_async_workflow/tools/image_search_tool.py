import asyncio
import json
import os
import time
from typing import Any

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


def _get_int_env(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        return int(raw_value)
    except (TypeError, ValueError):
        return default


class ImageSearchTool(DeepResearchTool):
    """Image search tool using Serper Images API."""

    RESULT_LIMIT = 5
    DEFAULT_CANDIDATE_LIMIT = 15
    REQUEST_TIMEOUT = 60
    MAX_ATTEMPTS = 3
    IMAGE_DOWNLOAD_TIMEOUT = 15

    def __init__(self):
        super().__init__(
            name="image_search",
            description="Search for images based on text descriptions. Returns relevant images with titles and source URLs.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Description of the desired images - be specific about what you want to find.",
                    },
                },
                "required": ["query"],
            },
        )
        self.serp_api_key = os.getenv("SERPER_API_KEY")
        self.image_search_url = os.getenv(
            "SERPER_IMAGES_URL", "https://google.serper.dev/images"
        )
        self.request_timeout = _get_int_env(
            "IMAGE_SEARCH_REQUEST_TIMEOUT_SECONDS",
            self.REQUEST_TIMEOUT,
        )
        self.max_attempts = _get_int_env(
            "IMAGE_SEARCH_MAX_ATTEMPTS",
            self.MAX_ATTEMPTS,
        )
        self.image_download_timeout = _get_int_env(
            "IMAGE_SEARCH_DOWNLOAD_TIMEOUT_SECONDS",
            self.IMAGE_DOWNLOAD_TIMEOUT,
        )
        self.candidate_limit = max(
            self.RESULT_LIMIT,
            _get_int_env(
                "IMAGE_SEARCH_MAX_CANDIDATES",
                self.DEFAULT_CANDIDATE_LIMIT,
            ),
        )
        self.max_validation_attempts = max(
            self.RESULT_LIMIT,
            _get_int_env(
                "IMAGE_SEARCH_MAX_VALIDATION_ATTEMPTS",
                self.candidate_limit,
            ),
        )
        self.download_concurrency = max(
            1,
            _get_int_env("IMAGE_SEARCH_DOWNLOAD_CONCURRENCY", 4),
        )
        self.proxies = self._get_requests_proxies()

    async def _download_and_validate_image(self, image: dict, semaphore: asyncio.Semaphore) -> dict | None:
        image_url = image.get("imageUrl", "")
        if not image_url:
            return None

        async with semaphore:
            try:
                img_base64 = await self._run_blocking(
                    lambda u=image_url: download_image_as_base64(
                        u, timeout=self.image_download_timeout
                    )
                )
                if not img_base64:
                    return None

                is_valid, clean_b64, err_msg = validate_and_filter_image(img_base64)
                if not is_valid or not clean_b64:
                    log_tool_event(
                        "ImageSearch",
                        "SkipInvalidImage",
                        f"url={image_url}",
                        error=err_msg,
                        level="WARNING",
                    )
                    return None

                mime_type = detect_image_format(clean_b64)
                return {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{mime_type};base64,{clean_b64}"
                    },
                    "title": image.get("title", ""),
                    "source_url": image.get("link", ""),
                }
            except UnsupportedImageSourceError as e:
                log_tool_event(
                    "ImageSearch",
                    "SkipUnsupportedImageUrl",
                    f"url={image_url}",
                    error=str(e),
                    level="INFO",
                )
                return None
            except Exception as e:
                log_tool_event(
                    "ImageSearch",
                    "DownloadFailed",
                    f"url={image_url}",
                    error=f"{type(e).__name__}: {e}",
                    level="WARNING",
                )
                return None

    async def call(self, query: str, **kwargs) -> Any:
        """Execute image search.

        Args:
            query: Text description of desired images.

        Returns:
            List of image result dicts with type, image_url, title, source_url.
            Returns a string error message on failure.
        """
        start_time = time.time()
        tool_args = {"query": query}
        try:
            if not self.serp_api_key:
                msg = (
                    "[ImageSearch - API Key Required]\n"
                    "Set SERPER_API_KEY to enable image search.\n"
                    f"Query was: '{query}'"
                )
                log_tool_event(
                    "ImageSearch", "APIKeyMissing", f"query={query}", level="ERROR"
                )
                log_tool_completion(
                    self.name, tool_args, result=msg, start_time=start_time
                )
                return msg

            try:
                import requests
            except ImportError:
                result = "[ImageSearch] Please install requests: pip install requests"
                log_tool_completion(
                    self.name, tool_args, result=result, start_time=start_time
                )
                return result

            headers = {
                "X-API-KEY": self.serp_api_key,
                "Content-Type": "application/json",
            }
            payload = json.dumps({"q": query, "num": self.candidate_limit})

            def send_request():
                return requests.post(
                    self.image_search_url,
                    headers=headers,
                    data=payload,
                    timeout=self.request_timeout,
                    proxies=self.proxies,
                )

            try:
                resp = await run_with_retries_async(
                    send_request,
                    attempts=self.max_attempts,
                    delay=1,
                    executor=self.executor,
                    tool_name="ImageSearch",
                    operation=f"query={query}",
                )
            except Exception as exc:
                result = f"Image search failed for '{query}': {exc}"
                log_tool_completion(
                    self.name, tool_args, result=result, start_time=start_time
                )
                return result

            if resp.status_code != 200:
                result = f"Image search returned HTTP {resp.status_code} for '{query}'"
                log_tool_completion(
                    self.name, tool_args, result=result, start_time=start_time
                )
                return result

            try:
                data = resp.json()
            except Exception:
                result = f"Image search returned invalid JSON for '{query}'"
                log_tool_completion(
                    self.name, tool_args, result=result, start_time=start_time
                )
                return result

            images = data.get("images", [])
            if not images:
                result = f"No images found for: {query}"
                log_tool_completion(
                    self.name, tool_args, result=result, start_time=start_time
                )
                return result

            candidate_images = images[: self.max_validation_attempts]
            download_semaphore = asyncio.Semaphore(
                min(self.download_concurrency, max(1, len(candidate_images)))
            )
            validated_results = await asyncio.gather(
                *[
                    self._download_and_validate_image(image, download_semaphore)
                    for image in candidate_images
                ]
            )
            message_list = [
                result for result in validated_results if result is not None
            ][: self.RESULT_LIMIT]

            if not message_list:
                result = f"No valid images found for: {query}"
                log_tool_completion(
                    self.name, tool_args, result=result, start_time=start_time
                )
                return result

            log_tool_completion(
                self.name, tool_args, result=message_list, start_time=start_time
            )
            return message_list
        except Exception as e:
            error_msg = f"Image search failed: {e}"
            log_tool_completion(
                self.name,
                tool_args,
                error=f"{type(e).__name__}: {e}",
                start_time=start_time,
            )
            return error_msg
