"""Visual search tool backed by Google Lens via Serper."""

from __future__ import annotations

import base64
import io
import os
import time
import uuid
from typing import Any, Dict, List
from urllib.parse import quote

import requests
from PIL import Image

from vision_deepresearch_async_workflow.tools.image_utils import (
    detect_image_format,
    download_image_as_base64,
    parse_reference_id,
    resize_image_base64,
    validate_and_filter_image,
)
from vision_deepresearch_async_workflow.tools.shared import (
    DeepResearchTool,
    log_tool_completion,
    log_tool_event,
    run_blocking,
)


def _get_int_env(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        return int(raw_value)
    except (TypeError, ValueError):
        return default


def _get_bool_env(name: str, default: bool = False) -> bool:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "y", "on"}


class VisualSearchTool(DeepResearchTool):
    """Reverse image search through Serper Google Lens.

    Serper Lens needs a publicly reachable image URL. The released harness
    uploads transient visual-search inputs to a user-owned public GitHub repo
    through the GitHub Contents API, then passes the raw image URL to Lens.
    """

    def __init__(self):
        super().__init__(
            name="visual_search",
            description=(
                "Search for information about objects/scenes in an image using Google Lens. "
                "Identifies objects, landmarks, text, or similar images."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "reference_id": {
                        "type": "string",
                        "description": 'Image reference in format "<image: N>" where N is the image index.',
                    },
                    "region_of_interest": {
                        "type": "string",
                        "description": (
                            'Normalized ROI coordinates as "[x1, y1, x2, y2]" where 0 <= x,y <= 1. '
                            "If not provided, searches the entire image."
                        ),
                    },
                },
                "required": ["reference_id"],
            },
        )
        self.all_images: List[str] = []
        self.serper_api_key = os.getenv("SERPER_API_KEY")
        self.lens_url = os.getenv("SERPER_LENS_URL", "https://google.serper.dev/lens")
        self.request_timeout = _get_int_env("VISUAL_SEARCH_REQUEST_TIMEOUT_SECONDS", 120)
        self.image_download_timeout = _get_int_env("VISUAL_SEARCH_IMAGE_DOWNLOAD_TIMEOUT_SECONDS", 30)
        self.max_retries = max(1, _get_int_env("VISUAL_SEARCH_MAX_RETRIES", 3))
        self.max_results = max(1, _get_int_env("VISUAL_SEARCH_MAX_RESULTS", 5))
        self.max_validation_attempts = max(
            self.max_results,
            _get_int_env("VISUAL_SEARCH_MAX_VALIDATE_ATTEMPTS", self.max_results * 2),
        )
        self.max_image_resolution = _get_int_env("VISUAL_SEARCH_MAX_IMAGE_RESOLUTION", 1920)
        self.github_token = os.getenv("VISUAL_SEARCH_GITHUB_TOKEN") or os.getenv("GITHUB_TOKEN")
        self.github_repo = os.getenv("VISUAL_SEARCH_GITHUB_REPO", "").strip()
        self.github_branch = os.getenv("VISUAL_SEARCH_GITHUB_BRANCH", "main").strip() or "main"
        self.github_upload_dir = os.getenv("VISUAL_SEARCH_GITHUB_UPLOAD_DIR", "img").strip().strip("/")
        self.github_api_base_url = os.getenv(
            "VISUAL_SEARCH_GITHUB_API_BASE_URL", "https://api.github.com"
        ).strip().rstrip("/")
        self.github_raw_base_url = os.getenv(
            "VISUAL_SEARCH_GITHUB_RAW_BASE_URL", "https://raw.githubusercontent.com"
        ).strip().rstrip("/")
        self.github_upload_timeout = _get_int_env("VISUAL_SEARCH_GITHUB_UPLOAD_TIMEOUT_SECONDS", 30)
        self.validate_public_url = _get_bool_env("VISUAL_SEARCH_VALIDATE_PUBLIC_URL", False)
        self.proxies = self._get_requests_proxies()

    async def call(
        self,
        reference_id: str,
        region_of_interest: str | list | None = None,
        **kwargs,
    ) -> Any:
        start_time = time.time()
        tool_args = {"reference_id": reference_id, "region_of_interest": region_of_interest}
        try:
            if not self.serper_api_key:
                result = [{"type": "text", "text": "Visual search requires SERPER_API_KEY."}]
                log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
                return result

            image_index = parse_reference_id(reference_id)
            if image_index >= len(self.all_images):
                result = [
                    {
                        "type": "text",
                        "text": f"Image index {image_index} out of range (have {len(self.all_images)} images).",
                    }
                ]
                log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
                return result

            image_base64 = self.all_images[image_index]
            if "base64," in image_base64:
                image_base64 = image_base64.split("base64,", 1)[1]
            if not self._is_full_image(region_of_interest):
                image_base64 = self._crop_image_to_roi(image_base64, region_of_interest)
            if self.max_image_resolution > 0:
                image_base64 = resize_image_base64(image_base64, self.max_image_resolution)

            result = await run_blocking(
                lambda: self._google_lens_search_sync(image_base64),
                executor=self.executor,
            )
            log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
            return result
        except Exception as exc:
            error_msg = f"Google Lens search failed: {exc}"
            log_tool_completion(
                self.name,
                tool_args,
                error=f"{type(exc).__name__}: {exc}",
                start_time=start_time,
            )
            return [{"type": "text", "text": error_msg}]

    def _google_lens_search_sync(self, image_base64: str) -> list:
        image_url = self._make_searchable_image_url(image_base64)
        log_tool_event(
            "VisualSearch/Upload",
            "ImageUrlReady",
            f"backend=github url={image_url[:200]}",
        )
        payload = {"url": image_url}
        headers = {
            "X-API-KEY": self.serper_api_key,
            "Content-Type": "application/json",
        }
        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = requests.post(
                    self.lens_url,
                    headers=headers,
                    json=payload,
                    timeout=self.request_timeout,
                    proxies=self.proxies,
                )
                response.raise_for_status()
                data = response.json()
                organic = data.get("organic") or []
                if not organic:
                    return [{"type": "text", "text": "Visual search completed but no results found."}]
                return self._parse_serper_result(data)
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                log_tool_event(
                    "VisualSearch/Serper",
                    "RequestFailed",
                    f"attempt={attempt}/{self.max_retries}",
                    error=last_error,
                    level="WARNING",
                )
                if attempt < self.max_retries:
                    time.sleep(2)

        hint = self._image_url_config_hint()
        return [{"type": "text", "text": f"Visual search failed: {last_error}.{hint}"}]

    def _make_searchable_image_url(self, image_base64: str) -> str:
        mime_type = detect_image_format(image_base64)
        image_bytes = base64.b64decode(image_base64)
        return self._upload_to_github(image_bytes, mime_type)

    def _upload_to_github(self, image_bytes: bytes, mime_type: str) -> str:
        self._validate_github_config()
        suffix = "jpg" if "jpeg" in mime_type else mime_type.rsplit("/", 1)[-1]
        filename = f"visual-search-{uuid.uuid4().hex}.{suffix}"
        remote_path = f"{self.github_upload_dir}/{filename}" if self.github_upload_dir else filename
        api_path = quote(remote_path, safe="/")
        api_url = f"{self.github_api_base_url}/repos/{self.github_repo}/contents/{api_path}"
        payload = {
            "message": f"Upload {filename}",
            "content": base64.b64encode(image_bytes).decode("ascii"),
            "branch": self.github_branch,
        }
        headers = {
            "Authorization": f"Bearer {self.github_token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        response = requests.put(
            api_url,
            headers=headers,
            json=payload,
            timeout=self.github_upload_timeout,
            proxies=self.proxies,
        )
        response.raise_for_status()
        image_url = (
            f"{self.github_raw_base_url}/{self.github_repo}/"
            f"{quote(self.github_branch, safe='')}/{api_path}"
        )
        self._validate_public_image_url(image_url)
        log_tool_event(
            "VisualSearch/Upload",
            "GitHubUploaded",
            f"url={image_url[:200]}",
        )
        return image_url

    def _validate_github_config(self) -> None:
        missing = []
        if not self.github_token:
            missing.append("VISUAL_SEARCH_GITHUB_TOKEN")
        if not self.github_repo:
            missing.append("VISUAL_SEARCH_GITHUB_REPO")
        if missing:
            raise RuntimeError(f"{self._image_url_config_hint()} Missing: {', '.join(missing)}.")

    def _validate_public_image_url(self, image_url: str) -> None:
        if not self.validate_public_url:
            return
        response = requests.get(
            image_url,
            timeout=self.github_upload_timeout,
            stream=True,
            proxies=self.proxies,
        )
        try:
            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "").split(";", 1)[0].lower()
            if content_type and not content_type.startswith("image/"):
                raise RuntimeError(f"public URL is not an image: content_type={content_type}")
        finally:
            response.close()

    def _image_url_config_hint(self) -> str:
        return (
            " Configure GitHub image upload for visual search: set "
            "VISUAL_SEARCH_GITHUB_TOKEN and VISUAL_SEARCH_GITHUB_REPO, with optional "
            "VISUAL_SEARCH_GITHUB_BRANCH and VISUAL_SEARCH_GITHUB_UPLOAD_DIR. "
            "The target repository must be public so Serper Lens can read raw image URLs."
        )

    def _is_full_image(self, region_of_interest: str | list | None) -> bool:
        if region_of_interest is None:
            return True
        if isinstance(region_of_interest, (list, tuple)):
            return list(region_of_interest) in ([0, 0, 1, 1], [0.0, 0.0, 1.0, 1.0])
        roi = str(region_of_interest).strip()
        return roi in {"", "[0, 0, 1, 1]", "[0.0, 0.0, 1.0, 1.0]"}

    def _crop_image_to_roi(self, image_base64: str, region_of_interest: str | list | None) -> str:
        try:
            import ast

            roi = region_of_interest
            if isinstance(region_of_interest, str):
                roi = ast.literal_eval(region_of_interest.strip())
            if not isinstance(roi, (list, tuple)) or len(roi) != 4:
                return image_base64
            min_x, min_y, max_x, max_y = [float(v) for v in roi]
            if not all(0 <= v <= 1 for v in [min_x, min_y, max_x, max_y]):
                return image_base64
            if min_x >= max_x or min_y >= max_y:
                return image_base64

            image = Image.open(io.BytesIO(base64.b64decode(image_base64)))
            width, height = image.size
            cropped = image.crop(
                (
                    int(min_x * width),
                    int(min_y * height),
                    int(max_x * width),
                    int(max_y * height),
                )
            )
            if cropped.mode != "RGB":
                cropped = cropped.convert("RGB")
            buffer = io.BytesIO()
            cropped.save(buffer, format="JPEG", quality=95)
            return base64.b64encode(buffer.getvalue()).decode("utf-8")
        except Exception as exc:
            log_tool_event(
                "VisualSearch/Crop",
                "CropFailed",
                f"roi={region_of_interest}",
                error=f"{type(exc).__name__}: {exc}",
                level="WARNING",
            )
            return image_base64

    def _parse_serper_result(self, result: dict) -> List[Dict]:
        output = []
        for idx, item in enumerate((result.get("organic") or [])[: self.max_validation_attempts], start=1):
            if len(output) >= self.max_results:
                break
            processed = self._process_single_result(item, idx)
            if processed:
                output.append(processed)
        return output or [{"type": "text", "text": "No valid visual search results found."}]

    def _process_single_result(self, image_result: dict, position: int) -> dict | None:
        title = image_result.get("title", "")
        source_url = image_result.get("link", "")
        source = image_result.get("source", "")
        image_url = image_result.get("imageUrl", "")
        if not image_url:
            return {
                "type": "text",
                "text": f"Visual match {position}: title={title} source={source} url={source_url}",
            }

        try:
            base64_data = download_image_as_base64(
                image_url,
                timeout=self.image_download_timeout,
                max_image_resolution=self.max_image_resolution,
            )
            is_valid, clean_b64, err_msg = validate_and_filter_image(base64_data)
            if not is_valid or not clean_b64:
                log_tool_event(
                    "VisualSearch/Download",
                    "SkipInvalidImage",
                    f"title={title}",
                    error=err_msg,
                    level="WARNING",
                )
                return None
            mime_type = detect_image_format(clean_b64)
            return {
                "type": "image_url",
                "title": title,
                "source": source,
                "source_url": source_url,
                "image_url": {"url": f"data:{mime_type};base64,{clean_b64}"},
                "position": position,
            }
        except Exception:
            return {
                "type": "text",
                "text": f"Visual match {position}: title={title} source={source} url={source_url}",
            }
