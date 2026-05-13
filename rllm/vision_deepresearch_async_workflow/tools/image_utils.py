"""Shared image utility functions for DeepResearch tools."""

import base64
import io
import re
from typing import List, Optional
from urllib.parse import urlparse

import requests
from PIL import Image

from vision_deepresearch_async_workflow.tools.shared import log_tool_event


class UnsupportedImageSourceError(ValueError):
    """Raised when an image URL/source is syntactically valid but unsupported."""


def _validate_remote_image_url(url: str) -> None:
    """Only remote http(s) image URLs are supported by the downloader."""
    if not isinstance(url, str) or not url.strip():
        raise UnsupportedImageSourceError("image URL is empty")

    parsed = urlparse(url.strip())
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise UnsupportedImageSourceError(
            f"unsupported image URL scheme: {scheme or '<missing>'}"
        )


def parse_reference_id(reference_id) -> int:
    """Parse image index from '<image: N>' format.

    Args:
        reference_id: Either an int, or a string like '<image: 3>'.

    Returns:
        The integer image index.

    Raises:
        ValueError: If the format is invalid.
    """
    if isinstance(reference_id, int):
        return reference_id

    if isinstance(reference_id, str):
        match = re.match(r"^<image:\s*(\d+)>$", reference_id.strip())
        if match:
            return int(match.group(1))
        if reference_id.strip().isdigit():
            raise ValueError(
                f"Invalid reference_id format: '{reference_id}'. "
                f"Must use complete format like: '<image: {reference_id.strip()}>'"
            )

    raise ValueError(f"Invalid reference_id format: '{reference_id}'")


def parse_array_from_string(array_str, param_name="parameter") -> list:
    """Convert a string-formatted array to a Python list.

    Args:
        array_str: String like '[0.0, 0.0, 1.0, 1.0]' or an actual list.
        param_name: Parameter name for error messages.

    Returns:
        Parsed list.
    """
    if isinstance(array_str, list):
        return array_str

    if isinstance(array_str, str):
        import json
        try:
            return json.loads(array_str)
        except (json.JSONDecodeError, ValueError):
            import ast
            try:
                return ast.literal_eval(array_str)
            except (ValueError, SyntaxError):
                raise ValueError(f"Invalid {param_name} format: '{array_str}'.")

    raise ValueError(
        f"Invalid {param_name} type: {type(array_str)}. Expected string or array."
    )


def crop_pil_bytes(image_bytes: bytes, coord: list, k: float = 1.0) -> bytes:
    """Crop image by normalized coordinates.

    Args:
        image_bytes: Raw image bytes.
        coord: [x1, y1, x2, y2] normalized coordinates (0-1).
        k: Expansion factor around center.

    Returns:
        Cropped image as JPEG bytes.
    """
    left_top_x, left_top_y, right_top_x, right_top_y = coord

    center_x = (left_top_x + right_top_x) / 2
    center_y = (left_top_y + right_top_y) / 2
    width = (right_top_x - left_top_x) * k
    height = (right_top_y - left_top_y) * k
    left_top_x = max(0, center_x - width / 2)
    left_top_y = max(0, center_y - height / 2)
    right_top_x = min(1, center_x + width / 2)
    right_top_y = min(1, center_y + height / 2)

    image = Image.open(io.BytesIO(image_bytes))
    w, h = image.size

    left = int(left_top_x * w)
    top = int(left_top_y * h)
    right = int(right_top_x * w)
    bottom = int(right_top_y * h)

    cropped_image = image.crop((left, top, right, bottom))

    buffer = io.BytesIO()
    if cropped_image.mode == "RGBA":
        cropped_image = cropped_image.convert("RGB")
    cropped_image.save(buffer, format="JPEG")
    return buffer.getvalue()


def resize_image_bytes(img_bytes: bytes, long_edge: int = 224) -> Optional[bytes]:
    """Resize image so its long edge equals the given size.

    Args:
        img_bytes: Raw image bytes.
        long_edge: Target long-edge pixel count.

    Returns:
        Resized image as JPEG bytes, or None on failure.
    """
    try:
        img = Image.open(io.BytesIO(img_bytes))
        width, height = img.size

        if width > height:
            new_width = long_edge
            new_height = int(height * (long_edge / width))
        else:
            new_height = long_edge
            new_width = int(width * (long_edge / height))

        resized_img = img.resize((new_width, new_height), Image.LANCZOS)

        buffer = io.BytesIO()
        if resized_img.mode == "RGBA":
            resized_img = resized_img.convert("RGB")
        resized_img.save(buffer, format="JPEG")
        buffer.seek(0)
        return buffer.getvalue()
    except Exception as e:
        log_tool_event(
            "ImageResize",
            "ResizeFailed",
            f"long_edge={long_edge}",
            error=f"{type(e).__name__}: {e}",
            level="WARNING",
        )
        return None


def get_image_bytes_from_base64(base64_str: str) -> bytes:
    """Extract raw bytes from a base64 string (with or without data URI prefix).

    Args:
        base64_str: Base64 string, optionally with 'data:image/...;base64,' prefix.

    Returns:
        Decoded image bytes.
    """
    if "base64," in base64_str:
        base64_str = base64_str.split("base64,")[1]
    return base64.b64decode(base64_str)


def pil_to_base64(img: Image.Image, fmt: str = "JPEG") -> str:
    """Convert a PIL Image to a data URI string.

    Args:
        img: PIL Image object.
        fmt: Image format (e.g. 'JPEG', 'PNG').

    Returns:
        Data URI string like 'data:image/jpeg;base64,...'.
    """
    if fmt.upper() == "JPEG" and img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGB")
    buffer = io.BytesIO()
    img.save(buffer, format=fmt)
    b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    mime = f"image/{fmt.lower()}"
    return f"data:{mime};base64,{b64}"


def validate_coord(coord: list) -> list:
    """Validate normalized coordinate format and range.

    Args:
        coord: [x1, y1, x2, y2] list.

    Returns:
        Validated coordinate list.

    Raises:
        ValueError: If coordinates are invalid.
    """
    if not isinstance(coord, list) or len(coord) != 4:
        raise ValueError("coord must be a list of 4 numbers")
    if not all(0 <= c <= 1 for c in coord):
        raise ValueError("All coordinates must be between 0 and 1")
    if coord[0] >= coord[2] or coord[1] >= coord[3]:
        raise ValueError(
            "Invalid coordinates: left_top must be less than right_bottom"
        )
    return coord


# ---------------------------------------------------------------------------
# Image validation for Qwen3-VL
#
# Qwen3-VL uses PIL.Image.open() → to_rgb() internally, so any format PIL
# can open is accepted.  No format allow-list is needed.
# We only guard against: corrupt data, too-small / too-large dimensions,
# and oversized files.  Oversized images are auto-resized.
#
# Pixel limits derived from official qwen-vl-utils/vision_process.py:
#   SPATIAL_MERGE_SIZE = 2, IMAGE_MIN_TOKEN_NUM = 4, IMAGE_MAX_TOKEN_NUM = 16384
#   Qwen3-VL patch_size = 16 → patch_factor = 16 * 2 = 32
#   min_pixels = 4 * 32^2 = 4096        → min dimension = 64
#   max_pixels = 16384 * 32^2 = 16777216 → max long edge = 4096
# ---------------------------------------------------------------------------

IMAGE_PATCH_SIZE = 16  # Qwen3-VL
SPATIAL_MERGE_SIZE = 2
_PATCH_FACTOR = IMAGE_PATCH_SIZE * SPATIAL_MERGE_SIZE  # 32

QWEN_MAX_PIXELS = 16384 * _PATCH_FACTOR ** 2  # 16_777_216
QWEN_MIN_PIXELS = 4 * _PATCH_FACTOR ** 2      # 4_096
QWEN_MIN_DIMENSION = int(QWEN_MIN_PIXELS ** 0.5)  # 64
QWEN_MAX_LONG_EDGE = int(QWEN_MAX_PIXELS ** 0.5)  # 4096
QWEN_MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB (reasonable default)


def strip_base64_header(base64_str: str) -> str:
    """Remove ``data:image/…;base64,`` prefix if present."""
    if not base64_str:
        return base64_str
    if "," in base64_str and base64_str.startswith("data:"):
        return base64_str.split(",", 1)[1]
    return base64_str


def detect_image_format(base64_str: str) -> str:
    """Return MIME type (e.g. ``image/png``) by inspecting magic bytes."""
    try:
        clean = strip_base64_header(base64_str)
        raw = base64.b64decode(clean[:64])
        if raw[:4] == b"\x89PNG":
            return "image/png"
        if raw[:3] == b"\xff\xd8\xff":
            return "image/jpeg"
        if raw[:2] == b"BM":
            return "image/bmp"
        if raw[:6] in (b"GIF87a", b"GIF89a"):
            return "image/gif"
        if raw[:4] == b"RIFF" and len(raw) > 12 and raw[8:12] == b"WEBP":
            return "image/webp"
        # Fallback: let PIL decide
        try:
            full = base64.b64decode(clean)
            img = Image.open(io.BytesIO(full))
            fmt = (img.format or "").lower()
            img.close()
            if fmt:
                return f"image/{fmt}"
        except Exception:
            pass
    except Exception:
        pass
    return "image/jpeg"


def validate_and_filter_image(
    base64_str: str,
    max_pixels: int = QWEN_MAX_PIXELS,
    min_dimension: int = QWEN_MIN_DIMENSION,
    max_file_size: int = QWEN_MAX_FILE_SIZE,
) -> tuple:
    """Validate a base64 image for Qwen3-VL.

    Qwen3-VL accepts any format PIL can open, so we simply try
    ``Image.open()`` + ``img.load()``.  Images that exceed the pixel
    limit are automatically resized (longest edge capped at 3584).
    Images that are too small or corrupt are rejected.

    Returns:
        ``(is_valid, base64_or_None, error_msg)``
    """
    if not base64_str:
        return False, None, "base64 string is None or empty"

    clean = strip_base64_header(base64_str)
    try:
        img_data = base64.b64decode(clean)
    except Exception as e:
        return False, None, f"Failed to decode base64: {e}"

    if not img_data or len(img_data) < 100:
        return False, None, f"Image data too small: {len(img_data) if img_data else 0} bytes"

    # PIL open — format-agnostic: anything PIL supports is fine
    try:
        img = Image.open(io.BytesIO(img_data))
        img.load()  # force full decode to catch truncated files
    except Exception as e:
        return False, None, f"PIL cannot open image: {e}"

    w, h = img.size
    if w < min_dimension or h < min_dimension:
        return False, None, f"Image too small: {w}x{h} (min {min_dimension}px per side)"

    # 像素超限 → 先缩到 QWEN_MAX_LONG_EDGE
    if w * h > max_pixels:
        clean = resize_image_base64(clean, max_resolution=QWEN_MAX_LONG_EDGE)

    # 文件大小超限 → 循环缩小直到达标（每轮缩 0.8×），最多 5 轮
    for _ in range(5):
        file_size = len(base64.b64decode(clean))
        if file_size <= max_file_size:
            break
        # 按面积比例估算新长边，再打个 0.8 的余量
        scale = (max_file_size / file_size) ** 0.5 * 0.8
        cur_img = Image.open(io.BytesIO(base64.b64decode(clean)))
        new_edge = max(int(max(cur_img.size) * scale), min_dimension)
        clean = resize_image_base64(clean, max_resolution=new_edge)

    return True, clean, ""


# ---------------------------------------------------------------------------
# Image download utilities — shared by visual_search, image_search, visit
# ---------------------------------------------------------------------------

def resize_image_base64(base64_data: str, max_resolution: int = 1920) -> str:
    """Resize image if its longest edge exceeds *max_resolution*."""
    try:
        image_bytes = base64.b64decode(base64_data)
        image = Image.open(io.BytesIO(image_bytes))
        width, height = image.size
        max_dimension = max(width, height)

        if max_dimension > max_resolution:
            scale = max_resolution / max_dimension
            new_width = int(width * scale)
            new_height = int(height * scale)
            image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)

            output_buffer = io.BytesIO()
            if image.mode in ('RGBA', 'LA', 'P'):
                background = Image.new('RGB', image.size, (255, 255, 255))
                if image.mode == 'P':
                    image = image.convert('RGBA')
                background.paste(image, mask=image.split()[-1] if image.mode in ('RGBA', 'LA') else None)
                image = background
            image.save(output_buffer, format='JPEG', quality=95)
            output_buffer.seek(0)
            return base64.b64encode(output_buffer.read()).decode('utf-8')
        else:
            return base64_data
    except Exception as e:
        log_tool_event(
            "ImageResize",
            "ResizeBase64Failed",
            f"max_resolution={max_resolution}",
            error=f"{type(e).__name__}: {e}",
            level="WARNING",
        )
        return base64_data


def download_image_as_base64(
    url: str,
    timeout: int = 15,
    max_size: int = 10485760,
    method: str = "auto",
    max_image_resolution: int = 0,
) -> str:
    """Download a remote image and return raw base64.

    ``method`` is kept for backward compatibility. The open-source
    implementation uses direct HTTP(S) download and standard proxy environment
    variables handled by ``requests``.
    """
    _validate_remote_image_url(url)

    base64_data = _download_direct(url, timeout, max_size)

    if max_image_resolution > 0:
        base64_data = resize_image_base64(base64_data, max_image_resolution)

    return base64_data


def _download_direct(url: str, timeout: int = 15, max_size: int = 10485760) -> str:
    """Download an image directly with ``requests``."""
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
        'Accept': 'image/webp,image/apng,image/*,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.9',
        'Accept-Encoding': 'gzip, deflate',
        'Connection': 'keep-alive',
    }

    response = requests.get(
        url,
        headers=headers,
        timeout=timeout,
        stream=True,
        allow_redirects=True,
    )
    response.raise_for_status()

    content_type = response.headers.get('content-type', '').lower()
    if not content_type.startswith('image/'):
        raise ValueError(f"URL is not an image, Content-Type: {content_type}")
    if "svg" in content_type:
        raise UnsupportedImageSourceError(
            f"unsupported image content-type: {content_type}"
        )

    content_length = response.headers.get('content-length')
    if content_length and int(content_length) > max_size:
        raise ValueError(f"image too large: {content_length} bytes, limit: {max_size}")

    image_data = bytearray()
    downloaded_size = 0
    for chunk in response.iter_content(chunk_size=8192):
        if not chunk:
            continue
        image_data.extend(chunk)
        downloaded_size += len(chunk)
        if downloaded_size > max_size:
            raise ValueError(f"image too large: {downloaded_size} bytes, limit: {max_size}")

    return base64.b64encode(bytes(image_data)).decode('utf-8')


def format_image_result(base64_data: str) -> list:
    """Format a base64 image as a standard result list.

    Args:
        base64_data: Raw base64 string (without data URI prefix).

    Returns:
        List containing an image_url dict.
    """
    return [
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{base64_data}"},
        }
    ]
