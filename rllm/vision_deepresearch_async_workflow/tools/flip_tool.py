import base64
import io
import time
from typing import Any, List

from PIL import Image

from vision_deepresearch_async_workflow.tools.image_utils import (
    format_image_result,
    get_image_bytes_from_base64,
    parse_reference_id,
    resize_image_bytes,
)
from vision_deepresearch_async_workflow.tools.shared import (
    DeepResearchTool,
    log_tool_completion,
)


class FlipTool(DeepResearchTool):
    """Image flip tool — flips images horizontally or vertically."""

    def __init__(self):
        super().__init__(
            name="flip",
            description=(
                "Flip an image horizontally or vertically. "
                "Use when text appears backwards/reversed or to correct mirror-image content."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "reference_id": {
                        "type": "string",
                        "description": 'Image reference in format "<image: N>".',
                    },
                    "direction": {
                        "type": "string",
                        "description": 'Flip direction: "horizontal" (or "h") or "vertical" (or "v").',
                    },
                },
                "required": ["reference_id", "direction"],
            },
        )
        self.all_images: List[str] = []

    async def call(self, reference_id: str, direction: str, **kwargs) -> Any:
        """Flip an image.

        Args:
            reference_id: Image reference like '<image: 0>'.
            direction: 'horizontal', 'h', 'vertical', or 'v'.

        Returns:
            List with a single image_url dict, or error string.
        """
        start_time = time.time()
        tool_args = {"reference_id": reference_id, "direction": direction}
        try:
            idx = parse_reference_id(reference_id)

            if idx < 0 or idx >= len(self.all_images):
                result = f"Image index {idx} out of range (0-{len(self.all_images) - 1})"
                log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
                return result

            direction = direction.lower()
            if direction not in ("horizontal", "vertical", "h", "v"):
                result = f"Invalid flip direction: {direction}. Use 'horizontal' or 'vertical'."
                log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
                return result

            image_bytes = get_image_bytes_from_base64(self.all_images[idx])
            img = Image.open(io.BytesIO(image_bytes))

            if direction in ("h", "horizontal"):
                flipped = img.transpose(Image.FLIP_LEFT_RIGHT)
            else:
                flipped = img.transpose(Image.FLIP_TOP_BOTTOM)

            buffer = io.BytesIO()
            if flipped.mode == "RGBA":
                flipped = flipped.convert("RGB")
            flipped.save(buffer, format="JPEG")

            normalized = resize_image_bytes(
                buffer.getvalue(),
                long_edge=max(flipped.size),
            )
            if normalized is None:
                result = "Failed to normalize flipped image."
                log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
                return result

            b64 = base64.b64encode(normalized).decode("utf-8")
            result = format_image_result(b64)
            log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
            return result

        except Exception as e:
            error_msg = f"Flip failed: {e}"
            log_tool_completion(
                self.name,
                tool_args,
                error=f"{type(e).__name__}: {e}",
                start_time=start_time,
            )
            return error_msg
