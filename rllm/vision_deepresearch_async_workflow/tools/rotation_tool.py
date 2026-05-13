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


class RotationTool(DeepResearchTool):
    """Image rotation tool — rotates images by specified angles."""

    def __init__(self):
        super().__init__(
            name="rotation",
            description=(
                "Rotate an image by specified degrees. "
                "Positive values rotate counterclockwise, negative clockwise. "
                "Use when content is tilted, sideways, or upside-down."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "reference_id": {
                        "type": "string",
                        "description": 'Image reference in format "<image: N>".',
                    },
                    "angle": {
                        "type": "number",
                        "description": "Rotation angle in degrees (positive = counterclockwise).",
                    },
                },
                "required": ["reference_id", "angle"],
            },
        )
        self.all_images: List[str] = []

    async def call(self, reference_id: str, angle: float, **kwargs) -> Any:
        """Rotate an image.

        Args:
            reference_id: Image reference like '<image: 0>'.
            angle: Rotation angle in degrees.

        Returns:
            List with a single image_url dict, or error string.
        """
        start_time = time.time()
        tool_args = {"reference_id": reference_id, "angle": angle}
        try:
            idx = parse_reference_id(reference_id)
            angle = float(angle)

            if idx < 0 or idx >= len(self.all_images):
                result = f"Image index {idx} out of range (0-{len(self.all_images) - 1})"
                log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
                return result

            image_bytes = get_image_bytes_from_base64(self.all_images[idx])

            img = Image.open(io.BytesIO(image_bytes))
            rotated = img.rotate(angle, expand=True)

            buffer = io.BytesIO()
            if rotated.mode == "RGBA":
                rotated = rotated.convert("RGB")
            rotated.save(buffer, format="JPEG")

            normalized = resize_image_bytes(
                buffer.getvalue(),
                long_edge=max(rotated.size),
            )
            if normalized is None:
                result = "Failed to normalize rotated image."
                log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
                return result

            b64 = base64.b64encode(normalized).decode("utf-8")
            result = format_image_result(b64)
            log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
            return result

        except Exception as e:
            error_msg = f"Rotation failed: {e}"
            log_tool_completion(
                self.name,
                tool_args,
                error=f"{type(e).__name__}: {e}",
                start_time=start_time,
            )
            return error_msg
