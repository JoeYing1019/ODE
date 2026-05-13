import base64
import time
from typing import Any, List

from vision_deepresearch_async_workflow.tools.image_utils import (
    crop_pil_bytes,
    format_image_result,
    get_image_bytes_from_base64,
    parse_array_from_string,
    parse_reference_id,
    resize_image_bytes,
    validate_coord,
)
from vision_deepresearch_async_workflow.tools.shared import (
    DeepResearchTool,
    log_tool_completion,
)


class ZoomInTool(DeepResearchTool):
    """Image zoom/crop tool — crops and enlarges a specific region."""

    def __init__(self):
        super().__init__(
            name="zoom_in",
            description=(
                "Crop and zoom into a specific region of an image to view details, "
                "recognize text, or enable further analysis."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "reference_id": {
                        "type": "string",
                        "description": 'Image reference in format "<image: N>".',
                    },
                    "region_of_interest": {
                        "type": "string",
                        "description": (
                            'Normalized coordinates "[x1, y1, x2, y2]" where 0 <= x,y <= 1. '
                            "Do not use [0, 0, 1, 1]."
                        ),
                    },
                },
                "required": ["reference_id", "region_of_interest"],
            },
        )
        self.all_images: List[str] = []

    async def call(
        self, reference_id: str, region_of_interest: str, **kwargs
    ) -> Any:
        """Crop and zoom into an image region.

        Args:
            reference_id: Image reference like '<image: 0>'.
            region_of_interest: Coordinates as '[x1, y1, x2, y2]'.

        Returns:
            List with a single image_url dict, or error string.
        """
        start_time = time.time()
        tool_args = {
            "reference_id": reference_id,
            "region_of_interest": region_of_interest,
        }
        try:
            idx = parse_reference_id(reference_id)

            if idx < 0 or idx >= len(self.all_images):
                result = f"Image index {idx} out of range (0-{len(self.all_images) - 1})"
                log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
                return result

            coord = parse_array_from_string(region_of_interest, "region_of_interest")
            validate_coord(coord)

            if coord == [0, 0, 1, 1]:
                result = "Full image crop [0,0,1,1] is not allowed — select a specific region."
                log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
                return result

            image_bytes = get_image_bytes_from_base64(self.all_images[idx])
            cropped = crop_pil_bytes(image_bytes, coord, k=1.0)
            resized = resize_image_bytes(cropped, long_edge=512)
            if resized is None:
                result = "Failed to resize cropped image."
                log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
                return result

            b64 = base64.b64encode(resized).decode("utf-8")
            result = format_image_result(b64)
            log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
            return result

        except Exception as e:
            error_msg = f"ZoomIn failed: {e}"
            log_tool_completion(
                self.name,
                tool_args,
                error=f"{type(e).__name__}: {e}",
                start_time=start_time,
            )
            return error_msg
