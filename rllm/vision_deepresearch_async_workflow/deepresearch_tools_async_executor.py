from vision_deepresearch_async_workflow.tools.flip_tool import FlipTool
from vision_deepresearch_async_workflow.tools.image_search_tool import ImageSearchTool
from vision_deepresearch_async_workflow.tools.python_interpreter_tool import (
    PythonInterpreterTool,
)
from vision_deepresearch_async_workflow.tools.rotation_tool import RotationTool
from vision_deepresearch_async_workflow.tools.scholar_search_tool import (
    ScholarSearchTool,
)
from vision_deepresearch_async_workflow.tools.search_serper_tool import (
    SearchSerperTool,
)
from vision_deepresearch_async_workflow.tools.shared import DeepResearchTool
from vision_deepresearch_async_workflow.tools.visit_fetch_tool import VisitFetchTool
from vision_deepresearch_async_workflow.tools.visual_search_tool import VisualSearchTool
from vision_deepresearch_async_workflow.tools.zoom_in_tool import ZoomInTool


# Tool registry — 9 tools aligned with SFT data format.
# Store classes instead of singleton instances so each caller can get fresh tools.
# web_search  -> serper
# scholar_search -> serper
# image_search -> serper
# visual_search -> serper (Google Lens)
# visit -> Jina Reader
# python_code -> local sandbox
# zoom_in, rotation, flip -> local image ops
DEEPRESEARCH_TOOLS = {
    "web_search": SearchSerperTool,
    "scholar_search": ScholarSearchTool,
    "image_search": ImageSearchTool,
    "visual_search": VisualSearchTool,
    "visit": VisitFetchTool,
    "python_code": PythonInterpreterTool,
    "zoom_in": ZoomInTool,
    "rotation": RotationTool,
    "flip": FlipTool,
}


def get_tool(name: str) -> DeepResearchTool | None:
    """Create a fresh tool instance by name."""
    tool_cls = DEEPRESEARCH_TOOLS.get(name)
    if tool_cls is None:
        return None
    return tool_cls()


def get_all_tools() -> dict[str, DeepResearchTool]:
    """Create a fresh tool set."""
    return {name: tool_cls() for name, tool_cls in DEEPRESEARCH_TOOLS.items()}


__all__ = [
    "DeepResearchTool",
    "SearchSerperTool",
    "ScholarSearchTool",
    "ImageSearchTool",
    "VisualSearchTool",
    "VisitFetchTool",
    "PythonInterpreterTool",
    "ZoomInTool",
    "RotationTool",
    "FlipTool",
    "DEEPRESEARCH_TOOLS",
    "get_tool",
    "get_all_tools",
]
