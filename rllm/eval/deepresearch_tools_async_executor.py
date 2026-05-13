from eval.tools.flip_tool import FlipTool
from eval.tools.image_search_tool import ImageSearchTool
from eval.tools.python_interpreter_tool import (
    PythonInterpreterTool,
)
from eval.tools.rotation_tool import RotationTool
from eval.tools.scholar_search_tool import (
    ScholarSearchTool,
)
from eval.tools.search_serper_tool import (
    SearchSerperTool,
)
from eval.tools.shared import DeepResearchTool
from eval.tools.visit_fetch_tool import VisitFetchTool
from eval.tools.visual_search_tool import VisualSearchTool
from eval.tools.zoom_in_tool import ZoomInTool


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
