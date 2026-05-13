"""Expose the workflow package from ``rllm/vision_deepresearch_async_workflow``.

Ray jobs often run with the repository root on ``sys.path`` rather than the
``rllm`` subdirectory. This wrapper makes
``vision_deepresearch_async_workflow.*`` importable in both cases.
"""

from pathlib import Path
import sys

_RLLM_ROOT = Path(__file__).resolve().parent.parent / "rllm"
_REAL_PACKAGE_DIR = (
    Path(__file__).resolve().parent.parent
    / "rllm"
    / "vision_deepresearch_async_workflow"
)

if str(_RLLM_ROOT) not in sys.path:
    sys.path.insert(0, str(_RLLM_ROOT))

if not _REAL_PACKAGE_DIR.is_dir():
    raise ImportError(
        f"Cannot locate real package directory: {_REAL_PACKAGE_DIR}"
    )

__path__ = [str(_REAL_PACKAGE_DIR)]
