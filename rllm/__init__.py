"""Compatibility shim for the repo-root ``rllm`` package layout.

The project source tree is nested as ``rllm/rllm/...`` while some Ray-packaged
workers only place the repo root on ``sys.path``. Expose the inner package on
``rllm.__path__`` so imports like ``rllm.agents`` and ``rllm.trainer`` resolve
consistently regardless of whether the import root is ``repo/`` or ``repo/rllm``.
"""

from pathlib import Path

_PKG_DIR = Path(__file__).resolve().parent
_INNER_PKG_DIR = _PKG_DIR / "rllm"

__path__ = [str(_PKG_DIR)]
if _INNER_PKG_DIR.is_dir():
    __path__.append(str(_INNER_PKG_DIR))

try:
    from .rllm import *  # type: ignore[F403]
    from .rllm import __all__ as _INNER_ALL

    __all__ = list(_INNER_ALL)
except Exception:
    __all__ = []
