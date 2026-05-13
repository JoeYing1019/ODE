"""Expose the vendored ``mbridge`` package from ``mbridge/mbridge``.

Ray jobs often run with the repository root on ``sys.path`` rather than the
vendored package root. This wrapper makes ``import mbridge`` work in both
cases.
"""

from pathlib import Path
import sys

_PACKAGE_ROOT = Path(__file__).resolve().parent
_REAL_PACKAGE_DIR = _PACKAGE_ROOT / "mbridge"
_REAL_INIT = _REAL_PACKAGE_DIR / "__init__.py"

if str(_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_ROOT))

if not _REAL_INIT.is_file():
    raise ImportError(f"Cannot locate real package init file: {_REAL_INIT}")

__file__ = str(_REAL_INIT)
__path__ = [str(_REAL_PACKAGE_DIR)]

if __spec__ is not None:
    __spec__.submodule_search_locations = __path__

with _REAL_INIT.open("rb") as f:
    exec(compile(f.read(), __file__, "exec"), globals(), globals())
