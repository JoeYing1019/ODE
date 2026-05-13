from pathlib import Path
import importlib.util

__version__ = "0.5.2"


def get_jit_cache_dir() -> str:
    spec = importlib.util.find_spec("flashinfer")
    if spec is None or spec.origin is None:
        raise RuntimeError("flashinfer package not found")
    pkg_root = Path(spec.origin).resolve().parent
    return str(pkg_root / "data" / "aot")
