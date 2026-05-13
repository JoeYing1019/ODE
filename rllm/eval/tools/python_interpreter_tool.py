import asyncio
import json
import os
import sys
import time

from eval.tools.shared import (
    DeepResearchTool,
    log_tool_completion,
    log_tool_event,
    shorten_for_log,
)

_DANGEROUS_PATTERNS = [
    "import os",
    "import subprocess",
    "import sys",
    "from os import",
    "from subprocess import",
    "from sys import",
    "exec(",
    "eval(",
    "compile(",
    "open(",
    "file(",
]

_SAFE_IMPORT_MODULES = [
    "ast",
    "math",
    "datetime",
    "time",
    "zoneinfo",
    "io",
    "json",
    "random",
    "re",
    "collections",
    "itertools",
    "statistics",
    "fractions",
    "calendar",
    "numbers",
    "array",
    "keyword",
    "warnings",
    "textwrap",
    "string",
    "functools",
    "operator",
    "inspect",
    "types",
    "abc",
    "contextlib",
    "csv",
    "hashlib",
    "base64",
    "uuid",
    "unicodedata",
    "difflib",
    "html",
    "html.parser",
    "xml",
    "xml.etree",
    "xml.etree.ElementTree",
    "email",
    "email.utils",
    "email.parser",
    "email.message",
    "dateutil",
    "dateutil.parser",
    "dateutil.relativedelta",
    "dateparser",
    "decimal",
    "cmath",
    "mpmath",
    "heapq",
    "bisect",
    "copy",
    "pprint",
    "typing",
    "enum",
    "dataclasses",
    "tomllib",
    "toml",
    "yaml",
    "orjson",
    "ujson",
    "regex",
    "rapidfuzz",
    "tabulate",
    "tqdm",
    "humanize",
    "pycountry",
    "jinja2",
    "markdown",
    "markdownify",
    "numpy",
    "pandas",
    "pyarrow",
    "polars",
    "xarray",
    "openpyxl",
    "scipy",
    "scipy.stats",
    "scipy.spatial",
    "scipy.integrate",
    "scipy.interpolate",
    "scipy.fft",
    "scipy.linalg",
    "scipy.optimize",
    "scipy.signal",
    "scipy.special",
    "sympy",
    "networkx",
    "sklearn",
    "statsmodels",
    "statsmodels.api",
    "matplotlib",
    "matplotlib.pyplot",
    "seaborn",
    "bokeh",
    "altair",
    "plotly",
    "plotly.express",
    "plotly.graph_objects",
    "PIL",
    "PIL.Image",
    "PIL.ImageOps",
    "PIL.ImageFilter",
    "imageio",
    "skimage",
    "cv2",
    "bs4",
    "lxml",
    "pypdf",
    "tiktoken",
    "ftfy",
    "babel",
    "urllib",
    "urllib.parse",
    "urllib.request",
    "requests",
    "sys",
]

_OPTIONAL_MODULE_IMPORTS = {
    "sympy": [("sympy", "sympy")],
    "numpy": [("numpy", "numpy"), ("np", "numpy")],
    "pandas": [("pandas", "pandas"), ("pd", "pandas")],
    "scipy": [("scipy", "scipy"), ("sp", "scipy")],
    "mpmath": [("mpmath", "mpmath"), ("mp", "mpmath")],
    "networkx": [("networkx", "networkx"), ("nx", "networkx")],
    "matplotlib": [("matplotlib", "matplotlib"), ("plt", "matplotlib.pyplot")],
    "seaborn": [("seaborn", "seaborn"), ("sns", "seaborn")],
    "sklearn": [("sklearn", "sklearn")],
    "statsmodels": [("statsmodels", "statsmodels"), ("sm", "statsmodels.api")],
    "plotly": [
        ("plotly", "plotly"),
        ("px", "plotly.express"),
        ("go", "plotly.graph_objects"),
    ],
    "pyarrow": [("pyarrow", "pyarrow"), ("pa", "pyarrow")],
    "polars": [("polars", "polars"), ("pl", "polars")],
    "xarray": [("xarray", "xarray"), ("xr", "xarray")],
    "yaml": [("yaml", "yaml")],
    "bs4": [("bs4", "bs4")],
    "PIL": [("PIL", "PIL"), ("Image", "PIL.Image")],
    "imageio": [("imageio", "imageio")],
    "skimage": [("skimage", "skimage")],
    "cv2": [("cv2", "cv2")],
    "bokeh": [("bokeh", "bokeh")],
    "altair": [("altair", "altair"), ("alt", "altair")],
    "tqdm": [("tqdm", "tqdm")],
    "tabulate": [("tabulate", "tabulate")],
    "tiktoken": [("tiktoken", "tiktoken")],
}

_OPTIONAL_MODULE_TRIGGERS = {
    "sympy": ("sympy",),
    "numpy": ("numpy", "np."),
    "pandas": ("pandas", "pd."),
    "scipy": ("scipy", "sp."),
    "mpmath": ("mpmath", "mp."),
    "networkx": ("networkx", "nx."),
    "matplotlib": ("matplotlib", "plt."),
    "seaborn": ("seaborn", "sns."),
    "sklearn": ("sklearn",),
    "statsmodels": ("statsmodels", "sm."),
    "plotly": ("plotly", "px.", "go."),
    "pyarrow": ("pyarrow", "pa."),
    "polars": ("polars", "pl."),
    "xarray": ("xarray", "xr."),
    "yaml": ("yaml",),
    "bs4": ("bs4", "beautifulsoup"),
    "PIL": ("pil",),
    "imageio": ("imageio",),
    "skimage": ("skimage",),
    "cv2": ("cv2",),
    "bokeh": ("bokeh",),
    "altair": ("altair", "alt."),
    "tqdm": ("tqdm",),
    "tabulate": ("tabulate",),
    "tiktoken": ("tiktoken",),
}

def _get_python_execution_concurrency(default: int = 4) -> int:
    raw_value = (
        os.getenv("PYTHON_CODE_MAX_CONCURRENCY")
        or os.getenv("PYTHON_EXECUTION_MAX_CONCURRENCY")
    )
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


_PYTHON_EXECUTION_SEMAPHORE = asyncio.Semaphore(_get_python_execution_concurrency())

_PYTHON_SUBPROCESS_RUNNER = r"""
import contextlib
import importlib
import io
import json
import sys
import traceback

SAFE_MODULES = """ + repr(_SAFE_IMPORT_MODULES) + r"""
OPTIONAL_MODULE_IMPORTS = """ + repr(_OPTIONAL_MODULE_IMPORTS) + r"""

payload = json.load(sys.stdin)
code = payload.get("code", "")
optional_modules = set(payload.get("optional_modules", []))

allowed_modules = {
    "ast": __import__("ast"),
    "math": __import__("math"),
    "datetime": __import__("datetime"),
    "time": __import__("time"),
    "zoneinfo": __import__("zoneinfo"),
    "io": __import__("io"),
    "json": __import__("json"),
    "random": __import__("random"),
    "re": __import__("re"),
    "collections": __import__("collections"),
    "itertools": __import__("itertools"),
    "statistics": __import__("statistics"),
    "fractions": __import__("fractions"),
    "calendar": __import__("calendar"),
    "numbers": __import__("numbers"),
    "array": __import__("array"),
    "keyword": __import__("keyword"),
    "warnings": __import__("warnings"),
    "textwrap": __import__("textwrap"),
    "string": __import__("string"),
    "functools": __import__("functools"),
    "operator": __import__("operator"),
    "inspect": __import__("inspect"),
    "types": __import__("types"),
    "abc": __import__("abc"),
    "contextlib": __import__("contextlib"),
}

def register_optional_module(module_key):
    for exposed_name, import_name in OPTIONAL_MODULE_IMPORTS.get(module_key, []):
        try:
            allowed_modules[exposed_name] = importlib.import_module(import_name)
        except ImportError:
            continue

for module_key in optional_modules:
    register_optional_module(module_key)

def safe_import(name, *args, **kwargs):
    if name in SAFE_MODULES or any(name.startswith(module + ".") for module in SAFE_MODULES):
        return __import__(name, *args, **kwargs)
    raise ImportError(f"Module '{name}' is not allowed for safety reasons")

restricted_builtins = {
    "abs": abs,
    "all": all,
    "any": any,
    "bin": bin,
    "bool": bool,
    "chr": chr,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "hex": hex,
    "int": int,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "oct": oct,
    "ord": ord,
    "pow": pow,
    "print": print,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "type": type,
    "zip": zip,
    "__import__": safe_import,
    "Exception": Exception,
    "ImportError": ImportError,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "AttributeError": AttributeError,
}

execution_namespace = {"__builtins__": restricted_builtins}
execution_namespace.update(allowed_modules)
stdout_buffer = io.StringIO()
stderr_buffer = io.StringIO()

try:
    with contextlib.redirect_stdout(stdout_buffer), contextlib.redirect_stderr(stderr_buffer):
        # Use a shared namespace so comprehensions and nested scopes can resolve
        # variables defined earlier in the snippet.
        exec(code, execution_namespace, execution_namespace)
except Exception as exc:
    error_trace = traceback.format_exc()
    print(
        json.dumps(
            {
                "status": "error",
                "message": f"Execution error: {exc}\n\nTraceback:\n{error_trace}",
            },
            ensure_ascii=False,
        )
    )
    raise SystemExit(0)

stdout_content = stdout_buffer.getvalue()
stderr_content = stderr_buffer.getvalue()
meaningful_vars = {
    key: str(value)
    for key, value in execution_namespace.items()
    if key != "__builtins__" and not key.startswith("_") and key not in allowed_modules
}
output_parts = []

if stdout_content:
    output_parts.append(f"Output:\n{stdout_content}")

if meaningful_vars:
    var_lines = [f"{key} = {value}" for key, value in meaningful_vars.items()]
    output_parts.append("Variables:\n" + "\n".join(var_lines))

if stderr_content:
    output_parts.append(f"Warnings:\n{stderr_content}")

result = "\n\n".join(output_parts) if output_parts else "Code executed successfully (no output)"
print(json.dumps({"status": "ok", "message": result}, ensure_ascii=False))
"""


class PythonInterpreterTool(DeepResearchTool):
    """Safe Python code execution using a subprocess per call."""

    def __init__(self):
        super().__init__(
            name="python_code",
            description="Execute Python code in a sandboxed environment for calculations, data processing, or logical operations. Use print() for any output you want to see.",
            parameters={
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "The Python code to execute. Remember to use print() statements for any output you want to see.",
                    }
                },
                "required": ["code"],
            },
        )
        self.timeout = 30

    async def call(self, code: str, timeout: int = None, **kwargs) -> str:
        """Execute Python code safely with timeout."""
        timeout = int(timeout or self.timeout)
        code = code or ""
        start_time = time.time()
        tool_args = {"code": code}
        code_len = len(code)

        def log_result(
            status: str,
            message: str,
            extra: str | None = None,
            *,
            level: str | None = None,
        ) -> None:
            preview = shorten_for_log(message)
            details = (
                f"code_len={code_len} result_len={len(message)} "
                f"preview={json.dumps(preview, ensure_ascii=False)}"
            )
            if extra:
                details += f" {extra}"
            log_tool_event(
                source="PythonInterpreter",
                status=status,
                message=details,
                level=level or "INFO",
            )

        code_lower = code.lower()
        for pattern in _DANGEROUS_PATTERNS:
            if pattern in code_lower:
                result = f"[Security Error] '{pattern}' not allowed for safety reasons"
                log_result(
                    "SecurityBlocked",
                    result,
                    extra=f"pattern={json.dumps(pattern, ensure_ascii=False)}",
                    level="WARNING",
                )
                log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
                return result

        optional_modules = [
            module_name
            for module_name, triggers in _OPTIONAL_MODULE_TRIGGERS.items()
            if any(trigger in code_lower for trigger in triggers)
        ]

        optional_modules = sorted(set(optional_modules))

        payload = json.dumps(
            {
                "code": code,
                "optional_modules": optional_modules,
            },
            ensure_ascii=False,
        ).encode("utf-8")

        async with _PYTHON_EXECUTION_SEMAPHORE:
            try:
                process = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-c",
                    _PYTHON_SUBPROCESS_RUNNER,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
            except Exception as exc:  # noqa: BLE001
                result = f"Execution error: Failed to start subprocess: {exc}"
                log_result("UnexpectedError", result, level="ERROR")
                log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
                return result

            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    process.communicate(payload),
                    timeout=timeout,
                )
            except asyncio.TimeoutError:
                if process.returncode is None:
                    process.kill()
                await process.communicate()
                result = f"Execution error: Execution exceeded {timeout}s"
                log_result("Timeout", result, level="WARNING")
                log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
                return result
            except Exception as exc:  # noqa: BLE001
                if process.returncode is None:
                    process.kill()
                    await process.communicate()
                result = f"Execution error: {exc}"
                log_result("UnexpectedError", result, level="ERROR")
                log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
                return result

        stdout_text = stdout_bytes.decode("utf-8", errors="replace").strip()
        stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()

        if process.returncode != 0:
            detail = stderr_text or stdout_text or f"subprocess exited with code {process.returncode}"
            result = f"Execution error: {detail}"
            log_result("Error", result, level="ERROR")
            log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
            return result

        if not stdout_text:
            result = "Execution error: Empty subprocess response"
            if stderr_text:
                result = f"{result}. stderr: {stderr_text}"
            log_result("Error", result, level="ERROR")
            log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
            return result

        try:
            response = json.loads(stdout_text)
        except json.JSONDecodeError:
            result = f"Execution error: Invalid subprocess response: {stdout_text}"
            if stderr_text:
                result = f"{result}\nWarnings:\n{stderr_text}"
            log_result("Error", result, level="ERROR")
            log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
            return result

        result = str(response.get("message", "Code executed successfully (no output)"))
        if response.get("status") == "error":
            log_result("Error", result, level="ERROR")
            log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
            return result

        if stderr_text:
            result = f"{result}\n\nWarnings:\n{stderr_text}"

        log_result("Success", result)
        log_tool_completion(self.name, tool_args, result=result, start_time=start_time)
        return result
