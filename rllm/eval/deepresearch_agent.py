from __future__ import annotations

import asyncio
import base64
import json
import os
import time

from io import BytesIO
from typing import Any, List, Optional

from PIL import Image
import re
from collections import Counter
import json5

# rLLM imports
from rllm.engine.rollout import RolloutEngine

# Constants from original DeepResearch
OBS_START = "<tool_response>"
OBS_END = "\n</tool_response>"
MAX_LLM_CALL_PER_RUN = 50
MAX_REPEAT_TURN = 3
MAX_IMAGES = 50
DEFAULT_MAX_TOOL_RESPONSE_CHARS = 40000


def _resolve_positive_int_limit(
    value: int | str | None, *, default: int, name: str
) -> int:
    if value is None:
        return default
    resolved = int(value)
    if resolved <= 0:
        raise ValueError(f"{name} must be > 0, got {resolved}")
    return resolved


def _resolve_bool_flag(value: str | None, *, default: bool, name: str) -> bool:
    if value is None or value == "":
        return default
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean flag, got {value!r}")

# ==================== System Prompts (aligned with SFT data) ====================

SYSTEM_PROMPT_WITH_IMAGES = """You are an expert problem-solving assistant equipped with powerful tools. Your goal is to analyze questions carefully and use the appropriate tools to gather information and solve problems step by step. You should combine multiple tools when necessary, cross-reference information from diverse sources, and chain tool outputs together to build a thorough, accurate answer. Once you have gathered sufficient information and are confident, provide your final answer within <answer></answer> tags.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "web_search", "description": "Search the web for text-based information. Use for finding facts, definitions, current events, general knowledge.", "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "Search query - be specific and use relevant keywords."}}, "required": ["query"]}}}
{"type": "function", "function": {"name": "scholar_search", "description": "Search for scholarly articles and research papers. Use for finding scientific research, academic papers, citations.", "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "Research topic or keywords."}}, "required": ["query"]}}}
{"type": "function", "function": {"name": "image_search", "description": "Search for images based on text descriptions. Use for finding visual references, diagrams, photos of objects/places.", "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "Description of the desired images."}}, "required": ["query"]}}}
{"type": "function", "function": {"name": "visual_search", "description": "Search for information about objects/scenes in an image (reverse image search). Use for identifying objects, landmarks, or finding similar images. MUST use the exact format '<image: N>' for reference_id.", "parameters": {"type": "object", "properties": {"reference_id": {"type": "string", "description": "Image reference in format '<image: N>' where N is the image index."}, "region_of_interest": {"type": "string", "description": "Normalized coordinates '[x1, y1, x2, y2]' where 0 <= x, y <= 1."}}, "required": ["reference_id"]}}}
{"type": "function", "function": {"name": "visit", "description": "Read and extract clean, readable text content from URLs (webpages, PDFs, etc.).", "parameters": {"type": "object", "properties": {"url": {"type": "string", "description": "The URL to read (must start with http or https)."}}, "required": ["url"]}}}
{"type": "function", "function": {"name": "python_code", "description": "Execute Python code for calculations, data processing, or logical operations. Use for complex calculations that require precision.", "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "Python code to execute (runs in secure sandbox)."}}, "required": ["code"]}}}
{"type": "function", "function": {"name": "zoom_in", "description": "Crop and zoom into a specific region of an image. Use for examining small details in a specific area of an image.", "parameters": {"type": "object", "properties": {"reference_id": {"type": "string", "description": "Image reference in format '<image: N>' where N is the image index."}, "region_of_interest": {"type": "string", "description": "Normalized coordinates '[x1, y1, x2, y2]' where 0 <= x, y <= 1."}}, "required": ["reference_id", "region_of_interest"]}}}
{"type": "function", "function": {"name": "rotation", "description": "Rotate an image by specified degrees to better view angled, sideways, or tilted content such as text, labels, or diagrams.", "parameters": {"type": "object", "properties": {"reference_id": {"type": "string", "description": "Image reference in format '<image: N>' where N is the image index."}, "angle": {"type": "number", "description": "Rotation angle in degrees (positive = counterclockwise)."}}, "required": ["reference_id", "angle"]}}}
{"type": "function", "function": {"name": "flip", "description": "Flip an image horizontally or vertically to read mirrored or reversed content, check symmetry, or correct mirror-image objects and labels.", "parameters": {"type": "object", "properties": {"reference_id": {"type": "string", "description": "Image reference in format '<image: N>' where N is the image index."}, "direction": {"type": "string", "description": "Either 'horizontal' or 'vertical'."}}, "required": ["reference_id", "direction"]}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"""

SYSTEM_PROMPT_TEXT_ONLY = """You are an expert problem-solving assistant equipped with powerful tools. Your goal is to analyze questions carefully and use the appropriate tools to gather information and solve problems step by step. You should combine multiple tools when necessary, cross-reference information from diverse sources, and chain tool outputs together to build a thorough, accurate answer. Once you have gathered sufficient information and are confident, provide your final answer within <answer></answer> tags.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "web_search", "description": "Search the web for text-based information. Use for finding facts, definitions, current events, general knowledge.", "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "Search query - be specific and use relevant keywords."}}, "required": ["query"]}}}
{"type": "function", "function": {"name": "scholar_search", "description": "Search for scholarly articles and research papers. Use for finding scientific research, academic papers, citations.", "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "Research topic or keywords."}}, "required": ["query"]}}}
{"type": "function", "function": {"name": "visit", "description": "Read and extract clean, readable text content from URLs (webpages, PDFs, etc.).", "parameters": {"type": "object", "properties": {"url": {"type": "string", "description": "The URL to read (must start with http or https)."}}, "required": ["url"]}}}
{"type": "function", "function": {"name": "python_code", "description": "Execute Python code for calculations, data processing, or logical operations. Use for complex calculations that require precision.", "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "Python code to execute (runs in secure sandbox)."}}, "required": ["code"]}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"""


SYSTEM_PROMPT_PUBLIC_STYLE = """You are a deep research assistant. Your goal is to investigate carefully, gather evidence from multiple sources, and solve the problem step by step. Once you have enough information, provide your final answer within <answer></answer> tags.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "web_search", "description": "Search the web for text-based information. Use for finding facts, definitions, current events, and general knowledge.", "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "Search query - be specific and use relevant keywords."}}, "required": ["query"]}}}
{"type": "function", "function": {"name": "visual_search", "description": "Search for information about objects or scenes in an image. You may provide region_of_interest to focus on a local area, which can be used like crop-and-search over the original image.", "parameters": {"type": "object", "properties": {"reference_id": {"type": "string", "description": "Image reference in format '<image: N>' where N is the image index."}, "region_of_interest": {"type": "string", "description": "Optional normalized coordinates '[x1, y1, x2, y2]' where 0 <= x, y <= 1."}}, "required": ["reference_id"]}}}
{"type": "function", "function": {"name": "zoom_in", "description": "Crop and zoom into a specific region of an image for closer visual inspection.", "parameters": {"type": "object", "properties": {"reference_id": {"type": "string", "description": "Image reference in format '<image: N>' where N is the image index."}, "region_of_interest": {"type": "string", "description": "Normalized coordinates '[x1, y1, x2, y2]' where 0 <= x, y <= 1."}}, "required": ["reference_id", "region_of_interest"]}}}
{"type": "function", "function": {"name": "visit", "description": "Read and extract clean, readable text content from URLs (webpages, PDFs, etc.).", "parameters": {"type": "object", "properties": {"url": {"type": "string", "description": "The URL to read (must start with http or https)."}}, "required": ["url"]}}}
{"type": "function", "function": {"name": "python_code", "description": "Execute Python code for calculations, data processing, or logical operations. Use for complex calculations that require precision.", "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "Python code to execute (runs in secure sandbox)."}}, "required": ["code"]}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"""


SYSTEM_PROMPT_SEARCH_IMAGE_VISIT = """You are an expert problem-solving assistant equipped with a small set of tools. Your goal is to analyze questions carefully, use the available tools when necessary, and solve problems step by step. Use web search to gather factual text information, image search to retrieve helpful visual references, zoom_in to inspect local details in the currently visible image, and visit to read the contents of specific URLs. Cross-check evidence before answering. Tool-returned images may be shown to you for inspection, but you should not rely on referring to them later by image ID. Once you have gathered sufficient information and are confident, provide your final answer within <answer></answer> tags.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "web_search", "description": "Search the web for text-based information. Use for finding facts, definitions, current events, general knowledge.", "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "Search query - be specific and use relevant keywords."}}, "required": ["query"]}}}
{"type": "function", "function": {"name": "image_search", "description": "Search for images based on text descriptions. Use for finding visual references, diagrams, photos of objects/places.", "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "Description of the desired images."}}, "required": ["query"]}}}
{"type": "function", "function": {"name": "zoom_in", "description": "Crop and zoom into a specific region of an image. Use for examining small details in a specific area of the currently visible image.", "parameters": {"type": "object", "properties": {"reference_id": {"type": "string", "description": "Image reference in format '<image: N>' where N is the image index."}, "region_of_interest": {"type": "string", "description": "Normalized coordinates '[x1, y1, x2, y2]' where 0 <= x, y <= 1."}}, "required": ["reference_id", "region_of_interest"]}}}
{"type": "function", "function": {"name": "visit", "description": "Read and extract clean, readable text content from URLs (webpages, PDFs, etc.).", "parameters": {"type": "object", "properties": {"url": {"type": "string", "description": "The URL to read (must start with http or https)."}}, "required": ["url"]}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"""


SYSTEM_PROMPT_NO_TOOLS = """You are an expert problem-solving assistant. Solve the user's question directly using only your own reasoning over the provided text and images. You do not have access to any external tools, and you must not request or simulate tool calls. Produce a single self-contained response. Think briefly but carefully, then provide your final answer in exactly this format:
<think>
your reasoning
</think>
<answer>
your final answer
</answer>"""


def convert_prompt_for_native_tool_calling(prompt: str) -> str:
    prompt = re.sub(
        r"\n# Tools\s*.*?\n</tools>\s*",
        "\n\n",
        prompt,
        flags=re.DOTALL,
    )
    prompt = re.sub(
        r"\nFor each function call, return a json object.*?</tool_call>\s*$",
        "",
        prompt,
        flags=re.DOTALL,
    ).strip()
    native_suffix = (
        "\n\nYou may use the provided tools when helpful. "
        "The available tools are supplied separately by the interface, so do not restate or simulate tool schemas. "
        "Call tools only through the native tool interface instead of emitting tool-call markup in plain text. "
        "When you have gathered sufficient information and are confident, "
        "provide your final answer within <answer></answer> tags."
    )
    return prompt + native_suffix


def analyze_repetition_ngram(text: str, n: int = 30, threshold: float = 0.5):
    """
    Use N-grams to detect repetition in a string.

    Args:
        text (str): Input text to analyze.
        n (int): N-gram window size (default 10).
            - For long repetitive sequences, 10-20 is recommended.
        threshold (float): Distinct-N threshold (0~1).
            - Values below this indicate heavy repetition (default 0.5).

    Returns:
        bool: True if repetition is detected, False otherwise.
    """
    if not text or len(text) < n:
        print("text is too short, cannot analyze.")
        return False

    # 1. Generate N-grams (character-level sliding window).
    ngrams = [text[i : i + n] for i in range(len(text) - n + 1)]

    total_count = len(ngrams)
    if total_count == 0:
        return False

    # 2. Count frequencies.
    ngram_counts = Counter(ngrams)
    unique_count = len(ngram_counts)

    # 3. Compute Distinct-N (unique count / total count).
    distinct_ratio = unique_count / total_count

    # 4. Determine repetition.
    is_repetitive = distinct_ratio < threshold

    return is_repetitive


def count_words(text: str) -> int:
    # Match segments that look like English words.
    pattern = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)*")
    words = pattern.findall(text)
    return len(words)


def build_text_completion_prompt(
    messages: list[dict], allow_special: bool = True
) -> str:
    """
    Build text completion prompt from messages list.
    Adapted from qwen_agent.utils.utils.build_text_completion_prompt
    """
    im_start = "<|im_start|>"
    im_end = "<|im_end|>"

    prompt_parts = []

    # Handle system message
    if messages and messages[0]["role"] == "system":
        sys_content = messages[0]["content"]
        prompt_parts.append(f"{im_start}system\n{sys_content}{im_end}")
        messages = messages[1:]

    # Ensure chat completes with assistant
    if messages and messages[-1]["role"] != "assistant":
        messages = messages + [{"role": "assistant", "content": ""}]

    # Format each message
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        prompt_parts.append(f"{im_start}{role}\n{content}{im_end}")

    return "\n".join(prompt_parts)


class MultiTurnReactAgent:
    """
    Multi-turn ReAct Agent adapted from Tongyi DeepResearch.

    This agent implements the core reasoning loop with tool calling capabilities,
    using rLLM's OpenAI engine for model inference.
    """

    def __init__(
        self,
        rollout_engine: RolloutEngine,
        tools: dict = None,
        system_prompt: str | None = None,
        default_max_tries: int = 3,
        mode: str = "auto",
        tool_image_mode: str = "full",
        use_native_function_calling: bool = False,
        max_turn_tokens: int | None = None,
        max_prompt_tokens: int | None = None,
        max_llm_calls: int | None = None,
        enable_final_answer_fallback: bool = True,
        **kwargs,
    ):
        """
        Initialize the ReAct agent.

        Args:
            rollout_engine: rLLM OpenAI engine for model inference
            tools: Dictionary of available tools {tool_name: tool_instance}
            system_prompt: Optional custom system prompt
            mode: "mm" always use image prompt, "text" always use text prompt, "auto" select by task images
            max_turn_tokens: Max response tokens per agent turn
            max_prompt_tokens: Max prompt tokens per turn
            max_llm_calls: Max rollout rounds per run
        """
        self.rollout_engine = rollout_engine
        self.tools = tools or {}
        self.system_prompt = system_prompt
        self.mode = mode
        self.tool_image_mode = tool_image_mode
        self.use_native_function_calling = bool(use_native_function_calling)
        self.native_tools = (
            self._build_native_tool_schemas(self.tools)
            if self.use_native_function_calling
            else None
        )
        self.enable_final_answer_fallback = bool(enable_final_answer_fallback)
        # Configuration from original DeepResearch
        self.max_llm_calls = (
            int(max_llm_calls) if max_llm_calls is not None else MAX_LLM_CALL_PER_RUN
        )
        self.default_max_tries = default_max_tries

        # Smart context management using actual API consumption
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

        # Auto-detect context limit based on model capabilities
        self.max_prompt_tokens, self.max_response_tokens, self.max_context_tokens = (
            self._get_model_context_limits(rollout_engine)
        )
        if max_prompt_tokens is not None:
            self.max_prompt_tokens = max(int(max_prompt_tokens), 1)
        if max_turn_tokens is not None:
            self.max_response_tokens = max(int(max_turn_tokens), 1)
        self.max_context_tokens = self.max_prompt_tokens + self.max_response_tokens
        self.truncate_tool_response = _resolve_bool_flag(
            os.getenv("DEEPRESEARCH_TRUNCATE_TOOL_RESPONSE"),
            default=True,
            name="DEEPRESEARCH_TRUNCATE_TOOL_RESPONSE",
        )
        self.max_tool_response_chars = _resolve_positive_int_limit(
            os.getenv("DEEPRESEARCH_TOOL_RESPONSE_MAX_CHARS"),
            default=DEFAULT_MAX_TOOL_RESPONSE_CHARS,
            name="DEEPRESEARCH_TOOL_RESPONSE_MAX_CHARS",
        )
        self.all_images: list[str] = []
        self.task_image_count = 0

    @staticmethod
    def _build_native_tool_schemas(tools: dict[str, Any]) -> list[dict[str, Any]]:
        """Convert tool instances into OpenAI/Azure-native function tool schemas."""
        native_tools: list[dict[str, Any]] = []
        for tool_name, tool in tools.items():
            schema = getattr(tool, "json", None)
            if isinstance(schema, dict):
                native_tools.append(schema)
                continue
            if isinstance(tool, dict):
                native_tools.append(tool)
                continue
            raise TypeError(
                f"Tool {tool_name!r} does not provide a serializable native schema"
            )
        return native_tools

    def _get_model_context_limits(self, rollout_engine) -> tuple[int, int, int]:
        """Infer prompt/response/context budgets from rollout engine configuration."""
        default_prompt = 2048
        default_response = 2048

        max_prompt = default_prompt
        max_response = default_response

        config = rollout_engine.config if hasattr(rollout_engine, "config") else None
        data_cfg = (
            config.data if config is not None and hasattr(config, "data") else None
        )

        if data_cfg is not None:
            if hasattr(data_cfg, "max_prompt_length") and data_cfg.max_prompt_length:
                max_prompt = int(data_cfg.max_prompt_length)
            if (
                hasattr(data_cfg, "max_response_length")
                and data_cfg.max_response_length
            ):
                max_response = int(data_cfg.max_response_length)

        if (
            hasattr(rollout_engine, "max_prompt_length")
            and rollout_engine.max_prompt_length
        ):
            max_prompt = int(rollout_engine.max_prompt_length)
        if (
            hasattr(rollout_engine, "max_response_length")
            and rollout_engine.max_response_length
        ):
            max_response = int(rollout_engine.max_response_length)

        # Ensure positive values
        max_prompt = max(max_prompt, 1)
        max_response = max(max_response, 1)

        return max_prompt, max_response, max_prompt + max_response

    def sanity_check_output(self, content: str) -> bool:
        """Check if the model output contains the expected thinking structure."""
        return "<think>" in content and "</think>" in content

    def _get_default_stop_sequences(self) -> list[str]:
        """Stop at the chat turn boundary to avoid over-generating past the answer."""
        chat_parser = getattr(self.rollout_engine, "chat_parser", None)
        eot_token = getattr(chat_parser, "eot_token", None)
        if isinstance(eot_token, str) and eot_token:
            stop_sequences = [eot_token]
            stripped_eot_token = eot_token.rstrip()
            if stripped_eot_token and stripped_eot_token not in stop_sequences:
                stop_sequences.append(stripped_eot_token)
            return stop_sequences
        return []

    async def call_server(
        self, messages: list[dict], max_tries: Optional[int] = None, **kwargs
    ):
        """Call rollout engine once; XML by default, native tools when enabled."""
        try:
            if "stop_sequences" in kwargs and "stop" not in kwargs:
                kwargs["stop"] = kwargs.pop("stop_sequences")
            else:
                kwargs.pop("stop_sequences", None)
            kwargs.setdefault("max_tokens", self.max_response_tokens)
            if self.use_native_function_calling:
                kwargs.pop("stop", None)
                if self.native_tools:
                    kwargs["tools"] = self.native_tools
            elif kwargs.get("stop") is None:
                default_stop_sequences = self._get_default_stop_sequences()
                if default_stop_sequences:
                    kwargs["stop"] = default_stop_sequences
            response = await self.rollout_engine.get_model_response(
                messages=messages, **kwargs
            )

            if hasattr(response, "prompt_length") and hasattr(
                response, "completion_length"
            ):
                self.total_prompt_tokens += response.prompt_length
                self.total_completion_tokens += response.completion_length

            return response
        except Exception as exc:  # noqa: BLE001
            print(f"call_server failed: {exc}")
            raise

    def record_token_usage(self, response) -> None:
        """Record the latest prompt/completion token count from rollout engine."""
        prompt_tokens = getattr(response, "prompt_length", None)
        completion_tokens = getattr(response, "completion_length", None)

        if prompt_tokens is not None:
            try:
                self.total_prompt_tokens = int(prompt_tokens)
            except (TypeError, ValueError):
                self.total_prompt_tokens = 0

        if completion_tokens is not None:
            try:
                self.total_completion_tokens = int(completion_tokens)
            except (TypeError, ValueError):
                self.total_completion_tokens = 0

    def get_total_tokens_used(self) -> int:
        """Return the latest prompt + completion token usage reported by the engine."""
        return self.total_prompt_tokens + self.total_completion_tokens

    def _estimate_prompt_tokens(self, messages: list[dict]) -> int:
        """Estimate prompt length for the next call using the rollout engine's tokenizer."""
        tokenizer = getattr(self.rollout_engine, "tokenizer", None)
        chat_parser = getattr(self.rollout_engine, "chat_parser", None)

        if tokenizer is None or chat_parser is None:
            return self.total_prompt_tokens

        try:
            prompt = chat_parser.parse(
                messages,
                add_generation_prompt=True,
                is_first_msg=True,
                tools=[],
                accumulate_reasoning=getattr(
                    self.rollout_engine, "accumulate_reasoning", False
                ),
            )
            token_ids = tokenizer.encode(prompt, add_special_tokens=False)
            return len(token_ids)
        except Exception as exc:  # noqa: BLE001
            print(f"[TokenEstimator] Failed to estimate prompt tokens: {exc}")
            return self.total_prompt_tokens

    def _build_result(
        self,
        *,
        question: str,
        answer: str | None,
        messages: list[dict],
        prediction: str,
        termination: str,
        rounds: int,
        start_time: float,
    ) -> dict:
        """Assemble result payload with token usage metadata."""
        token_usage = {
            "prompt": self.total_prompt_tokens,
            "completion": self.total_completion_tokens,
            "max_prompt": self.max_prompt_tokens,
        }

        result = {
            "question": question,
            "answer": answer,
            "messages": messages,
            "prediction": prediction,
            "termination": termination,
            "rounds": rounds,
            "time_taken": time.time() - start_time,
            "token_usage": token_usage,
        }
        return result

    def _evict_old_images(self):
        """Keep the full image history so image references remain stable."""
        return

    def _ensure_think_block(self, content: str) -> str:
        stripped = (content or "").strip()
        if "<think>" in stripped and "</think>" in stripped:
            return stripped
        if stripped:
            return f"<think>\n{stripped}\n</think>"
        return "<think>\n</think>"

    def _format_tool_call_xml(self, tool_name: str, tool_args: Any) -> str:
        tool_payload = {
            "name": tool_name,
            "arguments": tool_args if isinstance(tool_args, dict) else {},
        }
        return (
            "<tool_call>\n"
            + json.dumps(tool_payload, ensure_ascii=False)
            + "\n</tool_call>"
        )

    def _truncate_tool_response_text(self, text: str) -> str:
        if not self.truncate_tool_response:
            return text
        limit = self.max_tool_response_chars
        if limit <= 0 or len(text) <= limit:
            return text
        head = max(int(limit * 0.75), 1)
        tail = max(limit - head, 0)
        omitted = len(text) - head - tail
        marker = f"\n...[tool_response truncated, omitted {omitted} chars]...\n"
        print(
            f"[ToolResponse] Truncated oversized tool response: "
            f"original_chars={len(text)} max_chars={limit}"
        )
        if tail <= 0:
            return text[:head] + marker
        return text[:head] + marker + text[-tail:]

    def _normalize_tool_result(self, result: Any) -> tuple[str, list[str] | None]:
        tool_message_images = None
        if isinstance(result, list):
            text_parts = []
            tool_message_images = []
            for item in result:
                if isinstance(item, dict) and item.get("type") == "image_url":
                    base64_str = item.get("image_url", {}).get("url", "")
                    if base64_str:
                        if not base64_str.startswith("data:"):
                            base64_str = f"data:image/jpeg;base64,{base64_str}"
                        if self.tool_image_mode == "full":
                            idx = len(self.all_images)
                            self.all_images.append(base64_str)
                            tool_message_images.append(base64_str)
                            label = f"The following image is <image: {idx}>: <image>"
                        elif self.tool_image_mode == "visible_no_ref":
                            tool_message_images.append(base64_str)
                            label = "The tool returned the following image: <image>"
                        else:
                            label = "Tool returned an image."
                        if item.get("title"):
                            label += f"\n Title: {item['title']}"
                        if item.get("source_url"):
                            label += f"\n Source: {item['source_url']}"
                        text_parts.append(label)
                elif isinstance(item, dict) and item.get("type") == "text":
                    text_parts.append(
                        self._truncate_tool_response_text(item.get("text", ""))
                    )
            result_str = "\n".join(text_parts)
            if self.tool_image_mode == "full":
                self._evict_old_images()
            if not tool_message_images:
                tool_message_images = None
            return result_str, tool_message_images

        return self._truncate_tool_response_text(str(result)), None

    def _extract_native_tool_call(self, tool_call: Any) -> tuple[str, str, dict]:
        try:
            function = (
                tool_call.get("function", {})
                if isinstance(tool_call, dict)
                else getattr(tool_call, "function", {})
            )
        except Exception:
            function = tool_call

        call_id = (
            tool_call.get("id")
            if isinstance(tool_call, dict)
            else getattr(tool_call, "id", "unknown")
        )
        tool_name = (
            function.get("name")
            if isinstance(function, dict)
            else getattr(function, "name", "")
        )
        arguments_raw = (
            function.get("arguments")
            if isinstance(function, dict)
            else getattr(function, "arguments", "{}")
        )

        if isinstance(arguments_raw, str):
            try:
                tool_args = json5.loads(arguments_raw)
            except Exception:
                tool_args = {}
        elif isinstance(arguments_raw, dict):
            tool_args = arguments_raw
        else:
            tool_args = {}

        return str(call_id), str(tool_name), tool_args

    async def _run(
        self,
        question: str,
        answer: str = None,
        images: list = None,
        **kwargs,
    ) -> dict:
        """
        Main reasoning loop adapted from original DeepResearch.

        This is the core ReAct implementation that handles:
        - Multi-turn conversation
        - Tool calling and execution
        - Image management with <image: N> indexing
        - Context length management
        - Termination conditions

        Args:
            question: The research question to answer
            answer: Ground truth answer (for evaluation)
            images: List of PIL images

        Returns:
            Dictionary with results including messages, prediction, and termination reason
        """
        start_time = time.time()

        # Initialize image management
        self.all_images: list[str] = []
        self.task_image_count = 0

        if images:
            for img in images:
                buffer = BytesIO()
                img.save(buffer, format="JPEG")
                b64 = f"data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode()}"
                self.all_images.append(b64)
            self.task_image_count = len(self.all_images)

        # Select system prompt based on mode: mm/text/auto
        if self.mode == "mm":
            system_prompt = self.system_prompt or SYSTEM_PROMPT_WITH_IMAGES
        elif self.mode == "text":
            system_prompt = self.system_prompt or SYSTEM_PROMPT_TEXT_ONLY
        else:
            if images:
                system_prompt = self.system_prompt or SYSTEM_PROMPT_WITH_IMAGES
            else:
                system_prompt = self.system_prompt or SYSTEM_PROMPT_TEXT_ONLY
        if self.use_native_function_calling and self.native_tools:
            system_prompt = convert_prompt_for_native_tool_calling(system_prompt)

        # Build user message with image labels. Use the same registry payloads that
        # back <image: N> references so the model-visible image list stays aligned
        # with the tool-side image registry.
        initial_message_images = list(self.all_images) if self.all_images else None
        if initial_message_images:
            image_labels = "\n".join(
                f"The following image is <image: {i}>: <image>"
                for i in range(len(initial_message_images))
            )
            user_content = f"{image_labels}\n{question}"
            user_message = {
                "role": "user",
                "content": user_content,
                "images": initial_message_images,
            }
        else:
            user_message = {"role": "user", "content": question}

        messages = [
            {"role": "system", "content": system_prompt},
            user_message,
        ]

        num_llm_calls_available = self.max_llm_calls
        round = 0
        termination = None
        prediction = ""
        consecutive_bad_steps = 0
        repetition_count = 0

        while num_llm_calls_available > 0:
            round += 1
            num_llm_calls_available -= 1

            # Get model response from rollout engine
            try:
                response = await self.call_server(messages, **kwargs)
            except Exception as exc:  # noqa: BLE001
                prediction = "call_server failed"
                termination = "error"
                return self._build_result(
                    question=question,
                    answer=answer,
                    messages=messages,
                    prediction=prediction,
                    termination=termination,
                    rounds=round,
                    start_time=start_time,
                )

            # Synchronize token usage with rollout engine feedback
            self.record_token_usage(response)

            # Extract text content (may be None for pure function calling)
            content = (
                response.text if hasattr(response, "text") and response.text else ""
            )

            if "<tool_call>" in content:
                # Extract tool name for display
                if "python" in content.lower() and "<code>" in content:
                    pass
                elif '"name":' in content:
                    try:
                        tool_text = content.split("<tool_call>")[1].split(
                            "</tool_call>"
                        )[0]
                        tool_data = json5.loads(tool_text)
                        tool_name = tool_data.get("name", "Unknown")
                        if "arguments" in tool_data:
                            args_str = str(tool_data["arguments"])
                            pass
                        else:
                            pass
                    except Exception:
                        pass
                else:
                    pass

            # Clean up content if it contains tool_response
            if "<tool_response>" in content:
                pos = content.find("<tool_response>")
                content = content[:pos]

            if self.use_native_function_calling and getattr(response, "tool_calls", None):
                tool_calls = response.tool_calls or []
                round_had_error = False
                for native_tool_call in tool_calls:
                    _, tool_name, tool_args = self._extract_native_tool_call(native_tool_call)
                    tool_error = False

                    if tool_name == "python_code":
                        code = tool_args.get("code", "") if isinstance(tool_args, dict) else ""
                        if code:
                            try:
                                result = await self.execute_python(code)
                                if isinstance(result, str) and result.startswith(
                                    (
                                        "Python execution error:",
                                        "Execution error:",
                                        "python_code tool not available",
                                        "python_code tool is not callable",
                                    )
                                ):
                                    tool_error = True
                            except Exception:
                                result = "[Python Interpreter Error]: Python code formatting error."
                                tool_error = True
                        else:
                            result = "[Python Interpreter Error]: No code provided."
                            tool_error = True
                    else:
                        try:
                            tool = self.tools.get(tool_name)
                            if tool and hasattr(tool, "all_images"):
                                tool.all_images = self.all_images
                            result = await self.custom_call_tool(tool_name, tool_args)
                            if isinstance(result, str) and result.startswith(
                                f"Error calling tool {tool_name}:"
                            ):
                                tool_error = True
                        except Exception as e:
                            result = f"Error calling tool {tool_name}: {e}"
                            tool_error = True

                    reasoning_prefix = self._ensure_think_block(content)
                    assistant_content = (
                        reasoning_prefix
                        + "\n"
                        + self._format_tool_call_xml(tool_name, tool_args)
                    )
                    assistant_message = {
                        "role": "assistant",
                        "content": assistant_content.strip(),
                        "step_error": tool_error,
                    }
                    messages.append(assistant_message)

                    result_str, tool_message_images = self._normalize_tool_result(result)
                    tool_response = f"<tool_response>\n{result_str}\n</tool_response>"
                    tool_message = {"role": "user", "content": tool_response}
                    if tool_message_images:
                        tool_message["images"] = tool_message_images
                    messages.append(tool_message)

                    if tool_error:
                        round_had_error = True

                if round_had_error:
                    consecutive_bad_steps += 1
                else:
                    consecutive_bad_steps = 0
                if consecutive_bad_steps >= 3:
                    prediction = "Too many consecutive step errors."
                    termination = "consecutive_step_errors"
                    return self._build_result(
                        question=question,
                        answer=answer,
                        messages=messages,
                        prediction=prediction,
                        termination=termination,
                        rounds=round,
                        start_time=start_time,
                    )

            elif "<tool_call>" in content and "</tool_call>" in content:
                # ReAct text format path
                assistant_message = {
                    "role": "assistant",
                    "content": content.strip(),
                    "step_error": False,
                }
                messages.append(assistant_message)
                tool_error = False

                tool_call_text = content.split("<tool_call>")[1].split("</tool_call>")[
                    0
                ]

                # Unified JSON parsing for all tools
                try:
                    tool_call = json5.loads(tool_call_text)
                    tool_name = tool_call.get("name", "")
                    tool_args = tool_call.get("arguments", {})
                except Exception:
                    # Fallback: check for python code with <code> tags
                    if "python" in tool_call_text.lower() and "<code>" in content:
                        tool_name = "python_code"
                        tool_args = {}
                    else:
                        result = "[Json Parse Error]: Tool call is not a valid JSON."
                        tool_error = True
                        tool_name = ""
                        tool_args = {}

                if not tool_error:
                    if tool_name == "python_code":
                        # Extract code from arguments or <code> tags
                        code = tool_args.get("code", "")
                        if not code and "<code>" in content:
                            try:
                                code = (
                                    content.split("<tool_call>")[1]
                                    .split("</tool_call>")[0]
                                    .split("<code>")[1]
                                    .split("</code>")[0]
                                    .strip()
                                )
                            except Exception:
                                code = ""
                        if code:
                            try:
                                result = await self.execute_python(code)
                                if isinstance(result, str) and result.startswith(
                                    (
                                        "Python execution error:",
                                        "Execution error:",
                                        "python_code tool not available",
                                        "python_code tool is not callable",
                                    )
                                ):
                                    tool_error = True
                            except Exception:
                                result = "[Python Interpreter Error]: Python code formatting error."
                                tool_error = True
                        else:
                            result = "[Python Interpreter Error]: No code provided."
                            tool_error = True
                    else:
                        try:
                            # Inject all_images for image-aware tools
                            tool = self.tools.get(tool_name)
                            if tool and hasattr(tool, "all_images"):
                                tool.all_images = self.all_images

                            result = await self.custom_call_tool(tool_name, tool_args)
                        except Exception as e:
                            result = f"Error calling tool {tool_name}: {e}"
                            tool_error = True

                if tool_error:
                    assistant_message["step_error"] = True

                result_str, tool_message_images = self._normalize_tool_result(result)

                # Add tool response in ReAct format
                tool_response = f"<tool_response>\n{result_str}\n</tool_response>"
                tool_message = {"role": "user", "content": tool_response}
                if tool_message_images:
                    tool_message["images"] = tool_message_images
                messages.append(tool_message)
                if assistant_message["step_error"]:
                    consecutive_bad_steps += 1
                else:
                    consecutive_bad_steps = 0
                if consecutive_bad_steps >= 3:
                    prediction = "Too many consecutive step errors."
                    termination = "consecutive_step_errors"
                    return self._build_result(
                        question=question,
                        answer=answer,
                        messages=messages,
                        prediction=prediction,
                        termination=termination,
                        rounds=round,
                        start_time=start_time,
                    )

            # Check for final answer AFTER processing tools
            elif "<answer>" in content and "</answer>" in content:
                messages.append(
                    {
                        "role": "assistant",
                        "content": content.strip(),
                        "step_error": False,
                    }
                )
                prediction = content.split("<answer>")[1].split("</answer>")[0].strip()
                termination = "answer"
                consecutive_bad_steps = 0
                break

            # Priority 3: No tool call and answer, just reasoning or format error
            else:
                is_repetitive = analyze_repetition_ngram(content)
                is_overlong = count_words(content) > 2500
                if is_repetitive and is_overlong:
                    repetition_count += 1
                    print(f"Round {round}: Content repetition detected (count: {repetition_count}/{MAX_REPEAT_TURN})")

                    if repetition_count >= MAX_REPEAT_TURN:
                        final_instruction = {
                            "role": "user",
                            "content": f"Based on all the information above, please provide your best answer now in the format: <think>your final thinking</think>\n<answer>your answer</answer>"
                        }

                        messages.append(final_instruction)

                        print(f"Round {round}: Content repetition threshold reached, requesting final answer.")

                        try:
                            response = await self.call_server(messages)
                            final_content = response.text if hasattr(
                                response, "text") and response.text else ""
                            messages.append(
                                {"role": "assistant", "content": final_content.strip()})

                            if "<answer>" in final_content and "</answer>" in final_content:
                                prediction = final_content.split(
                                    "<answer>")[1].split("</answer>")[0].strip()
                                termination = "answer"
                            else:
                                prediction = final_content.strip() if final_content.strip(
                                ) else "No answer found due to content repetition."
                                termination = "answer"
                        except Exception as exc:
                            prediction = "No answer found due to content repetition and model failure."
                            termination = "answer"

                        break
                    else:
                        observation = f"Error: Content repetition detected. Invalid content format. Content must contain <tool_call> or <answer> tags. Let's try again."
                        messages.append(
                            {
                                "role": "assistant",
                                "content": content.strip(),
                                "step_error": True,
                            }
                        )
                        messages.append(
                            {"role": "user", "content": observation})
                        consecutive_bad_steps += 1
                        if consecutive_bad_steps >= 3:
                            prediction = "Too many consecutive step errors."
                            termination = "consecutive_step_errors"
                            return self._build_result(
                                question=question,
                                answer=answer,
                                messages=messages,
                                prediction=prediction,
                                termination=termination,
                                rounds=round,
                                start_time=start_time,
                            )
                else:
                    observation = "Error: Invalid content format. Content must contain <tool_call> or <answer> tags. Let's try again."
                    messages.append(
                        {
                            "role": "assistant",
                            "content": content.strip(),
                            "step_error": True,
                        }
                    )
                    messages.append({"role": "user", "content": observation})
                    consecutive_bad_steps += 1
                    if consecutive_bad_steps >= 3:
                        prediction = "Too many consecutive step errors."
                        termination = "consecutive_step_errors"
                        return self._build_result(
                            question=question,
                            answer=answer,
                            messages=messages,
                            prediction=prediction,
                            termination=termination,
                            rounds=round,
                            start_time=start_time,
                        )

            # Determine whether another round is feasible
            if (
                self.enable_final_answer_fallback
                and num_llm_calls_available <= 0
                and "<answer>" not in content
            ):
                # Round limit reached, give model one final chance to answer
                final_instruction = {
                    "role": "user",
                    "content": f"You have reached the maximum number of reasoning rounds ({self.max_llm_calls}). Based on all the information gathered so far, please provide your best final answer now in the format: <think>your final thinking</think>\n<answer>your answer</answer>"
                }

                messages.append(final_instruction)

                print(f"Round {round}: Round limit reached, requesting final answer")

                try:
                    response = await self.call_server(messages)
                    final_content = response.text if hasattr(
                        response, "text") and response.text else ""
                    messages.append(
                        {"role": "assistant", "content": final_content.strip()})

                    if "<answer>" in final_content and "</answer>" in final_content:
                        prediction = final_content.split(
                            "<answer>")[1].split("</answer>")[0].strip()
                        termination = "answer"
                    else:
                        prediction = final_content.strip() if final_content.strip(
                        ) else f"No answer found after {self.max_llm_calls} rounds."
                        termination = "max_rounds_reached_no_answer"
                except Exception as exc:
                    prediction = f"No answer found after {self.max_llm_calls} rounds and model failure."
                    termination = f"round limit reached, model failed: {str(exc)}"

                return self._build_result(
                    question=question,
                    answer=answer,
                    messages=messages,
                    prediction=prediction,
                    termination=termination,
                    rounds=round,
                    start_time=start_time,
                )

        last_message_content = (
            messages[-1].get("content", "") if isinstance(messages[-1], dict) else ""
        )
        if (
            last_message_content
            and "<answer>" in last_message_content
            and "</answer>" in last_message_content
        ):
            prediction = last_message_content.split("<answer>")[1].split("</answer>")[0]
            termination = "answer"
        else:
            prediction = "No answer found."
            termination = "answer not found"
            if num_llm_calls_available == 0:
                termination = "exceed available llm calls"

        result = self._build_result(
            question=question,
            answer=answer,
            messages=messages,
            prediction=prediction,
            termination=termination,
            rounds=round,
            start_time=start_time,
        )

        print("\n🏁 DeepResearch completed:")
        print(f"   Rounds: {round}")
        print(f"   Time: {result['time_taken']:.1f}s")
        print(f"   Termination: {termination}")
        print(
            "   Token usage: prompt={prompt}, completion={completion}, max_prompt={max_prompt}".format(
                prompt=self.total_prompt_tokens,
                completion=self.total_completion_tokens,
                max_prompt=self.max_prompt_tokens,
            )
        )
        return result

    async def custom_call_tool(self, tool_name: str, tool_args: dict, **kwargs):
        """
        Execute tool calls with the available tools.

        Returns:
            Tool execution result (str or list for multimodal results)
        """
        if tool_name in self.tools:
            try:
                if hasattr(self.tools[tool_name], "call"):
                    if asyncio.iscoroutinefunction(self.tools[tool_name].call):
                        result = await self.tools[tool_name].call(**tool_args)
                    else:
                        result = self.tools[tool_name].call(**tool_args)
                elif callable(self.tools[tool_name]):
                    result = self.tools[tool_name](**tool_args)
                else:
                    result = f"Tool {tool_name} is not callable"

                return result

            except Exception as e:
                return f"Error calling tool {tool_name}: {e}"
        else:
            available_tools = list(self.tools.keys())
            return f"Tool {tool_name} not found. Available tools: {available_tools}"

    async def execute_python(self, code: str) -> str:
        """Execute Python code using the python_code tool."""
        if "python_code" in self.tools:
            try:
                tool = self.tools["python_code"]
                if hasattr(tool, "call"):
                    if asyncio.iscoroutinefunction(tool.call):
                        result = await tool.call(code=code)
                    else:
                        result = tool.call(code=code)
                    return str(result)
                else:
                    return "python_code tool is not callable"
            except Exception as e:
                return f"Python execution error: {e}"
        else:
            return "python_code tool not available"

    def reset(self):
        """Reset the agent state (for compatibility with rLLM workflow)."""
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    async def run(
        self,
        question: str,
        answer: str = None,
        images: list = None,
        **kwargs,
    ) -> dict:
        """
        Public interface for running the agent.

        Args:
            question: Research question to answer
            answer: Ground truth answer (optional, for evaluation)
            images: List of PIL images (optional)

        Returns:
            Result dictionary
        """
        self.reset()
        return await self._run(question, answer, images, **kwargs)


DeepResearchAgent = MultiTurnReactAgent
