from __future__ import annotations

import asyncio
import base64
import os
import time
import uuid

from copy import deepcopy
from io import BytesIO
from typing import Any, List, Optional

from PIL import Image
import re
from collections import Counter
import json5

# rLLM imports
from rllm.engine.rollout import RolloutEngine
from vision_deepresearch_async_workflow.tools.shared import (
    pop_tool_log_context,
    push_tool_log_context,
)

# Constants from original DeepResearch
OBS_START = "<tool_response>"
OBS_END = "\n</tool_response>"
MAX_LLM_CALL_PER_RUN = 50
MAX_PROMPT_LENGTH_PER_RUN = 64000
MAX_RESPONSE_LENGTH_PER_RUN = 4096
MAX_IMAGES = 50
DEFAULT_MAX_TOOL_RESPONSE_CHARS = 40000
_INTERNAL_TOOL_RESPONSE_ENTRIES_KEY = "_tool_response_entries"
_INTERNAL_TOOL_RESPONSE_MESSAGE_KEY = "_is_tool_response_message"


def _resolve_positive_int_limit(
    value: int | str | None, *, default: int, name: str
) -> int:
    """Resolve optional config-provided limits while preserving historical defaults."""
    if value is None:
        return default

    resolved = int(value)
    if resolved <= 0:
        raise ValueError(f"{name} must be > 0, got {resolved}")
    return resolved


def _resolve_optional_condenser_limit(value: int | str | None) -> int | None:
    if value is None:
        return None

    resolved = int(value)
    if resolved <= 0:
        return None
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


class LLMCallTimeoutError(TimeoutError):
    def __init__(self, message: str, *, failure_details: dict[str, Any]):
        super().__init__(message)
        self.failure_details = failure_details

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
    # List comprehension: slice from index i to i+n.
    ngrams = [text[i : i + n] for i in range(len(text) - n + 1)]

    total_count = len(ngrams)
    if total_count == 0:
        return False

    # 2. Count frequencies.
    ngram_counts = Counter(ngrams)
    unique_count = len(ngram_counts)

    # 3. Compute Distinct-N (unique count / total count).
    # Repetitive text is typically < 0.4.
    distinct_ratio = unique_count / total_count

    # 4. Determine repetition.
    is_repetitive = distinct_ratio < threshold

    return is_repetitive


def count_words(text: str) -> int:
    # Match segments that look like English words.
    # Rule: starts and ends with a letter, may contain letters, apostrophes, or hyphens.
    pattern = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)*")
    words = pattern.findall(text)
    return len(words)


def detect_malformed_answer_loop(text: str) -> str | None:
    """Detect repeated malformed final-answer patterns that should be masked."""
    if not isinstance(text, str) or not text:
        return None

    open_answer_count = text.count("<answer>")
    close_answer_count = text.count("</answer>")
    answer_then_think_count = len(re.findall(r"<answer>\s*<think>", text))

    if close_answer_count == 0:
        if answer_then_think_count >= 2:
            return "repeated_answer_then_think_no_close"
        if answer_then_think_count >= 1:
            return "answer_then_think_no_close"
        if open_answer_count >= 2:
            return "multiple_open_answer_tags_no_close"

    return None


def build_text_completion_prompt(
    messages: list[dict], allow_special: bool = True
) -> str:
    """
    Build text completion prompt from messages list.
    Adapted from qwen_agent.utils.utils.build_text_completion_prompt

    Args:
        messages: List of message dictionaries with 'role' and 'content' keys
        allow_special: Whether to allow special tokens (for compatibility)

    Returns:
        Formatted prompt string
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
        max_turn_tokens: int | None = None,
        max_prompt_tokens: int | None = None,
        max_llm_calls: int | None = None,
        condenser_max_tool_responses: int | None = None,
        condenser_min_tool_responses: int | None = None,
        condenser_max_images: int | None = None,
        condenser_min_images: int | None = None,
        **kwargs,
    ):
        """
        Initialize the ReAct agent.

        Args:
            rollout_engine: rLLM OpenAI engine for model inference
            tools: Dictionary of available tools {tool_name: tool_instance}
            system_prompt: Optional custom system prompt
            mode: "mm" always use image prompt, "text" always use text prompt, "auto" select by task images
            max_turn_tokens: Max response tokens per agent turn (overrides MAX_RESPONSE_LENGTH_PER_RUN)
            max_prompt_tokens: Max cumulative prompt tokens per run (overrides MAX_PROMPT_LENGTH_PER_RUN)
            max_llm_calls: Max rollout rounds per run (overrides MAX_LLM_CALL_PER_RUN)
            condenser_max_tool_responses: Trigger condenser when tool-response count exceeds this.
            condenser_min_tool_responses: After condensation, keep only this many most recent tool responses.
            condenser_max_images: Trigger condenser when tool-response image count exceeds this.
            condenser_min_images: After condensation, keep only this many most recent tool images.
        """
        self.rollout_engine = rollout_engine
        self.tools = tools or {}
        self.system_prompt = system_prompt
        self.mode = mode
        # Configuration from original DeepResearch
        self.max_llm_calls = _resolve_positive_int_limit(
            max_llm_calls,
            default=MAX_LLM_CALL_PER_RUN,
            name="max_llm_calls",
        )
        self.default_max_tries = default_max_tries

        # Smart context management using actual API consumption
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

        self.max_prompt_tokens = _resolve_positive_int_limit(
            max_prompt_tokens,
            default=MAX_PROMPT_LENGTH_PER_RUN,
            name="max_prompt_tokens",
        )
        self.max_response_tokens = _resolve_positive_int_limit(
            max_turn_tokens,
            default=MAX_RESPONSE_LENGTH_PER_RUN,
            name="max_turn_tokens",
        )
        self.max_tool_response_chars = _resolve_positive_int_limit(
            os.getenv("DEEPRESEARCH_TOOL_RESPONSE_MAX_CHARS"),
            default=DEFAULT_MAX_TOOL_RESPONSE_CHARS,
            name="DEEPRESEARCH_TOOL_RESPONSE_MAX_CHARS",
        )
        self.llm_call_timeout_seconds = self._resolve_timeout_seconds(
            os.getenv("DEEPRESEARCH_LLM_CALL_TIMEOUT_SECONDS")
        )
        self.llm_abort_timeout_seconds = self._resolve_timeout_seconds(
            os.getenv("DEEPRESEARCH_LLM_ABORT_TIMEOUT_SECONDS", "5")
        )
        self.async_sglang_allow_string_stop = _resolve_bool_flag(
            os.getenv("DEEPRESEARCH_ASYNC_SGLANG_STRING_STOP"),
            default=False,
            name="DEEPRESEARCH_ASYNC_SGLANG_STRING_STOP",
        )
        self.condenser_max_tool_responses = _resolve_optional_condenser_limit(
            condenser_max_tool_responses
        )
        self.condenser_min_tool_responses = _resolve_optional_condenser_limit(
            condenser_min_tool_responses
        )
        self.condenser_max_images = _resolve_optional_condenser_limit(
            condenser_max_images
        )
        self.condenser_min_images = _resolve_optional_condenser_limit(
            condenser_min_images
        )

        if self.condenser_max_tool_responses is not None:
            if self.condenser_min_tool_responses is None:
                self.condenser_min_tool_responses = self.condenser_max_tool_responses
            if self.condenser_min_tool_responses > self.condenser_max_tool_responses:
                raise ValueError(
                    "condenser_min_tool_responses must be <= condenser_max_tool_responses"
                )

        if self.condenser_max_images is not None:
            if self.condenser_min_images is None:
                self.condenser_min_images = self.condenser_max_images
            if self.condenser_min_images > self.condenser_max_images:
                raise ValueError(
                    "condenser_min_images must be <= condenser_max_images"
                )

        self.task_uid: str | None = None
        self.current_round: int = 0

    @staticmethod
    def _resolve_timeout_seconds(value: float | int | str | None) -> float | None:
        if value is None:
            return None

        resolved = float(value)
        if resolved <= 0:
            return None
        return resolved

    @staticmethod
    def _has_timed_out(deadline: float | None) -> bool:
        return deadline is not None and time.time() >= deadline

    @staticmethod
    def _get_remaining_timeout_seconds(deadline: float | None) -> float | None:
        if deadline is None:
            return None
        return max(0.0, deadline - time.time())

    def _build_timeout_result(
        self,
        *,
        question: str,
        answer: str | None,
        messages: list[dict],
        rounds: int,
        start_time: float,
        timeout_seconds: float,
        phase: str,
    ) -> dict:
        elapsed_seconds = time.time() - start_time
        return self._build_result(
            question=question,
            answer=answer,
            messages=messages,
            prediction="Timed out before completing the workflow.",
            termination="timeout",
            rounds=rounds,
            start_time=start_time,
            failure_reason=(
                f"Workflow reached timeout budget ({timeout_seconds:.1f}s) "
                f"at phase={phase} after {elapsed_seconds:.1f}s."
            ),
            failure_details={
                "phase": phase,
                "timeout_seconds": timeout_seconds,
                "elapsed_seconds": elapsed_seconds,
                "rounds_completed": rounds,
            },
        )

    def _resolve_effective_llm_call_timeout(
        self, deadline: float | None
    ) -> tuple[float | None, float | None]:
        remaining_budget_seconds = self._get_remaining_timeout_seconds(deadline)
        effective_timeout = remaining_budget_seconds

        if self.llm_call_timeout_seconds is not None:
            if effective_timeout is None:
                effective_timeout = self.llm_call_timeout_seconds
            else:
                effective_timeout = min(
                    effective_timeout, self.llm_call_timeout_seconds
                )

        return effective_timeout, remaining_budget_seconds

    def _build_llm_request_id(self, phase: str) -> str:
        request_scope = self.task_uid or "deepresearch"
        safe_phase = re.sub(r"[^A-Za-z0-9_.:-]+", "_", phase).strip("_") or "llm"
        return f"{request_scope}:{safe_phase}:{self.current_round}:{uuid.uuid4().hex}"

    async def _abort_llm_request(self, request_id: str) -> dict[str, Any]:
        abort_request = getattr(self.rollout_engine, "abort_request", None)
        if not request_id or not callable(abort_request):
            return {
                "attempted": False,
                "succeeded": False,
                "error": None,
            }

        try:
            if self.llm_abort_timeout_seconds is None:
                abort_result = await abort_request(request_id)
            else:
                abort_result = await asyncio.wait_for(
                    abort_request(request_id),
                    timeout=self.llm_abort_timeout_seconds,
                )
            return {
                "attempted": True,
                # SGLang's HTTP /abort_request returns HTTP 200 with an empty body on
                # success, so truthiness of the payload is not a reliable success
                # signal.
                "succeeded": True,
                "error": None,
            }
        except asyncio.TimeoutError:
            return {
                "attempted": True,
                "succeeded": False,
                "error": (
                    "abort_request exceeded "
                    f"{self.llm_abort_timeout_seconds:.1f}s"
                ),
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "attempted": True,
                "succeeded": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

    async def _call_server_with_timeout(
        self,
        messages: list[dict],
        *,
        deadline: float | None,
        phase: str,
        start_time: float,
        workflow_timeout_seconds: float | None,
        **kwargs,
    ):
        request_id = self._build_llm_request_id(phase)
        effective_timeout_seconds, remaining_budget_seconds = (
            self._resolve_effective_llm_call_timeout(deadline)
        )
        call_kwargs = dict(kwargs)
        call_kwargs["application_id"] = request_id

        if effective_timeout_seconds is None:
            return await self.call_server(messages, **call_kwargs)

        call_start_time = time.time()
        try:
            return await asyncio.wait_for(
                self.call_server(messages, **call_kwargs),
                timeout=effective_timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            abort_status = await self._abort_llm_request(request_id)
            llm_call_elapsed_seconds = time.time() - call_start_time
            workflow_elapsed_seconds = time.time() - start_time
            failure_details = {
                "phase": phase,
                "request_id": request_id,
                "llm_call_timeout_seconds": effective_timeout_seconds,
                "llm_call_elapsed_seconds": llm_call_elapsed_seconds,
                "workflow_elapsed_seconds": workflow_elapsed_seconds,
                "workflow_timeout_seconds": workflow_timeout_seconds,
                "remaining_budget_seconds_at_call_start": remaining_budget_seconds,
                "configured_llm_call_timeout_seconds": self.llm_call_timeout_seconds,
                "abort_attempted": abort_status["attempted"],
                "abort_succeeded": abort_status["succeeded"],
                "abort_error": abort_status["error"],
            }
            raise LLMCallTimeoutError(
                (
                    "LLM call exceeded timeout budget "
                    f"({effective_timeout_seconds:.1f}s) at phase={phase} "
                    f"after {llm_call_elapsed_seconds:.1f}s."
                ),
                failure_details=failure_details,
            ) from exc

    def sanity_check_output(self, content: str) -> bool:
        """Check if the model output contains the expected thinking structure."""
        return "<think>" in content and "</think>" in content

    def _get_default_stop_sequences(self) -> list[str]:
        """Stop at the chat turn boundary to avoid over-generating past the answer."""
        stop_sequences = [
            "</think_never_used_",
            "<answer><think>",
            "<answer> <think>",
            "<answer>\n<think>",
            "<answer>\n\n<think>",
            "<answer>\r\n<think>",
            "<answer>\r\n\r\n<think>",
            "<answer>\t<think>",
        ]
        chat_parser = getattr(self.rollout_engine, "chat_parser", None)
        eot_token = getattr(chat_parser, "eot_token", None)
        if isinstance(eot_token, str) and eot_token:
            if eot_token not in stop_sequences:
                stop_sequences.append(eot_token)
            stripped_eot_token = eot_token.rstrip()
            if stripped_eot_token and stripped_eot_token not in stop_sequences:
                stop_sequences.append(stripped_eot_token)
        return stop_sequences

    def _is_async_sglang_rollout(self) -> bool:
        """Whether the current rollout backend is async SGLang token-in/token-out."""
        config = getattr(self.rollout_engine, "config", None)
        actor_rollout_ref = getattr(config, "actor_rollout_ref", None)
        rollout_cfg = getattr(actor_rollout_ref, "rollout", None)
        rollout_name = str(getattr(rollout_cfg, "name", "") or "").lower()
        rollout_mode = str(getattr(rollout_cfg, "mode", "") or "").lower()
        return rollout_name == "sglang" and rollout_mode == "async"

    def _encode_single_token_stop_ids(self, stop_sequences: list[str]) -> list[int]:
        """Best-effort conversion of stop strings into single-token stop ids.

        Async SGLang runs with skip_tokenizer_init=True, so passing string-based
        stop sequences can crash inside the server. If a stop boundary maps to a
        single token on the client tokenizer, prefer stop_token_ids instead.
        """
        tokenizer = getattr(self.rollout_engine, "tokenizer", None)
        if tokenizer is None:
            return []

        stop_token_ids: list[int] = []
        for stop_sequence in stop_sequences:
            if not isinstance(stop_sequence, str) or not stop_sequence:
                continue
            try:
                token_ids = tokenizer.encode(stop_sequence, add_special_tokens=False)
            except Exception:
                continue
            if len(token_ids) == 1 and token_ids[0] not in stop_token_ids:
                stop_token_ids.append(token_ids[0])
        return stop_token_ids

    async def call_server(
        self, messages: list[dict], max_tries: Optional[int] = None, **kwargs
    ):
        """Call rollout engine once; assumes XML ReAct format."""
        model_messages = self._build_messages_for_model(messages)
        try:
            # Force per-round limits from DeepResearchAgent without local token estimation.
            if hasattr(self.rollout_engine, "max_prompt_length"):
                self.rollout_engine.max_prompt_length = int(self.max_prompt_tokens)
            if hasattr(self.rollout_engine, "max_response_length"):
                self.rollout_engine.max_response_length = int(self.max_response_tokens)

            kwargs.pop("max_new_tokens", None)
            kwargs["max_tokens"] = int(self.max_response_tokens)
            if "stop_sequences" in kwargs and "stop" not in kwargs:
                kwargs["stop"] = kwargs.pop("stop_sequences")
            else:
                kwargs.pop("stop_sequences", None)
            if self._is_async_sglang_rollout():
                stop_sequences = kwargs.pop("stop", None)
                if isinstance(stop_sequences, str):
                    stop_sequences = [stop_sequences]
                elif stop_sequences is None:
                    stop_sequences = self._get_default_stop_sequences()
                else:
                    stop_sequences = [seq for seq in stop_sequences if isinstance(seq, str)]

                if self.async_sglang_allow_string_stop:
                    if stop_sequences:
                        kwargs["stop"] = stop_sequences
                else:
                    kwargs.pop("stop", None)

                if kwargs.get("stop_token_ids") is None:
                    stop_token_ids = self._encode_single_token_stop_ids(stop_sequences)
                    if stop_token_ids:
                        kwargs["stop_token_ids"] = stop_token_ids
            elif kwargs.get("stop") is None:
                default_stop_sequences = self._get_default_stop_sequences()
                if default_stop_sequences:
                    kwargs["stop"] = default_stop_sequences
            response = await self.rollout_engine.get_model_response(
                messages=model_messages, **kwargs
            )

            if hasattr(response, "prompt_length") and hasattr(
                response, "completion_length"
            ):
                self.total_prompt_tokens += response.prompt_length
                self.total_completion_tokens += response.completion_length

            return response
        except Exception as exc:  # noqa: BLE001
            termination, failure_details = self._classify_call_server_failure(
                exc, model_messages
            )
            setattr(exc, "_deepresearch_failure_termination", termination)
            setattr(exc, "_deepresearch_failure_details", failure_details)
            print(
                "call_server failed: "
                f"type={failure_details['exception_type']} "
                f"message={failure_details['exception_message']} "
                f"prompt_tokens_est={failure_details['prompt_tokens_est']} "
                f"max_prompt_tokens={failure_details['max_prompt_tokens']} "
                f"max_response_tokens={failure_details['max_response_tokens']}"
            )
            raise

    def record_token_usage(self, response) -> None:
        """Record the latest prompt/completion token count from rollout engine."""
        prompt_tokens = getattr(response, "prompt_length", None)
        completion_tokens = getattr(response, "completion_length", None)

        if prompt_tokens is not None:
            try:
                self.total_prompt_tokens = int(prompt_tokens)
            except (TypeError, ValueError):  # noqa: PERF203
                self.total_prompt_tokens = 0

        if completion_tokens is not None:
            try:
                self.total_completion_tokens = int(completion_tokens)
            except (TypeError, ValueError):  # noqa: PERF203
                self.total_completion_tokens = 0

    def get_total_tokens_used(self) -> int:
        """Return the latest prompt + completion token usage reported by the engine."""
        return self.total_prompt_tokens + self.total_completion_tokens

    def _estimate_prompt_tokens(self, messages: list[dict]) -> int:
        """Estimate prompt length using the same multimodal path as the rollout engine."""
        tokenizer = getattr(self.rollout_engine, "tokenizer", None)
        chat_parser = getattr(self.rollout_engine, "chat_parser", None)
        processor = getattr(self.rollout_engine, "processor", None)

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
            has_user_images = any(
                isinstance(msg, dict)
                and msg.get("role") == "user"
                and msg.get("images") is not None
                for msg in messages
            )
            if has_user_images and processor is not None:
                image_data = chat_parser.process_image_data(messages)
                model_inputs = processor(text=[prompt], images=image_data)
                prompt_ids = model_inputs.get("input_ids", [[]])[0]
                return len(prompt_ids)

            token_ids = tokenizer.encode(prompt, add_special_tokens=False)
            return len(token_ids)
        except Exception as exc:  # noqa: BLE001
            print(f"[TokenEstimator] Failed to estimate prompt tokens: {exc}")
            return self.total_prompt_tokens

    def _classify_call_server_failure(
        self, exc: Exception, messages: list[dict]
    ) -> tuple[str, dict]:
        """Classify a rollout failure and attach prompt-limit diagnostics."""
        reason = getattr(exc, "reason", None)
        if reason is not None:
            termination = getattr(reason, "value", str(reason))
        else:
            termination = "error"

        failure_details = {
            "exception_type": type(exc).__name__,
            "exception_message": str(exc),
            "prompt_tokens_est": self._estimate_prompt_tokens(messages),
            "max_prompt_tokens": self.max_prompt_tokens,
            "max_response_tokens": self.max_response_tokens,
        }
        return termination, failure_details

    def _clone_public_messages(self, messages: list[dict]) -> list[dict]:
        public_messages = deepcopy(messages)
        for message in public_messages:
            if isinstance(message, dict):
                message.pop(_INTERNAL_TOOL_RESPONSE_ENTRIES_KEY, None)
                message.pop(_INTERNAL_TOOL_RESPONSE_MESSAGE_KEY, None)
        return public_messages

    def _is_tool_response_message(self, message: dict) -> bool:
        if not isinstance(message, dict):
            return False
        if message.get(_INTERNAL_TOOL_RESPONSE_MESSAGE_KEY):
            return True
        return message.get("role") == "user" and "<tool_response>" in str(
            message.get("content", "")
        )

    def _is_tool_call_message(self, message: dict) -> bool:
        if not isinstance(message, dict):
            return False
        return message.get("role") == "assistant" and "<tool_call>" in str(
            message.get("content", "")
        )

    def _render_tool_response_message(
        self, entries: list[dict]
    ) -> tuple[str, list[str] | None]:
        rendered_parts: list[str] = []
        rendered_images: list[str] = []

        for entry in entries:
            entry_type = entry.get("type")
            if entry_type == "image":
                rendered_text = str(entry.get("rendered_text", "")).strip()
                if rendered_text:
                    rendered_parts.append(rendered_text)
                image_payload = entry.get("image")
                if isinstance(image_payload, str) and image_payload:
                    rendered_images.append(image_payload)
            elif entry_type == "text":
                rendered_text = str(entry.get("text", "")).strip()
                if rendered_text:
                    rendered_parts.append(rendered_text)

        body = self._truncate_tool_response_text("\n".join(rendered_parts))
        content = f"<tool_response>\n{body}\n</tool_response>"
        return content, rendered_images or None

    def _truncate_tool_response_text(self, text: str) -> str:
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

    def _materialize_tool_response_message(
        self, message: dict, entries: list[dict]
    ) -> bool:
        content, images = self._render_tool_response_message(entries)
        body = content[len("<tool_response>\n") : -len("\n</tool_response>")]
        if not body.strip() and not images:
            return False

        message["content"] = content
        if images:
            message["images"] = images
        else:
            message.pop("images", None)
        message[_INTERNAL_TOOL_RESPONSE_ENTRIES_KEY] = entries
        message[_INTERNAL_TOOL_RESPONSE_MESSAGE_KEY] = True
        return True

    def _build_messages_for_model(self, messages: list[dict]) -> list[dict]:
        model_messages = deepcopy(messages)
        if (
            self.condenser_max_tool_responses is None
            and self.condenser_max_images is None
        ):
            return self._clone_public_messages(model_messages)

        tool_blocks: list[tuple[int | None, int]] = []
        for idx, message in enumerate(model_messages):
            if self._is_tool_response_message(message):
                assistant_idx = (
                    idx - 1
                    if idx > 0 and self._is_tool_call_message(model_messages[idx - 1])
                    else None
                )
                tool_blocks.append((assistant_idx, idx))

        indexes_to_drop: set[int] = set()

        if (
            self.condenser_max_tool_responses is not None
            and len(tool_blocks) > self.condenser_max_tool_responses
        ):
            keep_count = min(
                self.condenser_min_tool_responses
                or self.condenser_max_tool_responses,
                len(tool_blocks),
            )
            dropped_blocks = tool_blocks[:-keep_count]
            tool_blocks = tool_blocks[-keep_count:]
            for assistant_idx, response_idx in dropped_blocks:
                indexes_to_drop.add(response_idx)
                if assistant_idx is not None:
                    indexes_to_drop.add(assistant_idx)

        if self.condenser_max_images is not None:
            image_refs: list[tuple[int, int]] = []
            for _, response_idx in tool_blocks:
                if response_idx in indexes_to_drop:
                    continue
                entries = model_messages[response_idx].get(
                    _INTERNAL_TOOL_RESPONSE_ENTRIES_KEY, []
                )
                for entry_idx, entry in enumerate(entries):
                    if entry.get("type") == "image":
                        image_refs.append((response_idx, entry_idx))

            if len(image_refs) > self.condenser_max_images:
                keep_count = min(
                    self.condenser_min_images or self.condenser_max_images,
                    len(image_refs),
                )
                keep_image_refs = set(image_refs[-keep_count:])

                for assistant_idx, response_idx in tool_blocks:
                    if response_idx in indexes_to_drop:
                        continue
                    original_entries = model_messages[response_idx].get(
                        _INTERNAL_TOOL_RESPONSE_ENTRIES_KEY, []
                    )
                    filtered_entries = []
                    for entry_idx, entry in enumerate(original_entries):
                        if entry.get("type") != "image" or (
                            response_idx,
                            entry_idx,
                        ) in keep_image_refs:
                            filtered_entries.append(entry)
                    if not self._materialize_tool_response_message(
                        model_messages[response_idx], filtered_entries
                    ):
                        indexes_to_drop.add(response_idx)
                        if assistant_idx is not None:
                            indexes_to_drop.add(assistant_idx)

        condensed_messages = [
            message
            for idx, message in enumerate(model_messages)
            if idx not in indexes_to_drop
        ]
        return self._clone_public_messages(condensed_messages)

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
        failure_reason: str | None = None,
        failure_details: dict | None = None,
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
            "messages": self._clone_public_messages(messages),
            "prediction": prediction,
            "termination": termination,
            "rounds": rounds,
            "time_taken": time.time() - start_time,
            "token_usage": token_usage,
        }
        if failure_reason is not None:
            result["failure_reason"] = failure_reason
        if failure_details is not None:
            result["failure_details"] = failure_details
        return result

    def _evict_old_images(self):
        """Keep the full image history so image references remain stable."""
        return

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
        timeout_seconds = self._resolve_timeout_seconds(kwargs.pop("timeout_seconds", None))
        deadline = (
            start_time + timeout_seconds if timeout_seconds is not None else None
        )

        # Initialize image management
        self.all_images: list[str] = []
        self.task_image_count = 0

        if images:
            for img in images:
                if isinstance(img, str):
                    # Already base64 (with or without data URI prefix)
                    if not img.startswith("data:"):
                        img = f"data:image/jpeg;base64,{img}"
                    self.all_images.append(img)
                else:
                    # PIL Image
                    buffer = BytesIO()
                    img_to_save = img.convert("RGB") if getattr(img, "mode", "RGB") != "RGB" else img
                    img_to_save.save(buffer, format="JPEG")
                    b64 = f"data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode()}"
                    self.all_images.append(b64)
            self.task_image_count = len(self.all_images)

        # Select system prompt based on mode: mm/text/auto
        if self.mode == "mm":
            system_prompt = self.system_prompt or SYSTEM_PROMPT_WITH_IMAGES
        elif self.mode == "text":
            system_prompt = self.system_prompt or SYSTEM_PROMPT_TEXT_ONLY
        else:  # auto
            if images:
                system_prompt = self.system_prompt or SYSTEM_PROMPT_WITH_IMAGES
            else:
                system_prompt = self.system_prompt or SYSTEM_PROMPT_TEXT_ONLY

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

        if timeout_seconds is not None and self._has_timed_out(deadline):
            return self._build_timeout_result(
                question=question,
                answer=answer,
                messages=messages,
                rounds=round,
                start_time=start_time,
                timeout_seconds=timeout_seconds,
                phase="before_first_llm_call",
            )

        while num_llm_calls_available > 0:
            if timeout_seconds is not None and self._has_timed_out(deadline):
                return self._build_timeout_result(
                    question=question,
                    answer=answer,
                    messages=messages,
                    rounds=round,
                    start_time=start_time,
                    timeout_seconds=timeout_seconds,
                    phase="before_llm_call",
                )

            round += 1
            num_llm_calls_available -= 1
            self.current_round = round

            # Get model response from rollout engine
            try:
                response = await self._call_server_with_timeout(
                    messages,
                    deadline=deadline,
                    phase=f"llm_call_round_{round}",
                    start_time=start_time,
                    workflow_timeout_seconds=timeout_seconds,
                    **kwargs,
                )
            except LLMCallTimeoutError as exc:
                return self._build_result(
                    question=question,
                    answer=answer,
                    messages=messages,
                    prediction="Timed out before completing the workflow.",
                    termination="timeout",
                    rounds=round,
                    start_time=start_time,
                    failure_reason=str(exc),
                    failure_details=exc.failure_details,
                )
            except Exception as exc:  # noqa: BLE001
                termination = getattr(
                    exc, "_deepresearch_failure_termination", None
                )
                failure_details = getattr(
                    exc, "_deepresearch_failure_details", None
                )
                if termination is None or failure_details is None:
                    termination, failure_details = self._classify_call_server_failure(
                        exc, messages
                    )
                prediction = "call_server failed"
                return self._build_result(
                    question=question,
                    answer=answer,
                    messages=messages,
                    prediction=prediction,
                    termination=termination,
                    rounds=round,
                    start_time=start_time,
                    failure_reason=(
                        f"{failure_details['exception_type']}: "
                        f"{failure_details['exception_message']}"
                    ),
                    failure_details=failure_details,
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

            # Only XML ReAct tool calls are supported.
            if "<tool_call>" in content and "</tool_call>" in content:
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
                    if timeout_seconds is not None and self._has_timed_out(deadline):
                        return self._build_timeout_result(
                            question=question,
                            answer=answer,
                            messages=messages,
                            rounds=round,
                            start_time=start_time,
                            timeout_seconds=timeout_seconds,
                            phase=f"before_tool:{tool_name or 'unknown'}",
                        )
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

                # Process result — handle list (multimodal) returns
                tool_response_entries = []
                if isinstance(result, list):
                    for item in result:
                        if isinstance(item, dict) and item.get("type") == "image_url":
                            base64_str = item.get("image_url", {}).get("url", "")
                            if base64_str:
                                if not base64_str.startswith("data:"):
                                    base64_str = f"data:image/jpeg;base64,{base64_str}"
                                idx = len(self.all_images)
                                self.all_images.append(base64_str)
                                label = f"The following image is <image: {idx}>: <image>"
                                if item.get("title"):
                                    label += f"\n Title: {item['title']}"
                                if item.get("source_url"):
                                    label += f"\n Source: {item['source_url']}"
                                tool_response_entries.append(
                                    {
                                        "type": "image",
                                        "image": base64_str,
                                        "rendered_text": label,
                                    }
                                )
                        elif isinstance(item, dict) and item.get("type") == "text":
                            tool_response_entries.append(
                                {
                                    "type": "text",
                                    "text": item.get("text", ""),
                                }
                            )
                    self._evict_old_images()
                else:
                    tool_response_entries.append(
                        {
                            "type": "text",
                            "text": str(result),
                        }
                    )

                # Add tool response in ReAct format
                tool_message = {"role": "user"}
                if not self._materialize_tool_response_message(
                    tool_message, tool_response_entries
                ):
                    tool_message["content"] = "<tool_response>\n\n</tool_response>"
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
            # This allows o3 to execute tools even when it includes answer in same message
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

            elif detect_malformed_answer_loop(content):
                messages.append(
                    {
                        "role": "assistant",
                        "content": content.strip(),
                        "step_error": True,
                    }
                )
                prediction = "Malformed answer loop."
                termination = "malformed_answer_loop"
                return self._build_result(
                    question=question,
                    answer=answer,
                    messages=messages,
                    prediction=prediction,
                    termination=termination,
                    rounds=round,
                    start_time=start_time,
                )

            # Priority 3: No tool call and answer, just reasoning or format error
            else:
                is_repetitive = analyze_repetition_ngram(content)
                is_overlong = count_words(content) > 2500
                if is_repetitive and is_overlong:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": content.strip(),
                            "step_error": True,
                        }
                    )
                    prediction = "Repetition response"
                    termination = "repetition_detected"
                    return self._build_result(
                        question=question,
                        answer=answer,
                        messages=messages,
                        prediction=prediction,
                        termination=termination,
                        rounds=round,
                        start_time=start_time,
                    )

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
            if num_llm_calls_available <= 0 and "<answer>" not in content:
                final_instruction = {
                    "role": "user",
                    "content": (
                        f"You have reached the maximum number of reasoning rounds ({self.max_llm_calls}). "
                        "Based on all the information gathered so far, please provide your best final "
                        "answer now in the format: <think>your final thinking</think>\n"
                        "<answer>your answer</answer>"
                    ),
                }
                messages.append(final_instruction)

                try:
                    final_response = await self._call_server_with_timeout(
                        messages,
                        deadline=deadline,
                        phase="final_llm_call_after_max_rounds",
                        start_time=start_time,
                        workflow_timeout_seconds=timeout_seconds,
                    )
                    final_content = (
                        final_response.text
                        if hasattr(final_response, "text") and final_response.text
                        else ""
                    )
                    messages.append({"role": "assistant", "content": final_content.strip()})

                    if detect_malformed_answer_loop(final_content):
                        prediction = "Malformed answer loop."
                        termination = "malformed_answer_loop"
                    elif "<answer>" in final_content and "</answer>" in final_content:
                        prediction = (
                            final_content.split("<answer>")[1]
                            .split("</answer>")[0]
                            .strip()
                        )
                        termination = "answer"
                    else:
                        prediction = (
                            final_content.strip()
                            if final_content.strip()
                            else f"No answer found after {self.max_llm_calls} rounds."
                        )
                        termination = "max_rounds_reached_no_answer"
                except LLMCallTimeoutError as exc:
                    return self._build_result(
                        question=question,
                        answer=answer,
                        messages=messages,
                        prediction="Timed out before completing the workflow.",
                        termination="timeout",
                        rounds=round,
                        start_time=start_time,
                        failure_reason=str(exc),
                        failure_details=exc.failure_details,
                    )
                except Exception as exc:
                    prediction = (
                        f"No answer found after {self.max_llm_calls} rounds and model failure."
                    )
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

        Args:
            tool_name: Name of the tool to call
            tool_args: Arguments to pass to the tool

        Returns:
            Tool execution result (str or list for multimodal results)
        """
        if tool_name in self.tools:
            log_context_token = push_tool_log_context(
                task_uid=self.task_uid,
                round=self.current_round,
            )
            try:
                # Call the tool
                if hasattr(self.tools[tool_name], "call"):
                    # Async tool
                    if asyncio.iscoroutinefunction(self.tools[tool_name].call):
                        result = await self.tools[tool_name].call(**tool_args)
                    else:
                        result = self.tools[tool_name].call(**tool_args)
                elif callable(self.tools[tool_name]):
                    # Direct callable
                    result = self.tools[tool_name](**tool_args)
                else:
                    result = f"Tool {tool_name} is not callable"

                # Return raw result (may be list for multimodal tools)
                return result

            except Exception as e:
                return f"Error calling tool {tool_name}: {e}"
            finally:
                pop_tool_log_context(log_context_token)
        else:
            available_tools = list(self.tools.keys())
            return f"Tool {tool_name} not found. Available tools: {available_tools}"

    async def execute_python(self, code: str) -> str:
        """
        Execute Python code using the python_code tool.

        Args:
            code: Python code to execute

        Returns:
            Execution result as string
        """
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
        # Reset token counters for each new task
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
        # Reset token counters for each new run
        self.reset()
        return await self._run(question, answer, images, **kwargs)


DeepResearchAgent = MultiTurnReactAgent
