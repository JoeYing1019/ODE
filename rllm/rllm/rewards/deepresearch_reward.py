import asyncio
import ast
import json
import math
import os
import re
import time
import unicodedata
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

import httpx

from rllm.rewards.reward_types import RewardConfig, RewardInput, RewardOutput


def _shorten_for_log(text: Any, limit: int = 200) -> str:
    """Create a concise preview string for debug prints."""

    if text is None:
        return ""
    if not isinstance(text, str):
        try:
            text = json.dumps(text, ensure_ascii=False)
        except Exception:  # noqa: BLE001
            text = str(text)

    text = text.replace("\n", "\\n")
    if len(text) <= limit * 2:
        return text
    return f"{text[:limit]} ... {text[-limit:]}"


def _print_debug(tag: str, **fields: Any) -> None:
    """Standardized stdout debugging for reward function."""

    debug_enabled = os.getenv("DEEPRESEARCH_REWARD_DEBUG", "1").strip().lower()
    if debug_enabled in {"0", "false", "no"}:
        return

    parts = [f"[Reward][DeepResearch][{tag}]"]
    for key, value in fields.items():
        if isinstance(value, float):
            parts.append(f"{key}={value:.4f}")
        else:
            parts.append(f"{key}={value}")
    print(" ".join(parts))


def _parse_judge_decision(text: str | None) -> bool | None:
    """Parse a judge decision from JSON or legacy free-form output."""

    if not text:
        return None

    stripped = text.strip()
    json_candidates: list[str] = []
    fenced_match = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", stripped, flags=re.IGNORECASE)
    if fenced_match is not None:
        json_candidates.append(fenced_match.group(1))

    object_match = re.search(r"\{[\s\S]*\}", stripped)
    if object_match is not None:
        json_candidates.append(object_match.group(0))

    json_candidates.append(stripped)

    for candidate in json_candidates:
        try:
            parsed_obj = json.loads(candidate)
        except Exception:
            continue

        if not isinstance(parsed_obj, dict):
            continue

        decision_value = parsed_obj.get("correct")
        if isinstance(decision_value, bool):
            return decision_value
        if isinstance(decision_value, str):
            normalized = decision_value.strip().lower()
            if normalized in {"yes", "true", "correct"}:
                return True
            if normalized in {"no", "false", "incorrect"}:
                return False

    match = re.search(
        r'"?correct"?\s*:\s*\[?\s*"?(yes|no|true|false|correct|incorrect)"?\s*\]?',
        text,
        flags=re.IGNORECASE,
    )
    if match is None:
        return None

    return match.group(1).strip().lower() in {"yes", "true", "correct"}


def _parse_judge_equivalence(text: str | None) -> str | None:
    """Parse judge equivalence label from JSON or partially-truncated JSON."""

    if not text:
        return None

    stripped = text.strip()
    json_candidates: list[str] = []
    fenced_match = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", stripped, flags=re.IGNORECASE)
    if fenced_match is not None:
        json_candidates.append(fenced_match.group(1))

    object_match = re.search(r"\{[\s\S]*\}", stripped)
    if object_match is not None:
        json_candidates.append(object_match.group(0))

    json_candidates.append(stripped)

    for candidate in json_candidates:
        try:
            parsed_obj = json.loads(candidate)
        except Exception:
            continue

        if not isinstance(parsed_obj, dict):
            continue

        equivalence = parsed_obj.get("equivalence")
        if isinstance(equivalence, str) and equivalence.strip():
            return _normalize_judge_equivalence_label(equivalence)

    match = re.search(
        r'"?equivalence"?\s*:\s*"?(exact|exact_match|format|semantic|wrong|missing|ambiguous)"?',
        text,
        flags=re.IGNORECASE,
    )
    if match is None:
        return None

    return _normalize_judge_equivalence_label(match.group(1))


def _normalize_judge_equivalence_label(label: str | None) -> str | None:
    """Normalize judge equivalence aliases to the canonical label set."""

    if label is None:
        return None

    normalized = label.strip().lower()
    if not normalized:
        return None

    alias_map = {
        "exact_match": "exact",
    }
    return alias_map.get(normalized, normalized)


def _normalize_azure_endpoint(endpoint: str | None) -> str | None:
    """Normalize Azure endpoint to the base form expected by AzureOpenAI."""

    if endpoint is None:
        return None

    normalized = endpoint.strip().rstrip("/")
    if not normalized:
        return None

    normalized = re.sub(r"/chat/completions/?$", "", normalized, flags=re.IGNORECASE)
    normalized = re.sub(
        r"/openai/deployments/[^/]+/?$",
        "",
        normalized,
        flags=re.IGNORECASE,
    )
    return normalized


def _latin_fold(text: str) -> str:
    """
    Fold accents for Latin-script matching without changing the main normalization path.
    """

    if not text:
        return ""
    return (
        unicodedata.normalize("NFKD", text)
        .encode("ascii", "ignore")
        .decode("ascii")
    )


T = TypeVar("T")


def _get_requests_proxies() -> dict[str, str | None] | None:
    """Build requests-compatible proxy mapping from TOOL_HTTPS_PROXY."""

    proxy_value = os.getenv("TOOL_HTTPS_PROXY")
    if proxy_value is None:
        return None

    proxy_value = proxy_value.strip()
    if not proxy_value or proxy_value.lower() == "none":
        return {"http": None, "https": None}

    return {"http": proxy_value, "https": proxy_value}


def _run_with_retries_sync(
    func: Callable[[], T], attempts: int = 3, delay: float = 1.0
) -> T:
    """Execute a callable with retry support (synchronous)."""

    last_error: Exception | None = None
    for attempt in range(1, max(attempts, 1) + 1):
        try:
            return func()
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt >= attempts:
                break
            if delay > 0:
                time.sleep(delay)

    if last_error is not None:
        raise last_error

    raise RuntimeError("run_with_retries_sync executed without performing any attempts")


async def _async_run_with_retries(
    func: Callable[[], T], attempts: int = 3, delay: float = 1.0
) -> T:
    """Execute a callable with retry support using asyncio.to_thread."""

    last_error: Exception | None = None
    for attempt in range(1, max(attempts, 1) + 1):
        try:
            return await asyncio.to_thread(func)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt >= attempts:
                break
            if delay > 0:
                await asyncio.sleep(delay)

    if last_error is not None:
        raise last_error

    raise RuntimeError(
        "async_run_with_retries executed without performing any attempts"
    )


def _run_async_or_sync(
    coro: Awaitable[T], fallback: Callable[[], T], *, fallback_tag: str
) -> tuple[T, str]:
    """
    Execute coroutine when no running event loop exists, otherwise use fallback.

    Returns a tuple of (result, execution_mode).
    """

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro), "async"

    _print_debug(fallback_tag, reason="event_loop_running", action="use_sync_fallback")
    return fallback(), "sync_fallback"


class RewardDeepResearchFn:
    """
    A simple 1/0 reward for DeepResearch-style answers.

    - Extract final answer from the model response (prefers <answer>...</answer> if present)
    - Normalize and exact-match against ground truth (string or list of strings)
    - Return 1.0 if correct, else 0.0
    """

    def __init__(self, config: RewardConfig):
        self.config = config
        # judge configuration from env
        self.use_judge: bool = True  # default enable LLM judge
        self.base_url: str | None = os.getenv("JUDGE_BASE_URL")
        requested_model = os.getenv("JUDGE_MODEL") or os.getenv("OPENAI_JUDGE_MODEL")
        # vLLM local judge support
        self.vllm_url: str | None = os.getenv("JUDGE_URL")
        self.is_vllm: bool = bool(self.vllm_url)
        # Azure OpenAI support
        self.azure_endpoint: str | None = _normalize_azure_endpoint(
            os.getenv("JUDGE_AZURE_ENDPOINT")
        )
        self.azure_api_version: str = os.getenv("JUDGE_AZURE_API_VERSION", "2024-03-01-preview")
        self.is_azure: bool = bool(self.azure_endpoint)
        # prefer explicit JUDGE_API_KEY; fallback to OPENAI / TOGETHER / AZURE
        self.api_key: str | None = (
            os.getenv("JUDGE_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("TOGETHER_AI_API_KEY")
        )
        self.azure_model_api_keys: dict[str, str] = {
            "gemini-3-pro-preview-new-priority": os.getenv(
                "JUDGE_GEMINI_3_PRO_PREVIEW_NEW_PRIORITY_API_KEY", ""
            )
        }
        self.model: str = requested_model or "gpt-5.2"
        fallback_models_env = os.getenv("JUDGE_FALLBACK_MODELS")
        if fallback_models_env is not None:
            configured_fallbacks = [
                model.strip() for model in fallback_models_env.split(",") if model.strip()
            ]
        else:
            configured_fallbacks = [
                "gemini-2.5-pro",
                "openai_qwen2.5-32b-instruct",
            ]
        self.azure_judge_models: list[str] = []
        for model_name in [self.model, *configured_fallbacks]:
            if self._is_unsupported_nonstream_azure_judge_model(model_name):
                _print_debug(
                    "Judge/Azure/SkipModel",
                    model=model_name,
                    reason="unsupported_nonstream_model",
                )
                continue
            if model_name not in self.azure_judge_models:
                self.azure_judge_models.append(model_name)
        self.judge_temperature = float(os.getenv("JUDGE_TEMPERATURE", "0"))
        self.judge_max_tokens = int(os.getenv("JUDGE_MAX_TOKENS", "800"))
        self.gemini_judge_max_tokens = max(
            self.judge_max_tokens,
            int(os.getenv("JUDGE_GEMINI_MAX_TOKENS", "12288")),
        )
        self.gemini_thinking_budget_tokens = max(
            1024,
            int(os.getenv("JUDGE_GEMINI_THINKING_BUDGET_TOKENS", "8192")),
        )
        self.gemini_include_thoughts = os.getenv(
            "JUDGE_GEMINI_INCLUDE_THOUGHTS", "0"
        ).strip().lower() in {"1", "true", "yes"}
        self.judge_force_json = os.getenv("JUDGE_FORCE_JSON", "1").strip().lower() not in {
            "0",
            "false",
            "no",
        }
        self.judge_extra_headers = {"X-TT-LOGID": os.getenv("JUDGE_X_TT_LOGID", "")}

        # Infer base_url if not provided
        if not self.is_vllm and not self.is_azure and self.base_url is None:
            if os.getenv("TOGETHER_AI_API_KEY") and self.api_key == os.getenv(
                "TOGETHER_AI_API_KEY"
            ):
                self.base_url = "https://api.together.xyz/v1"
                # provide a reasonable default together model id if not overridden
                if requested_model is None and "gpt-" in self.model.lower():
                    self.model = os.getenv(
                        "JUDGE_MODEL", "Qwen/Qwen3-VL-30B-A3B-Instruct"
                    )
            else:
                self.base_url = "https://api.openai.com/v1"

        # If using vLLM locally, prefer a local instruct model unless explicitly overridden.
        if self.is_vllm and requested_model is None:
            self.model = "Qwen/Qwen3-VL-30B-A3B-Instruct"

        # Azure OpenAI client cache (some judge models require different AKs)
        self._azure_client_cache: dict[str, Any] = {}
        self._azure_openai_module = None
        if self.is_azure:
            try:
                import openai as _openai

                self._azure_openai_module = _openai
            except Exception as exc:
                _print_debug("Azure/Init", status="Failed", error=str(exc))
                self._azure_openai_module = None

        # http client (sync)
        self._client: httpx.Client | None = None
        self._judge_proxies = _get_requests_proxies()
        self.judge_retry_attempts = int(os.getenv("JUDGE_RETRY_ATTEMPTS", "3"))
        self.judge_retry_delay = float(os.getenv("JUDGE_RETRY_DELAY", "1.0"))
        self.judge_timeout = float(os.getenv("JUDGE_TIMEOUT", "300"))
        if self.use_judge and (self.api_key or self.is_vllm):
            try:
                self._client = httpx.Client(timeout=60.0)
            except Exception:
                self._client = None

    def _strip_think(self, s: str) -> str:
        # Remove think-like blocks and rollout artifacts such as
        # <think_never_used_xxx> ... </think_never_used_xxx>.
        s = re.sub(r"<think[^>]*>[\s\S]*?</think[^>]*>", " ", s, flags=re.IGNORECASE)
        s = re.sub(r"</?think[^>]*>", " ", s, flags=re.IGNORECASE)
        s = re.sub(r"<tool_call[^>]*>[\s\S]*?</tool_call>", " ", s, flags=re.IGNORECASE)
        s = re.sub(r"</?tool_call[^>]*>", " ", s, flags=re.IGNORECASE)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    def _looks_like_missing_answer(self, text: str) -> bool:
        """Detect common failure strings that should never be judged as correct."""

        normalized = self.normalize(text)
        if not normalized:
            return True

        missing_markers = (
            "no answer found after",
            "no answer found",
            "answer not found",
            "call_server failed",
            "model failure",
            "failed to solve",
            "could not solve",
            "unable to solve",
            "unable to answer",
            "i could not answer",
            "i cannot answer",
            "i can't answer",
            "i do not know",
            "i don't know",
            "not enough information",
            "insufficient information",
            "refused to answer",
        )
        return any(marker in normalized for marker in missing_markers)

    def _build_judging_prompt(
        self,
        *,
        question: str,
        reference_answer: Any,
        candidate_answer: str,
        full_response: str,
    ) -> str:
        """Build the judge prompt."""

        return (
            "You are a precise final-answer judge.\n"
            "Your job is to decide whether the candidate final answer matches the correct answer.\n"
            "Be conservative, but grade like a careful human evaluator rather than a brittle string matcher.\n"
            "Do not require the candidate to copy the reference wording if it clearly gives the same answer.\n\n"
            "[Question]\n{question}\n\n"
            "[Correct Answer]\n{reference_answer}\n\n"
            "[Candidate Final Answer]\n{candidate_answer}\n\n"
            "[Full Model Response For Context]\n{full_response}\n\n"
            "Task: Determine whether the candidate final answer is correct.\n\n"
            "Decision rules:\n"
            "1. Judge the candidate final answer itself, not the quality or completeness of the explanation.\n"
            "2. A short answer can still be fully correct. Do NOT require supporting reasoning, derivations, citations, or extra context.\n"
            "3. If the candidate final answer exactly matches the correct answer after normalizing case, whitespace, simple punctuation, commas, or trailing zeros, you MUST mark it correct.\n"
            "4. First identify what kind of answer the question asks for: a named concept/entity, a definition, a purpose/function, a mechanism/explanation, a date/date range, a number, an identifier, a location, or a list/set of items.\n"
            "5. Accept direct semantic equivalence when the candidate gives the same answer in a different surface form.\n"
            "6. Accept term-definition equivalence if the candidate uniquely names the same concept as the reference definition, or uniquely gives the defining description of the referenced term.\n"
            "7. Accept a more specific but non-contradictory answer when it still directly answers the question. Example: 'Hungary' vs 'Budapest, Hungary' can still be correct for a birthplace/location question.\n"
            "8. Accept harmless category or wording variation when it preserves the same core meaning. Examples: 'tech sector' vs 'technology industry'; 'canvas art prints' vs 'canvas prints'; 'Cloudflare Ray ID' vs 'Ray ID'.\n"
            "9. Accept a correct answer embedded inside a full sentence if the sentence is still directly answering the question and is not contradicted by other content.\n"
            "10. For event questions such as 'what event is taking place', accept a scene description if it clearly identifies the same event, even when it also mentions people, actions, or outcomes within that event.\n"
            "11. For cause/reason/purpose questions, the stated cause must match. A related but different explanation is wrong, even if it concerns the same incident.\n"
            "12. For broad class questions like what animal/object/product/category it is, a correct subtype is acceptable. Example: 'a snake' vs 'a blue pit viper'.\n"
            "13. For numbers, dimensions, and formulas, accept mathematically equivalent forms and reasonable decimal approximations when they clearly refer to the same value. Example: 'log(2)/log(3)' vs '0.6309'.\n"
            "14. For dates or date ranges, every required boundary must match. A shifted start date or end date is wrong. But if the reference is only a year, a full date within that same year is acceptable.\n"
            "15. For people, places, products, projects, works, documents, organizations, or other named entities, a different entity is wrong even if it is similar, related, or from the same family.\n"
            "16. Accept standard abbreviated company names and obvious person-name variants when they still unambiguously identify the same entity. Examples: 'Anker' vs 'Anker Innovations'; 'Clément Delangue' vs 'Clem Delangue'.\n"
            "17. For open-set questions signaled by wording like 'some examples', 'for example', or 'what are examples', accept alternate valid examples even if they do not exactly match the reference list.\n"
            "18. For closed-set questions asking which organizations, which dates, what components, or what exact set of items, extra incorrect items or missing required items are wrong.\n"
            "19. If the candidate gives only a related topic, a broad discussion, or background context instead of the answer itself, mark no.\n"
            "20. If the candidate answer is ambiguous, hedged, contradictory, missing required specificity, or not an answer, mark no.\n"
            "21. If the candidate answer says it could not solve the task, refused to answer, gives no answer, or only shows tool traces / search queries, mark no.\n"
            "22. If the candidate merely mentions the reference phrase inside a negated statement, failure trace, or quoted query, that is still wrong.\n\n"
            "Calibration examples:\n"
            "- Correct: reference='A set of edges without common vertices.' candidate='matching'\n"
            "- Correct: reference='Thought experiments.' candidate='used to explore philosophical questions about perception and reality'\n"
            "- Correct: reference='Saxbys coffee shop' candidate='The Saxbys location at the University of Pennsylvania...'\n"
            "- Correct: reference='Barcelona vs Inter Milan Champions League match' candidate='The image shows Lamine Yamal celebrating during the Barcelona vs Inter Milan Champions League semi-final.'\n"
            "- Correct: reference='2025' candidate='April 17, 2025'\n"
            "- Correct: reference='A snake' candidate='Gary, a blue pit viper'\n"
            "- Correct: reference='Anker Innovations' candidate='Anker'\n"
            "- Correct: reference='Clem Delangue' candidate='Clément Delangue'\n"
            "- Correct: reference='log(2)/log(3)' candidate='0.6309'\n"
            "- Wrong: reference='April 22 - 29' candidate='April 23 to April 29, 2025'\n"
            "- Wrong: reference='The HIVE Evo' candidate='The HIVE - Modular Hex Drawers'\n"
            "- Wrong: reference='precautionary checks after a gruelling bout' candidate='severe dehydration from weight cut'\n"
            "- Wrong: reference='1500 light-years' candidate='1375 light-years'\n"
            "- Wrong: reference='the Ocean's trilogy' candidate='Ocean's Eleven'\n\n"
            "- Wrong: reference='Ex Machina' candidate='About Time'\n"
            "- Wrong: reference='Canvas art prints' candidate='giclee prints'\n"
            "- Wrong: reference='Martha' candidate='None of the characters... Martha'\n\n"
            "Return ONLY a single-line JSON object with no markdown fences and no extra text:\n"
            '{{"correct":"yes"|"no","equivalence":"exact"|"format"|"semantic"|"wrong"|"missing"|"ambiguous","reason":"one short sentence"}}'
        ).format(
            question=question,
            reference_answer=str(reference_answer),
            candidate_answer=str(candidate_answer),
            full_response=str(full_response or ""),
        )

    def _build_judge_request_kwargs(self, *, include_response_format: bool) -> dict[str, Any]:
        """Build request kwargs shared by Azure and OpenAI-compatible judge calls."""

        kwargs: dict[str, Any] = {
            "temperature": self.judge_temperature,
            "max_tokens": self.judge_max_tokens,
        }
        if include_response_format and self.judge_force_json:
            kwargs["response_format"] = {"type": "json_object"}
        return kwargs

    def _judge_request_variants(self) -> list[tuple[str, dict[str, Any]]]:
        """Try JSON mode first, then a plain-text fallback if needed."""

        plain_kwargs = self._build_judge_request_kwargs(include_response_format=False)
        if not self.judge_force_json:
            return [("plain", plain_kwargs)]

        json_kwargs = self._build_judge_request_kwargs(include_response_format=True)
        return [("json", json_kwargs), ("plain", plain_kwargs)]

    def _azure_model_sequence(self) -> list[str]:
        """Return the ordered Azure judge fallback chain."""

        if not self.is_azure:
            return [self.model]
        return list(self.azure_judge_models)

    def _is_unsupported_nonstream_azure_judge_model(self, model_name: str) -> bool:
        """Return whether the Azure judge model is unsupported in non-stream judge mode."""

        return model_name.strip().lower() in {"qwq-plus"}

    def _get_azure_api_key_for_model(self, model_name: str) -> str | None:
        """Return the Azure AK to use for the given judge model."""

        return self.azure_model_api_keys.get(model_name) or self.api_key

    def _get_azure_client_for_model(self, model_name: str):
        """Return a cached Azure client for the model's configured AK."""

        if not self.is_azure or self._azure_openai_module is None:
            return None

        api_key = self._get_azure_api_key_for_model(model_name)
        if not api_key:
            return None

        cache_key = f"{self.azure_endpoint}|{self.azure_api_version}|{api_key}"
        client = self._azure_client_cache.get(cache_key)
        if client is not None:
            return client

        try:
            client = self._azure_openai_module.AzureOpenAI(
                azure_endpoint=self.azure_endpoint,
                api_version=self.azure_api_version,
                api_key=api_key,
            )
        except Exception as exc:
            _print_debug(
                "Azure/Init",
                status="Failed",
                model=model_name,
                error=str(exc),
            )
            return None

        self._azure_client_cache[cache_key] = client
        return client

    def _is_gemini_judge_model(self, model_name: str) -> bool:
        """Return whether the Azure judge model is a Gemini-family deployment."""

        return model_name.strip().lower().startswith("gemini-")

    def _build_azure_request_kwargs(
        self,
        *,
        model_name: str,
        request_kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        """Apply model-specific Azure request tuning for judge calls."""

        adjusted_kwargs = dict(request_kwargs)
        if not self._is_gemini_judge_model(model_name):
            return adjusted_kwargs

        adjusted_kwargs["max_tokens"] = max(
            int(adjusted_kwargs.get("max_tokens", self.judge_max_tokens)),
            self.gemini_judge_max_tokens,
        )
        adjusted_kwargs["extra_body"] = {
            **dict(adjusted_kwargs.get("extra_body") or {}),
            "thinking": {
                "include_thoughts": self.gemini_include_thoughts,
                "budget_tokens": self.gemini_thinking_budget_tokens,
            },
        }
        return adjusted_kwargs

    def _should_switch_azure_model(self, exc: Exception) -> bool:
        """Decide whether an Azure judge error should trigger model fallback immediately."""

        timeout_types = (TimeoutError,)
        if isinstance(exc, timeout_types):
            return True

        exc_name = type(exc).__name__.lower()
        message = str(exc).lower()
        switch_markers = (
            "timeout",
            "timed out",
            "readtimeout",
            "connecttimeout",
            "apitimeouterror",
            "connection error",
            "apiconnectionerror",
            "rate limit",
            "ratelimit",
            "too many requests",
            "429",
            "qpm",
            "quota",
            "resource exhausted",
            "resource_exhausted",
        )
        return any(marker in exc_name or marker in message for marker in switch_markers)

    def _semantic_entity_anchor_missing(self, *, reference: str, candidate: str) -> bool:
        """
        Guard against false positives on short named entities.

        Allow semantic matches only when the candidate preserves at least two
        informative reference tokens (or all tokens when there are exactly two).
        """

        if not self._looks_like_named_entity_reference(reference):
            return False

        if self._phrase_containment_equivalent(reference=reference, candidate=candidate):
            return False

        if self._generic_modifier_equivalent(reference=reference, candidate=candidate):
            return False

        stop_tokens = {"the", "and", "for", "with", "from", "into", "onto"}

        def alias_match(token: str, token_set: set[str]) -> bool:
            if token in token_set:
                return True
            if len(token) < 4:
                return False
            return any(
                len(other) >= 4 and (token.startswith(other) or other.startswith(token))
                for other in token_set
            )

        def informative_tokens(text: str) -> list[str]:
            folded = _latin_fold(text).lower()
            return [
                token
                for token in re.findall(r"[a-z0-9]+", folded)
                if len(token) >= 3 and token not in stop_tokens
            ]

        ref_tokens = informative_tokens(reference)
        if len(ref_tokens) < 2 or len(ref_tokens) > 6:
            return False

        candidate_tokens = set(informative_tokens(candidate))
        overlap = sum(1 for token in ref_tokens if alias_match(token, candidate_tokens))
        required_overlap = min(2, len(ref_tokens))
        return overlap < required_overlap

    def _looks_like_named_entity_reference(self, reference: str) -> bool:
        """
        Restrict the semantic-yes guard to title-like short entities.

        This avoids overriding the judge for generic category phrases such as
        "tech sector" or "canvas art prints", while still catching cases like
        "The HIVE Evo".
        """

        if any(separator in reference for separator in {"|", ",", ";"}):
            return False

        normalized_reference = self.normalize(reference)
        if self._extract_single_numeric_value(normalized_reference) is not None:
            return False

        lower_tokens = re.findall(r"[a-z0-9]+", normalized_reference)
        if not lower_tokens:
            return False

        generic_prefixes = {
            "children",
            "adults",
            "students",
            "visitors",
            "people",
            "pensioners",
            "parts",
            "regions",
            "areas",
        }
        descriptor_words = {
            "brand",
            "company",
            "startup",
            "ceo",
            "founder",
            "team",
            "group",
            "agency",
            "organization",
            "organisation",
            "museum",
            "program",
        }
        generic_suffixes = {
            "sneaker",
            "sneakers",
            "shoe",
            "shoes",
            "material",
            "materials",
            "generation",
            "dollar",
            "dollars",
            "million",
            "billion",
            "year",
            "years",
            "payment",
            "payments",
        }
        if lower_tokens[0] in generic_prefixes or lower_tokens[-1] in generic_suffixes:
            return False
        if len(lower_tokens) >= 2 and lower_tokens[1] in descriptor_words:
            return False
        if lower_tokens[0] in {"the", "a", "an"} and len(lower_tokens) >= 3 and lower_tokens[2] in descriptor_words:
            return False

        tokens = re.findall(r"[A-Za-z0-9À-ÿα-ωΑ-Ω']+", reference)
        if len(tokens) < 2 or len(tokens) > 6:
            return False

        alphabetic_tokens = [token for token in tokens if any(ch.isalpha() for ch in token)]
        if len(alphabetic_tokens) < 1:
            return False

        title_like_count = sum(
            1
            for token in alphabetic_tokens
            if (token[:1].isupper() and token[1:].islower())
            or (token.isupper() and len(token) >= 2)
        )
        required = max(1, len(alphabetic_tokens) // 2 + len(alphabetic_tokens) % 2)
        return title_like_count >= required

    def _phrase_containment_equivalent(self, *, reference: str, candidate: str) -> bool:
        """
        Accept non-contradictory phrase containment.

        Examples:
        - "Hungary" vs "Budapest, Hungary"
        - "Cloudflare Ray ID" vs "Ray ID"
        - "Acèh" vs "Ôn Keue - Wikipèdia bahsa Acèh"
        """

        ref_norm = self.normalize(reference)
        cand_norm = self.normalize(candidate)
        if not ref_norm or not cand_norm or ref_norm == cand_norm:
            return False

        shorter, longer = (
            (ref_norm, cand_norm) if len(ref_norm) <= len(cand_norm) else (cand_norm, ref_norm)
        )
        if shorter not in longer:
            return False

        shorter_tokens = re.findall(r"[a-z0-9]+", shorter)
        if not shorter_tokens:
            return False

        if len(shorter_tokens) == 1 and len(shorter_tokens[0]) < 5:
            return False

        longer_tokens = re.findall(r"[a-z0-9]+", longer)
        if len(longer_tokens) > len(shorter_tokens) + 6:
            return False

        negative_markers = (
            " no ",
            " not ",
            " none ",
            " without ",
            " unable ",
            " could not ",
            " did not ",
            " does not ",
            " do not ",
            " not found ",
            " no answer ",
            " answer not found ",
            " missing ",
            " failed ",
            " tool_call ",
            " query ",
            " search ",
        )
        longer_with_padding = f" {longer} "
        if any(marker in longer_with_padding for marker in negative_markers):
            return False

        return True

    def _semantic_core_tokens(self, text: str) -> tuple[str, ...]:
        """
        Build a lenient token representation for short product/category phrases.
        """

        synonym_map = {
            "tech": "technology",
            "technology": "technology",
            "sector": "industry",
            "industry": "industry",
            "print": "print",
            "prints": "print",
        }
        removable_tokens = {
            "the",
            "a",
            "an",
            "art",
        }

        tokens: list[str] = []
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            mapped = synonym_map.get(token, token)
            if mapped in removable_tokens:
                continue
            if mapped == "print":
                continue
            tokens.append(mapped)
        return tuple(tokens)

    def _generic_modifier_equivalent(self, *, reference: str, candidate: str) -> bool:
        """
        Accept mild modifier differences for generic noun phrases.

        Examples:
        - "Canvas art prints" vs "Canvas prints"
        - "Photography prints" vs "photography"
        - "Tech sector" vs "technology industry"
        """

        ref_core = self._semantic_core_tokens(reference)
        cand_core = self._semantic_core_tokens(candidate)
        return bool(ref_core) and ref_core == cand_core

    def _extract_single_numeric_value(self, text: str) -> float | None:
        stripped = text.strip().lower()
        if not stripped:
            return None

        tokens = re.findall(r"[-+]?\d+(?:\.\d+)?", stripped)
        if len(tokens) != 1:
            return None

        words = re.findall(r"[a-z0-9\.]+", stripped)
        if len(words) > 4:
            return None

        try:
            return float(tokens[0])
        except Exception:
            return None

    def _contains_approximation_marker(self, text: str) -> bool:
        normalized = self.normalize(text)
        markers = (
            "about",
            "around",
            "approximately",
            "approx",
            "approx.",
            "over",
            "more than",
            "less than",
            "nearly",
            "almost",
        )
        return any(marker in normalized for marker in markers)

    def _safe_eval_numeric_expression(self, expr: str) -> float | None:
        allowed_funcs = {
            "log": math.log,
            "sqrt": math.sqrt,
        }
        allowed_names = {
            "pi": math.pi,
            "e": math.e,
        }

        expr = expr.strip().lower().replace("^", "**")
        if not expr:
            return None
        if not re.fullmatch(r"[0-9a-z\.\+\-\*\/\(\)\s,]+", expr):
            return None

        def _eval(node: ast.AST) -> float:
            if isinstance(node, ast.Expression):
                return _eval(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return float(node.value)
            if isinstance(node, ast.Num):
                return float(node.n)
            if isinstance(node, ast.BinOp):
                left = _eval(node.left)
                right = _eval(node.right)
                if isinstance(node.op, ast.Add):
                    return left + right
                if isinstance(node.op, ast.Sub):
                    return left - right
                if isinstance(node.op, ast.Mult):
                    return left * right
                if isinstance(node.op, ast.Div):
                    return left / right
                if isinstance(node.op, ast.Pow):
                    return left**right
                raise ValueError("unsupported operator")
            if isinstance(node, ast.UnaryOp):
                value = _eval(node.operand)
                if isinstance(node.op, ast.UAdd):
                    return value
                if isinstance(node.op, ast.USub):
                    return -value
                raise ValueError("unsupported unary operator")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                func_name = node.func.id
                if func_name not in allowed_funcs:
                    raise ValueError("unsupported function")
                args = [_eval(arg) for arg in node.args]
                return float(allowed_funcs[func_name](*args))
            if isinstance(node, ast.Name) and node.id in allowed_names:
                return float(allowed_names[node.id])
            raise ValueError("unsupported expression")

        try:
            parsed = ast.parse(expr, mode="eval")
            return _eval(parsed)
        except Exception:
            return None

    def _numeric_component_equivalent(self, *, reference: str, candidate: str) -> bool:
        """
        Accept numeric answers that match a formula/value embedded in the reference.

        Example:
        - "Cantor set, log(2)/log(3)" vs "0.6309"
        """

        candidate_value = self._extract_single_numeric_value(candidate)
        if candidate_value is None:
            return False

        numeric_candidates: list[float] = []
        for segment in re.split(r"[;,]", reference):
            segment = segment.strip()
            if not segment:
                continue

            evaluated = self._safe_eval_numeric_expression(segment)
            if evaluated is not None:
                numeric_candidates.append(evaluated)
                continue

            plain_value = self._extract_single_numeric_value(segment)
            if plain_value is not None:
                numeric_candidates.append(plain_value)

        for reference_value in numeric_candidates:
            tolerance = max(1e-4, abs(reference_value) * 1e-3)
            if abs(candidate_value - reference_value) <= tolerance:
                return True

        return False

    def _numeric_value_conflicts(self, *, reference: str, candidate: str) -> bool:
        """
        Reject semantic-yes decisions when two plain numeric answers disagree materially.
        """

        if self._contains_approximation_marker(reference) or self._contains_approximation_marker(
            candidate
        ):
            return False

        reference_value = self._extract_single_numeric_value(reference)
        candidate_value = self._extract_single_numeric_value(candidate)
        if reference_value is None or candidate_value is None:
            return False

        reference_words = tuple(re.findall(r"[a-z]+", reference.lower()))
        candidate_words = tuple(re.findall(r"[a-z]+", candidate.lower()))
        if reference_words and candidate_words and set(reference_words).isdisjoint(
            set(candidate_words)
        ):
            return False

        tolerance = max(1e-4, abs(reference_value) * 0.05)
        return abs(reference_value - candidate_value) > tolerance

    def _judge_no_positive_override(
        self, *, question: str, reference: str, candidate: str
    ) -> str | None:
        """
        Conservative post-judge overrides for common false negatives.
        """

        if self._phrase_containment_equivalent(reference=reference, candidate=candidate):
            return "phrase_containment_override"

        if self._generic_modifier_equivalent(reference=reference, candidate=candidate):
            return "generic_modifier_equivalence_override"

        if self._numeric_component_equivalent(reference=reference, candidate=candidate):
            return "numeric_component_equivalence_override"

        return None

    def _judge_yes_negative_override(
        self, *, question: str, reference: str, candidate: str
    ) -> str | None:
        """
        Conservative post-judge overrides for common false positives.
        """

        if self._numeric_value_conflicts(reference=reference, candidate=candidate):
            return "numeric_value_mismatch_guard"

        return None

    def extract_final_answer(self, response: str) -> str:
        response = (response or "").strip()
        if not response:
            return ""

        # Remove <think> ... </think>
        response = self._strip_think(response)

        # Prefer <answer>...</answer>
        m = re.search(r"<answer>([\s\S]*?)</answer>", response, flags=re.IGNORECASE)
        if m:
            return m.group(1).strip()

        # Fallback: try boxed LaTeX like \boxed{...}
        def unbox(s: str) -> str | None:
            try:
                i = s.find("boxed{")
                if i == -1:
                    return None
                i += 6
                depth = 1
                j = i
                while depth and j < len(s):
                    depth += (s[j] == "{") - (s[j] == "}")
                    j += 1
                if depth:
                    return None
                return s[i : j - 1]
            except Exception:
                return None

        boxed = unbox(response)
        if boxed is not None:
            return boxed.strip()

        return response

    def normalize(self, s: str) -> str:
        s = s or ""
        s = s.strip().lower()
        s = re.sub(r"\s+", " ", s)
        # remove simple surrounding punctuation
        s = re.sub(r"^[^\w\-]+|[^\w\-]+$", "", s)
        return s

    async def async_call(self, input: RewardInput) -> RewardOutput:
        """Async wrapper to avoid blocking event loop."""
        return await asyncio.to_thread(self.__call__, input)

    def __call__(self, input: RewardInput) -> RewardOutput:
        model_response = input.action
        task_info: dict[str, Any] = input.task_info or {}
        answer = task_info.get("answer")
        question = str(task_info.get("question", ""))

        _print_debug(
            "Input",
            question_len=len(question),
            question_preview=_shorten_for_log(question),
            answer_type=type(answer).__name__,
            answer_len=len(str(answer)) if answer is not None else 0,
            answer_preview=_shorten_for_log(answer),
            response_len=len(model_response or ""),
            response_preview=_shorten_for_log(model_response),
        )

        if answer is None:
            _print_debug("InputError", reason="No answer provided")
            return RewardOutput(
                reward=self.config.unk_error_reward,
                is_correct=False,
                metadata={"error": "No answer provided"},
            )

        extracted = self.extract_final_answer(model_response)
        # _print_debug(
        #     "Extracted",
        #     extracted_len=len(extracted),
        #     extracted_preview=_shorten_for_log(extracted),
        # )

        # Support list of references
        if isinstance(answer, (list, tuple)):
            refs = [self.normalize(str(g)) for g in answer]
        else:
            refs = [self.normalize(str(answer))]

        pred = self.normalize(extracted)
        exact_match = pred in refs
        # _print_debug(
        #     "Normalized",
        #     prediction=pred,
        #     refs_count=len(refs),
        #     refs_preview=_shorten_for_log(refs),
        #     exact_match=exact_match,
        # )

        if self._looks_like_missing_answer(extracted):
            fallback_reason = "detected_missing_answer_marker"
            _print_debug(
                "JudgeSkipped",
                reason=fallback_reason,
                extracted_preview=_shorten_for_log(extracted),
            )
            return RewardOutput(
                reward=self.config.incorrect_reward,
                is_correct=False,
                metadata={
                    "extracted_answer": extracted,
                    "normalized_prediction": pred,
                    "normalized_refs": refs,
                    "judge_used": False,
                    "judge_decided": False,
                    "judge_attempts": 0,
                    "judge_proxy_enabled": bool(self._judge_proxies),
                    "exact_match": exact_match,
                    "exact_match_override": False,
                    "fallback_reason": fallback_reason,
                },
            )

        # Try LLM judge first; if unable to obtain explicit yes/no after retries, default to no
        is_correct = False
        judgment_text: str | None = None
        judge_equivalence: str | None = None
        judge_decided: bool = False
        judge_attempts: int = 0
        fallback_reason: str | None = None
        judge_execution_mode: str | None = None

        judging_prompt = self._build_judging_prompt(
            question=question,
            reference_answer=answer,
            candidate_answer=extracted,
            full_response=model_response,
        )

        # _print_debug(
        #     "JudgeConfig",
        #     use_judge=self.use_judge,
        #     is_vllm=self.is_vllm,
        #     has_client=bool(self._client),
        #     model=self.model,
        #     base_url=self.base_url or "N/A",
        #     vllm_url=self.vllm_url or "N/A",
        #     prompt_len=len(judging_prompt),
        # )

        if self.use_judge and self.is_azure and self._azure_openai_module is not None:
            # ---- Azure OpenAI judge path ----
            try:
                judging_messages = [
                    {"role": "user", "content": judging_prompt},
                ]

                def _azure_call(model_name: str, request_kwargs: dict[str, Any]):
                    azure_client = self._get_azure_client_for_model(model_name)
                    if azure_client is None:
                        raise RuntimeError(
                            f"Azure judge client unavailable for model={model_name}"
                        )
                    model_request_kwargs = self._build_azure_request_kwargs(
                        model_name=model_name,
                        request_kwargs=request_kwargs,
                    )
                    return azure_client.chat.completions.create(
                        model=model_name,
                        messages=judging_messages,
                        timeout=self.judge_timeout,
                        extra_headers=self.judge_extra_headers,
                        **model_request_kwargs,
                    )

                attempted_models: list[str] = []
                for model_idx, model_name in enumerate(self._azure_model_sequence()):
                    attempted_models.append(model_name)
                    for attempt in range(self.judge_retry_attempts):
                        judge_attempts += 1
                        last_error: Exception | None = None
                        for variant_name, request_kwargs in self._judge_request_variants():
                            _print_debug(
                                "Judge/Azure/Request",
                                attempt=judge_attempts,
                                variant=variant_name,
                                model=model_name,
                                endpoint=self.azure_endpoint,
                            )
                            try:
                                completion = _azure_call(model_name, request_kwargs)
                                content_text = completion.choices[0].message.content or ""
                                judgment_text = str(content_text)
                                _print_debug(
                                    "Judge/Azure/Response",
                                    attempt=judge_attempts,
                                    variant=variant_name,
                                    model=model_name,
                                    content_preview=_shorten_for_log(judgment_text),
                                )

                                parsed = _parse_judge_decision(judgment_text)
                                if parsed is not None:
                                    is_correct = bool(parsed)
                                    judge_equivalence = _parse_judge_equivalence(judgment_text)
                                    judge_decided = True
                                    self.model = model_name
                                    _print_debug(
                                        "Judge/Azure/Decision",
                                        attempt=judge_attempts,
                                        variant=variant_name,
                                        model=model_name,
                                        parsed=is_correct,
                                        equivalence=judge_equivalence or "N/A",
                                    )
                                    break
                            except Exception as exc:
                                last_error = exc
                                _print_debug(
                                    "Judge/Azure/Error",
                                    attempt=judge_attempts,
                                    variant=variant_name,
                                    model=model_name,
                                    error=str(exc),
                                )
                                judgment_text = f"judge_error: {exc}"
                                if self._should_switch_azure_model(exc):
                                    _print_debug(
                                        "Judge/Azure/SwitchModel",
                                        attempt=judge_attempts,
                                        from_model=model_name,
                                        reason=str(exc),
                                    )
                                    break
                        if judge_decided:
                            break
                        if last_error is not None and attempt < self.judge_retry_attempts - 1:
                            time.sleep(self.judge_retry_delay)
                    if judge_decided:
                        break
                    if model_idx < len(self._azure_model_sequence()) - 1:
                        _print_debug(
                            "Judge/Azure/FallbackModel",
                            from_model=model_name,
                            to_model=self._azure_model_sequence()[model_idx + 1],
                            attempts=judge_attempts,
                        )
            except Exception as e:
                judgment_text = f"judge_error: {e}"
                _print_debug("Judge/Azure/Failure", error=str(e))

        elif self.use_judge and self._client is not None:
            if self.is_vllm and self.vllm_url:
                try:
                    import requests
                except ImportError as exc:  # noqa: PERF203
                    judgment_text = f"judge_error: requests_missing ({exc})"
                    _print_debug(
                        "Judge/vLLM", status="DependencyMissing", error=str(exc)
                    )
                else:
                    url = self.vllm_url
                    # accept either full endpoint or base URL
                    if not re.search(r"/v1/chat/completions/?$", url):
                        url = f"{url.rstrip('/')}/v1/chat/completions"

                    judging_messages = [
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": judging_prompt},
                    ]
                    payload = {
                        "model": self.model,
                        "messages": judging_messages,
                    }
                    headers = {"Content-Type": "application/json"}
                    attempt_counter: dict[str, int] = {"value": 0}
                    proxies_state = "enabled" if self._judge_proxies else "disabled"

                    def send_request(request_kwargs: dict[str, Any]) -> requests.Response:
                        attempt_counter["value"] += 1
                        attempt_idx = attempt_counter["value"]
                        request_payload = payload | request_kwargs
                        _print_debug(
                            "Judge/vLLM/Request",
                            attempt=attempt_idx,
                            url=url,
                            payload_preview=_shorten_for_log(request_payload),
                            proxies=proxies_state,
                        )
                        try:
                            return requests.post(
                                url=url,
                                headers=headers,
                                json=request_payload,
                                timeout=self.judge_timeout,
                                proxies=self._judge_proxies,
                            )
                        except Exception as exc:  # noqa: BLE001
                            _print_debug(
                                "Judge/vLLM/Error",
                                attempt=attempt_idx,
                                error=str(exc),
                            )
                            raise

                    try:
                        request_kwargs = self._build_judge_request_kwargs(
                            include_response_format=False
                        )
                        async_coro = _async_run_with_retries(
                            lambda: send_request(request_kwargs),
                            attempts=self.judge_retry_attempts,
                            delay=self.judge_retry_delay,
                        )
                        resp, judge_execution_mode = _run_async_or_sync(
                            async_coro,
                            lambda: _run_with_retries_sync(
                                lambda: send_request(request_kwargs),
                                attempts=self.judge_retry_attempts,
                                delay=self.judge_retry_delay,
                            ),
                            fallback_tag="Judge/vLLM/AsyncFallback",
                        )
                    except Exception as exc:  # noqa: BLE001
                        judgment_text = f"judge_error: {exc}"
                        judge_attempts = attempt_counter["value"]
                        _print_debug(
                            "Judge/vLLM/Failure",
                            attempts=attempt_counter["value"],
                            error=str(exc),
                        )
                    else:
                        judge_attempts = attempt_counter["value"]
                        response_text = resp.text
                        # _print_debug(
                        #     "Judge/vLLM/Response",
                        #     attempt=judge_attempts,
                        #     status=resp.status_code,
                        #     mode=judge_execution_mode,
                        #     proxies=proxies_state,
                        #     body_preview=_shorten_for_log(response_text),
                        # )
                        try:
                            resp.raise_for_status()
                            data = resp.json()
                        except Exception as exc:  # noqa: BLE001
                            judgment_text = f"judge_error: {exc}"
                            _print_debug(
                                "Judge/vLLM/Error",
                                attempt=judge_attempts,
                                error=str(exc),
                            )
                        else:
                            choices = data.get("choices") or [{}]
                            first_choice = choices[0] or {}
                            content_text = ""
                            content_source = None
                            finish_reason = None
                            if isinstance(first_choice, dict):
                                message_dict = first_choice.get("message")
                                if isinstance(message_dict, dict):
                                    message_content = message_dict.get("content", "")
                                    if (
                                        isinstance(message_content, str)
                                        and message_content.strip()
                                    ):
                                        content_text = message_content
                                        content_source = "choices[0].message.content"
                                if not content_text:
                                    text_candidate = first_choice.get("text", "")
                                    if (
                                        isinstance(text_candidate, str)
                                        and text_candidate.strip()
                                    ):
                                        content_text = text_candidate
                                        content_source = "choices[0].text"
                                finish_reason = (
                                    first_choice.get("finish_reason")
                                    if finish_reason is None
                                    else finish_reason
                                )
                            if not content_text and isinstance(data, dict):
                                fallback_content = data.get("content")
                                if (
                                    isinstance(fallback_content, str)
                                    and fallback_content.strip()
                                ):
                                    content_text = fallback_content
                                    content_source = "response.content"
                            usage_info = data.get("usage")
                            judgment_text = str(content_text or "")
                            _print_debug(
                                "Judge/vLLM/Parsed",
                                attempt=judge_attempts,
                                finish_reason=finish_reason or "N/A",
                                usage=_shorten_for_log(usage_info),
                                content_source=content_source or "N/A",
                                content_preview=_shorten_for_log(judgment_text),
                            )
                            if not judgment_text.strip():
                                _print_debug(
                                    "Judge/vLLM/EmptyContent",
                                    attempt=judge_attempts,
                                    finish_reason=finish_reason or "N/A",
                                    usage=_shorten_for_log(usage_info),
                                    content_source=content_source or "N/A",
                                    body_preview=_shorten_for_log(response_text),
                                )
                            parsed = _parse_judge_decision(judgment_text)
                            if parsed is not None:
                                is_correct = bool(parsed)
                                judge_equivalence = _parse_judge_equivalence(judgment_text)
                                judge_decided = True
                                _print_debug(
                                    "Judge/vLLM/Decision",
                                    attempt=judge_attempts,
                                    parsed=is_correct,
                                    equivalence=judge_equivalence or "N/A",
                                )
            elif self.api_key:
                try:
                    for attempt in range(3):
                        judge_attempts = attempt + 1
                        last_error = None
                        for variant_name, request_kwargs in self._judge_request_variants():
                            payload = {
                                "model": self.model,
                                "messages": [{"role": "user", "content": judging_prompt}],
                                **request_kwargs,
                            }
                            _print_debug(
                                "Judge/OpenAI/Request",
                                attempt=judge_attempts,
                                variant=variant_name,
                                url=f"{self.base_url.rstrip('/')}/chat/completions",
                                payload_preview=_shorten_for_log(payload),
                            )
                            try:
                                resp = self._client.post(
                                    url=f"{self.base_url.rstrip('/')}/chat/completions",
                                    headers={
                                        "Authorization": f"Bearer {self.api_key}",
                                        "Content-Type": "application/json",
                                    },
                                    json=payload,
                                )
                                response_text = resp.text
                                resp.raise_for_status()
                                data = resp.json()
                            except Exception as e:
                                last_error = e
                                judgment_text = f"judge_error: {e}"
                                _print_debug(
                                    "Judge/OpenAI/Error",
                                    attempt=judge_attempts,
                                    variant=variant_name,
                                    error=str(e),
                                )
                                continue

                            choices = data.get("choices") or [{}]
                            first_choice = choices[0] or {}
                            message_dict = (
                                first_choice.get("message", {})
                                if isinstance(first_choice, dict)
                                else {}
                            )
                            content = ""
                            finish_reason = None
                            if isinstance(message_dict, dict):
                                content = message_dict.get("content", "") or ""
                            if isinstance(first_choice, dict):
                                finish_reason = first_choice.get("finish_reason")
                            usage_info = data.get("usage")
                            judgment_text = str(content or "")
                            _print_debug(
                                "Judge/OpenAI/Response",
                                attempt=judge_attempts,
                                variant=variant_name,
                                status=resp.status_code,
                                finish_reason=finish_reason or "N/A",
                                usage=_shorten_for_log(usage_info),
                                content_preview=_shorten_for_log(judgment_text),
                                body_preview=_shorten_for_log(response_text),
                            )
                            if not judgment_text.strip():
                                _print_debug(
                                    "Judge/OpenAI/EmptyContent",
                                    attempt=judge_attempts,
                                    variant=variant_name,
                                    finish_reason=finish_reason or "N/A",
                                    usage=_shorten_for_log(usage_info),
                                    body_preview=_shorten_for_log(response_text),
                                )
                            parsed = _parse_judge_decision(judgment_text)
                            if parsed is not None:
                                is_correct = bool(parsed)
                                judge_equivalence = _parse_judge_equivalence(judgment_text)
                                judge_decided = True
                                _print_debug(
                                    "Judge/OpenAI/Decision",
                                    attempt=judge_attempts,
                                    variant=variant_name,
                                    parsed=is_correct,
                                    equivalence=judge_equivalence or "N/A",
                                )
                                break
                        if judge_decided:
                            break
                        if last_error is not None:
                            judgment_text = f"judge_error: {last_error}"
                except Exception as e:
                    judgment_text = f"judge_error: {e}"
                    _print_debug(
                        "Judge/OpenAI/Error", attempt=judge_attempts, error=str(e)
                    )
                    # fall back below
        else:
            _print_debug(
                "JudgeSkipped",
                use_judge=self.use_judge,
                has_client=bool(self._client),
            )

        exact_match_override = False

        if not judge_decided:
            fallback_reason = "judge_undecided_use_exact_match"
            is_correct = bool(exact_match)
            _print_debug(
                "JudgeFallback",
                reason=fallback_reason,
                exact_match=exact_match,
            )
        elif exact_match and not is_correct:
            # Prevent obvious false negatives when the extracted final answer
            # already matches the reference exactly after normalization.
            exact_match_override = True
            is_correct = True
            fallback_reason = "exact_match_override_after_judge_no"
            _print_debug(
                "JudgeOverride",
                reason=fallback_reason,
                exact_match=exact_match,
            )
        elif not is_correct:
            positive_override_reason = self._judge_no_positive_override(
                question=question,
                reference=str(answer),
                candidate=extracted,
            )
            if positive_override_reason is not None:
                is_correct = True
                fallback_reason = positive_override_reason
                _print_debug(
                    "JudgeOverride",
                    reason=fallback_reason,
                    equivalence=judge_equivalence or "N/A",
                )
        elif judge_equivalence == "semantic" and not exact_match:
            negative_override_reason = self._judge_yes_negative_override(
                question=question,
                reference=str(answer),
                candidate=extracted,
            )
            if negative_override_reason is not None:
                is_correct = False
                fallback_reason = negative_override_reason
                _print_debug(
                    "JudgeOverride",
                    reason=fallback_reason,
                    equivalence=judge_equivalence,
                )
            elif self._semantic_entity_anchor_missing(reference=str(answer), candidate=extracted):
                is_correct = False
                fallback_reason = "semantic_entity_anchor_guard"
                _print_debug(
                    "JudgeOverride",
                    reason=fallback_reason,
                    equivalence=judge_equivalence,
                )
        else:
            # judge decided "yes"
            pass

        reward = (
            self.config.correct_reward if is_correct else self.config.incorrect_reward
        )
        _print_debug(
            "RewardResult",
            reward=reward,
            is_correct=is_correct,
            judge_decided=judge_decided,
            judge_attempts=judge_attempts,
            judge_mode=judge_execution_mode or "N/A",
            proxy_state="enabled" if self._judge_proxies else "disabled",
            exact_match=exact_match,
            fallback=fallback_reason or "None",
            judgment_preview=_shorten_for_log(judgment_text),
        )
        metadata = {
            "extracted_answer": extracted,
            "normalized_prediction": pred,
            "normalized_refs": refs,
            "judge_used": bool(judgment_text is not None),
            "judge_decided": judge_decided,
            "judge_attempts": judge_attempts,
            "judgment": judgment_text,
            "judge_proxy_enabled": bool(self._judge_proxies),
        }
        metadata["judge_model"] = self.model
        if judge_equivalence is not None:
            metadata["judge_equivalence"] = judge_equivalence
        metadata["exact_match"] = exact_match
        metadata["exact_match_override"] = exact_match_override
        if judge_execution_mode is not None:
            metadata["judge_execution_mode"] = judge_execution_mode
        if fallback_reason is not None:
            metadata["fallback_reason"] = fallback_reason
        return RewardOutput(reward=reward, is_correct=is_correct, metadata=metadata)
