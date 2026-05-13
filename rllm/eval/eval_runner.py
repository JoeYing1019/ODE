"""
Benchmark evaluation runner for Vision DeepResearch (single workflow).

Goals:
- Use the same workflow/tools/reward as training (`DeepResearchWorkflow`, `deepresearch_reward_fn`).
- Default rollout: OpenAI-compatible (can point to local vLLM server via base_url).
- Input: Parquet only with columns question/answer/(images).
- Save full trajectories (sanitized) and metrics under eval/outputs/<timestamp>/ by default.
- Support resuming from an existing output directory and custom run names.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import fcntl
import hashlib
import json
import os
import signal
import sys
import uuid
from collections import defaultdict
from datetime import datetime
from pathlib import Path

# Ensure `rllm/` is on sys.path so imports work regardless of cwd / IDE launch config.
_RLLM_ROOT = str(Path(__file__).resolve().parent.parent)
if _RLLM_ROOT not in sys.path:
    sys.path.insert(0, _RLLM_ROOT)
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import urlparse
from urllib.request import urlopen

from datasets import load_dataset

import yaml
from PIL import Image

from eval.deepresearch_tools_async_executor import DEEPRESEARCH_TOOLS
from eval.deepresearch_agent import (
    SYSTEM_PROMPT_PUBLIC_STYLE,
    SYSTEM_PROMPT_SEARCH_IMAGE_VISIT,
)
from eval.direct_answer_workflow import (
    DirectAnswerWorkflow,
    SYSTEM_PROMPT_DIRECT_ANSWER,
)
from eval.deepresearch_workflow import (
    DeepResearchWorkflow,
)
from eval.tools.search_serper_tool import (
    get_blocked_search_result_domains,
    set_hf_search_filter_enabled,
)
from rllm.engine.agent_workflow_engine import AgentWorkflowEngine
from rllm.engine.rollout import OpenAIEngine, OpenAIResponsesEngine
from rllm.rewards.reward_fn import deepresearch_reward_fn

FULL_TOOL_NAMES = tuple(DEEPRESEARCH_TOOLS.keys())
PUBLIC_STYLE_TOOL_NAMES = (
    "web_search",
    "visual_search",
    "zoom_in",
    "visit",
    "python_code",
)
TEXT_BASELINE_TOOL_NAMES = (
    "web_search",
    "scholar_search",
    "visit",
    "python_code",
)
SEARCH_IMAGE_VISIT_TOOL_NAMES = (
    "web_search",
    "image_search",
    "zoom_in",
    "visit",
)

DEFAULT_CLI_MODEL = "Qwen3-VL-8B-Instruct"
DEFAULT_CLI_BASE_URL = "http://0.0.0.0:8002/v1"
DEFAULT_CLI_API_KEY = "EMPTY"
OPENAI_RESPONSES_PRESETS = {
    "gpt-5.2": {
        "model": os.getenv("OPENAI_RESPONSES_MODEL", "gpt-5.2"),
        "base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "api_key": os.getenv("OPENAI_API_KEY", ""),
        "reasoning_effort": "none",
    },
    "gpt-5.2-low": {
        "model": os.getenv("OPENAI_RESPONSES_MODEL", "gpt-5.2"),
        "base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "api_key": os.getenv("OPENAI_API_KEY", ""),
        "reasoning_effort": "low",
    },
    "gpt-5.2-medium": {
        "model": os.getenv("OPENAI_RESPONSES_MODEL", "gpt-5.2"),
        "base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "api_key": os.getenv("OPENAI_API_KEY", ""),
        "reasoning_effort": "medium",
    },
    "gpt-5.2-high": {
        "model": os.getenv("OPENAI_RESPONSES_MODEL", "gpt-5.2"),
        "base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "api_key": os.getenv("OPENAI_API_KEY", ""),
        "reasoning_effort": "high",
    },
}


# ---------------------- Data loading ---------------------- #


def _extract_from_content(content: list) -> tuple[str, List[Any]]:
    """Convert OpenAI-style content array (text + image_url) to question + images list."""
    texts: List[str] = []
    images: List[Any] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "text" and "text" in item:
            texts.append(str(item["text"]))
        elif item.get("type") == "image_url":
            url = item.get("image_url", {}) or {}
            if isinstance(url, dict) and "url" in url:
                images.append({"url": url["url"]})
    question = "\n".join([t for t in texts if t.strip()])
    return question, images


def _url_to_bytes(url: str) -> dict:
    try:
        parsed = urlparse(url)
        if parsed.scheme in {"http", "https"}:
            with urlopen(url, timeout=10) as resp:
                data = resp.read()
                return {"bytes": data, "origin_url": url}
    except Exception:
        pass
    return {"url": url}


def _normalize_images(images: List[Any]) -> List[Any]:
    normalized: List[Any] = []
    for img in images:
        if isinstance(img, str) and img.startswith(("http://", "https://")):
            normalized.append(_url_to_bytes(img))
        elif isinstance(img, dict) and "url" in img and isinstance(img["url"], str):
            normalized.append(_url_to_bytes(img["url"]))
        else:
            normalized.append(img)
    return normalized


def _record_to_task(record: dict) -> dict:
    """Strict mapping to the unified schema question/answer/images."""
    question = record.get("question", "")
    answer = record.get("answer", "")
    images: List[Any] = []

    if "images" in record and record["images"] is not None:
        imgs = record["images"]
        images.extend(imgs if isinstance(imgs, list) else [imgs])

    if not isinstance(question, str):
        question = str(question)
    if not isinstance(answer, str):
        answer = str(answer)

    return {
        "id": record.get("id") or record.get("idx"),
        "question": question,
        "answer": answer,
        "images": _normalize_images(images),
    }


def _record_from_parquet(rec: dict, idx: int) -> dict:
    # Strict allowed fields
    if "question" not in rec or "answer" not in rec:
        raise ValueError(f"Record {idx} missing required fields 'question'/'answer'")

    question_raw = rec.get("question")
    answer_raw = rec.get("answer")

    question = str(question_raw) if question_raw is not None else ""
    if not question.strip():
        raise ValueError(f"Record {idx} has empty question")

    answer = str(answer_raw) if answer_raw is not None else ""
    if not answer.strip():
        raise ValueError(f"Record {idx} has empty answer")
    images_raw = rec.get("images", [])
    if images_raw is None:
        images_raw = []
    images_list: List[Any] = (
        images_raw if isinstance(images_raw, list) else [images_raw]
    )

    return {
        "id": rec.get("id") or rec.get("idx") or rec.get("_id"),
        "question": question,
        "answer": answer,
        "images": _normalize_images(images_list),
    }


def load_tasks(args) -> List[dict]:
    if not args.parquet:
        raise ValueError(
            "Parquet path is required. Please set --parquet or data.parquet."
        )

    ds_dict = load_dataset("parquet", data_files=str(args.parquet))
    ds = ds_dict["train"]

    allowed_cols = {"question", "answer", "images", "id", "idx", "_id","image_caption","question_original"}
    required_cols = {"question", "answer"}
    cols = set(ds.column_names)

    missing = required_cols - cols
    if missing:
        raise ValueError(f"Parquet file missing required columns: {sorted(missing)}")

    extras = cols - allowed_cols
    if extras:
        raise ValueError(
            f"Parquet file contains unsupported columns (allowed: question/answer/images/id): {sorted(extras)}"
        )

    if args.max_samples is not None:
        ds = ds.select(range(min(args.max_samples, len(ds))))

    tasks: List[dict] = []
    for idx, rec in enumerate(ds):
        rec_dict = dict(rec)
        task = _record_from_parquet(rec_dict, idx)
        tasks.append(task)

    if not tasks:
        raise ValueError("No valid tasks loaded from Parquet.")

    shard_count = max(1, int(getattr(args, "task_shard_count", 1) or 1))
    shard_index = int(getattr(args, "task_shard_index", 0) or 0)
    if shard_index < 0 or shard_index >= shard_count:
        raise ValueError(
            f"Invalid task shard index/count: index={shard_index}, count={shard_count}"
        )
    if shard_count > 1:
        tasks = [
            task for idx, task in enumerate(tasks) if idx % shard_count == shard_index
        ]

    return tasks


# ---------------------- Rollout setup ---------------------- #


def build_rollout_engine(args):
    if args.provider == "openai_responses":
        defaults = get_default_openai_responses_config()
        preset = resolve_openai_responses_preset(args.model)
        provider_cfg = preset or defaults
        model = (
            preset["model"]
            if preset is not None
            else (
                defaults["model"]
                if args.model == DEFAULT_CLI_MODEL
                else args.model
            )
        )
        client_type = provider_cfg.get("client_type", "openai")
        base_url_default = provider_cfg.get("base_url")
        azure_endpoint_default = provider_cfg.get("azure_endpoint")
        base_url = None
        azure_endpoint = None
        if client_type == "azure":
            azure_endpoint = (
                azure_endpoint_default
                if args.base_url == DEFAULT_CLI_BASE_URL
                else args.base_url
            )
        else:
            base_url = (
                base_url_default
                if args.base_url == DEFAULT_CLI_BASE_URL
                else args.base_url
            )
        api_key = (
            provider_cfg["api_key"]
            if args.api_key == DEFAULT_CLI_API_KEY
            else args.api_key
        )
        reasoning = None
        if client_type != "azure" and args.reasoning_effort is not None:
            reasoning = {"effort": args.reasoning_effort}
        elif provider_cfg.get("reasoning") is not None:
            reasoning = copy.deepcopy(provider_cfg["reasoning"])
        elif provider_cfg.get("reasoning_effort") is not None:
            reasoning = {"effort": provider_cfg["reasoning_effort"]}
        extra_body = copy.deepcopy(provider_cfg.get("extra_body"))
        reasoning_effort = (
            reasoning.get("effort")
            if isinstance(reasoning, dict)
            else None
        )

        if client_type == "azure":
            sampling_params = {
                "temperature": args.temperature,
                "top_p": args.top_p,
            }
            if args.max_tokens is not None:
                sampling_params["max_tokens"] = args.max_tokens
            if extra_body is not None:
                sampling_params["extra_body"] = extra_body
            return OpenAIEngine(
                model=model,
                base_url=DEFAULT_CLI_BASE_URL,
                azure_endpoint=azure_endpoint,
                api_version=provider_cfg.get("api_version"),
                api_key=api_key,
                max_prompt_length=args.max_prompt_tokens or 4096,
                max_response_length=args.max_turn_tokens or 4096,
                max_model_length=(
                    (args.max_prompt_tokens or 4096) + (args.max_turn_tokens or 4096)
                ),
                sampling_params=sampling_params,
                client_type="azure",
                supports_native_tool_calling=True,
            )

        sampling_params = {}
        if args.max_tokens is not None:
            sampling_params["max_tokens"] = args.max_tokens
        if reasoning_effort in {None, "none"}:
            sampling_params["temperature"] = args.temperature
            sampling_params["top_p"] = args.top_p
        elif args.temperature is not None or args.top_p is not None:
            print(
                "⚠️ Dropping temperature/top_p for Responses API reasoning model "
                f"{args.model} because the endpoint rejects those parameters."
            )

        return OpenAIResponsesEngine(
            model=model,
            base_url=base_url,
            azure_endpoint=azure_endpoint,
            api_version=provider_cfg.get("api_version"),
            api_key=api_key,
            max_prompt_length=args.max_prompt_tokens or 4096,
            max_response_length=args.max_turn_tokens or 4096,
            max_model_length=(
                (args.max_prompt_tokens or 4096) + (args.max_turn_tokens or 4096)
            ),
            sampling_params=sampling_params,
            reasoning=reasoning,
            extra_body=extra_body,
            client_type=client_type,
        )

    sampling_params = {
        "temperature": args.temperature,
        "top_p": args.top_p,
    }
    if args.max_tokens is not None:
        sampling_params["max_tokens"] = args.max_tokens
    # OpenAIEngine also works with local OpenAI-compatible servers (e.g., vLLM)
    return OpenAIEngine(
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        max_prompt_length=args.max_prompt_tokens or 4096,
        max_response_length=args.max_turn_tokens or 4096,
        max_model_length=(
            (args.max_prompt_tokens or 4096) + (args.max_turn_tokens or 4096)
        ),
        sampling_params=sampling_params,
    )


def get_default_openai_responses_config() -> dict[str, Any]:
    return copy.deepcopy(OPENAI_RESPONSES_PRESETS["gpt-5.2"])


def resolve_openai_responses_preset(model_name: str | None) -> dict[str, Any] | None:
    if not model_name:
        return None
    preset = OPENAI_RESPONSES_PRESETS.get(model_name)
    if preset is None:
        return None
    return copy.deepcopy(preset)


def resolve_harness_preset_config(name: str | None) -> dict:
    normalized = (name or "full").strip().lower()
    preset_map = {
        "full": {
            "mode": "mm",
            "visit_output_mode": "multimodal",
            "tool_names": FULL_TOOL_NAMES,
            "tool_image_mode": "full",
            "workflow_backend": "current",
            "system_prompt": None,
        },
        "osilly_agent_workflow": {
            "mode": "mm",
            "visit_output_mode": "text",
            "tool_names": PUBLIC_STYLE_TOOL_NAMES,
            "tool_image_mode": "visible_no_ref",
            "workflow_backend": "current",
            "system_prompt": SYSTEM_PROMPT_PUBLIC_STYLE,
        },
        "ablate_tool_images": {
            "mode": "mm",
            "visit_output_mode": "multimodal",
            "tool_names": FULL_TOOL_NAMES,
            "tool_image_mode": "visible_no_ref",
            "workflow_backend": "current",
            "system_prompt": None,
        },
        "hide_tool_images": {
            "mode": "mm",
            "visit_output_mode": "multimodal",
            "tool_names": FULL_TOOL_NAMES,
            "tool_image_mode": "hidden",
            "workflow_backend": "current",
            "system_prompt": None,
        },
        "no_tool_images": {
            "mode": "mm",
            "visit_output_mode": "multimodal",
            "tool_names": FULL_TOOL_NAMES,
            "tool_image_mode": "hidden",
            "workflow_backend": "current",
            "system_prompt": None,
        },
        "text_baseline": {
            "mode": "text",
            "visit_output_mode": "text",
            "tool_names": TEXT_BASELINE_TOOL_NAMES,
            "tool_image_mode": "hidden",
            "workflow_backend": "current",
            "system_prompt": None,
        },
        "search_image_visit_ablate_tool_images": {
            "mode": "mm",
            "visit_output_mode": "multimodal",
            "tool_names": SEARCH_IMAGE_VISIT_TOOL_NAMES,
            "tool_image_mode": "visible_no_ref",
            "workflow_backend": "current",
            "system_prompt": SYSTEM_PROMPT_SEARCH_IMAGE_VISIT,
        },
        "no_tools_single_shot": {
            "mode": "auto",
            "visit_output_mode": "text",
            "tool_names": (),
            "tool_image_mode": "hidden",
            "workflow_backend": "direct_answer_single_shot",
            "system_prompt": SYSTEM_PROMPT_DIRECT_ANSWER,
            "max_llm_calls": 1,
            "enable_final_answer_fallback": False,
        },
    }
    if normalized not in preset_map:
        raise ValueError(
            "Unsupported harness preset: "
            f"{name}. Supported presets: {sorted(preset_map)}"
        )
    return preset_map[normalized]


def build_tool_blueprint(tool_names: Iterable[str]) -> Dict[str, Any]:
    selected: Dict[str, Any] = {}
    missing: List[str] = []
    for name in tool_names:
        tool = DEEPRESEARCH_TOOLS.get(name)
        if tool is None:
            missing.append(name)
            continue
        selected[name] = tool
    if missing:
        raise ValueError(f"Unknown tool(s) requested by harness preset: {missing}")
    return selected


def resolve_workflow_class(workflow_backend: str):
    if workflow_backend == "current":
        return DeepResearchWorkflow
    if workflow_backend == "direct_answer_single_shot":
        return DirectAnswerWorkflow
    raise ValueError(f"Unsupported workflow backend: {workflow_backend}")


# ---------------------- Serialization helpers ---------------------- #


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, Image.Image):
        return {"type": "PIL.Image", "size": obj.size}
    if isinstance(obj, bytes):
        return f"<bytes:{len(obj)}>"
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    return obj


def episode_to_dict(ep) -> Dict[str, Any]:
    trajectories = []
    for tr in ep.trajectories or []:
        steps = []
        for st in tr.steps or []:
            action_val = getattr(st.action, "action", st.action)
            steps.append(
                {
                    "chat_completions": _sanitize(st.chat_completions),
                    "model_response": _sanitize(st.model_response),
                    "action": _sanitize(action_val),
                    "observation": _sanitize(st.observation),
                    "reward": st.reward,
                }
            )
        trajectories.append(
            {
                "name": tr.name,
                "reward": tr.reward,
                "info": _sanitize(getattr(tr, "info", {})),
                "steps": steps,
            }
        )

    return {
        "id": ep.id,
        "task": _sanitize(ep.task),
        "termination_reason": (
            ep.termination_reason.value if ep.termination_reason else None
        ),
        "is_correct": ep.is_correct,
        "metrics": _sanitize(ep.metrics),
        "info": _sanitize(ep.info),
        "trajectories": trajectories,
    }


# ---------------------- Metrics & IO ---------------------- #


def task_signature(task: Any) -> str:
    """Build a stable signature so completed tasks can be skipped on resume."""
    task_dict = _sanitize(task)
    if isinstance(task_dict, dict) and task_dict.get("id") is not None:
        return f"id::{task_dict['id']}"

    if not isinstance(task_dict, dict):
        payload = task_dict
    else:
        payload = {
            "question": task_dict.get("question"),
            "answer": task_dict.get("answer"),
            "images": task_dict.get("images"),
        }

    payload_json = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return f"qa::{hashlib.sha1(payload_json.encode('utf-8')).hexdigest()}"


def load_existing_episodes(output_dir: Path) -> List[dict]:
    ep_path = output_dir / "episodes.jsonl"
    if not ep_path.exists():
        return []

    episodes: List[dict] = []
    with ep_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                episodes.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(
                    f"⚠️ Skipping invalid JSONL line {line_no} in {ep_path}: {exc}"
                )
    return episodes


def resolve_output_dir(eval_root: Path, args) -> Path:
    if args.resume_from:
        resume_path = Path(args.resume_from)
        return resume_path if resume_path.is_absolute() else eval_root / resume_path

    base_dir = Path(args.output_dir)
    if not base_dir.is_absolute():
        base_dir = eval_root / base_dir

    run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    return base_dir / run_name


def _episode_is_correct(ep: Any) -> bool:
    if isinstance(ep, dict):
        return bool(ep.get("is_correct", False))
    return bool(getattr(ep, "is_correct", False))


def _episode_termination_reason(ep: Any) -> str:
    if isinstance(ep, dict):
        return ep.get("termination_reason") or "unknown"
    reason = getattr(ep, "termination_reason", None)
    return reason.value if reason else "unknown"


def _episode_rewards(ep: Any) -> List[float]:
    if isinstance(ep, dict):
        trajectories = ep.get("trajectories") or []
        return [
            tr["reward"]
            for tr in trajectories
            if isinstance(tr, dict) and tr.get("reward") is not None
        ]

    rewards: List[float] = []
    trajectories = getattr(ep, "trajectories", None) or []
    for tr in trajectories:
        if tr.reward is not None:
            rewards.append(tr.reward)
    return rewards


def compute_metrics(episodes: Iterable[Any]) -> dict:
    episodes = list(episodes)
    total = len(episodes)
    correct = sum(1 for ep in episodes if _episode_is_correct(ep))
    termination = {}
    rewards: List[float] = []
    for ep in episodes:
        reason = _episode_termination_reason(ep)
        termination[reason] = termination.get(reason, 0) + 1
        rewards.extend(_episode_rewards(ep))
    avg_reward = (sum(rewards) / len(rewards)) if rewards else None
    return {
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "termination_distribution": termination,
        "average_reward": avg_reward,
    }


class StreamingEpisodeWriter:
    """Append each episode to a JSONL file as soon as it completes."""

    def __init__(self, output_dir: Path, existing_count: int = 0):
        output_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir = output_dir
        self.ep_path = output_dir / "episodes.jsonl"
        self._file = self.ep_path.open("a", encoding="utf-8")
        self.count = existing_count

    def write_episode(self, ep):
        line = json.dumps(episode_to_dict(ep), ensure_ascii=False)
        self._file.write(line + "\n")
        self._file.flush()
        self.count += 1

    def close(self):
        self._file.close()


class OutputDirLock:
    """Prevent multiple eval runners from writing the same output directory."""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.lock_path = output_dir / ".eval.lock"
        self._file = None

    def acquire(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._file = self.lock_path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(self._file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._file.seek(0)
            holder = self._file.read().strip() or "unknown holder"
            self._file.close()
            self._file = None
            raise ValueError(
                f"Output dir is already being written by another eval process: "
                f"{self.output_dir} ({holder})"
            )

        self._file.seek(0)
        self._file.truncate()
        json.dump(
            {
                "pid": os.getpid(),
                "cwd": os.getcwd(),
                "output_dir": str(self.output_dir),
                "cmd": sys.argv,
            },
            self._file,
            ensure_ascii=False,
        )
        self._file.flush()

    def release(self):
        if self._file is None:
            return
        try:
            self._file.seek(0)
            self._file.truncate()
            fcntl.flock(self._file.fileno(), fcntl.LOCK_UN)
        finally:
            self._file.close()
            self._file = None


def save_metrics(metrics: dict, config: dict, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    with (output_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"📊 Metrics: {metrics}")


# ---------------------- Arg parsing ---------------------- #




def load_config(path: Path) -> dict:
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def _env_flag(name: str, *, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if not normalized:
        return default
    return normalized in {"1", "true", "yes", "on"}


def merge_args_with_config(cfg: dict, args) -> argparse.Namespace:
    # Rollout source
    provider = args.provider or cfg.get("provider", "openai")
    rollout_cfg = cfg.get(provider, {}) if isinstance(cfg, dict) else {}

    data_cfg = cfg.get("data", {}) if isinstance(cfg, dict) else {}
    exec_cfg = cfg.get("execution", {}) if isinstance(cfg, dict) else {}
    out_cfg = cfg.get("output", {}) if isinstance(cfg, dict) else {}
    harness_preset = args.harness_preset or exec_cfg.get("harness_preset", "full")
    harness_cfg = resolve_harness_preset_config(harness_preset)

    merged = argparse.Namespace(
        provider=provider,
        model=args.model or rollout_cfg.get("model") or "gpt-4o",
        base_url=args.base_url
        or rollout_cfg.get("base_url")
        or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        api_key=args.api_key
        or rollout_cfg.get("api_key")
        or os.getenv("OPENAI_API_KEY", ""),
        temperature=(
            args.temperature
            if args.temperature is not None
            else rollout_cfg.get("sampling_params", {}).get("temperature", 0.6)
        ),
        top_p=(
            args.top_p
            if args.top_p is not None
            else rollout_cfg.get("sampling_params", {}).get("top_p", 0.95)
        ),
        max_tokens=(
            args.max_tokens
            if args.max_tokens is not None
            else rollout_cfg.get("sampling_params", {}).get("max_tokens")
        ),
        reasoning_effort=(
            args.reasoning_effort
            if args.reasoning_effort is not None
            else rollout_cfg.get("reasoning", {}).get("effort")
        ),
        parquet=args.parquet or data_cfg.get("parquet"),
        max_samples=(
            args.max_samples
            if args.max_samples is not None
            else data_cfg.get("max_samples")
        ),
        parallel_tasks=(
            args.parallel_tasks
            if args.parallel_tasks is not None
            else exec_cfg.get("parallel_tasks", 4)
        ),
        retry_limit=(
            args.retry_limit
            if args.retry_limit is not None
            else exec_cfg.get("retry_limit", 1)
        ),
        output_dir=args.output_dir or out_cfg.get("dir") or "./outputs",
        run_name=args.run_name,
        resume_from=args.resume_from,
        harness_preset=harness_preset,
        mode=(
            args.mode
            if args.mode is not None
            else exec_cfg.get("mode", harness_cfg["mode"])
        ),
        max_turn_tokens=args.max_turn_tokens,
        max_prompt_tokens=(
            args.max_prompt_tokens
            if args.max_prompt_tokens is not None
            else exec_cfg.get("max_prompt_tokens")
        ),
        max_llm_calls=(
            args.max_llm_calls
            if args.max_llm_calls is not None
            else harness_cfg.get("max_llm_calls", exec_cfg.get("max_llm_calls"))
        ),
        visit_output_mode=(
            args.visit_output_mode
            if args.visit_output_mode is not None
            else exec_cfg.get("visit_output_mode", harness_cfg["visit_output_mode"])
        ),
        tool_names=harness_cfg["tool_names"],
        tool_image_mode=harness_cfg["tool_image_mode"],
        workflow_backend=harness_cfg["workflow_backend"],
        system_prompt=harness_cfg.get("system_prompt"),
        enable_final_answer_fallback=harness_cfg.get(
            "enable_final_answer_fallback", True
        ),
        disable_hf_search_filter=args.disable_hf_search_filter,
        task_shard_count=max(
            1,
            (
                args.task_shard_count
                if args.task_shard_count is not None
                else exec_cfg.get("task_shard_count", 1)
            ),
        ),
        task_shard_index=(
            args.task_shard_index
            if args.task_shard_index is not None
            else exec_cfg.get("task_shard_index", 0)
        ),
    )
    return merged


# ---------------------- Main ---------------------- #


async def main():
    args_cli = parse_args()
    cfg = load_config(Path(args_cli.config))
    args = merge_args_with_config(cfg, args_cli)
    set_hf_search_filter_enabled(not args.disable_hf_search_filter)

    tasks = load_tasks(args)
    if not tasks and args.task_shard_count <= 1:
        raise ValueError("No tasks loaded. Please check dataset or JSONL path.")

    eval_root = Path(__file__).parent
    output_dir = resolve_output_dir(eval_root, args)
    auto_resume = False

    if args.run_name and not args.resume_from and output_dir.exists():
        if output_dir.is_file():
            raise ValueError(
                f"Run path exists but is not a directory: {output_dir}"
            )
        args.resume_from = str(output_dir)
        auto_resume = True
        output_dir = resolve_output_dir(eval_root, args)

    output_lock = OutputDirLock(output_dir)
    output_lock.acquire()

    if not args.resume_from and (output_dir / "episodes.jsonl").exists():
        raise ValueError(
            f"Output dir already exists: {output_dir}. "
            f"Use --resume-from {output_dir} to continue that run."
        )

    existing_episodes = load_existing_episodes(output_dir) if args.resume_from else []
    completed_signatures = {
        task_signature(ep.get("task"))
        for ep in existing_episodes
        if isinstance(ep, dict)
    }
    pending_tasks = [
        task for task in tasks if task_signature(task) not in completed_signatures
    ]

    rollout_engine = build_rollout_engine(args)

    workflow_cls = resolve_workflow_class(args.workflow_backend)
    workflow_args = {
        "tools": build_tool_blueprint(args.tool_names),
        "reward_function": deepresearch_reward_fn,
        "mode": args.mode,
        "max_turn_tokens": args.max_turn_tokens,
        "max_prompt_tokens": args.max_prompt_tokens,
        "max_llm_calls": args.max_llm_calls,
        "visit_output_mode": args.visit_output_mode,
        "system_prompt": args.system_prompt,
        "tool_image_mode": args.tool_image_mode,
        "enable_final_answer_fallback": args.enable_final_answer_fallback,
    }

    workflow_engine = AgentWorkflowEngine(
        workflow_cls=workflow_cls,
        workflow_args=workflow_args,
        rollout_engine=rollout_engine,
        n_parallel_tasks=args.parallel_tasks,
        retry_limit=args.retry_limit,
    )

    writer = StreamingEpisodeWriter(output_dir, existing_count=len(existing_episodes))

    print(f"🚀 Running DeepResearch evaluation with {len(tasks)} tasks")
    print(f"💾 Streaming episodes to {writer.ep_path}")
    print(
        "🧪 Harness preset: "
        f"{args.harness_preset} | backend={args.workflow_backend} | mode={args.mode} "
        f"| visit_output_mode={args.visit_output_mode} | tool_image_mode={args.tool_image_mode}"
    )
    print(
        "🔎 Search domain filter: "
        f"{','.join(get_blocked_search_result_domains()) or '<disabled>'}"
    )
    if args.task_shard_count > 1:
        print(
            "🧩 Task shard: "
            f"{args.task_shard_index + 1}/{args.task_shard_count}"
        )
    if args.resume_from:
        if auto_resume:
            print(
                f"♻️ Auto-resume enabled for existing run-name directory: {output_dir}"
            )
        print(
            f"♻️ Resume mode: found {len(existing_episodes)} completed episodes, "
            f"{len(pending_tasks)} tasks remaining"
        )

    all_episodes: List[Any] = list(existing_episodes)
    try:
        # Initialize workflow pool
        if pending_tasks and workflow_engine.workflow_queue is None:
            await workflow_engine.initialize_pool()

        # Generate task IDs and create futures
        task_ids = [str(uuid.uuid4()) for _ in pending_tasks]

        task_states = defaultdict(
            lambda: {
                "idx": None,
                "task": None,
                "episodes": [],
                "completed": 0,
                "total_rollouts": 0,
            }
        )

        futures = []
        idx_counter = 0
        for task, task_id in zip(pending_tasks, task_ids, strict=True):
            state = task_states[task_id]
            if state["idx"] is None:
                state["idx"] = idx_counter
                state["task"] = task
                idx_counter += 1
            rollout_idx = state["total_rollouts"]
            futures.append(
                workflow_engine.process_task_with_retry(task, task_id, rollout_idx)
            )
            state["total_rollouts"] += 1

        # Register signal handlers for clean shutdown in IDE debug
        shutdown_event = asyncio.Event()
        loop = asyncio.get_running_loop()

        def _signal_handler(sig, frame):
            print(f"\n⚠️ Received signal {sig}, shutting down gracefully...")
            shutdown_event.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, lambda s=sig: (
                    print(f"\n⚠️ Received signal {s}, shutting down gracefully..."),
                    shutdown_event.set(),
                ))
            except NotImplementedError:
                # Windows doesn't support add_signal_handler
                signal.signal(sig, _signal_handler)

        # Collect results, streaming each episode to disk as it completes
        from tqdm import tqdm

        with tqdm(
            total=len(tasks),
            initial=len(existing_episodes),
            desc="Generating trajectories",
        ) as pbar:
            for future in asyncio.as_completed(futures):
                if shutdown_event.is_set():
                    print("🛑 Shutdown requested, cancelling remaining tasks...")
                    for f in futures:
                        f.cancel()
                    break
                try:
                    task_id, rollout_idx, episode = await future
                except asyncio.CancelledError:
                    continue

                state = task_states[task_id]
                state["episodes"].append(episode)
                state["completed"] += 1

                # Stream write immediately
                writer.write_episode(episode)
                all_episodes.append(episode)
                pbar.update(1)

        writer.close()

        # Compute and save final metrics
        metrics = compute_metrics(all_episodes)
        save_metrics(metrics, {"config": cfg, "resolved_args": vars(args)}, output_dir)
        print(f"💾 Saved {writer.count} episodes to {writer.ep_path}")

    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\n🛑 Interrupted — stopping evaluation...")
        writer.close()
        if all_episodes:
            metrics = compute_metrics(all_episodes)
            save_metrics(
                metrics, {"config": cfg, "resolved_args": vars(args)}, output_dir
            )
            print(f"💾 Saved {writer.count} episodes before interruption")
    finally:
        output_lock.release()
        workflow_engine.shutdown()
        # Force exit to kill any lingering threads (executor threads survive shutdown)
        print("✅ Cleanup complete, exiting.")
        os._exit(0)

def parse_args():
    parser = argparse.ArgumentParser(
        description="DeepResearch evaluation (Parquet only)"
    )
    parser.add_argument(
        "--config", default="eval/config/eval_hle.yaml", help="YAML config path"
    )

    # Data (Parquet only)
    parser.add_argument("--parquet", default=None, help="Local Parquet path (required unless configured in YAML)")
    parser.add_argument("--max-samples", type=int, default=None, help="Max samples")

    # Rollout
    parser.add_argument(
        "--provider",
        default=None,
        help="openai (default) | vllm (still uses OpenAIEngine base_url) | openai_responses",
    )
    parser.add_argument("--model", default=DEFAULT_CLI_MODEL, help="Model name")
    parser.add_argument("--base-url", default=DEFAULT_CLI_BASE_URL, help="OpenAI-compatible base URL")
    parser.add_argument("--api-key", default=DEFAULT_CLI_API_KEY, help="API key")
    parser.add_argument(
        "--temperature", type=float, default=None, help="Sampling temperature"
    )
    parser.add_argument("--top-p", type=float, default=None, help="Top-p")
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default=None,
        choices=["none", "low", "medium", "high"],
        help="Responses API reasoning effort. Defaults to none for GPT eval.",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=None, help="Max tokens for completion"
    )
    parser.add_argument(
        "--max-turn-tokens", type=int, default=None,
        help="Max response tokens per agent turn (default: 16384)",
    )
    parser.add_argument(
        "--max-prompt-tokens", type=int, default=None,
        help="Max prompt tokens per sample",
    )
    parser.add_argument(
        "--max-llm-calls", type=int, default=None,
        help="Max reasoning rounds per sample",
    )

    # Execution
    parser.add_argument(
        "--parallel-tasks", type=int, default=None, help="Parallel tasks"
    )
    parser.add_argument("--retry-limit", type=int, default=None, help="Retry limit")
    parser.add_argument(
        "--output-dir", default=None, help="Output dir (relative to eval/)"
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Custom run directory name under --output-dir (default: timestamp)",
    )
    parser.add_argument(
        "--resume-from",
        default=None,
        help="Resume from an existing output directory (absolute path or relative to eval/)",
    )
    parser.add_argument(
        "--harness-preset",
        type=str,
        default=None,
        choices=[
            "full",
            "osilly_agent_workflow",
            "ablate_tool_images",
            "hide_tool_images",
            "no_tool_images",
            "text_baseline",
            "search_image_visit_ablate_tool_images",
            "no_tools_single_shot",
        ],
        help=(
            "Harness preset. "
            "full/current multimodal harness; "
            "osilly_agent_workflow=public-style reduced-tool workflow with no reusable tool-image refs; "
            "ablate_tool_images=tool images visible to model but not reusable via <image:N>; "
            "hide_tool_images=tool images hidden from model; "
            "text_baseline=controlled 4-tool text-only baseline; "
            "search_image_visit_ablate_tool_images=4-tool harness (web_search/image_search/zoom_in/visit) with visible-but-non-reusable tool images; "
            "no_tools_single_shot=no tools, one model generation only."
        ),
    )
    parser.add_argument(
        "--mode", type=str, default=None, choices=["mm", "text", "auto"],
        help="System prompt mode: mm (always image prompt), text (always text prompt), auto (select by task images)",
    )
    parser.add_argument(
        "--visit-output-mode",
        type=str,
        default=None,
        choices=["text", "multimodal"],
        help="Visit tool output mode. Defaults to multimodal.",
    )
    parser.add_argument(
        "--disable-hf-search-filter",
        action="store_true",
        default=_env_flag("DISABLE_HF_SEARCH_FILTER", default=False),
        help=(
            "Disable the default Hugging Face search leakage filter "
            "(huggingface.co,hf.co). Can also be set with "
            "DISABLE_HF_SEARCH_FILTER=1."
        ),
    )
    parser.add_argument(
        "--task-shard-count",
        type=int,
        default=None,
        help="Split the dataset into N shards and only run one shard.",
    )
    parser.add_argument(
        "--task-shard-index",
        type=int,
        default=None,
        help="0-based shard index to execute when --task-shard-count > 1.",
    )

    return parser.parse_args()

if __name__ == "__main__":
    asyncio.run(main())
