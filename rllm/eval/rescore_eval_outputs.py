#!/usr/bin/env python3
"""
Rescore saved eval outputs with the current DeepResearch reward model.

By default this writes sidecar files:
  - metrics.rescored.json
  - summary.rescored.tsv
  - rescore_manifest.rescored.json

Use --in-place to overwrite metrics.json / summary.tsv instead.
Use --update-episodes to also write rescored episode files.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

_RLLM_ROOT = str(Path(__file__).resolve().parent.parent)
if _RLLM_ROOT not in sys.path:
    sys.path.insert(0, _RLLM_ROOT)

from rllm.rewards.deepresearch_reward import RewardDeepResearchFn
from rllm.rewards.reward_types import RewardConfig, RewardInput, RewardOutput


thread_local = threading.local()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rescore eval output directories with the latest DeepResearch RM."
    )
    parser.add_argument(
        "--run-root",
        required=True,
        help="Run root, model dir, or bench dir that contains episodes.jsonl outputs.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Parallel reward calls per bench.",
    )
    parser.add_argument(
        "--suffix",
        default=".rescored",
        help="Suffix for sidecar files when not using --in-place.",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite metrics.json / summary.tsv instead of writing sidecars.",
    )
    parser.add_argument(
        "--update-episodes",
        action="store_true",
        help="Also write rescored episode files.",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Debug option to rescore only the first N episodes in each bench.",
    )
    parser.add_argument(
        "--limit-benches",
        type=int,
        default=None,
        help="Debug option to rescore only the first N bench directories found.",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Override JUDGE_MODEL for this run.",
    )
    parser.add_argument(
        "--judge-fallback-models",
        default=None,
        help="Override JUDGE_FALLBACK_MODELS for this run.",
    )
    parser.add_argument(
        "--judge-timeout",
        type=float,
        default=None,
        help="Override JUDGE_TIMEOUT for this run.",
    )
    parser.add_argument(
        "--judge-retry-attempts",
        type=int,
        default=None,
        help="Override JUDGE_RETRY_ATTEMPTS for this run.",
    )
    parser.add_argument(
        "--reward-debug",
        action="store_true",
        help="Keep DeepResearch reward debug logs enabled.",
    )
    parser.add_argument(
        "--allow-episode-count-mismatch",
        action="store_true",
        help="Allow rescoring even when episodes.jsonl count disagrees with existing metrics.json total.",
    )
    return parser.parse_args()


def configure_env(args: argparse.Namespace) -> None:
    if not args.reward_debug:
        os.environ["DEEPRESEARCH_REWARD_DEBUG"] = "0"
    if args.judge_model:
        os.environ["JUDGE_MODEL"] = args.judge_model
    if args.judge_fallback_models:
        os.environ["JUDGE_FALLBACK_MODELS"] = args.judge_fallback_models
    if args.judge_timeout is not None:
        os.environ["JUDGE_TIMEOUT"] = str(args.judge_timeout)
    if args.judge_retry_attempts is not None:
        os.environ["JUDGE_RETRY_ATTEMPTS"] = str(args.judge_retry_attempts)


def get_reward_fn() -> RewardDeepResearchFn:
    reward_fn = getattr(thread_local, "reward_fn", None)
    if reward_fn is None:
        reward_fn = RewardDeepResearchFn(RewardConfig())
        thread_local.reward_fn = reward_fn
    return reward_fn


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL line {line_no} in {path}: {exc}") from exc
    return items


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def discover_bench_dirs(run_root: Path) -> list[Path]:
    if (run_root / "episodes.jsonl").exists():
        return [run_root]

    bench_dirs: list[Path] = []
    for ep_path in run_root.rglob("episodes.jsonl"):
        if "_shards" in ep_path.parts:
            continue
        bench_dirs.append(ep_path.parent)
    bench_dirs = sorted(set(bench_dirs))
    return bench_dirs


def infer_model_and_bench(run_root: Path, bench_dir: Path) -> tuple[str, str]:
    rel_parts = bench_dir.relative_to(run_root).parts if bench_dir != run_root else ()
    if len(rel_parts) >= 2:
        return rel_parts[0], rel_parts[-1]
    if len(rel_parts) == 1:
        return run_root.name, rel_parts[0]
    return bench_dir.parent.name, bench_dir.name


def extract_prediction(ep: dict[str, Any]) -> str:
    info = ep.get("info") or {}
    prediction = info.get("prediction")
    if isinstance(prediction, str) and prediction.strip():
        return prediction

    trajectories = ep.get("trajectories") or []
    for trajectory in reversed(trajectories):
        steps = trajectory.get("steps") or []
        for step in reversed(steps):
            action = step.get("action")
            if isinstance(action, dict):
                final_answer = action.get("answer")
                if isinstance(final_answer, str) and final_answer.strip():
                    return final_answer
            elif isinstance(action, str) and action.strip():
                return action

            model_response = step.get("model_response")
            if isinstance(model_response, str) and model_response.strip():
                return model_response
    return ""


def reward_one(ep: dict[str, Any]) -> tuple[bool, float, dict[str, Any]]:
    prediction = extract_prediction(ep)
    reward_out: RewardOutput = get_reward_fn()(
        RewardInput(task_info=ep.get("task") or {}, action=prediction)
    )
    is_correct = bool(reward_out.is_correct)
    masked = bool((ep.get("metrics") or {}).get("masked"))
    outcome_reward = 0.0 if masked else (1.0 if is_correct else 0.0)
    return is_correct, outcome_reward, reward_out.metadata or {}


def recompute_metrics(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(episodes)
    correct = 0
    rewards: list[float] = []
    termination: dict[str, int] = {}

    for ep in episodes:
        if bool(ep.get("is_correct", False)):
            correct += 1

        reason = ep.get("termination_reason") or "unknown"
        termination[reason] = termination.get(reason, 0) + 1

        for trajectory in ep.get("trajectories") or []:
            reward = trajectory.get("reward")
            if reward is not None:
                rewards.append(float(reward))

    return {
        "total": total,
        "correct": correct,
        "accuracy": (correct / total) if total else 0.0,
        "termination_distribution": termination,
        "average_reward": (sum(rewards) / len(rewards)) if rewards else None,
    }


def load_existing_metrics_total(bench_dir: Path) -> int | None:
    metrics_path = bench_dir / "metrics.json"
    if not metrics_path.exists():
        return None

    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    total = payload.get("total")
    return total if isinstance(total, int) else None


def sidecar_path(base_path: Path, suffix: str) -> Path:
    if suffix.startswith("."):
        return base_path.with_name(f"{base_path.stem}{suffix}{base_path.suffix}")
    return base_path.with_name(f"{base_path.stem}.{suffix}{base_path.suffix}")


def output_path(base_path: Path, args: argparse.Namespace) -> Path:
    if args.in_place:
        return base_path
    return sidecar_path(base_path, args.suffix)


def summary_row(metrics: dict[str, Any], model_name: str, bench_name: str) -> str:
    avg_reward = metrics.get("average_reward")
    avg_reward_text = "" if avg_reward is None else f"{float(avg_reward):.6f}"
    return "\t".join(
        [
            model_name,
            bench_name,
            str(metrics.get("total", 0)),
            str(metrics.get("correct", 0)),
            f"{float(metrics.get('accuracy', 0.0)):.6f}",
            avg_reward_text,
        ]
    )


def rescore_bench(
    run_root: Path,
    bench_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    model_name, bench_name = infer_model_and_bench(run_root, bench_dir)
    episodes_path = bench_dir / "episodes.jsonl"
    episodes = load_jsonl(episodes_path)

    expected_total = load_existing_metrics_total(bench_dir)
    if (
        expected_total is not None
        and args.max_episodes is None
        and not args.allow_episode_count_mismatch
        and len(episodes) != expected_total
    ):
        raise ValueError(
            "Episode count mismatch for "
            f"{bench_dir}: episodes.jsonl has {len(episodes)} rows, "
            f"but metrics.json reports total={expected_total}. "
            "This bench output is likely partial or corrupted. "
            "Fix/regenerate episodes.jsonl first, or rerun with "
            "--allow-episode-count-mismatch if this is intentional."
        )

    if args.max_episodes is not None:
        episodes = episodes[: args.max_episodes]

    old_correct = sum(bool(ep.get("is_correct", False)) for ep in episodes)
    flips_0_to_1 = 0
    flips_1_to_0 = 0

    print(
        f"[rescore] model={model_name} bench={bench_name} episodes={len(episodes)}",
        flush=True,
    )

    scored: dict[int, tuple[bool, float, dict[str, Any]]] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {
            executor.submit(reward_one, ep): idx for idx, ep in enumerate(episodes)
        }
        for future in as_completed(futures):
            idx = futures[future]
            scored[idx] = future.result()

    rescored_episodes: list[dict[str, Any]] = []
    for idx, ep in enumerate(episodes):
        is_correct_new, outcome_reward, metadata = scored[idx]
        is_correct_old = bool(ep.get("is_correct", False))
        if not is_correct_old and is_correct_new:
            flips_0_to_1 += 1
        elif is_correct_old and not is_correct_new:
            flips_1_to_0 += 1

        ep_copy = dict(ep)
        ep_copy["is_correct"] = is_correct_new

        info = dict(ep_copy.get("info") or {})
        info["rescored_reward_metadata"] = metadata
        info["rescored_reward"] = outcome_reward
        ep_copy["info"] = info

        metrics = dict(ep_copy.get("metrics") or {})
        metrics["reward/outcome"] = outcome_reward
        metrics["masked"] = float(metrics.get("masked", 0.0))
        ep_copy["metrics"] = metrics

        updated_trajectories = []
        for trajectory in ep_copy.get("trajectories") or []:
            traj_copy = dict(trajectory)
            traj_copy["reward"] = outcome_reward
            updated_steps = []
            for step_idx, step in enumerate(traj_copy.get("steps") or []):
                step_copy = dict(step)
                if step_idx == len(traj_copy.get("steps") or []) - 1:
                    step_copy["reward"] = outcome_reward
                updated_steps.append(step_copy)
            traj_copy["steps"] = updated_steps
            updated_trajectories.append(traj_copy)
        ep_copy["trajectories"] = updated_trajectories
        rescored_episodes.append(ep_copy)

    metrics = recompute_metrics(rescored_episodes)

    metrics_out_path = output_path(bench_dir / "metrics.json", args)
    write_json(metrics_out_path, metrics)

    episodes_out_path = None
    if args.update_episodes:
        episodes_out_path = output_path(bench_dir / "episodes.jsonl", args)
        write_jsonl(episodes_out_path, rescored_episodes)

    return {
        "model": model_name,
        "bench": bench_name,
        "bench_dir": str(bench_dir),
        "episodes_path": str(episodes_path),
        "episodes_output_path": str(episodes_out_path) if episodes_out_path else None,
        "metrics_output_path": str(metrics_out_path),
        "old_correct": old_correct,
        "new_correct": metrics["correct"],
        "total": metrics["total"],
        "flips_0_to_1": flips_0_to_1,
        "flips_1_to_0": flips_1_to_0,
        "metrics": metrics,
    }


def write_summary(run_root: Path, bench_results: list[dict[str, Any]], args: argparse.Namespace) -> Path:
    summary_path = output_path(run_root / "summary.tsv", args)
    rows = ["model\tbench\ttotal\tcorrect\taccuracy\taverage_reward"]
    for result in sorted(bench_results, key=lambda item: (item["model"], item["bench"])):
        rows.append(summary_row(result["metrics"], result["model"], result["bench"]))
    summary_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return summary_path


def write_manifest(run_root: Path, bench_results: list[dict[str, Any]], args: argparse.Namespace) -> Path:
    manifest_path = output_path(run_root / "rescore_manifest.json", args)
    total = sum(item["total"] for item in bench_results)
    old_correct = sum(item["old_correct"] for item in bench_results)
    new_correct = sum(item["new_correct"] for item in bench_results)
    payload = {
        "run_root": str(run_root),
        "mode": "in_place" if args.in_place else "sidecar",
        "suffix": "" if args.in_place else args.suffix,
        "workers": args.workers,
        "judge_model": os.getenv("JUDGE_MODEL"),
        "judge_fallback_models": os.getenv("JUDGE_FALLBACK_MODELS"),
        "judge_timeout": os.getenv("JUDGE_TIMEOUT"),
        "judge_retry_attempts": os.getenv("JUDGE_RETRY_ATTEMPTS"),
        "benches": bench_results,
        "totals": {
            "episodes": total,
            "old_correct": old_correct,
            "new_correct": new_correct,
            "old_accuracy": (old_correct / total) if total else 0.0,
            "new_accuracy": (new_correct / total) if total else 0.0,
            "flips_0_to_1": sum(item["flips_0_to_1"] for item in bench_results),
            "flips_1_to_0": sum(item["flips_1_to_0"] for item in bench_results),
        },
    }
    write_json(manifest_path, payload)
    return manifest_path


def main() -> int:
    args = parse_args()
    configure_env(args)

    run_root = Path(args.run_root).resolve()
    if not run_root.exists():
        raise FileNotFoundError(f"Run root does not exist: {run_root}")

    bench_dirs = discover_bench_dirs(run_root)
    if not bench_dirs:
        raise FileNotFoundError(f"No episodes.jsonl found under {run_root}")

    if args.limit_benches is not None:
        bench_dirs = bench_dirs[: args.limit_benches]

    print(f"[rescore] run_root={run_root} benches={len(bench_dirs)}", flush=True)

    bench_results = [rescore_bench(run_root, bench_dir, args) for bench_dir in bench_dirs]
    summary_path = write_summary(run_root, bench_results, args)
    manifest_path = write_manifest(run_root, bench_results, args)

    total = sum(item["total"] for item in bench_results)
    old_correct = sum(item["old_correct"] for item in bench_results)
    new_correct = sum(item["new_correct"] for item in bench_results)
    flips_0_to_1 = sum(item["flips_0_to_1"] for item in bench_results)
    flips_1_to_0 = sum(item["flips_1_to_0"] for item in bench_results)

    print(
        "[rescore] done "
        f"episodes={total} old_correct={old_correct} new_correct={new_correct} "
        f"flips_0_to_1={flips_0_to_1} flips_1_to_0={flips_1_to_0}",
        flush=True,
    )
    print(f"[rescore] summary={summary_path}", flush=True)
    print(f"[rescore] manifest={manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
