#!/usr/bin/env bash
set -euo pipefail

# Example:
#   SERPER_API_KEY=... python3 -m eval.eval_runner \
#     --parquet data/bench/example.parquet \
#     --base-url http://127.0.0.1:8002/v1 \
#     --model Qwen3-VL-8B-Instruct \
#     --api-key EMPTY \
#     --max-turn-tokens 8192 \
#     --parallel-tasks 8 \
#     --run-name example_eval

python3 -m eval.eval_runner "$@"
