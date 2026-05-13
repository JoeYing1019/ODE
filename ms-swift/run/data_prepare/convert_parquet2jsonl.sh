#!/usr/bin/env bash
set -euo pipefail

PARQUET_PATH="${PARQUET_PATH:-data/sft/train.parquet}"
OUTPUT_JSONL="${OUTPUT_JSONL:-data/sft/train.jsonl}"
IMAGE_DIR="${IMAGE_DIR:-data/sft/images}"

python3 "$(dirname "$0")/convert_parquet2jsonl.py" \
    --parquet_path "${PARQUET_PATH}" \
    --output_jsonl "${OUTPUT_JSONL}" \
    --image_dir "${IMAGE_DIR}"
