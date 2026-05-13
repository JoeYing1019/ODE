"""Small helper for inspecting JSONL datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_jsonl(file_path: str | Path):
    records = []
    with Path(file_path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="Path to a JSONL file")
    parser.add_argument("--limit", type=int, default=1)
    args = parser.parse_args()

    for record in read_jsonl(args.path)[: args.limit]:
        print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
