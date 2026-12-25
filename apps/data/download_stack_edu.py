#!/usr/bin/env python3
"""Download the Hugging Face Stack-Edu dataset into the pretraining downloads tree.

This is acquisition only. The Stack-Edu Parquet files are metadata/Software
Heritage blob IDs; they are not tokenized or inserted into an active mixture.

Run from MyLocal_LLM repository root:
    python apps/data/download_stack_edu.py
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import snapshot_download


REPO_ID = "HuggingFaceTB/stack-edu"
# Pinned revision at download time for reproducibility.
REVISION = "eeec5caac5cc3758a18f1d3ba4416837a9ba814c"
DEFAULT_OUTPUT = Path("../data/assistant_code_v2/downloads/stack_edu").resolve()
DEFAULT_ALLOW_PATTERNS = ("*/train-*.parquet", "README.md", ".gitattributes")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repo-id", default=REPO_ID)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument(
        "--allow-pattern",
        action="append",
        default=None,
        help="Optional patterns. Defaults to all train Parquet files plus dataset card.",
    )
    args = parser.parse_args()

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    patterns = args.allow_pattern or list(DEFAULT_ALLOW_PATTERNS)

    started = time.monotonic()
    snapshot_dir = snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        revision=args.revision,
        local_dir=str(output_dir),
        allow_patterns=patterns,
    )
    elapsed = time.monotonic() - started

    parquet_paths = sorted((output_dir / p).resolve() for p in [
        path.relative_to(output_dir).as_posix()
        for path in output_dir.rglob("train-*.parquet")
    ])
    manifest = {
        "format_version": "hf_dataset_acquisition_v1",
        "status": "complete",
        "dataset": args.repo_id,
        "revision": args.revision,
        "local_dir": str(output_dir),
        "snapshot_dir": str(Path(snapshot_dir).resolve()),
        "allow_patterns": patterns,
        "elapsed_seconds": elapsed,
        "acquired_at": datetime.now(timezone.utc).isoformat(),
        "note": (
            "Stack-Edu Parquet files contain SWH blob metadata, not the code blob "
            "contents; retrieval from Software Heritage is a separate later step."
        ),
        "train_parquet_count": len(parquet_paths),
        "train_parquet_bytes": sum(path.stat().st_size for path in parquet_paths),
    }

    manifest_path = output_dir / "acquisition_manifest.json"
    temp = manifest_path.with_name(manifest_path.name + ".tmp")
    temp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    temp.replace(manifest_path)

    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
