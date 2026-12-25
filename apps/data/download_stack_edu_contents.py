#!/usr/bin/env python3
"""Retrieve actual Stack-Edu code from the dataset card's Software Heritage S3.

Acquisition only: all languages/scores/licenses are archived, not approved for
training. Atomic, compressed Parquet batches are resumable; no mixture is edited.
The `text` column preserves exact decoded formatting. Undecodable content is
stored losslessly in `raw_content` instead of replacing or discarding bytes.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time

import pyarrow as pa
import pyarrow.parquet as pq
import requests

REPO_ID = "HuggingFaceTB/stack-edu"
REVISION = "eeec5caac5cc3758a18f1d3ba4416837a9ba814c"
ENDPOINT = "https://softwareheritage.s3.amazonaws.com/content/"
PRIORITY = ("Cpp", "C", "Python", "Rust", "Go", "JavaScript", "TypeScript", "SQL", "Shell")
EXTRA_FIELDS = [pa.field("text", pa.large_string()), pa.field("raw_content", pa.large_binary()),
                pa.field("content_encoding", pa.string()), pa.field("download_status", pa.string())]


def atomic_json(path, value):
    pending = path.with_suffix(path.suffix + ".tmp")
    with pending.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    pending.replace(path)


@contextmanager
def acquisition_lock(root):
    with (root / "download.lock").open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        handle.seek(0)
        handle.truncate()
        handle.write(str(os.getpid()) + "\n")
        handle.flush()
        yield


class RateLimiter:
    def __init__(self, requests_per_second):
        self.interval = 1.0 / requests_per_second
        self.next_request = 0.0
        self.lock = threading.Lock()

    def wait(self):
        while True:
            with self.lock:
                now = time.monotonic()
                delay = self.next_request - now
                if delay <= 0:
                    self.next_request = now + self.interval
                    return
            time.sleep(min(delay, 1.0))

    def cooldown(self, seconds):
        with self.lock:
            self.next_request = max(self.next_request, time.monotonic() + seconds)


def retry_delay(value, attempt):
    if value:
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                when = parsedate_to_datetime(value)
                return max(0.0, when.timestamp() - time.time())
            except (ValueError, TypeError, OverflowError):
                pass
    return min(60.0, 2.0 ** attempt)


def decode_content(raw, declared_encoding):
    for encoding in dict.fromkeys((declared_encoding or "utf-8", "utf-8")):
        try:
            text = raw.decode(encoding, errors="strict")
            if text.encode(encoding, errors="strict") == raw:
                return text, None, encoding
        except (UnicodeError, LookupError):
            continue
    return None, raw, None


class BlobDownloader:
    def __init__(self, requests_per_second=64.0, attempts=6, session_factory=requests.Session):
        self.limiter = RateLimiter(requests_per_second)
        self.attempts = attempts
        self.local = threading.local()
        self.session_factory = session_factory

    def __call__(self, row):
        blob = row["blob_id"]
        if not isinstance(blob, str) or not re.fullmatch(r"[0-9a-f]{40}", blob):
            raise ValueError(f"invalid Software Heritage blob ID: {blob!r}")
        expected = int(row["length_bytes"])
        if expected < 0:
            raise ValueError("negative content length")
        if not hasattr(self.local, "session"):
            self.local.session = self.session_factory()
            self.local.session.headers.update({"User-Agent": "StackEduAcquisition/1.0"})
        for attempt in range(self.attempts):
            self.limiter.wait()
            try:
                with self.local.session.get(ENDPOINT + blob, timeout=(15, 60), stream=True) as response:
                    if response.status_code == 404:
                        return {"text": None, "raw_content": None, "content_encoding": None,
                                "download_status": "missing_swh_object"}
                    if response.status_code == 429 or response.status_code in (500, 502, 503, 504):
                        delay = retry_delay(response.headers.get("Retry-After"), attempt)
                        self.limiter.cooldown(delay)
                        raise requests.ConnectionError(f"temporary HTTP {response.status_code}")
                    response.raise_for_status()
                    payload = bytearray()
                    for chunk in response.iter_content(chunk_size=65536):
                        payload.extend(chunk)
                        if len(payload) > max(1024 * 1024, expected + expected // 20 + 65536):
                            raise ValueError(f"oversized S3 payload for {blob}")
                # Upstream length_bytes can exclude a BOM or reflect another
                # encoding. The content-addressed SHA1 is authoritative.
                limit = max(1024 * 1024, expected * 4 + 65536)
                with gzip.GzipFile(fileobj=io.BytesIO(payload)) as handle:
                    raw = handle.read(limit + 1)
                if len(raw) > limit or hashlib.sha1(raw).hexdigest() != blob:
                    raise ValueError(f"content size/hash mismatch for {blob}")
                text, original, encoding = decode_content(raw, row.get("src_encoding"))
                return {"text": text, "raw_content": original, "content_encoding": encoding,
                        "download_status": "acquired" if text is not None else "acquired_raw"}
            except requests.HTTPError:
                # Authentication/permission errors are not missing content.
                raise
            except (requests.RequestException, OSError, EOFError, ValueError):
                if attempt + 1 == self.attempts:
                    raise
                self.limiter.cooldown(min(60.0, 2.0 ** attempt))
        raise RuntimeError("unreachable retry state")


def ensure_space(output, reserve_bytes, batch_bytes=0):
    required = reserve_bytes + batch_bytes + 64 * 1024 * 1024
    free = shutil.disk_usage(output).free
    if free < required:
        raise OSError(f"low disk space: {free / 2**30:.2f} GiB free; "
                      f"need {required / 2**30:.2f} GiB including safety reserve")


def batch_identity(source, root, index, batch_rows):
    stat = source.stat()
    value = [source.relative_to(root).as_posix(), stat.st_size, stat.st_mtime_ns,
             index, batch_rows, REPO_ID, REVISION]
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def read_completed_batch(path, identity, rows):
    parquet = pq.ParquetFile(path)
    saved = json.loads(parquet.schema_arrow.metadata[b"stack_edu_acquisition"])
    if saved["identity"] != identity or parquet.metadata.num_rows != rows:
        raise ValueError(f"existing batch provenance/count differs: {path}")
    return saved


def write_batch(path, batch, results, identity):
    output = pa.Table.from_batches([batch])
    for field in EXTRA_FIELDS:
        output = output.append_column(field, pa.array([r[field.name] for r in results], type=field.type))
    counts = {key: sum(r["download_status"] == key for r in results)
              for key in ("acquired", "acquired_raw", "missing_swh_object")}
    counts.update(identity=identity, documents=len(results),
                  content_bytes=sum(len(result["text"].encode(result["content_encoding"]))
                                    if result["text"] is not None else len(result["raw_content"] or b"")
                                    for result in results))
    metadata = dict(output.schema.metadata or {})
    metadata[b"stack_edu_acquisition"] = json.dumps(counts).encode()
    output = output.replace_schema_metadata(metadata)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".parquet.part")
    pq.write_table(output, pending, compression="zstd", compression_level=6,
                   use_dictionary=["language", "license_type", "download_status", "content_encoding"])
    with pending.open("rb") as handle:
        os.fsync(handle.fileno())
    pending.replace(path)
    return counts


def acquire(args, downloader=None):
    metadata_root = args.metadata_root.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    source_manifest = json.loads((metadata_root / "acquisition_manifest.json").read_text())
    if (source_manifest.get("dataset") != REPO_ID or source_manifest.get("revision") != REVISION
            or source_manifest.get("status") != "complete"):
        raise ValueError("a complete metadata acquisition at the pinned Stack-Edu revision is required")
    priority = {name: index for index, name in enumerate(PRIORITY)}
    paths = sorted(metadata_root.glob("*/train-*.parquet"),
                   key=lambda p: (priority.get(p.parent.name, len(priority)), p.parent.name, p.name))
    if len(paths) != source_manifest["train_parquet_count"]:
        raise ValueError("metadata Parquet count differs from acquisition manifest")
    inventory = [{"path": p.relative_to(metadata_root).as_posix(), "bytes": p.stat().st_size,
                  "mtime_ns": p.stat().st_mtime_ns, "documents": pq.ParquetFile(p).metadata.num_rows}
                 for p in paths]
    contract = {"format_version": "stack_edu_contents_v1", "dataset": REPO_ID,
                "revision": REVISION, "endpoint": ENDPOINT, "batch_rows": args.batch_rows,
                "scope": "all metadata rows; no quality/language/license filtering",
                "encoding": "strict reversible decode or lossless raw_content bytes",
                "input_files": inventory}
    output.mkdir(parents=True, exist_ok=True)
    with acquisition_lock(output):
        manifest_path = output / "acquisition_manifest.json"
        if manifest_path.exists():
            if json.loads(manifest_path.read_text()) != contract:
                raise ValueError("acquisition contract changed; refusing incompatible resume")
        else:
            atomic_json(manifest_path, contract)
        stats = {"status": "running", "expected_documents": sum(r["documents"] for r in inventory),
                 "documents": 0, "acquired": 0, "acquired_raw": 0, "missing_swh_object": 0,
                 "content_bytes": 0, "parquet_bytes": 0, "completed_batches": 0, "by_language": {}}
        started = time.monotonic()
        new_documents = new_batches = 0
        downloader = downloader or BlobDownloader(args.requests_per_second)
        progress_path = output / "progress.json"

        def publish():
            elapsed = time.monotonic() - started
            stats.update(updated_at=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
                         session_elapsed_seconds=elapsed,
                         session_documents_per_second=new_documents / max(elapsed, 1e-9))
            atomic_json(progress_path, stats)

        publish()
        print(f"Starting/resuming actual content acquisition: {stats['expected_documents']:,} rows, "
              f"{len(paths)} input files; {args.workers} workers; "
              f"request ceiling {args.requests_per_second:g}/s; output={output}", flush=True)
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for source in paths:
                    for index, batch in enumerate(pq.ParquetFile(source).iter_batches(batch_size=args.batch_rows)):
                        path = output / "content" / source.parent.name / source.stem / f"part_{index:06d}.parquet"
                        identity = batch_identity(source, metadata_root, index, args.batch_rows)
                        if path.exists():
                            counts = read_completed_batch(path, identity, len(batch))
                        else:
                            rows = batch.to_pylist()
                            batch_bytes = sum(int(row["length_bytes"]) for row in rows)
                            ensure_space(output, args.reserve_gib * 2**30, batch_bytes)
                            results = list(pool.map(downloader, rows))
                            ensure_space(output, args.reserve_gib * 2**30, batch_bytes)
                            counts = write_batch(path, batch, results, identity)
                            new_documents += len(rows)
                            new_batches += 1
                        for name in ("documents", "acquired", "acquired_raw", "missing_swh_object", "content_bytes"):
                            stats[name] += counts[name]
                        stats["parquet_bytes"] += path.stat().st_size
                        stats["completed_batches"] += 1
                        language = stats["by_language"].setdefault(source.parent.name,
                                   {k: 0 for k in ("documents", "acquired", "acquired_raw", "missing_swh_object", "content_bytes")})
                        for name in language:
                            language[name] += counts[name]
                        stats["current_input"] = source.relative_to(metadata_root).as_posix()
                        publish()
                        print(f"{source.parent.name}: {stats['documents']:,}/{stats['expected_documents']:,} rows; "
                              f"acquired={stats['acquired'] + stats['acquired_raw']:,}; "
                              f"missing={stats['missing_swh_object']:,}; "
                              f"stored={stats['parquet_bytes']/2**30:.3f} GiB; "
                              f"session={stats['session_documents_per_second']:.1f} rows/s", flush=True)
                        if args.max_batches is not None and new_batches >= args.max_batches:
                            stats["status"] = "paused_after_pilot"
                            publish()
                            return stats
            assert stats["documents"] == stats["expected_documents"]
            stats["status"] = "complete" if stats["missing_swh_object"] == 0 else "finished_with_missing_objects"
            publish()
            return stats
        except BaseException as exc:
            stats.update(status="stopped", error=f"{type(exc).__name__}: {exc}")
            publish()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--requests-per-second", type=float, default=64.0)
    parser.add_argument("--batch-rows", type=int, default=2048)
    parser.add_argument("--reserve-gib", type=float, default=20.0)
    parser.add_argument("--max-batches", type=int, help="Pilot: stop after this many new batches")
    args = parser.parse_args()
    if (args.workers < 1 or args.batch_rows < 1 or args.requests_per_second <= 0
            or args.reserve_gib < 0 or (args.max_batches is not None and args.max_batches < 1)):
        parser.error("positive workers, batch size, request rate and pilot cap; nonnegative reserve required")
    acquire(args)


if __name__ == "__main__":
    main()
