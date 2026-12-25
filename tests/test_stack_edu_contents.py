"""Offline acquisition integrity and resume tests; never contact Software Heritage."""
from argparse import Namespace
import gzip
import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import requests

from apps.data import download_stack_edu_contents as acquisition


class Response:
    def __init__(self, status, payload=b"", headers=None):
        self.status_code = status
        self.payload = payload
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def iter_content(self, chunk_size):
        yield self.payload


class Session:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.headers = {}
        self.calls = 0

    def get(self, *args, **kwargs):
        self.calls += 1
        return next(self.responses)


def row(raw):
    return {"blob_id": hashlib.sha1(raw).hexdigest(), "language": "Python", "path": "/example.py",
            "src_encoding": "UTF-8", "length_bytes": len(raw), "int_score": 4}


def downloader(responses, attempts=1):
    session = Session(responses)
    client = acquisition.BlobDownloader(1e9, attempts=attempts, session_factory=lambda: session)
    client.limiter.wait = lambda: None
    client.cooldowns = []
    client.limiter.cooldown = client.cooldowns.append
    return client, session


@pytest.mark.parametrize("metadata_length_delta", [0, -3, 3])
def test_exact_code_format_and_hash(metadata_length_delta):
    raw = b'# Preserve indentation\r\ndef example():\r\n    return 4\r\n'
    client, _ = downloader([Response(200, gzip.compress(raw))])
    metadata = row(raw)
    metadata["length_bytes"] += metadata_length_delta
    result = client(metadata)
    assert result["text"].encode(result["content_encoding"]) == raw
    assert result["download_status"] == "acquired"
    assert result["raw_content"] is None


def test_corrupted_blob_is_not_committed():
    client, _ = downloader([Response(200, gzip.compress(b"incorrect"))])
    with pytest.raises(ValueError, match="size/hash mismatch"):
        client(row(b"correct"))


def test_missing_is_distinct_from_permission_failure():
    client, _ = downloader([Response(404)])
    assert client(row(b"code"))["download_status"] == "missing_swh_object"
    client, _ = downloader([Response(403)])
    with pytest.raises(requests.HTTPError):
        client(row(b"code"))


def test_rate_limit_is_retried_and_honors_retry_after():
    raw = b'print("hello")\n'
    client, session = downloader([Response(429, headers={"Retry-After": "7"}),
                                  Response(200, gzip.compress(raw))], attempts=2)
    assert client(row(raw))["download_status"] == "acquired"
    assert session.calls == 2
    assert 7 in client.cooldowns


def test_bad_encoding_preserves_original_bytes():
    raw = b"\xff\xfe\x80"
    text, original, encoding = acquisition.decode_content(raw, "UTF-8")
    assert text is None and original == raw and encoding is None


def test_atomic_batches_resume_without_redownloading(tmp_path):
    metadata = tmp_path / "metadata"
    source = metadata / "Python"
    source.mkdir(parents=True)
    originals = [b'# One\ndef one():\n    return 1\n', b'# Two\ndef two():\n    return 2\n']
    records = [row(raw) for raw in originals]
    pq.write_table(pa.Table.from_pylist(records), source / "train-00000-of-00001.parquet")
    (metadata / "acquisition_manifest.json").write_text(json.dumps({
        "dataset": acquisition.REPO_ID, "revision": acquisition.REVISION,
        "status": "complete", "train_parquet_count": 1}))
    args = Namespace(metadata_root=metadata, output_dir=tmp_path / "output", workers=2,
                     requests_per_second=64, batch_rows=1, reserve_gib=0, max_batches=1)
    calls = []

    def fetch(record):
        calls.append(record["blob_id"])
        raw = next(raw for raw in originals if hashlib.sha1(raw).hexdigest() == record["blob_id"])
        text, original, encoding = acquisition.decode_content(raw, "UTF-8")
        return dict(text=text, raw_content=original, content_encoding=encoding, download_status="acquired")

    assert acquisition.acquire(args, fetch)["status"] == "paused_after_pilot"
    args.max_batches = None
    result = acquisition.acquire(args, fetch)
    assert result["status"] == "complete"
    assert result["acquired"] == 2
    assert len(calls) == 2
    files = sorted((args.output_dir / "content").rglob("*.parquet"))
    assert [pq.read_table(p).column("text")[0].as_py().encode("UTF-8") for p in files] == originals
    acquisition.acquire(args, fetch)
    assert len(calls) == 2
    assert not list(args.output_dir.rglob("*.part"))