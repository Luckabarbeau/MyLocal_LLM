#!/usr/bin/env python3
"""Prepare the natural long-context corpus with the checkpoint tokenizer.

From the repo root: python -m apps.data.benchmark_datasets.prepare_natural_long_context --download
Without --download, only local inputs are used. PG19 uses the local Hugging Face
Arrow cache first (or --pg19 with an Arrow/Parquet file), then the pinned Parquet
snapshot. PG19 requires pyarrow, and PDF sources require Poppler's pdftotext.
Raw sources and .npy arrays stay local, alongside the generated manifest.

The overlap audit can write training_overlap.json into a separate build directory, or
pass --overlap-report. Its format is {"documents": {"<doc_id>": {"status":
"unknown" | "known_overlap" | "probable_holdout" | "verified_holdout",
"evidence": ...}}}. Non-unknown findings require evidence; known overlaps are
excluded before tier selection. The legacy status "no_known_overlap" is unknown.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree

import numpy as np
import tokenizers

from benchmarks.natural_long_context import PUBLISHED_METADATA_ROOT, corpus_payload_root
from mini_llm.tokenizer.tokenizer import FastBPETokenizer

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TOKENIZER = ROOT / "checkpoints/model_b_parallel_fork_migration_long/tokenizer.json"
DEFAULT_OUTPUT = ROOT / "benchmarks/data/builds/natural_long_context"
DEFAULT_CANDIDATES = ROOT / "benchmarks/datasets/natural_long_context/natural_long_context_candidates.json"
MAX_CONTEXT = 65_536
BLOCK_SIZE = 128
TARGET_COUNT = 16
MIN_TOKENS = MAX_CONTEXT + TARGET_COUNT * BLOCK_SIZE
TIER_TARGETS = {"smoke": 1, "standard": 4, "full": 16}
STANDARD_DOCUMENT_LIMIT = 10
# Four interleaved quartiles in the standard prefix, all 16 points in full.
TARGET_PRIORITY = (9, 1, 13, 5, 11, 3, 15, 7, 8, 0, 12, 4, 10, 2, 14, 6)


def ensure_build_directory(output: Path) -> None:
    output = output.resolve()
    published = [PUBLISHED_METADATA_ROOT]
    for version in ('v1', 'v2'):
        published.append(corpus_payload_root(PUBLISHED_METADATA_ROOT / version / 'manifest.json'))
    if any(output.is_relative_to(root) for root in published):
        raise ValueError('Build output must not replace a published corpus; choose a separate --output directory')


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json_hash(text: str) -> str:
    return sha256(json.dumps(json.loads(text), sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False).encode("utf-8"))


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def cached_source(path: Path, url: str, expected: str, download: bool) -> Path:
    if not path.exists() and download:
        request = urllib.request.Request(url, headers={"User-Agent": "MyLocal_LLM-corpus-prep/1"})
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as tmp:
            partial = Path(tmp.name)
            try:
                with urllib.request.urlopen(request, timeout=45) as response:
                    shutil.copyfileobj(response, tmp)
                tmp.flush()
                if file_hash(partial) != expected:
                    raise ValueError(f"downloaded source SHA-256 does not match pin: {url}")
                os.replace(partial, path)
            finally:
                partial.unlink(missing_ok=True)
    if not path.is_file():
        raise FileNotFoundError(f"missing local source {path.name} (use --download)")
    if file_hash(path) != expected:
        raise ValueError(f"cached source SHA-256 does not match pin: {path.name}")
    return path


def pg19_table(spec: dict, override: Path | None, cache: Path, download: bool):
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ValueError("PG19 needs pyarrow") from exc

    if override is None:
        hf_root = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
        dataset_cache = Path(os.environ.get("HF_DATASETS_CACHE", hf_root / "datasets"))
        pattern = f"emozilla___pg19-test/*/*/{spec['revision']}/pg19-test-test.arrow"
        override = next(iter(sorted(dataset_cache.glob(pattern))), None)
    if override is None:
        override = cached_source(cache / "pg19-test.parquet", spec["parquet_url"],
                                 spec["parquet_sha256"], download)
    if override.suffix == ".parquet":
        return pq.read_table(override)
    if override.suffix == ".arrow":
        with pa.memory_map(str(override)) as stream:
            return pa.ipc.open_stream(stream).read_all()
    raise ValueError("--pg19 must point to a PG19 test .arrow or .parquet file")


class TextHTMLParser(HTMLParser):
    """Keep published text and preformatted blocks without rendering markup."""

    SKIP = {"head", "script", "style", "svg"}
    BREAK = {"article", "blockquote", "br", "dd", "div", "dl", "dt", "h1", "h2", "h3",
             "h4", "h5", "h6", "hr", "li", "ol", "p", "pre", "section", "table", "tr", "ul"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip = 0
        self.pre = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        if self.skip:
            return
        if tag in self.BREAK:
            self.parts.append("\n")
        if tag in {"td", "th"}:
            self.parts.append("\t")
        if tag == "pre":
            self.pre += 1

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.skip = max(0, self.skip - 1)
        elif not self.skip:
            if tag == "pre":
                self.pre = max(0, self.pre - 1)
            if tag in self.BREAK:
                self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data if self.pre else re.sub(r"\s+", " ", data))


def normalize_text(text: str) -> str:
    text = text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n")
    text = re.sub(r"[ \t]+(?=\n)", "", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def html_text(text: str) -> str:
    parser = TextHTMLParser()
    parser.feed(text)
    parser.close()
    return "".join(parser.parts)


def archive_member(archive: tarfile.TarFile, name: str) -> bytes:
    member = archive.getmember(name)
    if not member.isfile():
        raise ValueError(f"configured archive member is not a file: {name}")
    with archive.extractfile(member) as stream:
        return stream.read()


def epub_spine_text(archive: tarfile.TarFile, opf_name: str) -> str:
    opf = ElementTree.fromstring(archive_member(archive, opf_name))
    pages = {item.attrib["id"]: item.attrib["href"]
             for item in opf.findall("{*}manifest/{*}item")
             if item.get("media-type") == "application/xhtml+xml"}
    boilerplate = {"titlepage.xhtml", "halftitlepage.xhtml", "imprint.xhtml",
                   "colophon.xhtml", "uncopyright.xhtml"}
    book_root = PurePosixPath(opf_name).parent
    sections = []
    for item in opf.findall("{*}spine/{*}itemref"):
        if item.get("linear") == "no":
            continue
        href = PurePosixPath(pages[item.attrib["idref"]])
        if href.name not in boilerplate:
            raw = archive_member(archive, (book_root / href).as_posix())
            sections.append(html_text(raw.decode("utf-8")).strip())
    return "\n\n".join(sections)


def external_text(spec: dict, path: Path) -> str:
    kind = spec["kind"]
    if kind == "pdf":
        command = ["pdftotext", "-enc", "UTF-8", "-nopgbrk", str(path), "-"]
        return subprocess.run(command, check=True, capture_output=True, timeout=90).stdout.decode("utf-8")
    if kind in {"tar_html", "tar_epub_spine"}:
        with tarfile.open(path, "r:gz") as archive:
            if kind == "tar_epub_spine":
                return epub_spine_text(archive, spec["archive_member"])
            return html_text(archive_member(archive, spec["archive_member"]).decode("utf-8"))
    if kind == "html":
        return html_text(path.read_text(encoding="utf-8"))
    if kind in {"text", "code"}:
        return path.read_bytes().decode("utf-8")
    raise ValueError(f"unsupported source format: {kind}")


def target_positions(n_tokens: int) -> list[int]:
    if n_tokens < MIN_TOKENS:
        raise ValueError(f"{n_tokens} tokens; need at least {MIN_TOKENS}")
    last = (n_tokens - BLOCK_SIZE) // BLOCK_SIZE * BLOCK_SIZE
    span = (last - MAX_CONTEXT) // BLOCK_SIZE
    # The span is at least 15 grid steps, so rounding cannot duplicate starts.
    return [MAX_CONTEXT + (rank * span // (TARGET_COUNT - 1)) * BLOCK_SIZE
            for rank in TARGET_PRIORITY]


def byte_level_pieces(tokenizer: FastBPETokenizer, config: dict) -> dict[int, bytes]:
    if (config.get("decoder") or {}).get("type") != "ByteLevel":
        return {}
    # HF ByteLevel uses GPT-2's byte alphabet: printable bytes map to themselves,
    # and the remaining bytes map to successive Unicode code points above 255.
    direct = [*range(33, 127), *range(161, 173), *range(174, 256)]
    other = [byte for byte in range(256) if byte not in direct]
    alphabet = {chr(byte): byte for byte in direct}
    alphabet.update({chr(256 + i): byte for i, byte in enumerate(other)})
    added = {entry["id"] for entry in config["added_tokens"]}
    return {idx: bytes(alphabet[char] for char in piece)
            for piece, idx in tokenizer._tokenizer.get_vocab().items()
            if idx not in added and piece and all(char in alphabet for char in piece)}


def exact_byte_lengths(ids: list[int], pieces: dict[int, bytes], utf8: bytes) -> np.ndarray | None:
    try:
        chunks = [pieces[idx] for idx in ids]
    except KeyError:
        return None
    # Offsets can overlap when multiple tokens split a UTF-8 code point. Only
    # publish lengths if the underlying byte spans reconstruct the document.
    if b"".join(chunks) != utf8:
        return None
    return np.fromiter(map(len, chunks), dtype="<u2", count=len(chunks))


def write_array(output: Path, doc_id: str, kind: str, array: np.ndarray) -> tuple[str, str]:
    digest = sha256(array.tobytes())
    relative = Path("arrays") / f"{doc_id}.{digest[:16]}.{kind}.npy"
    with tempfile.NamedTemporaryFile(dir=output / "arrays", suffix=".tmp", delete=False) as tmp:
        path = Path(tmp.name)
        try:
            np.save(tmp, array, allow_pickle=False)
            tmp.flush()
            os.replace(path, output / relative)
        finally:
            path.unlink(missing_ok=True)
    return relative.as_posix(), digest


def write_manifest(path: Path, manifest: dict) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as tmp:
        partial = Path(tmp.name)
        try:
            tmp.write((json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
            tmp.flush()
            os.replace(partial, path)
        finally:
            partial.unlink(missing_ok=True)


def load_overlap_report(path: Path) -> dict:
    documents = json.loads(path.read_text(encoding="utf-8"))["documents"]
    for doc_id, entry in documents.items():
        status = entry["status"]
        if status not in {"unknown", "known_overlap", "no_known_overlap", "probable_holdout", "verified_holdout"}:
            raise ValueError(f"{doc_id}: unsupported training overlap status {status!r}")
        if status != "unknown" and not entry.get("evidence"):
            raise ValueError(f"{doc_id}: training overlap finding requires evidence")
    return documents


def load_candidate(spec: dict, pg19, pg_spec: dict, cache: Path, download: bool) -> tuple[dict, str]:
    doc_id = spec["doc_id"]
    if "pg19_row" in spec:
        index = spec["pg19_row"]
        row = pg19.slice(index, 1).to_pylist()[0]
        text = row["text"]
        if (row["url"].rstrip("/").split("/")[-1] != doc_id.removeprefix("pg19-")
                or sha256(text.encode("utf-8")) != spec["source_sha256"]):
            raise ValueError(f"PG19 test row {index} does not match the pinned candidate")
        metadata = {
            "title": row["short_book_title"], "publication_year": row["publication_date"],
            "source": "Project Gutenberg via PG19 test", "source_url": row["url"].replace("http:", "https:", 1),
            "license": pg_spec["license"], "license_url": pg_spec["license_url"], "source_split": "test",
            "provenance": {"dataset": pg_spec["dataset"], "revision": pg_spec["revision"],
                           "row_index": index, "gutenberg_id": int(doc_id.removeprefix("pg19-")),
                           "source_utf8_sha256": spec["source_sha256"]},
        }
        # PG19 may leave a Gutenberg end-of-book credit after removing the license.
        tail = max(0, len(text) - 4096)
        footer = re.search(r"\n[ \t]*End of (?:the )?Project Gutenberg\b", text[tail:])
        if footer:
            text = text[:tail + footer.start()]
    else:
        path = cached_source(cache / spec["filename"], spec["source_url"], spec["source_sha256"], download)
        text = external_text(spec, path)
        metadata = {key: spec[key] for key in ("title", "publication_year", "source", "source_url",
                                               "license", "license_url")}
        metadata["provenance"] = {"format": spec["kind"], "source_file_sha256": spec["source_sha256"]}
        for key in ("archive_member", "source_revision", "repository_path"):
            if key in spec:
                metadata["provenance"][key] = spec[key]
    return metadata, text if spec.get("kind") == "code" else normalize_text(text)


def select_tier_documents(documents: list[dict], priority: list[str]) -> dict[str, list[str]]:
    domain_by_id = {doc["doc_id"]: doc["domain"] for doc in documents}
    ranked = [doc_id for doc_id in priority if doc_id in domain_by_id]
    first_by_domain = {}
    for doc_id in ranked:
        first_by_domain.setdefault(domain_by_id[doc_id], doc_id)
    smoke = list(first_by_domain.values())
    ranked = list(dict.fromkeys([*smoke, *ranked]))
    standard_limit = max(STANDARD_DOCUMENT_LIMIT, len(smoke))
    return {"smoke": smoke, "standard": ranked[:standard_limit], "full": ranked}


def prepare(args: argparse.Namespace) -> dict:
    ensure_build_directory(args.output)
    candidates = json.loads(args.candidates.read_text(encoding="utf-8"))
    specs = candidates["documents"]
    domain_labels = candidates.get("domain_labels", {})
    ids = [spec["doc_id"] for spec in specs]
    if len(ids) != len(set(ids)) or any(not re.fullmatch(r"[a-z0-9][a-z0-9-]*", doc_id) for doc_id in ids):
        raise ValueError("candidate doc_id values must be unique lowercase slugs")
    priority = list(dict.fromkeys([*candidates["tier_priority"], *ids]))
    audit_path = args.overlap_report or args.output / "training_overlap.json"
    if args.overlap_report is None and args.output.resolve() == DEFAULT_OUTPUT and not audit_path.exists():
        audit_path = PUBLISHED_METADATA_ROOT / 'v1/training_overlap.json'
    audit_used = args.overlap_report is not None or audit_path.exists()
    audit = load_overlap_report(audit_path) if audit_used else {}

    tokenizer_text = args.tokenizer.read_text(encoding="utf-8")
    tokenizer_hash = canonical_json_hash(tokenizer_text)
    config = json.loads(tokenizer_text)
    tokenizer = FastBPETokenizer.load(str(args.tokenizer))
    if canonical_json_hash(tokenizer._tokenizer.to_str()) != tokenizer_hash:
        raise ValueError("tokenizer file hash differs from the loaded backend's canonical JSON hash")
    if any(config.get(key) is not None for key in ("truncation", "padding", "post_processor")):
        raise ValueError("benchmark tokenizer must not truncate, pad, or add tokens via a post-processor")
    pieces = byte_level_pieces(tokenizer, config)

    cache = args.output / "sources"
    cache.mkdir(parents=True, exist_ok=True)
    (args.output / "arrays").mkdir(exist_ok=True)
    pg_spec = candidates["pg19"]
    pg19, pg_error = None, None
    if any("pg19_row" in spec and audit.get(spec["doc_id"], {}).get("status") != "known_overlap"
           for spec in specs):
        try:
            pg19 = pg19_table(pg_spec, args.pg19, cache, args.download)
        except (OSError, ValueError) as exc:
            pg_error = str(exc)

    documents, rejected = [], []
    seen_sequences = set()
    for spec in specs:
        doc_id = spec["doc_id"]
        entry = audit.get(doc_id, {})
        status = entry.get("status", "unknown")
        if status == "no_known_overlap":
            status = "unknown"
        evidence = entry.get("evidence")
        if status == "known_overlap":
            rejected.append({"doc_id": doc_id, "reason": "known training overlap", "evidence": evidence})
            continue
        try:
            if "pg19_row" in spec and pg_error is not None:
                raise ValueError(pg_error)
            metadata, text = load_candidate(spec, pg19, pg_spec, cache, args.download)
        except (OSError, ValueError, tarfile.TarError, ElementTree.ParseError, subprocess.SubprocessError) as exc:
            rejected.append({"doc_id": doc_id, "reason": str(exc)})
            print(f"Skip {doc_id}: {exc}", flush=True)
            continue
        token_ids = tokenizer.encode(text)
        n_tokens = len(token_ids)
        if n_tokens < MIN_TOKENS:
            rejected.append({"doc_id": doc_id, "reason": "too short", "token_count": n_tokens})
            print(f"Skip {doc_id}: {n_tokens:,} tokens (need {MIN_TOKENS:,})", flush=True)
            continue
        if min(token_ids) < 0 or max(token_ids) > np.iinfo(np.uint16).max:
            raise ValueError(f"{doc_id}: token IDs do not fit in uint16")
        tokens = np.asarray(token_ids, dtype="<u2")
        digest = sha256(tokens.tobytes())
        if digest in seen_sequences:
            rejected.append({"doc_id": doc_id, "reason": "duplicate token sequence"})
            continue
        seen_sequences.add(digest)
        token_path, token_hash = write_array(args.output, doc_id, "tokens", tokens)
        utf8 = text.encode("utf-8")
        internal_domain = spec["domain"]
        domain = domain_labels.get(internal_domain, internal_domain)
        year = metadata["publication_year"]
        document = {
            "doc_id": doc_id, "document_id": doc_id,
            "domain": domain, "internal_domain": internal_domain,
            "subgroup": spec.get("subgroup"),
            "subcategory": spec.get("subcategory") or spec.get("subgroup") or internal_domain,
            **metadata, "source_name": metadata["source"], "source_license": metadata["license"],
            "publication_date": str(year) if year is not None else None,
            "language": spec.get("language", "en"),
            "training_overlap_status": status, "contamination_status": status,
            "training_overlap_evidence": evidence, "contamination_evidence": evidence,
            "token_count": n_tokens, "n_tokens": n_tokens, "tokenizer_hash": tokenizer_hash,
            "token_path": token_path, "token_sequence_hash": token_hash,
            "text_utf8_sha256": sha256(utf8), "text_utf8_bytes": len(utf8),
            "target_block_positions": target_positions(n_tokens),
        }
        lengths = exact_byte_lengths(token_ids, pieces, utf8)
        if lengths is not None:
            byte_path, byte_hash = write_array(args.output, doc_id, "bytes", lengths)
            document.update(byte_path=byte_path, byte_sequence_hash=byte_hash)
        documents.append(document)
        print(f"Prepared {doc_id} ({domain}): {n_tokens:,} tokens", flush=True)

    tier_docs = select_tier_documents(documents, priority)
    for doc in documents:
        doc["benchmark_tiers"] = [tier for tier, members in tier_docs.items() if doc["doc_id"] in members]
    domain_counts = dict(sorted(Counter(doc["domain"] for doc in documents).items()))
    prep = {
        "candidate_definitions": args.candidates.name, "candidate_definition_sha256": file_hash(args.candidates),
        "tokenizer_file": args.tokenizer.name, "tokenizer_backend": "FastBPETokenizer._tokenizer",
        "tokenizers_version": tokenizers.__version__,
        "pg19_snapshot": {"dataset": pg_spec["dataset"], "revision": pg_spec["revision"],
                          "parquet_url": pg_spec["parquet_url"], "parquet_sha256": pg_spec["parquet_sha256"]},
        "overlap_report_used": audit_used,
        "overlap_report_sha256": file_hash(audit_path) if audit_used else None,
        "training_overlap_status_counts": dict(sorted(Counter(doc["training_overlap_status"] for doc in documents).items())),
        "min_tokens": MIN_TOKENS, "targets_per_tier": TIER_TARGETS,
        "target_selection": "16 block-aligned starts uniformly spread from 65536 to last complete block, in tier priority order",
        "target_rank_priority": list(TARGET_PRIORITY), "document_tier_priority": tier_docs["full"],
        "documents_per_tier": {tier: len(members) for tier, members in tier_docs.items()},
        "text_extraction": "One natural work or source file per sequence; no padding, repeats, or inserted tokens. EPUB follows the publisher's linear spine, omitting publisher boilerplate. Normalize prose whitespace and extract HTML pre blocks or PDF via pdftotext -enc UTF-8 -nopgbrk; preserve repository source code bytes exactly.",
        "byte_accounting": "Optional exact count of unique original UTF-8 bytes per byte-level token, verified by reconstruction.",
        "domain_counts": domain_counts, "rejected_candidates": rejected,
    }
    if any(doc.get("provenance", {}).get("format") == "pdf" for doc in documents):
        version = subprocess.run(["pdftotext", "-v"], check=True, capture_output=True, text=True, timeout=10)
        prep["pdftotext_version"] = version.stderr.splitlines()[0]
    preprocessing = {
        "version": 1,
        "text_extraction": prep["text_extraction"],
        "byte_accounting": prep["byte_accounting"],
        "tokenizer_file_sha256": file_hash(args.tokenizer),
        "tokenizer_hash_algorithm": "SHA-256 of compact, key-sorted tokenizer JSON encoded as UTF-8 with ensure_ascii=False",
        "corpus_hash_algorithm": "SHA-256 of compact, key-sorted manifest JSON encoded as UTF-8 with ensure_ascii=False, excluding corpus_hash",
        "array_dtype": "<u2",
        "array_hash_algorithm": "SHA-256 of raw little-endian array payload, excluding the NPY header",
    }
    manifest = {"schema_version": 1, "tokenizer_hash": tokenizer_hash, "max_context": MAX_CONTEXT,
                "canonical_block_size": BLOCK_SIZE, "documents": documents, "preparation": prep,
                "preprocessing": preprocessing}
    manifest["corpus_hash"] = canonical_json_hash(json.dumps(manifest, ensure_ascii=False))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--pg19", type=Path, help="Path to a PG19 test Arrow or Parquet file")
    parser.add_argument("--download", action="store_true", help="Fetch missing pinned inputs")
    parser.add_argument("--overlap-report", type=Path, help="Optional training-overlap audit JSON")
    args = parser.parse_args()
    manifest = prepare(args)
    if not manifest["documents"]:
        parser.exit(1, "No qualifying documents; not replacing the manifest.\n")
    path = args.output / "manifest.json"
    write_manifest(path, manifest)
    identities = ('document_id', 'title', 'source_url', 'provenance', 'text_utf8_sha256', 'token_sequence_hash')
    write_manifest(args.output / 'validation_exclusions.json', {
        'schema_version': 1,
        'corpus_hash': manifest['corpus_hash'],
        'purpose': 'Exclude these works and overlapping editions or segments when curating future training data.',
        'documents': [{key: doc[key] for key in identities} for doc in manifest['documents']],
    })
    print(f"Wrote {path}: {len(manifest['documents'])} documents, "
          f"{len(manifest['preparation']['domain_counts'])} domains", flush=True)


if __name__ == "__main__":
    main()
