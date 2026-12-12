"""Pinned base-HF inventory, recoverable downloads, and offline scheduler entry point.

No network imports are needed to inspect a manifest or run adapter unit tests.
Run from the repository root: python -m benchmarks.reasoning_v2.models --help.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re

from benchmarks.compare_foundation_hf import (
    HFModelAdapter, HFTokenizerAdapter, _native_context, atomic_json,
)

ROOT = Path(__file__).resolve().parents[3] / "pretrained_models"
TOKENS_PER_STEP = 2_097_152
PYTHIA_SOURCE = "https://huggingface.co/EleutherAI/pythia-410m/blob/9879c9b5f8bea9051dcb0e68dff21493d67e9d4f/README.md"
CATALOG = {
    "pythia-160m": ("EleutherAI/pythia-160m", "required"),
    "pythia-410m": ("EleutherAI/pythia-410m", "required"),
    "smollm2-135m": ("HuggingFaceTB/SmolLM2-135M", "required"),
    "smollm2-360m": ("HuggingFaceTB/SmolLM2-360M", "required"),
    "qwen2.5-0.5b": ("Qwen/Qwen2.5-0.5B", "required"),
    "olmo-2-0425-1b": ("allenai/OLMo-2-0425-1B", "secondary"),
    "smollm2-1.7b": ("HuggingFaceTB/SmolLM2-1.7B", "secondary"),
    "qwen2.5-1.5b": ("Qwen/Qwen2.5-1.5B", "secondary"),
}
PYTHIA_PARAMS = {"pythia-160m": 162_322_944, "pythia-410m": 405_334_016}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def storage_root(value):
    value = Path(value).expanduser().resolve()
    if value != ROOT.resolve():
        raise ValueError(f"base models must live only in sibling {ROOT}")
    return value


class Hub:
    """Timeout-bounded metadata requests; weight transfers use Hub resume support."""
    def __init__(self, timeout=20):
        import requests
        self.session = requests.Session()
        self.timeout = timeout

    def get(self, path, *, raw=False):
        response = self.session.get("https://huggingface.co/" + path,
                                    timeout=(5, self.timeout))
        response.raise_for_status()
        return response.content if raw else response.json()


def milestones(branches):
    """Nearest *available* ref, with deterministic earlier-ref tie breaking."""
    steps = {int(b["name"][4:]): b for b in branches
             if re.fullmatch(r"step\d+", b["name"])}
    if not steps:
        raise ValueError("no published Pythia step refs")
    result = []
    for requested in (10_000_000_000, 25_000_000_000, 50_000_000_000,
                      100_000_000_000, None):
        step = (min(steps, key=lambda s: (abs(s * TOKENS_PER_STEP - requested), s))
                if requested is not None else max(steps))
        actual = step * TOKENS_PER_STEP
        result.append({"requested_tokens": requested, "actual_tokens": actual,
                       "difference_tokens": actual - requested if requested is not None else None,
                       "optimizer_step": step, "revision": steps[step]["name"],
                       "commit": steps[step]["targetCommit"],
                       "confidence": "documented_step_product", "source": PYTHIA_SOURCE})
    return result


def selected_files(siblings):
    """Choose exactly one HF weight format; no GGUF/ONNX/optimizer copies."""
    names = {s["rfilename"] for s in siblings}
    safe = sorted(n for n in names if re.fullmatch(r"model(?:-\d+-of-\d+)?\.safetensors", n))
    binary = sorted(n for n in names if re.fullmatch(r"pytorch_model(?:-\d+-of-\d+)?\.bin", n))
    weights = safe or binary
    if not weights:
        raise ValueError("no standard causal-LM weights")
    if len(weights) > 32:
        raise ValueError("refusing unexpectedly large shard set")
    fmt = "safetensors" if safe else "pytorch_bin"
    index = "model.safetensors.index.json" if safe else "pytorch_model.bin.index.json"
    metadata = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt",
                "tokenizer.model", "spiece.model", "README.md", "LICENSE", "LICENSE.txt", index}
    return fmt, sorted(set(weights) | (names & metadata))


def discover(hub, key, root):
    repo, priority = CATALOG[key]
    info = hub.get(f"api/models/{repo}?blobs=true")
    license_id = info.get("cardData", {}).get("license")
    if license_id != "apache-2.0":
        raise ValueError(f"license requires review: {repo}: {license_id!r}")
    refs = None
    if key.startswith("pythia"):
        refs = milestones(hub.get(f"api/models/{repo}/refs")["branches"])
    revisions = refs or [{"revision": "main", "commit": info["sha"],
                          "requested_tokens": None, "actual_tokens": None,
                          "difference_tokens": None, "optimizer_step": None,
                          "confidence": "unknown_not_inferred_from_model_size"}]
    entries = []
    for exposure in revisions:
        commit = exposure["commit"]
        pinned = hub.get(f"api/models/{repo}/revision/{commit}?blobs=true")
        if pinned["sha"] != commit:
            raise ValueError("Hub commit mismatch")
        config_bytes = hub.get(f"{repo}/raw/{commit}/config.json", raw=True)
        config = json.loads(config_bytes)
        if config.get("auto_map"):
            raise ValueError("remote-code architecture is not permitted")
        fmt, names = selected_files(pinned["siblings"])
        files = {}
        for item in pinned["siblings"]:
            name = item["rfilename"]
            if name not in names:
                continue
            lfs = item.get("lfs") or {}
            files[name] = {"size": item.get("size", lfs.get("size")),
                           "sha256": lfs.get("sha256"), "git_blob": item.get("blobId")}
        label = key + ("-" + exposure["revision"] if refs else "")
        params = (pinned.get("safetensors") or {}).get("total") or PYTHIA_PARAMS.get(key)
        entries.append({"id": label, "repo": repo, "commit": commit,
                        "revision": exposure["revision"], "priority": priority,
                        "status": "resolved_not_downloaded", "base": True,
                        "base_evidence": f"https://huggingface.co/{repo}/blob/{commit}/README.md",
                        "license": license_id, "license_source": f"https://huggingface.co/api/models/{repo}",
                        "config": config, "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
                        "parameters_actual": params,
                        "parameters_source": "hub_safetensors_or_published_pythia_table" if params else "unknown_until_load",
                        "context_length": config.get("max_position_embeddings"),
                        "vocab_size": config.get("vocab_size"),
                        "tokenizer": {"policy": "raw_completion_no_auto_bos_eos_no_chat_template",
                                      "bos_token_id": config.get("bos_token_id"),
                                      "eos_token_id": config.get("eos_token_id"),
                                      "files": [n for n in names if 'token' in n or n in ('vocab.json', 'merges.txt')]},
                        "training_exposure": exposure, "weight_format": fmt, "files": files,
                        "local_path": str(root / "reasoning_v2" / label / commit),
                        "resolved_at": datetime.now(timezone.utc).isoformat()})
    return entries


def read_manifest(path):
    data = json.loads(Path(path).read_text())
    if data.get("format") != "reasoning_v2_base_hf_v1":
        raise ValueError("unsupported manifest")
    return data


def verify_local(entry):
    path = Path(entry["local_path"])
    for name, item in entry["files"].items():
        target = path / name
        if not target.is_file():
            raise ValueError(f"missing file: {target}")
        if item.get("size") is not None and target.stat().st_size != item["size"]:
            raise ValueError(f"size mismatch: {target}")
        if item.get("download_sha256") and sha256(target) != item["download_sha256"]:
            raise ValueError(f"hash mismatch: {target}")
        if item.get("sha256") and sha256(target) != item["sha256"]:
            raise ValueError(f"Hub LFS hash mismatch: {target}")
    if sha256(path / "config.json") != entry["config_sha256"]:
        raise ValueError("config hash mismatch")
    return path


def download(entry, root, *, max_bytes):
    from huggingface_hub import hf_hub_download
    if entry.get("base") is not True or entry["repo"] not in {v[0] for v in CATALOG.values()}:
        raise ValueError("only catalogued base models may be downloaded")
    path = Path(entry["local_path"]).resolve()
    if not path.is_relative_to(root / "reasoning_v2"):
        raise ValueError("download path outside sibling model store")
    sizes = [v.get("size") for v in entry["files"].values()]
    if any(v is None for v in sizes) or sum(sizes) > max_bytes:
        raise ValueError("unknown or over-budget download size")
    entry["status"] = "downloading"
    # local_dir keeps bytes here, not a second global-cache snapshot. Hub stores
    # incomplete files/etag metadata here and resumes an interrupted transfer.
    for name, item in entry["files"].items():
        local = Path(hf_hub_download(entry["repo"], filename=name,
                                    revision=entry["commit"], local_dir=path,
                                    etag_timeout=15))
        if item.get("size") is not None and local.stat().st_size != item["size"]:
            raise ValueError(f"size mismatch: {name}")
        checksum = sha256(local)
        if item.get("sha256") and checksum != item["sha256"]:
            raise ValueError(f"LFS hash mismatch: {name}")
        if item.get("git_blob") and not item.get("sha256"):
            blob = hashlib.sha1(b"blob " + str(local.stat().st_size).encode() + b"\0" + local.read_bytes()).hexdigest()
            if blob != item["git_blob"]:
                raise ValueError(f"git blob mismatch: {name}")
        item["download_sha256"] = checksum
    verify_local(entry)
    entry["status"] = "complete"
    entry.pop("error", None)


def load_local(path, *, context_length=1024, device="cpu"):
    """Never resolve an identifier through the network, execute code, or truncate."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    path = Path(path).resolve(strict=True)
    if not path.is_dir():
        raise ValueError("a local standard HF model directory is required")
    kwargs = {"local_files_only": True, "trust_remote_code": False}
    config = AutoConfig.from_pretrained(path, **kwargs)
    native = _native_context(config)
    if not 0 < context_length <= native:
        raise ValueError(f"requested context {context_length} exceeds native {native}")
    tokenizer = AutoTokenizer.from_pretrained(path, **kwargs)
    if tokenizer.eos_token_id is None:
        raise ValueError("EOS token required")
    # Weight initialization during loading must not change the caller's RNG.
    with torch.random.fork_rng(devices=[]):
        model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.float32, **kwargs).to(device).eval()
    return HFModelAdapter(model, tokenizer, torch, native,
                          context_limit=context_length, raw_completion=True)


def run_suite(args):
    from benchmarks.live_suite import LiveBenchmarkScheduler
    suite = json.loads(args.suite.read_text())
    active = [b for b in suite["benchmarks"] if b.get("enabled", True)]
    if not active or any(b["type"] not in ("reasoning_v2_pilot", "reasoning_v2")
                         for b in active):
        raise ValueError("only opt-in frozen reasoning suites may be run")
    if args.tier:
        for job in active:
            if args.tier not in ("fast", "standard", "full", "unseen"):
                raise ValueError("unsupported tier")
            bank = json.loads(Path(job["parameters"]["tasks"]).read_text())
            if args.tier not in bank.get("tier_ids", {}):
                raise ValueError("tier not present in frozen task bank; no regeneration")
            job["parameters"]["tier"] = args.tier
    horizon = max(int(b["parameters"].get("max_context", 1024)) for b in active)
    entry = None
    if args.model_path:
        path = args.model_path
    else:
        data = read_manifest(args.manifest)
        entry = next(e for e in data["models"] if e["id"] == args.model)
        if entry["status"] != "complete" or not entry.get("base"):
            raise ValueError("model is not a completed base checkpoint")
        path = verify_local(entry)
    adapter = load_local(path, context_length=horizon, device=args.device)
    args.output_root.mkdir(parents=True, exist_ok=True)
    resolved_suite = args.output_root / "resolved_suite.json"
    atomic_json(resolved_suite, suite)
    exposure = (entry or {}).get("training_exposure", {})
    tokens = exposure.get("actual_tokens")
    identity = {"local_path": str(Path(path).resolve()), "manifest_entry": entry,
                "config_sha256": sha256(Path(path) / "config.json"),
                "parameters_actual_loaded": sum(p.numel() for p in adapter.model.parameters()),
                "tokenizer_policy": "raw_completion_no_auto_bos_eos_no_chat_template",
                "tokenizer_policy_version": "hf_raw_completion_v1",
                "device": str(adapter.device), "dtype": str(next(adapter.model.parameters()).dtype)}
    atomic_json(args.output_root / "hf_model.json", identity)
    scheduler = LiveBenchmarkScheduler(suite, adapter.tokenizer, int(tokens or 0),
                                       suite_path=resolved_suite)
    scheduler.output_root = args.output_root
    scheduler.run_selected(adapter, step=int(exposure.get("optimizer_step") or 0),
                           supervised_tokens_total=float(tokens or 0),
                           provenance=exposure.get("confidence", "unknown_local_model_exposure"),
                           checkpoint_id=(entry or {}).get("commit", identity["config_sha256"]),
                           checkpoint_path=str(Path(path).resolve()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    resolve = sub.add_parser("resolve", help="verify live Hub metadata; no weight downloads")
    resolve.add_argument("--root", type=storage_root, default=ROOT)
    resolve.add_argument("--manifest", type=Path)
    resolve.add_argument("--model", action="append", choices=CATALOG)
    resolve.add_argument("--timeout", type=int, default=20)
    dl = sub.add_parser("download", help="resume explicitly selected pinned checkpoints")
    dl.add_argument("--root", type=storage_root, default=ROOT)
    dl.add_argument("--manifest", type=Path)
    dl.add_argument("--model", action="append", required=True)
    dl.add_argument("--max-gb", type=float, default=4.0, help="total selected bytes, decimal GB")
    verify = sub.add_parser("verify", help="offline file integrity check")
    verify.add_argument("--manifest", type=Path, required=True)
    run = sub.add_parser("run", help="offline scheduler, never downloads")
    run.add_argument("--manifest", type=Path)
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--model")
    source.add_argument("--model-path", type=Path)
    run.add_argument("--suite", type=Path, required=True)
    run.add_argument("--tier", choices=("fast", "standard", "full", "unseen"))
    run.add_argument("--output-root", type=Path, required=True)
    run.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    if args.command == "run":
        if args.model and not args.manifest:
            parser.error("--model requires --manifest")
        run_suite(args)
        return 0
    if args.command == "verify":
        for entry in read_manifest(args.manifest)["models"]:
            if entry["status"] == "complete":
                verify_local(entry)
                print(entry["id"], "verified")
        return 0
    root = storage_root(args.root)
    manifest = args.manifest or root / "reasoning_v2" / "manifest.json"
    if args.command == "resolve":
        old = read_manifest(manifest) if manifest.exists() else {"format": "reasoning_v2_base_hf_v1", "models": []}
        by_id = {e["id"]: e for e in old["models"]}
        errors = []
        hub = Hub(args.timeout)
        for key in args.model or CATALOG:
            try:
                for entry in discover(hub, key, root):
                    previous = by_id.get(entry["id"])
                    if previous and previous["commit"] == entry["commit"]:
                        entry.update({k: previous[k] for k in ("status", "files", "error") if k in previous})
                    by_id[entry["id"]] = entry
                    print(entry["id"], entry["commit"], flush=True)
            except Exception as exc:
                errors.append({"model": key, "error": f"{type(exc).__name__}: {exc}"})
                print(key, errors[-1]["error"], flush=True)
            old.update(models=list(by_id.values()), resolution_errors=errors)
            atomic_json(manifest, old)
        return int(bool(errors))
    data = read_manifest(manifest)
    chosen = [e for e in data["models"] if e["id"] in args.model]
    if {e["id"] for e in chosen} != set(args.model):
        parser.error("unknown checkpoint; resolve first and use exact manifest IDs")
    budget = int(args.max_gb * 1e9)
    sizes = [f.get("size") for e in chosen for f in e["files"].values()]
    if any(s is None for s in sizes) or sum(sizes) > budget:
        parser.error("total selected download exceeds budget or has unknown file sizes")
    failed = False
    for entry in chosen:
        entry["status"] = "downloading"
        atomic_json(manifest, data)
        try:
            download(entry, root, max_bytes=budget)
        except Exception as exc:
            entry.update(status="partial_or_failed", error=f"{type(exc).__name__}: {exc}")
            failed = True
        atomic_json(manifest, data)
        print(entry["id"], entry["status"], entry.get("error", ""), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
