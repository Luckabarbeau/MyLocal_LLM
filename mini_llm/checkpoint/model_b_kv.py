"""Offline, one-way Model B GQA checkpoint migration. Requires no GPU."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np


MANIFEST = "model_b_kv_migration.json"


def token_kv_names(layers):
    return tuple(f"blocks.{layer}.attention.W{kind}"
                 for layer in range(layers) for kind in ("k", "v"))


def expand_projection(array, head_dim, *, groups=4, descendants=4):
    """Repeat contiguous output-head slices, not individual columns."""
    if array.ndim != 2 or array.shape[1] != groups * head_dim:
        raise ValueError(f"Invalid KV projection shape: {array.shape}")
    return np.repeat(array.reshape(array.shape[0], groups, head_dim),
                     descendants, axis=1).reshape(array.shape[0], -1)


def _index(directory):
    entries = sorted(directory.rglob("*"))
    if any(p.is_symlink() or not (p.is_file() or p.is_dir()) for p in entries):
        raise ValueError("Migration requires a self-contained checkpoint without symlinks")
    return {p.relative_to(directory).as_posix(): p for p in entries if p.is_file()}


def _fingerprint(files):
    digests = {}
    for name, path in sorted(files.items()):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        digests[name] = digest.hexdigest()
    payload = json.dumps(digests, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest(), digests


def migrate(source, destination, *, optimizer_state):
    if optimizer_state not in {"duplicate", "reset"}:
        raise ValueError("Choose duplicate or reset optimizer state")
    source = Path(source).resolve(strict=True)
    destination = Path(destination).absolute()
    if destination.is_symlink():
        raise FileExistsError(destination)
    destination = destination.resolve()
    if not source.is_dir() or source == destination or source in destination.parents:
        raise ValueError("Use a new checkpoint directory outside the source")
    if destination.exists() or destination.with_name(destination.name + ".previous").exists():
        raise FileExistsError(destination)
    files = _index(source)
    if MANIFEST in files:
        raise ValueError("Checkpoint already contains a KV migration manifest")

    def read(name):
        return json.loads(files[name].read_text())

    config = read("config.json")
    dual = config["dual_resolution"]
    if (config["n_q_heads"], config["n_kv_heads"]) != (16, 4) or not (
        dual["enabled"] and dual["compression_mode"] == "matrix_pool"
        and dual["sparse_retrieval_stride"] == 16 and dual["sparse_retrieval_head"] == 1
    ):
        raise ValueError("Expected a four-KV native sparse matrix-pool Model B checkpoint")
    training = read("training_state.json")
    opt_step = int(read("optimizer_state/scalars.json")["step"])
    trainer_step = int(training["step"])
    kind = training["optimizer_kind"]
    if kind not in {"hybrid-muon", "adamw"}:
        raise ValueError(f"Unsupported optimizer: {kind}")
    names = set(token_kv_names(config["n_layers"]))
    model_names = {p.stem for name, p in files.items() if p.parent == source / "model_params" and p.suffix == ".npy"}
    expected = {"master_weights": model_names, "m": model_names, "v": model_names}
    if kind == "hybrid-muon":
        muon_names = set(training["muon_hyperparameters"]["group_names"])
        if not names <= muon_names <= model_names:
            raise ValueError("Saved Muon assignment does not include all token K/V matrices")
        expected.update(muon_m=muon_names, m=model_names - muon_names, v=model_names - muon_names)
    for component, required in expected.items():
        root = source / "optimizer_state" / component
        found = {p.stem for p in files.values() if p.parent == root and p.suffix == ".npy"}
        if found != required:
            raise ValueError(f"Incomplete or unexpected optimizer tensors in {component}")
    if not names <= model_names:
        raise ValueError("Missing token K/V weights")

    operations = {f"model_params/{name}.npy": "duplicate" for name in names}
    for component, required in expected.items():
        for name in names & required:
            operations[f"optimizer_state/{component}/{name}.npy"] = (
                "duplicate" if component == "master_weights" else optimizer_state
            )
    for name, path in files.items():
        if name.startswith("optimizer_state/") and path.stem in names and name not in operations:
            raise ValueError(f"Unknown KV optimizer tensor: {name}")

    source_fingerprint, source_hashes = _fingerprint(files)
    config["n_kv_heads"] = 16
    if "training_options" in training:
        training["training_options"]["model"] = "model-b"
    if kind == "adamw" and optimizer_state == "reset":
        birth_steps = training.setdefault("optimizer_parameter_birth_steps", {})
        birth_steps.update({name: opt_step for name in sorted(names)})

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}.pending-", dir=destination.parent) as tmp:
        stage = Path(tmp) / "snapshot"
        stage.mkdir()
        for path in source.rglob("*"):
            if path.is_dir():
                (stage / path.relative_to(source)).mkdir(parents=True, exist_ok=True)
        for name, path in files.items():
            shutil.copy2(path, stage / name)
        # Detect changes while reading a checkpoint being published, before transforming anything.
        _, staged_hashes = _fingerprint(_index(stage))
        if staged_hashes != source_hashes:
            raise ValueError("Source changed during copy; use a stable checkpoint snapshot")
        width, head_dim = config["d_model"], config["d_head"]
        tensors = []
        for name, operation in sorted(operations.items()):
            path = stage / name
            array = np.load(path, allow_pickle=False)
            if array.shape != (width, 4 * head_dim):
                raise ValueError(f"Invalid shape for {name}: {array.shape}")
            expanded = (expand_projection(array, head_dim) if operation == "duplicate"
                        else np.zeros((width, 16 * head_dim), dtype=array.dtype))
            np.save(path, expanded, allow_pickle=False)
            tensors.append(dict(path=name, operation=operation, dtype=str(array.dtype),
                                old_shape=list(array.shape), new_shape=list(expanded.shape)))
        for name, value in (("config.json", config), ("training_state.json", training)):
            (stage / name).write_text(json.dumps(value, indent=2) + "\n")
        new_fingerprint, _ = _fingerprint(_index(stage))
        manifest = dict(version=1, source=str(source), source_sha256=source_fingerprint,
                        destination_sha256=new_fingerprint, head_mapping=[i // 4 for i in range(16)],
                        fingerprint_format="sha256 of sorted compact JSON map of relative paths to SHA-256; manifest excluded",
                        optimizer_kind=kind, optimizer_state=optimizer_state,
                        trainer_step=trainer_step, optimizer_step=opt_step, config=config, tensors=tensors)
        (stage / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
        # Reserve the destination without touching any existing checkpoint.
        destination.mkdir()
        os.replace(stage, destination)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("destination")
    parser.add_argument("--optimizer-state", choices=("duplicate", "reset"), required=True)
    args = parser.parse_args()
    manifest = migrate(args.source, args.destination, optimizer_state=args.optimizer_state)
    print(f"Migrated {len(manifest['tensors'])} tensors to {args.destination} ({args.optimizer_state}); "
          f"trainer step {manifest['trainer_step']}, optimizer step {manifest['optimizer_step']}; "
          f"SHA-256 {manifest['destination_sha256']}")


if __name__ == "__main__":
    main()
