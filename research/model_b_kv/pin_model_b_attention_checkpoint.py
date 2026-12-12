"""Copy an atomically published checkpoint from one directory generation (Linux)."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time


def sha256(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


@contextmanager
def pinned_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        yield Path(f'/proc/self/fd/{fd}'), fd
    finally:
        os.close(fd)


def snapshot(source, destination):
    source, destination = source.resolve(), destination.resolve()
    if destination.is_relative_to(source) or destination.exists():
        raise ValueError('Use a new destination outside the source checkpoint')
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            with tempfile.TemporaryDirectory(prefix='.checkpoint-', dir=destination.parent) as temporary:
                stage = Path(temporary) / 'snapshot'
                with pinned_directory(source) as (pinned, fd):
                    state_path = pinned / 'training_state.json'
                    marker = sha256(state_path)
                    state = json.loads(state_path.read_text())
                    files = sorted(p.relative_to(pinned).as_posix() for p in pinned.rglob('*') if p.is_file())
                    if not {'config.json', 'training_state.json', 'optimizer_state/scalars.json'} <= set(files):
                        raise ValueError('Expected a completed model and optimizer checkpoint')
                    if any((pinned / name).is_symlink() for name in files):
                        raise ValueError('Snapshot does not accept symlinked payload files')
                    # Reflink if possible, otherwise copy bytes. Never hard-link originals.
                    subprocess.run(['cp', '-a', '--reflink=auto', f'{pinned}/.', str(stage)],
                                   pass_fds=(fd,), check=True)
                    if marker != sha256(state_path):
                        raise RuntimeError('Source marker changed during copy')
                    if files != sorted(p.relative_to(stage).as_posix() for p in stage.rglob('*') if p.is_file()):
                        raise RuntimeError('Snapshot file inventory changed during copy')
                    hashes = {name: sha256(stage / name) for name in files}
                    for name, digest in hashes.items():
                        if digest != sha256(pinned / name):
                            raise RuntimeError(f'Snapshot copy differs: {name}')
                manifest = dict(source=str(source), step=state['step'], state_sha256=marker, files=hashes,
                                payload_sha256=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest())
                (stage / 'analysis_snapshot.json').write_text(json.dumps(manifest, indent=2) + '\n')
                for file in stage.rglob('*'):
                    if file.is_file():
                        file.chmod(0o444)
                # Payload is isolated and read-only; leave directories removable.
                stage.rename(destination)
                return manifest
        except (FileNotFoundError, subprocess.CalledProcessError):
            if attempt == 3:
                raise
            time.sleep(.25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    result = snapshot(args.source, args.destination)
    print(f"Pinned step {result['step']} at {args.destination}; payload sha256 {result['payload_sha256']}")


if __name__ == '__main__':
    main()
