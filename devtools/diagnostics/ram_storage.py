"""Optional Linux tmpfs handoff for inference only, never a resume checkpoint."""
import hashlib
import io
import json
import zipfile

from pathlib import Path
import shutil
import stat
import tempfile
import time


SHM = Path('/dev/shm')



def capacity():
    if not any(line.split()[1:3] == [str(SHM), 'tmpfs'] for line in Path('/proc/mounts').read_text().splitlines()):
        raise RuntimeError('/dev/shm must be a tmpfs mount')
    available = next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines()
                     if line.startswith('MemAvailable:'))
    return min(shutil.disk_usage(SHM).free, available)


def inventory(source):
    params = source / 'model_params'
    weights = sorted(params.glob('*.npy'))
    files = weights + [source / 'config.json', source / 'tokenizer.json']
    auxiliary = source / 'optimizer_state' / 'auxiliary.npz'
    if auxiliary.parent.is_symlink():
        raise ValueError('Expected a native optimizer directory, not a symlink')
    if auxiliary.exists():
        files.append(auxiliary)
    state_path = source / 'training_state.json'
    if not weights or params.is_symlink() or any(not stat.S_ISREG(p.lstat().st_mode) for p in files + [state_path]):
        raise ValueError('Expected regular native weights, config, tokenizer and state files')
    return {p: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
            for p in files + [state_path] for s in [p.lstat()]}


def provenance(root):
    if not root.is_relative_to(SHM):
        return {}
    marker = root / 'ram_snapshot.json'
    if not marker.is_file():
        return {}
    return json.loads(marker.read_text())


def published_path(root):
    return Path(provenance(root).get('source', root))


def prepare(source, request, original):
    name = original.name
    before = inventory(source)
    state_path = source / 'training_state.json'
    files = [p for p in before if p != state_path]
    state_bytes = state_path.read_bytes()
    state = json.loads(state_bytes)
    meta = dict(source=str(original), state_sha256=hashlib.sha256(state_bytes).hexdigest(), inference_only=True)
    summary = {k: state[k] for k in ('step', 'supervised_tokens_total', 'progressive_active_layers') if k in state}
    jepa = state.get('jepa') or {}
    if jepa.get('enabled'):
        summary['jepa'] = dict(enabled=True, config={'semantic_head': jepa.get('config', {}).get('semantic_head')})
    if not isinstance(state.get('step'), int):
        raise ValueError('Missing checkpoint step')
    size = sum(p.stat().st_size for p in files)
    if size + (1 << 30) > capacity():
        raise MemoryError(f'Need {size / 2**30:.2f} GiB plus 1 GiB reserve in available RAM and /dev/shm')
    temp = tempfile.TemporaryDirectory(dir=request, prefix='mini-llm-stage-')
    try:
        stage = Path(temp.name) / name
        (stage / 'model_params').mkdir(parents=True)
        for src in files:
            dst = stage / src.relative_to(source)
            if src.name == 'auxiliary.npz':
                if not jepa.get('enabled'):
                    continue
                # The published archive also contains optimizer tensors. Never expose those to workers.
                payload = src.read_bytes()
                meta['auxiliary_sha256'] = hashlib.sha256(payload).hexdigest()
                dst.parent.mkdir()
                with zipfile.ZipFile(io.BytesIO(payload)) as origin, zipfile.ZipFile(dst, 'w') as target:
                    for entry in origin.infolist():
                        if entry.filename.startswith('weight.') and entry.filename.endswith('.npy'):
                            with origin.open(entry) as input_file, target.open(entry, 'w') as output_file:
                                shutil.copyfileobj(input_file, output_file)
                del payload
                dst.parent.chmod(0o500)
            else:
                shutil.copyfile(src, dst)
            dst.chmod(0o400)
        meta.update(bytes=sum(p.stat().st_size for p in stage.rglob('*') if p.is_file()), created=time.time())
        for filename, data in [('training_state.json', summary), ('ram_snapshot.json', meta)]:
            target = stage / filename
            target.write_text(json.dumps(data))
            target.chmod(0o400)
        if before != inventory(source):
            raise RuntimeError('Checkpoint files changed during capture; retry the RAM snapshot')
        (stage / 'model_params').chmod(0o500)
        # Moving between parents requires write permission to update '..'.
        stage.chmod(0o700)
        return temp, stage, request / name
    except BaseException:
        temp.cleanup()
        raise



def finish(pending, committed):
    temp, stage, target = pending
    try:
        if committed:
            stage.rename(target)
            target.chmod(0o500)

    finally:
        temp.cleanup()
