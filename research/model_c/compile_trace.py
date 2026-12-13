"""Opt-in, process-local compiler tracing for the mixed-length benchmark."""

from collections import Counter
from functools import wraps
import json
import os
from pathlib import Path
from time import monotonic


def install():
    """Called from a temporary sitecustomize in the owner and peer only."""
    from cupy.cuda import compiler
    from triton import knobs

    directory = Path(os.environ['MODEL_C_COMPILE_TRACE_DIR'])
    role = os.environ.get('MODEL_C_COMPILE_TRACE_ROLE', 'owner')
    log = (directory / f'{role}-{os.getpid()}.jsonl').open('a', buffering=1)

    def record(kind, name, duration=0.0, **extra):
        log.write(json.dumps(dict(role=role, kind=kind, name=name, end=monotonic(),
                                  seconds=duration, **extra)) + '\n')

    previous = knobs.compilation.listener

    def listener(**event):
        src = event['src']
        cache_hit = event['cache_hit']
        record('triton_cache' if cache_hit else 'triton_compile', src.name,
               event['times'].total * 1e-6,
               key=event['metadata'].get('hash'),
               shape_constants=repr(getattr(src, 'constants', {}))[:500])
        if previous is not None:
            previous(**event)

    knobs.compilation.listener = listener
    original = compiler._compile_using_nvrtc_no_warning

    @wraps(original)
    def nvrtc(*args, **kwargs):
        start = monotonic()
        try:
            return original(*args, **kwargs)
        finally:
            filename = kwargs.get('filename', args[3] if len(args) > 3 else 'kern.cu')
            record('nvrtc_compile', filename, monotonic() - start)

    compiler._compile_using_nvrtc_no_warning = nvrtc
    record('ready', 'triton,nvrtc')


def summarize(directory, windows, roles=('owner', 'peer')):
    """Return observed compile records by trainer interval, without subtracting overlap."""
    records = []
    for path in Path(directory).glob('*.jsonl'):
        with path.open() as f:
            for line in f:
                records.append(json.loads(line))
    ready = {event['role'] for event in records if event['kind'] == 'ready'}
    phases = []
    for end, seconds in windows:
        # Lines are timestamped by the pipe reader; permit brief scheduling lag.
        begin = end - seconds - 0.1
        per_role = {}
        for role in roles:
            relevant = [e for e in records if e['role'] == role and begin <= e['end'] <= end + 0.1]
            builds = [e for e in relevant if e['kind'] in {'triton_compile', 'nvrtc_compile'}]
            per_role[role] = dict(builds=len(builds), seconds=sum(e['seconds'] for e in builds),
                                  cache_hits=sum(e['kind'] == 'triton_cache' for e in relevant),
                                  common=Counter(e['name'] for e in builds).most_common(4))
        phases.append(per_role)
    return ready, phases
