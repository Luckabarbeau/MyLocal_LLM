"""Lab-only snapshot of one published native checkpoint generation."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys

from . import ram_storage as ram



@contextmanager
def published(source):
    # Never resolve this handle back to a name: a save can rotate that name.
    fd = os.open(source, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        yield Path(f'/proc/self/fd/{fd}')
    finally:
        os.close(fd)


def capture(source, folder):
    source = source.resolve()
    if not source.name or source.name.endswith('.previous') or '.pending-' in source.name:
        raise ValueError('Select the main checkpoint directory, not a recovery or staging directory')
    pending = None
    try:
        with published(source) as root:
            pending = ram.prepare(root, folder, source.name)
    except BaseException:
        if pending:
            ram.finish(pending, False)
        raise
    ram.finish(pending, True)


if __name__ == '__main__':
    capture(Path(sys.argv[1]), Path(sys.argv[2]))
