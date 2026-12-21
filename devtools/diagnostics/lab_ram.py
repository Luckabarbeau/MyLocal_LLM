"""Lab-only snapshot of one published native checkpoint generation."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import time

from . import ram_storage as ram



@contextmanager
def published(source):
    # Never resolve this handle back to a name: a save can rotate that name.
    # Directory publication may briefly leave the public name absent.
    for attempt in range(6):
        try:
            fd = os.open(source, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            break
        except FileNotFoundError:
            if attempt == 5:
                raise
            time.sleep(.1)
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
        for attempt in range(2):
            with published(source) as root:
                try:
                    pending = ram.prepare(root, folder, source)
                    break
                except (FileNotFoundError, ValueError, RuntimeError):
                    # An open directory pins its inode, not the files a later save retires.
                    # Only retry a replacement generation, never a torn in-place update.
                    if attempt or (source.exists() and root.samefile(source)):
                        raise
    except BaseException:
        if pending:
            ram.finish(pending, False)
        raise
    ram.finish(pending, True)


if __name__ == '__main__':
    capture(Path(sys.argv[1]), Path(sys.argv[2]))
