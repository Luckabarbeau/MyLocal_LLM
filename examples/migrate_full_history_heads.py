"""Compatibility entry point for ``ops.checkpoints.migrate_full_history_heads``."""
import sys

if __name__ == '__main__' and not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ops.checkpoints import migrate_full_history_heads as _implementation

if __name__ == "__main__":
    _implementation.main()

sys.modules[__name__] = _implementation
