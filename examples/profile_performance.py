"""Compatibility entry point for ``devtools.perf.profile_performance``."""
import sys

if __name__ == '__main__' and not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from devtools.perf import profile_performance as _implementation

if __name__ == "__main__":
    import sys
    sys.exit(_implementation.main())

sys.modules[__name__] = _implementation
