"""Compatibility entry point for ``devtools.perf.benchmark_full_history_head_0100``."""
import sys

if __name__ == '__main__' and not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from devtools.perf import benchmark_full_history_head_0100 as _implementation

if __name__ == "__main__":
    _implementation.main()

sys.modules[__name__] = _implementation
