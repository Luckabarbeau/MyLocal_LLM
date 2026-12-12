"""Compatibility entry point for ``devtools.perf.benchmark_0106d_heterogeneous_moe``."""
import sys

if __name__ == '__main__' and not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from devtools.perf import benchmark_0106d_heterogeneous_moe as _implementation

if __name__ == '__main__':
    raise SystemExit(_implementation.main())

sys.modules[__name__] = _implementation
