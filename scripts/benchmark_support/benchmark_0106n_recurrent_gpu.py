"""Compatibility entry point for ``devtools.perf.benchmark_0106n_recurrent_gpu``."""
import sys

if __name__ == '__main__' and not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from devtools.perf import benchmark_0106n_recurrent_gpu as _implementation

if __name__ == '__main__':
    raise SystemExit(_implementation.main())

sys.modules[__name__] = _implementation
