"""Compatibility entry point for ``apps.data.benchmark_datasets.prepare_natural_long_context_v2``."""
import sys

if __name__ == '__main__' and not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apps.data.benchmark_datasets import prepare_natural_long_context_v2 as _implementation

if __name__ == '__main__':
    raise SystemExit(_implementation.main())

sys.modules[__name__] = _implementation
