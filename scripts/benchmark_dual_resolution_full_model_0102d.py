#!/usr/bin/env python3
"""Compatibility entry point for ``devtools.perf.model_b.benchmark_dual_resolution_full_model_0102d``."""
import sys

if __name__ == '__main__' and not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from devtools.perf.model_b import benchmark_dual_resolution_full_model_0102d as _implementation

if __name__ == '__main__':
    raise SystemExit(_implementation.main())

sys.modules[__name__] = _implementation
