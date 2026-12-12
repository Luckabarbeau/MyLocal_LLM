#!/usr/bin/env python3
"""Compatibility entry point for ``devtools.perf.benchmark_0088a_custom_attention``."""
import sys

if __name__ == '__main__' and not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from devtools.perf import benchmark_0088a_custom_attention as _implementation

if __name__ == '__main__':
    raise SystemExit(_implementation.main())

sys.modules[__name__] = _implementation
