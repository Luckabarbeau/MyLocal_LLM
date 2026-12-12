#!/usr/bin/env python3
"""Compatibility entry point for ``apps.benchmark.comparisons.evaluate_external_wikitext``."""
import sys

if __name__ == '__main__' and not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from apps.benchmark.comparisons import evaluate_external_wikitext as _implementation

if __name__ == '__main__':
    raise SystemExit(_implementation.main())

sys.modules[__name__] = _implementation
