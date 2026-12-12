#!/usr/bin/env python3
"""Compatibility entry point for ``research.natural_long_context.audit_natural_long_context_v2``."""
import sys

if __name__ == '__main__' and not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.natural_long_context import audit_natural_long_context_v2 as _implementation

if __name__ == '__main__':
    raise SystemExit(_implementation.main())

sys.modules[__name__] = _implementation
