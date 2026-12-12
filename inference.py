#!/usr/bin/env python3
"""Compatibility entry point for ``apps.inference``."""
import sys

from apps import inference as _implementation

if __name__ == '__main__':
    raise SystemExit(_implementation.main())

sys.modules[__name__] = _implementation
