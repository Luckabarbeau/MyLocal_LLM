#!/usr/bin/env python3
"""Compatibility entry point for ``research.native_engine.build_native_decode_diagnostic``."""
import sys

if __name__ == '__main__' and not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.native_engine import build_native_decode_diagnostic as _implementation

if __name__ == '__main__':
    _implementation.main()

sys.modules[__name__] = _implementation
