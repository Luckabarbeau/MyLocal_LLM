#!/usr/bin/env python3
"""Compatibility entry point for ``research.native_engine.profile_native_qwen_decode``."""
import sys

if __name__ == '__main__' and not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.native_engine import profile_native_qwen_decode as _implementation

if __name__ == '__main__':
    _implementation.main()

sys.modules[__name__] = _implementation
