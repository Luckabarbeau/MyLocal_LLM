#!/usr/bin/env python3
"""Compatibility entry point for ``apps.data.validate_source_sampling``."""
import sys

if __name__ == '__main__' and not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apps.data import validate_source_sampling as _implementation

if __name__ == "__main__":
    _implementation.main()

sys.modules[__name__] = _implementation
