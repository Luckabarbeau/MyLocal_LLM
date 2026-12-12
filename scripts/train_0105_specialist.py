#!/usr/bin/env python3
"""Compatibility entry point for ``apps.experimental.specialist.train_0105_specialist``."""
import sys

if __name__ == '__main__' and not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apps.experimental.specialist import train_0105_specialist as _implementation

if __name__ == '__main__':
    raise SystemExit(_implementation.main())

sys.modules[__name__] = _implementation
