#!/usr/bin/env python3
"""Compatibility entry point for ``research.probability_fusion.validation.evaluate_probability_fusion_checkpoint_0082s``."""
import sys

if __name__ == '__main__' and not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.probability_fusion.validation import evaluate_probability_fusion_checkpoint_0082s as _implementation

if __name__ == '__main__':
    raise SystemExit(_implementation.main())

sys.modules[__name__] = _implementation
