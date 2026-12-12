#!/usr/bin/env python3
"""Compatibility entry point for ``devtools.reference.reference_fused_attention_oracle``."""
import sys

if __name__ == '__main__' and not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from devtools.reference import reference_fused_attention_oracle as _implementation

if __name__ == '__main__':
    raise SystemExit(_implementation._self_test())

sys.modules[__name__] = _implementation
