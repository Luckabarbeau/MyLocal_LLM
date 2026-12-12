#!/usr/bin/env python3
"""Compatibility entry point for ``ops.preflight.rocm.probe_0107a_r9700``."""
import sys

if __name__ == '__main__' and not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ops.preflight.rocm import probe_0107a_r9700 as _implementation

if __name__ == "__main__":
    raise SystemExit(_implementation.main())

sys.modules[__name__] = _implementation
