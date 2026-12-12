#!/usr/bin/env python3
"""Compatibility entry point for ``ops.preflight.data.preflight_stream_registry``."""
import sys

from ops.preflight.data import preflight_stream_registry as _implementation

if __name__ == '__main__':
    raise SystemExit(_implementation.main())

sys.modules[__name__] = _implementation
