#!/usr/bin/env python3
"""Compatibility entry point for ``research.rocm_model_b.probe_0107j_amd_fastpaths``."""
import sys

if __name__ == '__main__' and not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.rocm_model_b import probe_0107j_amd_fastpaths as _implementation

if __name__ == '__main__':
    _implementation.main()

sys.modules[__name__] = _implementation
