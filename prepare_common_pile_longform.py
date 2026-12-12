#!/usr/bin/env python3
"""Compatibility entry point for ``apps.data.prepare_common_pile_longform``."""
import sys

from apps.data import prepare_common_pile_longform as _implementation

if __name__ == "__main__":
    _implementation.main()

sys.modules[__name__] = _implementation
