#!/usr/bin/env python3
"""Compatibility entry point for ``apps.data.prepare_ensemble_mixture``."""
import sys

from apps.data import prepare_ensemble_mixture as _implementation

if __name__ == "__main__":
    _implementation.main()

sys.modules[__name__] = _implementation
