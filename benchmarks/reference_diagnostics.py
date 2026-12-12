"""Compatibility entry point for ``mini_llm_eval.metrics.reference_diagnostics``."""
import sys

from mini_llm_eval.metrics import reference_diagnostics as _implementation

sys.modules[__name__] = _implementation
