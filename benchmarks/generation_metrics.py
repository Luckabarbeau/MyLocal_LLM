"""Compatibility import for the generation repetition metrics."""
import sys

from mini_llm_eval.metrics import generation_metrics as _implementation

sys.modules[__name__] = _implementation
