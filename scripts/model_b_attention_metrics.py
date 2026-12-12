"""Compatibility entry point for ``research.model_b_kv.model_b_attention_metrics``."""
import sys

from research.model_b_kv import model_b_attention_metrics as _implementation

sys.modules[__name__] = _implementation
