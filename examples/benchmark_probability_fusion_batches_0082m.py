"""Compatibility entry point for ``research.probability_fusion.benchmark_probability_fusion_batches_0082m``."""
import sys

if __name__ == '__main__' and not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.probability_fusion import benchmark_probability_fusion_batches_0082m as _implementation

if __name__ == '__main__':
    _implementation.main()

sys.modules[__name__] = _implementation
