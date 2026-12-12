"""Compatibility entry point for ``research.probability_fusion.prepare_probability_fusion_windows_0082b``."""
import sys

if __name__ == '__main__' and not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.probability_fusion import prepare_probability_fusion_windows_0082b as _implementation

if __name__ == "__main__":
    _implementation.main()

sys.modules[__name__] = _implementation
