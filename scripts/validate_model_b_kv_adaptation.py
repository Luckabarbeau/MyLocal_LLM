"""Compatibility entry point for ``research.model_b_kv.validate_model_b_kv_adaptation``."""
import sys

if __name__ == '__main__' and not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.model_b_kv import validate_model_b_kv_adaptation as _implementation

if __name__ == '__main__':
    raise SystemExit(_implementation.main())

sys.modules[__name__] = _implementation
