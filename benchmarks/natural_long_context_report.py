"""Compatibility entry point for ``mini_llm_eval.reporting.natural_long_context_report``."""
import sys

if __name__ == '__main__' and not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mini_llm_eval.reporting import natural_long_context_report as _implementation

if __name__ == '__main__':
    raise SystemExit(_implementation.main())

sys.modules[__name__] = _implementation
