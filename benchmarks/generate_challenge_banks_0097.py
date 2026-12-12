"""Compatibility entry point for ``research.challenge_banks_0097.generate_challenge_banks_0097``."""
import sys

if __name__ == '__main__' and not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.challenge_banks_0097 import generate_challenge_banks_0097 as _implementation

if __name__ == '__main__':
    raise SystemExit(_implementation.main())

sys.modules[__name__] = _implementation
