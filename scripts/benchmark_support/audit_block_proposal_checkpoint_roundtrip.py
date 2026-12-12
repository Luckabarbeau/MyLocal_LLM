#!/usr/bin/env python3
"""Compatibility entry point for ``research.block_proposal.validation.audit_block_proposal_checkpoint_roundtrip``."""
import sys

if __name__ == '__main__' and not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.block_proposal.validation import audit_block_proposal_checkpoint_roundtrip as _implementation

if __name__ == '__main__':
    raise SystemExit(_implementation.main())

sys.modules[__name__] = _implementation
