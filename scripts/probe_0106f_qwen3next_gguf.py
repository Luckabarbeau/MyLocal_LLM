#!/usr/bin/env python3
"""Compatibility entry point for ``research.qwen3next.probe_0106f_qwen3next_gguf``."""
import sys

if __name__ == '__main__' and not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.qwen3next import probe_0106f_qwen3next_gguf as _implementation

if __name__ == '__main__':
    try:
        raise SystemExit(_implementation.main())
    except (ValueError, RuntimeError, FileNotFoundError, IndexError, NotImplementedError) as exc:
        print(f'Qwen3Next GGUF probe: {exc}', file=sys.stderr)
        raise SystemExit(2)

sys.modules[__name__] = _implementation
