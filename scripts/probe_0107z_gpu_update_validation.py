"""Compatibility entry point for ``research.rocm_model_b.probe_0107z_gpu_update_validation``."""
import sys

if __name__ == '__main__' and not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from runpy import run_module
    run_module('research.rocm_model_b.probe_0107z_gpu_update_validation', run_name='__main__', alter_sys=True)
else:
    from research.rocm_model_b import probe_0107z_gpu_update_validation as _implementation
    sys.modules[__name__] = _implementation
