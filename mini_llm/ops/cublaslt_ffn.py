"""SM120 packed FFN backward plans for measured 2K–4K training buckets."""

import ctypes as ct
from contextlib import ExitStack
from functools import lru_cache

from mini_llm.backend import BACKEND_NAME, is_bfloat16_dtype, xp
from .cublas_fp16_gemm import _ALPHA_ONE, _BETA_ZERO, _CUBLAS_COMPUTE_32F, _CUDA_R_16BF


class _Heuristic(ct.Structure):
    # cublasLtMatmulHeuristicResult_t. Never persist opaque algorithms across versions.
    _fields_ = [('algo', ct.c_uint64 * 8), ('workspace', ct.c_size_t),
                ('state', ct.c_int), ('waves', ct.c_float), ('reserved', ct.c_int * 4)]


def _matches(lib, result):
    if result.state or result.workspace:
        return False
    # Measured on 5080 and 5070 Ti: algorithm 21, 64x64, 32x6, no split K.
    # Match public configuration attributes, not a position in the heuristic list.
    for attr, expected in ((0, 21), (1, 15), (6, 12), (2, 1)):
        value = ct.c_int()
        status = lib.cublasLtMatmulAlgoConfigGetAttribute(
            ct.byref(result.algo), attr, ct.byref(value), ct.c_size_t(4), None)
        if status or value.value != expected:
            return False
    return True


def _plan(lib, resources, handle, preference, wgrad, tokens):
    # Column-major views: dH.T = Wdown @ dy.T; dWgu.T += dGU.T @ x.
    desc = ct.c_void_p()
    if lib.cublasLtMatmulDescCreate(ct.byref(desc), _CUBLAS_COMPUTE_32F, 0):
        return None
    resources.callback(lib.cublasLtMatmulDescDestroy, desc)
    trans = ct.c_int(1)
    if lib.cublasLtMatmulDescSetAttribute(desc, 4 if wgrad else 3, ct.byref(trans), ct.c_size_t(4)):
        return None
    shapes = ((12288, tokens), (1024, tokens), (12288, 1024)) if wgrad else (
        (1024, 6144), (1024, tokens), (6144, tokens))
    layouts = []
    for i, (rows, columns) in enumerate(shapes):
        layout = ct.c_void_p()
        dtype = 0 if wgrad and i == 2 else _CUDA_R_16BF
        if lib.cublasLtMatrixLayoutCreate(ct.byref(layout), dtype, ct.c_uint64(rows),
                                         ct.c_uint64(columns), ct.c_int64(rows)):
            return None
        resources.callback(lib.cublasLtMatrixLayoutDestroy, layout)
        layouts.append(layout)
    a, b, c = layouts
    choices = (_Heuristic * 20)()
    count = ct.c_int()
    if lib.cublasLtMatmulAlgoGetHeuristic(handle, desc, a, b, c, c, preference,
                                         len(choices), choices, ct.byref(count)):
        return None
    choice = next((r for r in choices[:count.value] if _matches(lib, r)), None)
    if choice is None:
        return None
    beta = ct.byref(_ALPHA_ONE if wgrad else _BETA_ZERO)

    def submit(left, right, output):
        dest = ct.c_void_p(output.data.ptr)
        status = lib.cublasLtMatmul(
            handle, desc, ct.byref(_ALPHA_ONE), ct.c_void_p(left.data.ptr), a,
            ct.c_void_p(right.data.ptr), b, beta, dest, c, dest, c, ct.byref(choice.algo),
            None, ct.c_size_t(0), ct.c_void_p(xp.cuda.get_current_stream().ptr))
        if status:
            # Never retry an accumulating GEMM after a submission error.
            raise RuntimeError(f'cuBLASLt FFN backward failed: status={status}, wgrad={wgrad}')

    return submit


@lru_cache(maxsize=None)
def _plans(device_id, tokens):
    if xp.cuda.Device(device_id).compute_capability != '120':
        return None
    try:
        lib = ct.CDLL('libcublasLt.so.13')
    except OSError:
        return None
    lib.cublasLtGetVersion.restype = ct.c_size_t
    if lib.cublasLtGetVersion() != 130800:
        return None
    with ExitStack() as resources:
        handle, pref = ct.c_void_p(), ct.c_void_p()
        if lib.cublasLtCreate(ct.byref(handle)):
            return None
        resources.callback(lib.cublasLtDestroy, handle)
        if lib.cublasLtMatmulPreferenceCreate(ct.byref(pref)):
            return None
        resources.callback(lib.cublasLtMatmulPreferenceDestroy, pref)
        dh = _plan(lib, resources, handle, pref, False, tokens)
        dw = _plan(lib, resources, handle, pref, True, tokens)
        if dh is None or dw is None:
            return None
        # At most 17 descriptor pairs per device; no cached array pointers.
        import atexit
        atexit.register(resources.pop_all().close)
        return dh, dw


def backward_tile_device(x, dy, packed, down, grad):
    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip or x.ndim != 2:
        return None
    tokens, width = x.shape
    if (width != 1024 or not 2048 <= tokens <= 4096
            or dy.shape != x.shape or packed.shape != (tokens, 12288)
            or down.shape != (6144, 1024) or grad.shape != (1024, 12288)
            or grad.dtype != xp.float32 or not is_bfloat16_dtype(x.dtype)
            or not x.dtype == dy.dtype == packed.dtype == down.dtype):
        return None
    device = xp.cuda.runtime.getDevice()
    if any(not a.flags.c_contiguous or a.data.ptr % 256 or a.device.id != device
           for a in (x, dy, packed, down, grad)):
        return None
    return device


def backward_plans(x, dy, packed, down, grad):
    if x.ndim != 2 or x.shape[0] % 128:
        return None
    device = backward_tile_device(x, dy, packed, down, grad)
    return None if device is None else _plans(device, x.shape[0])
