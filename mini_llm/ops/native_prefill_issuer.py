"""Lazy host-only C++ issuer bridge; ctypes.CDLL calls release the GIL.

All addresses are borrowed from a prepared NativePrefillPipeline. The pipeline
must stop/join, fence its compute/copy streams, then close this handle before
releasing any weights, sources, pinned arrays, rings, or CUDA events. No CUDA
runtime/toolkit headers, GGML service, engine code, or GPU kernels are compiled.
"""
import ctypes as C
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import threading
import uuid


class _Blob(C.Structure):
    _fields_ = [('host', C.c_uint64 * 3), ('sizes', C.c_uint64 * 3),
                ('direct', C.c_uint64), ('layer', C.c_uint32), ('expert', C.c_uint32)]


class _Layer(C.Structure):
    _fields_ = [('counts', C.c_uint64), ('event', C.c_uint64),
                ('experts', C.c_uint32), ('reserved', C.c_uint32)]


class _Config(C.Structure):
    _fields_ = [(name, C.c_uint64) for name in
        ('entries', 'layers', 'nentries', 'nlayers', 'host', 'device', 'stride',
         'stream', 'copied', 'used', 'dma', 'queue')] + [(name, C.c_uint32) for name in
        ('capacity', 'host_depth', 'workers', 'queue_depth', 'routed', 'selective',
         'wave_fences', 'reserved')]


class _Execution(C.Structure):
    _fields_ = [(name, C.c_uint64) for name in
        ('gu', 'down', 'ptrs', 'gu_row', 'd_row', 'scratch', 'xa', 'src', 'H', 'Dm',
         'grouped_weights', 'output', 'sequences', 'stream', 'routes')] + [(name, C.c_uint32) for name in
        ('experts', 'persistent', 'gu_columns', 'down_columns', 'gu_smem', 'down_smem',
         'layer', 'reserved')]


class _Result(C.Structure):
    _fields_ = [(name, C.c_uint64) for name in ('batches', 'issued', 'consumed')]


class LayerSubmission:
    """Chunk-owned descriptor; retain the plan, modules and sequence array to fence."""
    def __init__(self, plan, sequences, stream, layer):
        self.plan = plan
        self.sequences = (C.c_int64 * len(sequences))(
            *(-1 if seq is None else seq for seq in sequences))
        gu, down = plan.kernels
        self.descriptor = _Execution(gu[0].kernel.ptr, down[0].kernel.ptr,
            plan.ptrs.data.ptr, plan.gu_row, plan.d_row, plan.grouped.scratch.data.ptr,
            plan.xa.data.ptr, plan.grouped.src.data.ptr, plan.H.data.ptr,
            0 if plan.Dm is None else plan.Dm.data.ptr,
            0 if plan.grouped_weights is None else plan.grouped_weights.data.ptr,
            0 if plan.output is None else plan.output.data.ptr,
            C.addressof(self.sequences), stream, plan.total_routes, plan.total_experts,
            plan.persistent, gu[2], down[2], gu[1], down[1], layer, 0)


_COUNTERS = ('weight_bytes_streamed', 'experts_streamed', 'direct_dma_bytes', 'direct_dma_copies',
    'bounce_dma_bytes', 'bounce_dma_copies', 'host_copy_bytes', 'host_copies',
    'skipped_bytes', 'skipped_copies', 'native_host_copy_ns', 'native_issue_ns',
    'native_wait_issued_ns', 'native_route_wait_ns', 'native_copied_records', 'native_used_records',
    'native_used_slots', 'native_wave_records', 'native_used_waits',
    'native_used_waits_deduplicated', 'native_wave_fence_reuses')
_PROGRESS = ('issued', 'consumed', 'next_job', 'live_threads')


class _Stats(C.Structure):
    _fields_ = [(name, C.c_uint64) for name in _COUNTERS + _PROGRESS]


_LOCK = threading.Lock()
_LIB = None


def _load():
    global _LIB
    with _LOCK:
        if _LIB is not None:
            return _LIB
        if sys.platform != 'linux':
            raise RuntimeError('native prefill issuer currently requires Linux CUDA')
        source = Path(__file__).with_suffix('.cpp')
        compiler = os.environ.get('CXX') or shutil.which('g++') or shutil.which('clang++')
        if not compiler:
            raise RuntimeError('native prefill issuer needs g++ or clang++; set CXX')
        flags = ['-O3', '-std=c++17', '-shared', '-fPIC', '-pthread']
        digest = hashlib.sha256(source.read_bytes() + repr(
            (compiler, flags, platform.machine(), sys.platform)).encode()).hexdigest()[:20]
        cache = Path(os.environ.get('MINI_LLM_NATIVE_BUILD_DIR',
                                   str(Path.home() / '.cache/mylocal_llm/native')))
        cache.mkdir(parents=True, exist_ok=True)
        library = cache / f'native_prefill_issuer_{digest}.so'
        if not library.exists():
            temporary = library.with_name(library.name + '.' + uuid.uuid4().hex + '.tmp.so')
            try:
                try:
                    result = subprocess.run([compiler, *flags, str(source), '-ldl', '-o', str(temporary)],
                        capture_output=True, text=True, timeout=60)
                except (OSError, subprocess.TimeoutExpired) as exc:
                    raise RuntimeError('native prefill issuer compiler failed or exceeded 60s') from exc
                if result.returncode:
                    raise RuntimeError('native prefill issuer build failed: ' + result.stderr[-2500:])
                os.replace(temporary, library)
            finally:
                temporary.unlink(missing_ok=True)
        lib = C.CDLL(str(library))
        signatures = {
            'npi_abi': ([], C.c_int),
            'npi_create': ([C.POINTER(_Config), C.c_char_p, C.c_size_t], C.c_void_p),
            'npi_publish': ([C.c_void_p, C.c_uint64], C.c_int),
            'npi_wait': ([C.c_void_p, C.c_uint64, C.c_uint64, C.POINTER(C.c_uint64)], C.c_int),
            'npi_consume': ([C.c_void_p, C.c_uint64, C.c_uint64], C.c_int),
            'npi_run_layer': ([C.c_void_p, C.POINTER(_Execution), C.POINTER(_Result)], C.c_int),
            'npi_fail': ([C.c_void_p, C.c_char_p], None),
            'npi_error': ([C.c_void_p, C.c_char_p, C.c_size_t], C.c_int),
            'npi_stats': ([C.c_void_p, C.POINTER(_Stats)], None),
            'npi_stop_join': ([C.c_void_p], None),
            'npi_destroy': ([C.c_void_p], None),
        }
        for name, (args, result) in signatures.items():
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = args, result
        if lib.npi_abi() != 3:
            raise RuntimeError('native prefill issuer ABI mismatch')
        _LIB = lib
        return lib


class NativePrefillIssuer:
    """One native plan per chunk; errors are sticky until retirement.

    No Python callback is invoked by either native worker path. Statistics are
    snapshots (nanosecond host timings, not CUDA kernel timings); the pipeline
    merges the final native counters once, after joining threads.
    native_used_records counts actual release event records; native_used_slots
    counts retired entries (including skips). native_used_waits and
    native_used_waits_deduplicated count copy-stream slot-reuse waits performed
    and elided. native_wave_fence_reuses counts pool event re-recordings, whose
    distinct generations must never be confused by wait deduplication.
    """
    def __init__(self, pipeline):
        self._lib = _load()
        self._handle = None
        self._owner = pipeline
        cached = pipeline._metadata_cache if pipeline.metadata_cache else None
        entries = None if cached is None else cached['entries']
        if entries is None:
            entries = (_Blob * len(pipeline._seq))()
            for idx, weights in enumerate(pipeline._seq):
                blob = entries[idx]
                blob.host[:] = [w.data.ctypes.data for w in weights]
                blob.sizes[:] = [w.data.nbytes for w in weights]
                blob.direct = pipeline._direct[idx]
                blob.layer, blob.expert = pipeline._seq_routes[idx]
        else:
            pipeline.counters['metadata_blob_cache_hits'] += 1
        self._entries = entries
        self._layers = (_Layer * len(pipeline._layers))()
        for i, layer in enumerate(pipeline._layers):
            self._layers[i] = _Layer(
                0 if layer.counts is None else layer.counts.ctypes.data,
                0 if layer.counts_event is None else layer.counts_event.ptr,
                layer.experts.n_experts, 0)
        self._events = [(C.c_uint64 * len(events))(*(event.ptr for event in events))
            for events in (pipeline._copied, pipeline._used, pipeline._dma, pipeline._queue_done)]
        config = _Config(C.addressof(self._entries), C.addressof(self._layers),
            len(self._entries), len(self._layers), pipeline._host.ctypes.data,
            pipeline._device.data.ptr, pipeline.slot_bytes, pipeline._copy.ptr,
            *(C.addressof(events) for events in self._events),
            pipeline.capacity, pipeline.host_depth, pipeline.workers, pipeline.routed_stream_depth,
            pipeline.routed_stream, pipeline.selective_unpinned, pipeline.wave_fences, 0)
        error = C.create_string_buffer(2048)
        self._handle = self._lib.npi_create(C.byref(config), error, len(error))
        if not self._handle:
            self._owner = None
            raise RuntimeError('native prefill issuer creation failed: ' + error.value.decode(errors='replace'))
        if cached is not None:
            cached['entries'] = entries

    @property
    def _plan(self):
        if self._handle is None:
            raise RuntimeError('native prefill issuer is closed')
        return self._handle

    def check(self):
        error = C.create_string_buffer(2048)
        if self._lib.npi_error(self._plan, error, len(error)):
            raise RuntimeError('native prefill issuer: ' + error.value.decode(errors='replace'))

    def _result(self, code):
        if code:
            self.check()
            raise RuntimeError('native prefill issuer API failed without an error detail')

    def publish(self, layer):
        self._result(self._lib.npi_publish(self._plan, layer))

    def wait_issued(self, end, stream):
        issued = C.c_uint64()
        self._result(self._lib.npi_wait(self._plan, end, stream, C.byref(issued)))
        return issued.value

    def consume(self, end, stream):
        self._result(self._lib.npi_consume(self._plan, end, stream))

    def run_layer(self, submission):
        result = _Result()
        self._result(self._lib.npi_run_layer(self._plan,
            C.byref(submission.descriptor), C.byref(result)))
        return result

    def fail(self, reason):
        self._lib.npi_fail(self._plan, str(reason).encode())

    def statistics(self):
        result = _Stats()
        self._lib.npi_stats(self._plan, C.byref(result))
        return {name: int(getattr(result, name)) for name in _COUNTERS + _PROGRESS}

    def counters(self):
        stats = self.statistics()
        return {name: stats[name] for name in _COUNTERS}

    def stop_join(self):
        self._lib.npi_stop_join(self._plan)

    def close(self):
        """Caller must already have fenced CUDA consumers of all borrowed data."""
        if self._handle is not None:
            self._lib.npi_destroy(self._handle)
            self._handle = None
            self._owner = None
