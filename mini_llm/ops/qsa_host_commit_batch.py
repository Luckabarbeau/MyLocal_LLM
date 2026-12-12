"""Serialized token-level host-history publication after global finite validation.

Only source INT8 attention uses this seam. GPU pooled/index state may advance
speculatively, like recurrent state; failed requests must not resume. Canonical
host K/V/raw rows are published only by commit(), after the caller has fenced
and checked all layer statuses and the native service. No process-global state:
ContextVar scopes the batch to the current execution context.
"""
from contextvars import ContextVar

import numpy as np

from mini_llm.backend import xp

_CURRENT = ContextVar('qsa_host_commit_batch', default=None)


def current():
    return _CURRENT.get()


class TokenHostCommits:
    """Reusable bounded 12-layer workspace; owns pinned and device staging."""
    capacity = 12
    row_floats = 1152  # K[2,256], V[2,256], raw[128]

    def __init__(self):
        self._device = xp.cuda.runtime.getDevice()
        self._pinned = xp.cuda.alloc_pinned_memory(self.capacity*self.row_floats*4)
        self.host = np.frombuffer(self._pinned, np.float32,
                                  count=self.capacity*self.row_floats).reshape(self.capacity,self.row_floats)
        self.device = xp.empty(self.host.shape, xp.float32)
        self.pending = []
        self.closed = False
        self._token = None
        self._stream = None
        self._pack = xp.RawKernel(r'''
        extern "C" __global__ void pack_history(const float* k, const float* v,
                                                const float* raw, float* out) {
            int j=blockIdx.x*blockDim.x+threadIdx.x;
            if(j<512) out[j]=k[j];
            else if(j<1024) out[j]=v[j-512];
            else if(j<1152) out[j]=raw[j-1024];
        }
        ''', 'pack_history')

    def close(self):
        if self._token is not None or self.pending:
            raise RuntimeError('Cannot close an active token host batch')
        self.device = self.host = self._pinned = None
        self.closed = True

    def begin(self):
        if self.closed:
            raise RuntimeError('Token host commit batch is closed')
        if self._token is not None or self.pending or current() is not None:
            raise RuntimeError('Token host commit batches cannot overlap')
        if xp.cuda.runtime.getDevice()!=self._device:
            raise ValueError('Token host batch belongs to another device')
        self._stream = xp.cuda.get_current_stream()
        if self._stream.is_capturing():
            raise RuntimeError('Token host publication cannot start during graph capture')
        self._token = _CURRENT.set(self)
        return self

    def enqueue(self, state, k, v, raw, new_pool, t, completed):
        if current() is not self or self._stream.ptr != xp.cuda.get_current_stream().ptr:
            raise RuntimeError('Token host publication requires its original active stream')
        if len(self.pending)>=self.capacity or any(s is state for s,*_ in self.pending):
            raise ValueError('Token host batch capacity exceeded or state reused')
        for a,shape in ((k,(2,256)),(v,(2,256)),(raw,(128,))):
            if not isinstance(a,xp.ndarray) or a.dtype!=xp.float32 or a.shape!=shape or not a.flags.c_contiguous:
                raise ValueError('Token history pack requires contiguous source FP32 geometry')
        if t!=state.length:
            raise ValueError('Token history position must match canonical state length')
        row = len(self.pending)
        # Retain inputs even if a later enqueue fails; abort fences before reuse.
        self.pending.append((state,t,k,v,raw))
        self._pack((5,),(256,),(k,v,raw,self.device[row]))
        self.device[row].get(out=self.host[row],stream=self._stream,blocking=False)
        if new_pool is not None:
            state.pooled[completed-1]=new_pool

    def commit(self):
        from mini_llm.external.qwen4exp_hoststate import gpu_kv_commit
        # Caller checked global statuses. Fence explicitly for independent use
        # and ensure pinned DMA is complete before publishing NumPy rows.
        self._stream.synchronize()
        for row,(state,t,k,v,raw) in enumerate(self.pending):
            h=self.host[row]
            state.keys[t]=h[:512].reshape(2,256)
            state.values[t]=h[512:1024].reshape(2,256)
            state.raw_index[t]=h[1024:]
            gpu_kv_commit(state,t,k,v)
        self.pending.clear()

    def end(self):
        try:
            if self.pending:
                self._stream.synchronize()
                for state,*_ in self.pending:
                    if state.gpu_kv is not None:
                        state.gpu_kv.invalidate()
                self.pending.clear()
        finally:
            if self._token is not None:
                _CURRENT.reset(self._token)
                self._token=None
            self._stream=None
