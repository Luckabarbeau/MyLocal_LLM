"""Seven-format CPU Test A under explicit pinned singleton-IQ/AVX2-Q2 config.

CPU-only actual packed synthetic weights, D=2560,F=640. Not default-dispatch parity.
Every comparison calls separately compiled pinned Strata or actual GGML C code.
No model loading, CUDA import, pool or runtime edits. Existing synchronous GGML
bridge is built only in the temporary test directory and used as the local baseline.
Run with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 STRATA_Q2_BITPLANE=0.
"""
import ctypes as C
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from native_strata_cpu_oracle import (
    GGML, GGMLQ2, CPU_CONFIG, Callbacks, Matrix, Expert, Result,
    build, configure_callbacks, digest,
)


def ptr(a):
    return a.ctypes.data


def exact(a, b):
    if a.dtype == np.float32:
        a, b = a.view(np.uint32), b.view(np.uint32)
    np.testing.assert_array_equal(a, b)


@pytest.fixture(scope='module')
def libraries(tmp_path_factory):
    assert os.environ.get('OMP_NUM_THREADS') == '1', 'run CPU tests with threads=1'
    assert os.environ.get('OPENBLAS_NUM_THREADS') == '1'
    assert os.environ.get('STRATA_Q2_BITPLANE', '0') != '1', 'legacy AVX2 oracle only'
    environment = pytest.MonkeyPatch()
    for name, value in CPU_CONFIG.items():
        environment.setenv(name,value)
    environment.setenv('MINI_LLM_BACKEND','numpy')
    directory = tmp_path_factory.mktemp('strata-cpu-q2')
    environment.setenv('MINI_LLM_NATIVE_BUILD_DIR',str(directory))
    native, oracle, provenance = build(directory)
    if not native.ml_strata_cpu_q2_available() or not oracle.strata0335_q2_available():
        pytest.skip('AVX2/FMA/F16C required')
    path = Path(os.environ.get('MINI_LLM_GGML_CPU_LIBRARY', str(GGML)))
    assert path.resolve() == GGML.resolve(), 'this gate requires the user-selected GGML build'
    ggml = GGMLQ2(path)
    ggml.callbacks = configure_callbacks(oracle,ggml)
    ggml.quantk = ggml.lib.quantize_row_q8_K
    ggml.quantk.argtypes, ggml.quantk.restype = [C.c_void_p,C.c_void_p,C.c_int64], None
    from mini_llm.ops.ggml_packed_cpu import GGMLPackedCPUExecutor
    ggml.executor = GGMLPackedCPUExecutor(path,q2_simd=False,q2_rows=False,q2_rows_exact=False,
        iq2_gather=False,iq3_gather=False,iq4_vnni=False,iq3xxs_gather=False,iq3xxs_pair=False)
    print('\nCPU_PROVENANCE ' + json.dumps(dict(provenance, ggml=ggml.provenance)))
    try:
        yield native, oracle, ggml
    finally:
        environment.undo()


class Activation:
    def __init__(self, lib, x, reference=False):
        self.lib, self.reference = lib, reference
        self.prefix = 'strata0335_q2_' if reference else 'ml_strata_cpu_q2_'
        self.handle = self.fn('create')()
        assert self.handle
        self.n = x.size
        assert self.fn('quantize')(self.handle, ptr(x), self.n) == 0

    def fn(self, name):
        return getattr(self.lib, self.prefix + name)

    def close(self):
        self.fn('destroy')(self.handle)

    def export(self):
        q = np.empty(self.n, np.int8)
        scale, hx = (np.empty(self.n//32, np.float32) for _ in range(2))
        sums = np.empty(self.n//32, np.int32)
        if self.reference:
            assert self.fn('export')(self.handle, ptr(q), q.size, ptr(scale), scale.size) == 0
            assert self.lib.oracle_details(self.handle, ptr(sums), ptr(hx)) == 0
        else:
            assert self.fn('export')(self.handle, ptr(q), q.size, ptr(scale),
                                     ptr(sums), ptr(hx), scale.size) == 0
        return q, scale, sums, hx

    def rows(self, w, k, r0=0, r1=None):
        if r1 is None:
            r1 = len(w)
        guard = np.full(len(w)+2, -987.25, np.float32)
        out = guard[1:-1]
        assert self.fn('rows')(self.handle, ptr(w), w.nbytes, w.strides[0], k,
                                r0, r1, ptr(out), len(out)) == 0
        assert np.all(guard[:r0+1] == -987.25)
        assert np.all(guard[r1+1:] == -987.25)
        return out.copy()


def packed(rows, k, padding, seed):
    rng = np.random.default_rng(seed)
    row_bytes = k//64*18
    # Unaligned start and odd stride exercise byte decoding without repacking.
    w = rng.integers(0,256,rows*(row_bytes+padding)+1,np.uint8)[1:].reshape(rows,-1)
    blocks = w[:,:row_bytes].copy().reshape(rows,k//64,18)
    scales = rng.uniform(-.025,.025,(rows,k//64)).astype('<f2')
    scales.flat[:6] = np.array([0.,-0.,2**-24,-2**-24,.03125,-.015625],np.float16)
    blocks[:,:,:2] = scales.view(np.uint8).reshape(rows,k//64,2)
    w[:,:row_bytes] = blocks.reshape(rows,row_bytes)
    return w


def inputs(n, case, seed=991):
    rng = np.random.default_rng(seed)
    x = rng.normal(0,.7,n).astype(np.float32)
    if case == 'zero':
        x.fill(0)
        x[::2] = -0.
    elif case == 'halfway':
        # Exactly representable scale and half-code ties, both signs and neighbors.
        block = np.resize(np.array([.5,-.5,1.5,-1.5,126.5,-126.5,127,-127],np.float32),32)
        block[8:16] = np.nextafter(block[8:16],np.float32(0))
        block[16:24] = np.nextafter(block[16:24],np.float32(np.inf))
        x[:] = np.tile(block,n//32) * np.float32(2**-8)
    elif case == 'small':
        # Finite inverse; FP32 scales below the smallest positive half scale.
        x *= np.float32(1e-8)
    elif case == 'large':
        x *= np.float32(1e25)
    return x


@pytest.mark.parametrize('n',[640,2560])
@pytest.mark.parametrize('case',['random','zero','halfway','small','large'])
def test_actq_quantbytes_scales_and_correction(libraries,n,case):
    native, oracle, _ = libraries
    x = inputs(n,case)
    before = x.copy()
    actual, reference = Activation(native,x), Activation(oracle,x,True)
    try:
        a, b = actual.export(), reference.export()
        for got, expected in zip(a,b):
            exact(got,expected)
        q, scales, sums, hx = a
        exact(sums, q.reshape(-1,32).astype(np.int32).sum(axis=1).astype(np.int32))
        exact(hx, scales*sums.astype(np.float32))
        exact(x,before)
    finally:
        actual.close(); reference.close()


def fp64_dot(w, k, q, scales):
    blocks = w[:,:k//64*18].copy().reshape(len(w),k//64,18)
    d = blocks[:,:,:2].copy().view('<f2').reshape(len(w),-1).astype(np.float64)
    codes = ((blocks[:,:,2:,None] >> np.array([0,2,4,6],np.uint8)) & 3)
    weights = (codes.astype(np.float64)-1).reshape(len(w),k)*np.repeat(d,64,axis=1)
    activation = q.astype(np.float64)*np.repeat(scales.astype(np.float64),32)
    terms = weights*activation
    return terms.sum(axis=1), np.abs(terms).sum(axis=1)


def roundoff(actual, expected, contribution, k):
    # Conservative FP32 lane-FMA / scalar-correction forward error bound.
    bound = 4*(k//64+8)*np.finfo(np.float32).eps*contribution + 1e-20
    error = np.abs(actual.astype(np.float64)-expected)
    assert np.isfinite(actual).all()
    assert np.all(error <= bound), (float(error.max()),float(bound.max()))


def metrics(actual, expected):
    delta = actual.astype(np.float64)-expected.astype(np.float64)
    norm = np.linalg.norm(expected.astype(np.float64))
    return dict(max_abs=float(np.max(np.abs(delta))),
                relative_l2=float(np.linalg.norm(delta)/max(norm,1e-30)))


@pytest.mark.parametrize('count',[1,3,10])
@pytest.mark.parametrize('k,rows',[(640,2560),(2560,640)])
def test_q2_down_actual_pinned_vs_prospective_vs_ggml(libraries,count,k,rows):
    native, oracle, ggml = libraries
    differences = []
    for expert in range(count):
        # Distinct hidden teacher forcing and packed matrix per expert. This
        # isolates down; gate/up/SwiGLU are deliberately NOT claimed as verified.
        x = inputs(k,'random',1100+expert)
        w = packed(rows,k,1+2*(expert%3),1200+expert)
        before = w.copy()
        actual, reference = Activation(native,x), Activation(oracle,x,True)
        matched = oracle.strata0335_q2_create()
        try:
            a, b = actual.export(), reference.export()
            for got, expected in zip(a,b):
                exact(got,expected)
            got, expected = actual.rows(w,k), reference.rows(w,k)
            exact(got,expected)  # zero tolerance, including signed zero
            ref64, contribution = fp64_dot(w,k,a[0],a[1])
            roundoff(got,ref64,contribution,k)
            q8 = np.empty((k//32,34),np.uint8)
            ggml.quant(ptr(x),ptr(q8),k)
            ggml_out = np.empty(rows,np.float32)
            for r in range(rows):
                ggml.dot(k,ptr(ggml_out[r:]),0,ptr(w[r:]),0,ptr(q8),0,1)
            assert oracle.strata0335_q2_import_q8_0(matched,ptr(q8),q8.nbytes,k) == 0
            matched_out = np.empty(rows,np.float32)
            assert oracle.strata0335_q2_rows(matched,ptr(w),w.nbytes,w.strides[0],k,
                0,rows,ptr(matched_out),rows) == 0
            ggml_scale = q8[:,:2].copy().view('<f2').reshape(-1).astype(np.float32)
            ggml_q = q8[:,2:].copy().view(np.int8).reshape(-1)
            base64, base_contribution = fp64_dot(w,k,ggml_q,ggml_scale)
            roundoff(ggml_out,base64,base_contribution,k)
            roundoff(matched_out,base64,base_contribution,k)
            changed = int(np.count_nonzero(a[1].view(np.uint32) != ggml_scale.view(np.uint32)))
            assert changed > 0
            assert np.any(got.view(np.uint32) != ggml_out.view(np.uint32))
            differences.append(dict(expert=expert,scale_chunks_changed=changed,
                quantbytes_changed=int(np.count_nonzero(a[0] != ggml_q)),
                actq_vs_ggml=metrics(got,ggml_out),
                same_q8_reduction_only=metrics(matched_out,ggml_out)))
            exact(w,before)
        finally:
            actual.close(); reference.close()
            oracle.strata0335_q2_destroy(matched)
    print('\nCPU_Q2_RESULT ' + json.dumps(dict(k=k,rows=rows,count=count,
        prospective_vs_pinned='bit-exact',experts=differences)))


@pytest.mark.parametrize('count',[1,2,3,10])
def test_original_multi_activation_row_kernel(libraries,count):
    native, oracle, _ = libraries
    k, rows = 640, 2560
    w = packed(rows,k,3,1771)
    actual, reference = [], []
    try:
        for i in range(count):
            x = inputs(k,'random',1800+i)
            actual.append(Activation(native,x))
            reference.append(Activation(oracle,x,True))
        outputs = [np.empty(rows,np.float32) for _ in range(count)]
        handles = (C.c_void_p*count)(*[a.handle for a in reference])
        pointers = (C.c_void_p*count)(*[ptr(a) for a in outputs])
        assert oracle.oracle_multi(ptr(w),w.strides[0],k,handles,count,pointers,rows) == 0
        for a, expected in zip(actual,outputs):
            exact(a.rows(w,k),expected)
    finally:
        for a in actual+reference:
            a.close()


def test_bounds_invalidation_and_row_slices(libraries):
    native, _, _ = libraries
    x = inputs(640,'random')
    a = Activation(native,x)
    w = packed(17,640,5,1991)
    out = np.full(17,-987.25,np.float32)
    try:
        part, full = a.rows(w,640,3,14), a.rows(w,640)
        exact(part[3:14],full[3:14])
        for bytes_, stride, k, r0, r1, count in (
            (w.nbytes-6,w.strides[0],640,0,17,17),
            (w.nbytes,179,640,0,17,17),
            (w.nbytes,w.strides[0],2560,0,17,17),
            (w.nbytes,w.strides[0],640,-1,17,17),
            (w.nbytes,w.strides[0],640,0,17,16),
            (w.nbytes,2**64-1,640,0,17,17)):
            assert a.fn('rows')(a.handle,ptr(w),bytes_,stride,k,r0,r1,ptr(out),count) == 1
            assert np.all(out == -987.25)
        for bad, status in ((np.nan,3),(np.inf,3),(1e-38,3)):
            assert a.fn('quantize')(a.handle,ptr(x),640) == 0
            broken = np.full(640,bad,np.float32)
            assert a.fn('quantize')(a.handle,ptr(broken),640) == status
            assert a.fn('rows')(a.handle,ptr(w),w.nbytes,w.strides[0],640,
                                0,17,ptr(out),17) == 1
            assert np.all(out == -987.25)
        for n in (0,-64,63,2624):
            assert a.fn('quantize')(a.handle,ptr(x),n) == 1
    finally:
        a.close()


D, F = 2560, 640
TRIPLES = [(22,20),(22,42),(18,20),(18,42),(21,20),(21,42),(23,20)]
FORMATS = {18:('IQ3_XXS',256,98),21:('IQ3_S',256,110),22:('IQ2_S',256,82),
           23:('IQ4_XS',256,136),20:('IQ4_NL',32,18),42:('Q2_0',64,18)}


def format_matrix(ty,rows,cols,seed,padding=0):
    from mini_llm.ops.quantized_weight import PackedGGUFWeight
    name,qk,qb = FORMATS[ty]
    rng = np.random.default_rng(seed)
    raw = rng.integers(0,256,(rows,cols//qk,qb),np.uint8)
    scales = rng.uniform(-.0003,.0003,(rows,cols//qk)).astype('<f2')
    scales.flat[:6] = np.array([0.,-0.,2**-24,-2**-24,.0002,-.0002],np.float16)
    raw[:,:,:2] = scales.view(np.uint8).reshape(rows,cols//qk,2)
    stride = cols//qk*qb+padding
    storage = np.full(rows*stride+1,0xCD,np.uint8)[1:].reshape(rows,stride)
    storage[:,:cols//qk*qb] = raw.reshape(rows,-1)
    matrix = Matrix(ptr(storage),storage.nbytes,stride,ty)
    baseline = PackedGGUFWeight(raw,(rows,cols),name)
    return storage,matrix,baseline


def expert_bank(tg,td,count,padded=False):
    descriptors = (Expert*count)()
    storage,baseline = [],[]
    for i in range(count):
        group = [format_matrix(ty,rows,cols,3000+100*i+role,
                 (1+2*role) if padded else 0)
                 for role,(ty,rows,cols) in enumerate(((tg,F,D),(tg,F,D),(td,D,F)))]
        descriptors[i] = Expert(*[a[1] for a in group])
        storage.extend(a[0] for a in group)
        baseline.append(tuple(a[2] for a in group))
    return descriptors,storage,baseline


class FullBuffers:
    def __init__(self,count,td):
        self.owners=[]
        self.arrays=[]
        self.results=(Result*count)()
        self.td=td
        for i in range(count):
            a={}
            for key,n,dtype in (('gate',F,np.float32),('up',F,np.float32),
                ('hidden',F,np.float32),('out',D,np.float32),
                ('hidden_quant',640 if td==42 else 680,np.uint8),
                ('q2_scale',20,np.float32),('q2_sum',20,np.int32),('q2_hx',20,np.float32)):
                owner=np.full(n+2,123,dtype)
                self.owners.append(owner)
                a[key]=owner[1:-1]
            self.arrays.append(a)
            self.results[i]=Result(ptr(a['gate']),ptr(a['up']),ptr(a['hidden']),ptr(a['out']),F,D,
                ptr(a['hidden_quant']),a['hidden_quant'].size,ptr(a['q2_scale']),
                ptr(a['q2_sum']),ptr(a['q2_hx']),20)
        self.xowner=np.full(2922,0xCD,np.uint8)
        self.xq=self.xowner[1:-1]

    def guards(self):
        for owner in self.owners:
            assert owner[0]==123 and owner[-1]==123
        assert self.xowner[0]==0xCD and self.xowner[-1]==0xCD

    def exact(self,other):
        exact(self.xq,other.xq)
        for a,b in zip(self.arrays,other.arrays):
            for name in a:
                exact(a[name],b[name])
        self.guards();other.guards()


def reset_counts(oracle):
    counts=np.empty(10,np.uint64)
    oracle.oracle_cpu_counts(ptr(counts),1)


def read_counts(oracle):
    counts=np.empty(10,np.uint64)
    oracle.oracle_cpu_counts(ptr(counts),0)
    return counts.tolist()


def raw_hash(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def check_q8k_fields(raw):
    # Actual GGML block_q8_K: float d, int8 qs[256], int16 bsums[16].
    block=raw.reshape(10,292)
    scales=block[:,:4].copy().view('<f4').reshape(-1)
    q=block[:,4:260].copy().view(np.int8).reshape(10,256)
    sums=block[:,260:].copy().view('<i2').reshape(10,16)
    # GGML's all-zero branch deliberately does not write bsums. They are not
    # generated quantization fields for that block; its d and qs are both zero.
    active=scales!=0
    exact(sums[active],q.reshape(10,16,16).astype(np.int32).sum(axis=2).astype('<i2')[active])
    assert np.all(q[~active]==0)
    assert np.isfinite(scales).all()
    return scales,q,sums


@pytest.mark.parametrize('tg,td',TRIPLES)
@pytest.mark.parametrize('count',[1,2,10])
@pytest.mark.parametrize('case',['random','zero','halfway'])
def test_a_seven_format_full_experts(libraries,tg,td,count,case):
    native,oracle,ggml=libraries
    descriptors,storage,weights=expert_bank(tg,td,count,padded=count==2)
    hashes=[raw_hash(a) for a in storage]
    x=inputs(D,case,4001)
    before=x.copy()
    actual,reference=FullBuffers(count,td),FullBuffers(count,td)
    reset_counts(oracle)
    assert oracle.oracle_cpu_experts(C.byref(ggml.callbacks),count,descriptors,ptr(x),
        ptr(reference.xq),reference.xq.nbytes,reference.results)==0
    # These counts prove original format, quantization, GU/SwiGLU and down
    # functions ran, and that GU/down callbacks were reached through those paths.
    expected_counts=[count,count,count,count if td==20 else 0,
        count if td==42 else 0,count if td==20 else 0,count if td==42 else 0,
        count*2*F,count*D if td==20 else 0,count*(2 if td==20 else 1)]
    assert read_counts(oracle)==expected_counts
    assert native.ml_strata_cpu_experts(C.byref(ggml.callbacks),count,descriptors,ptr(x),
        ptr(actual.xq),actual.xq.nbytes,actual.results)==0
    actual.exact(reference)
    direct_xq=np.full(2920,0xCD,np.uint8)
    ggml.quantk(ptr(x),ptr(direct_xq),D)
    exact(actual.xq,direct_xq)
    check_q8k_fields(actual.xq)
    report=[]
    for a,ws in zip(actual.arrays,weights):
        gate=ggml.executor.linear(x[None,:],ws[0])[0]
        up=ggml.executor.linear(x[None,:],ws[1])[0]
        exact(a['gate'],gate);exact(a['up'],up)
        baseline=ggml.executor.expert(x[None,:],ws)[0]
        # Existing GGML bridge really computes its own GU, SwiGLU and down.
        # Teacher-forced hidden through existing linear isolates its down stage.
        teacher=ggml.executor.linear(a['hidden'][None,:],ws[2])[0]
        exact(baseline,teacher)
        q8=np.empty((20,34),np.uint8)
        ggml.quant(ptr(a['hidden']),ptr(q8),F)
        if td==20:
            exact(a['hidden_quant'],q8.reshape(-1))
            exact(a['out'],baseline)
            changed=0
        else:
            ref64,contribution=fp64_dot(ws[2].data.reshape(D,-1),F,
                a['hidden_quant'].view(np.int8),a['q2_scale'])
            roundoff(a['out'],ref64,contribution,F)
            halfscales=q8[:,:2].copy().view('<f2').reshape(-1).astype(np.float32)
            changed=int(np.count_nonzero(a['q2_scale'].view(np.uint32)!=halfscales.view(np.uint32)))
            if case!='zero':
                assert changed>0
                assert np.any(a['out'].view(np.uint32)!=baseline.view(np.uint32))
        report.append(dict(ggml_down=metrics(a['out'],baseline),q2_scale_chunks_changed=changed))
    exact(x,before)
    assert [raw_hash(a) for a in storage]==hashes
    print('\nCPU_TEST_A '+json.dumps(dict(gu=tg,down=td,experts=count,case=case,
        original_vs_prospective='bit-exact: xq/gate/up/hidden/hq/q2_fields/out',
        ggml_max_abs=max(r['ggml_down']['max_abs'] for r in report),
        ggml_max_relative_l2=max(r['ggml_down']['relative_l2'] for r in report),
        q2_scale_chunks_changed=sum(r['q2_scale_chunks_changed'] for r in report))))


@pytest.mark.parametrize('tg,td',TRIPLES)
@pytest.mark.parametrize('count',[1,2,10])
def test_original_window_singleton_configuration(libraries,tg,td,count):
    native,oracle,ggml=libraries
    e,storage,_=expert_bank(tg,td,1)
    x=inputs(D,'random',5777)
    actual,reference=FullBuffers(count,td),FullBuffers(count,td)
    repeated=(Expert*count)(*[e[0] for _ in range(count)])
    xs=np.tile(x,(count,1))
    xq=np.full((count,2920),0xCD,np.uint8)
    reset_counts(oracle)
    assert oracle.oracle_cpu_window(count,e,ptr(xs),ptr(xq),reference.results)==0
    reference.xq[:]=xq[0]
    for row in xq:
        exact(row,xq[0])
    assert read_counts(oracle)==[1,count,1,count if td==20 else 0,
        count if td==42 else 0,1 if td==20 else 0,1 if td==42 else 0,
        count*2*F,count*D if td==20 else 0,count*(2 if td==20 else 1)]
    assert native.ml_strata_cpu_experts(C.byref(ggml.callbacks),count,repeated,ptr(x),
        ptr(actual.xq),actual.xq.nbytes,actual.results)==0
    actual.exact(reference)


def test_full_api_rejects_metadata_before_writes(libraries):
    native,_,ggml=libraries
    e,storage,_=expert_bank(22,42,2)
    x=inputs(D,'random')
    b=FullBuffers(2,42)
    snapshot=[a.copy() for a in b.owners]+[b.xowner.copy()]
    def rejected(count=2,cb=None):
        assert native.ml_strata_cpu_experts(C.byref(ggml.callbacks) if cb is None else cb,
            count,e,ptr(x),ptr(b.xq),b.xq.nbytes,b.results)==1
        for a,s in zip(b.owners+[b.xowner],snapshot):exact(a,s)
    rejected(count=0);rejected(count=11);rejected(cb=C.byref(Callbacks()))
    old=e[1].gate.type;e[1].gate.type=20;rejected();e[1].gate.type=old
    old=e[1].down.bytes;e[1].down.bytes=1;rejected();e[1].down.bytes=old
    old=e[1].up.stride;e[1].up.stride=2**64-1;rejected();e[1].up.stride=old
    b.results[1].q2_chunks=19;rejected();b.results[1].q2_chunks=20
    b.results[0].hidden_quant_bytes=639;rejected()
