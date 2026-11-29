"""Explicit benchmark variants keep defaults and validation constraints."""
import pytest
from scripts import benchmark_qwen4exp_context_scaling as benchmark


@pytest.mark.parametrize('chunk', [4096, 8192, 16384])
def test_bounded_larger_prompt_chunks(chunk):
    args = benchmark.parser().parse_args(['--output', 'unused.json', '--chunk-size', str(chunk)])
    assert benchmark.validate(args) == [4096, 8192, 16384]
    assert args.chunk_size == chunk
    assert not args.compare_sparse_frontend


def test_frontend_comparison_requires_source_selection():
    args = benchmark.parser().parse_args(['--output', 'unused.json', '--compare-sparse-frontend'])
    with pytest.raises(ValueError, match='requires decode-select-policies=source'):
        benchmark.validate(args)
    args.decode_select_policies = 'source'
    assert benchmark.validate(args) == [4096, 8192, 16384]
