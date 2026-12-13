"""CPU-only policy contracts: synthetic headers/snapshots, never open a checkpoint."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from mini_llm.ops.serving_resource_policy import (
    GiB, MiB, max_resident_budget, post_model_source_budget,
)
from apps.experimental.qwen4exp import serve_qwen4exp as serving


def headers():
    return NS(context=262144, width=2560, constructor_bytes=128*MiB,
              recurrent=(True, True, True, False)*12,
              attention=NS(n_kv_heads=2, head_dim=256, index_dim=128),
              mixer=NS(conv_kernel_size=4, qkv_channels=8192, n_value_heads=32, head_dim=128))


def budget(**kw):
    options = dict(context=262144, cpu_workers=15, expert_width=1024,
                   device_total_bytes=int(15.46*GiB), device_free_bytes=int(14.3*GiB),
                   host_available_bytes=96*GiB)
    options.update(kw)
    return max_resident_budget(headers(), **options)


def parse(argv):
    args = serving.argument_parser().parse_args(argv)
    serving.apply_memory_policy_defaults(args)
    return args


def test_preserve_defaults_unchanged():
    args = parse([])
    assert args.memory_policy == 'preserve'
    assert (args.context, args.prefill_chunk_size, args.qsa_state_storage) == (16384, 0, 'device')
    assert (args.cache_gib, args.host_state_budget_gib, args.resident_host_source_gib) == ('6', 24, 0)
    assert (args.ram_reserve_gib, args.cpu_workers) == (8, 19)
    assert not hasattr(args, 'memory_policy_report')


def test_opt_in_defaults_and_explicit_workers():
    args = parse(['--memory-policy', 'max-resident', '--cpu-workers', '15'])
    assert (args.context, args.prefill_chunk_size, args.qsa_state_storage) == (262144, 8192, 'host')
    assert (args.cache_gib, args.ram_reserve_gib, args.cpu_workers) == ('auto', 4, 15)
    assert args.resident_host_source_gib == 0  # resolved only after the snapshot


def test_explicit_options_retained_including_equals_form():
    args = parse(['--memory-policy=max-resident', '--context=32768', '--prefill-chunk-size', '4096',
                  '--cache-gib=auto', '--host-state-budget-gib', '48',
                  '--resident-host-source-gib', '20', '--ram-reserve-gib', '6'])
    assert (args.context, args.prefill_chunk_size, args.host_state_budget_gib) == (32768, 4096, 48)
    assert (args.resident_host_source_gib, args.ram_reserve_gib) == (20, 6)


@pytest.mark.parametrize('extra,match', [
    (['--cache-gib', '6'], 'cache-gib auto'),
    (['--cache-gib', '0'], 'cache-gib auto'),
    (['--backend', 'native'], 'python backend'),
    (['--qsa-state-storage', 'device'], 'host QSA'),
    (['--ram-reserve-gib', '2'], '4GiB'),
])
def test_conflicts_are_errors_not_silent_fallbacks(extra, match):
    with pytest.raises(ValueError, match=match):
        parse(['--memory-policy', 'max-resident', *extra])


def test_physical_total_and_driver_free_not_fixed_14gib():
    report = budget()
    assert report['device_budget_bytes'] == int(14.3*GiB)
    report = budget(device_free_bytes=int(15.3*GiB))
    assert report['device_budget_bytes'] == int(15.46*GiB)-512*MiB
    assert report['static_device_budget_bytes'] == 6*GiB
    assert report['headroom_bytes'] == 512*MiB
    assert report['cache_bytes'] == 'auto'


def test_only_explicit_model_credit_is_counted():
    report = budget(resident_device_bytes=128*MiB)
    assert report['device_budget_bytes'] == int(14.3*GiB)+128*MiB


def test_canonical_host_history_and_single_charge():
    report = budget()
    assert report['host_state_bytes'] == int(13.5*GiB)
    assert report['host_budget_bytes'] == 92*GiB
    overhead = headers().constructor_bytes+64*MiB+512*MiB
    assert report['host_overhead_bytes'] == overhead
    assert report['host_expert_bytes'] == 92*GiB-int(13.5*GiB)-overhead-2*GiB
    assert report['host_reserved_with_startup_bytes'] == report['host_budget_bytes']
    assert report['recurrent_device_bytes'] > 0  # not charged again to host
    assert report['condition'] == 'startup_no_request_route_profile'


def test_manual_host_limits_respected_without_arbitrary_auto_cap():
    report = budget(host_budget_bytes=48*GiB, host_expert_bytes=20*GiB)
    assert report['host_budget_bytes'] == 48*GiB
    assert report['host_expert_bytes'] == 20*GiB
    assert budget(host_available_bytes=256*GiB)['host_expert_bytes'] > 128*GiB


@pytest.mark.parametrize('kw,match', [
    (dict(host_available_bytes=16*GiB), 'Insufficient host'),
    (dict(host_budget_bytes=94*GiB), 'MemAvailable'),
    (dict(host_expert_bytes=90*GiB), 'Insufficient host'),
    (dict(device_free_bytes=17*GiB), 'physical memory'),
    (dict(device_total_bytes=256*MiB, device_free_bytes=128*MiB), 'device budget'),
    (dict(context=262145), 'Invalid context'),
])
def test_unavailable_budgets_rejected(kw, match):
    with pytest.raises((ValueError, MemoryError), match=match):
        budget(**kw)


@pytest.mark.parametrize('source_args,source_auto', [([], True),
    (['--resident-host-source-gib', '0'], True), (['--resident-host-source-gib', '20'], False)])
def test_header_preflight_closes_before_return_and_sets_numeric_source(monkeypatch, source_args, source_auto):
    from mini_llm import backend
    from mini_llm.external import gguf_store, qwen4exp_gguf, qwen4exp_weights
    from mini_llm.ops import expert_host_prefetch

    store = Mock()
    store.__enter__ = Mock(return_value=store)
    store.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(gguf_store.MultiShardTensorStore, 'open', Mock(return_value=store))
    monkeypatch.setattr(qwen4exp_gguf, 'Qwen4ExpGGUFIndex', Mock(return_value=NS(d_ff=1024, top_k=10)))
    inspect = Mock(return_value=headers())
    monkeypatch.setattr(qwen4exp_weights, 'inspect_headers', inspect)
    monkeypatch.setattr(backend, 'BACKEND_NAME', 'cupy')
    monkeypatch.setattr(backend, 'xp', NS(cuda=NS(runtime=NS(memGetInfo=lambda: (14*GiB, 16*GiB)))))
    monkeypatch.setattr(expert_host_prefetch, 'memory_info', lambda: {'MemAvailable': 96*GiB})
    args = parse(['--memory-policy', 'max-resident', '--cpu-workers', '15', *source_args])
    report = serving.resolve_serving_memory_policy(args)
    store.__exit__.assert_called_once()
    store.tensor_bytes.assert_not_called()
    inspect.assert_called_once()
    assert args.host_state_budget_gib == 92
    assert isinstance(args.resident_host_source_gib, float)
    assert int(args.resident_host_source_gib*GiB) == report['host_expert_bytes']
    assert report['resident_device_bytes'] == 0
    assert report['source_budget_auto'] is source_auto


def test_source_setup_protects_future_state_and_startup_margin():
    args = parse(['--memory-policy', 'max-resident'])
    args.resident_host_source_gib = 40
    args.memory_policy_report = budget(host_expert_bytes=40*GiB)
    model = NS(plan={'host_state_bytes': int(13.5*GiB)},
               prepare_host_experts=Mock(return_value=dict(pin_error=None,
                   pinned_expert_source_bytes=4096, private_weight_copy_bytes=4096)))
    serving.prepare_serving_host_source(model, args)
    model.prepare_host_experts.assert_called_once_with(
        pin=True, reserve_bytes=4*GiB+int(13.5*GiB)+2*GiB)


def test_main_admits_resolved_budget_then_prepares_source_before_session(monkeypatch):
    from mini_llm.external import gguf_tokenizer, qwen4exp_chat, qwen4exp_model
    patch_source_availability(monkeypatch, 128*GiB)

    args = parse(['--memory-policy', 'max-resident', '--cpu-workers', '15', '--no-warmup'])
    parser = serving.argument_parser()
    monkeypatch.setattr(parser, 'parse_args', lambda: args)
    monkeypatch.setattr(serving, 'argument_parser', lambda: parser)
    report = budget()
    events = []

    def resolve(args):
        events.append('headers_closed')
        args.resident_host_source_gib = report['host_expert_bytes']/GiB
        args.host_state_budget_gib = report['host_budget_bytes']/GiB
        args.memory_policy_report = report
        return report

    model = Mock()
    model.plan = dict(cache_bytes=2*GiB, device_reserved_bytes=13*GiB,
                      host_reserved_bytes=90*GiB, host_state_bytes=int(13.5*GiB),
                      device_state_bytes=32*MiB, activation_bytes=5*GiB)
    model.plan['host_expert_bytes'] = report['host_expert_bytes']
    model.weights.plan = dict(model.plan)
    model.weights.index = source_index()
    model.expert_executor._resident_source = None
    model.expert_executor._dispatch_depth = 0
    model.expert_executor._device_expert_plans = {}
    model.expert_executor.cache.resident = {}
    model.expert_executor.reserve_device_slots.return_value = None
    model.prepare_host_experts.side_effect = lambda **kw: events.append('source') or dict(
        pin_error=None, pinned_expert_source_bytes=4096, private_weight_copy_bytes=4096)
    owner = Mock()
    owner.__enter__ = Mock(return_value=model)
    owner.__exit__ = Mock(return_value=False)

    def open_model(path, **options):
        events.append('model_admitted')
        for key in ('device_budget_bytes', 'host_budget_bytes', 'host_expert_bytes', 'headroom_bytes'):
            assert options[key] == report[key]
        assert options['cache_bytes'] == 'auto'
        assert options['activation_bytes'] == 8192*2560*4*64
        return owner

    monkeypatch.setattr(serving, 'resolve_serving_memory_policy', resolve)
    monkeypatch.setattr(qwen4exp_model.Qwen4ExpGGUFModel, 'open', open_model)
    monkeypatch.setattr(gguf_tokenizer, 'load_gguf_tokenizer', Mock())
    monkeypatch.setattr(qwen4exp_chat, 'ChatSession', lambda *a, **kw: events.append('session') or Mock())
    serve = Mock()
    monkeypatch.setattr(serving, 'serve_http', serve)
    serving.main()
    assert events == ['headers_closed', 'model_admitted', 'source', 'session']
    config = serve.call_args.args[0].config
    assert config['memory_policy_report']['admitted_plan']['cache_bytes'] == 2*GiB
    assert config['resident_host_source']['condition'] == 'startup_no_request_route_profile'
    assert config['memory_policy_report']['host_source_resolution']['final_resolved_source_bytes'] > 0


def source_index():
    return NS(n_layers=2, n_experts=2, model_id='qwen4exp', descriptors={
        f'blk.{layer}.ffn_{part}_exps.weight': NS(nbytes=2*MiB)
        for layer in range(2) for part in ('gate', 'up', 'down')})


def source_model(*, shared_plan=False):
    plan = dict(host_expert_bytes=40*GiB, host_reserved_bytes=56*GiB,
                host_state_bytes=int(13.5*GiB), device_reserved_bytes=14*GiB,
                cache_bytes=2*GiB, host_budget_bytes=60*GiB)
    return NS(plan=plan, weights=NS(plan=plan if shared_plan else dict(plan), index=source_index()),
              expert_executor=NS(_resident_source=None, _dispatch_depth=0,
                                 _device_expert_plans={}, cache=NS(resident={})),
              prepare_host_experts=Mock(return_value=dict(pin_error=None,
                  pinned_expert_source_bytes=4096, private_weight_copy_bytes=4096)))


def patch_source_availability(monkeypatch, available, *, cgroup_available=None):
    from mini_llm.ops import expert_host_prefetch, resident_expert_source
    monkeypatch.setattr(expert_host_prefetch, 'memory_info', lambda: {'MemAvailable': available})
    monkeypatch.setattr(resident_expert_source, 'host_available_bytes',
                        lambda: available if cgroup_available is None else cgroup_available)


def auto_source_args():
    args = parse(['--memory-policy', 'max-resident', '--decode-cache-gib', '3'])
    args.resident_host_source_gib = 40
    args.memory_policy_report = budget()
    args.memory_policy_report['host_expert_bytes'] = 40*GiB
    args.memory_policy_report['admitted_plan'] = dict(host_reserved_bytes=56*GiB)
    return args


@pytest.mark.parametrize('shared_plan', [False, True])
def test_auto_source_clamps_after_load_both_plan_copies_once(monkeypatch, shared_plan):
    patch_source_availability(monkeypatch, 50*GiB)
    model = source_model(shared_plan=shared_plan)
    args = auto_source_args()
    original_report = dict(args.memory_policy_report)
    before = dict(model.plan)
    result = serving.prepare_serving_host_source(model, args)
    reserve = 4*GiB+int(13.5*GiB)+2*GiB
    final = 50*GiB-reserve-256*MiB
    for plan in (model.plan, model.weights.plan):
        assert plan['host_expert_bytes'] == final < 40*GiB
        assert plan['host_reserved_bytes'] == before['host_reserved_bytes']-(40*GiB-final)
        for key in ('host_state_bytes', 'host_budget_bytes', 'device_reserved_bytes', 'cache_bytes'):
            assert plan[key] == before[key]
    model.prepare_host_experts.assert_called_once_with(pin=True, reserve_bytes=reserve)
    assert args.resident_host_source_gib == final/GiB
    assert args.decode_cache_gib == '3'
    resolution = result['budget_resolution']
    assert resolution['initial_approved_source_bytes'] == 40*GiB
    assert resolution['final_resolved_source_bytes'] == final
    assert resolution['mem_available_bytes'] == 50*GiB
    assert resolution['reserve_bytes'] == reserve
    assert resolution['host_state_reserve_bytes'] == int(13.5*GiB)
    assert resolution['startup_margin_bytes'] == 2*GiB
    assert resolution['reason'] == 'post_model_available_ram_clamp'
    for key, value in original_report.items():
        assert args.memory_policy_report[key] == value


def test_post_model_budget_never_increases_approved_and_is_page_aligned():
    result = post_model_source_budget(approved_bytes=40*GiB, available_bytes=96*GiB,
                                     reserve_bytes=20*GiB, minimum_bundle_bytes=3*MiB, page_bytes=4096)
    assert result['final_resolved_source_bytes'] == 40*GiB
    result = post_model_source_budget(approved_bytes=40*GiB, available_bytes=30*GiB+123,
                                     reserve_bytes=20*GiB, minimum_bundle_bytes=3*MiB, page_bytes=4096)
    assert result['final_resolved_source_bytes'] % 4096 == 0
    assert result['final_resolved_source_bytes']+result['reserve_bytes']+256*MiB <= 30*GiB+123


def test_cgroup_bounded_post_model_snapshot(monkeypatch):
    patch_source_availability(monkeypatch, 96*GiB, cgroup_available=30*GiB)
    model, args = source_model(), auto_source_args()
    result = serving.prepare_serving_host_source(model, args)['budget_resolution']
    assert result['mem_available_bytes'] == 96*GiB
    assert result['post_model_available_bytes'] == 30*GiB
    assert result['final_resolved_source_bytes'] == 30*GiB-result['reserve_bytes']-256*MiB


def test_too_small_for_one_bundle_fails_before_mutation_or_construction(monkeypatch):
    reserve = 4*GiB+int(13.5*GiB)+2*GiB
    patch_source_availability(monkeypatch, reserve+256*MiB+3*MiB-1)
    model, args = source_model(), auto_source_args()
    before = dict(model.plan)
    with pytest.raises(MemoryError, match='one complete bundle'):
        serving.prepare_serving_host_source(model, args)
    assert model.plan == model.weights.plan == before
    assert args.resident_host_source_gib == 40
    assert 'host_source_resolution' not in args.memory_policy_report
    model.prepare_host_experts.assert_not_called()


@pytest.mark.parametrize('field,value', [('_resident_source', object()),
                                         ('_device_expert_plans', {'plan': object()}),
                                         ('_dispatch_depth', 1)])
def test_existing_source_or_device_plans_refuse_budget_mutation(monkeypatch, field, value):
    patch_source_availability(monkeypatch, 30*GiB)
    model, args = source_model(), auto_source_args()
    setattr(model.expert_executor, field, value)
    before = dict(model.plan)
    with pytest.raises(RuntimeError, match='initial setup'):
        serving.prepare_serving_host_source(model, args)
    assert model.plan == model.weights.plan == before
    model.prepare_host_experts.assert_not_called()


def test_completed_resolution_cannot_overwrite_initial_budget_report(monkeypatch):
    patch_source_availability(monkeypatch, 50*GiB)
    model, args = source_model(), auto_source_args()
    serving.prepare_serving_host_source(model, args)
    resolution = dict(args.memory_policy_report['host_source_resolution'])
    before = dict(model.plan)
    patch_source_availability(monkeypatch, 30*GiB)
    with pytest.raises(RuntimeError, match='initial setup'):
        serving.prepare_serving_host_source(model, args)
    assert model.plan == before
    assert args.memory_policy_report['host_source_resolution'] == resolution
    assert model.prepare_host_experts.call_count == 1


def test_manual_source_budget_never_silently_clamped(monkeypatch):
    patch_source_availability(monkeypatch, 21*GiB)
    model, args = source_model(), auto_source_args()
    args.memory_policy_report['source_budget_auto'] = False
    model.prepare_host_experts.side_effect = MemoryError('RAM reserve reached while filling')
    before = dict(model.plan)
    with pytest.raises(MemoryError, match='RAM reserve reached'):
        serving.prepare_serving_host_source(model, args)
    assert model.plan == model.weights.plan == before
    assert 'host_source_resolution' not in args.memory_policy_report
    model.prepare_host_experts.assert_called_once_with(
        pin=True, reserve_bytes=4*GiB+int(13.5*GiB)+2*GiB)


def test_dynamic_guard_failure_still_propagates_after_auto_clamp(monkeypatch):
    patch_source_availability(monkeypatch, 50*GiB)
    model, args = source_model(), auto_source_args()
    model.prepare_host_experts.side_effect = MemoryError('RAM reserve reached during paced source registration')
    with pytest.raises(MemoryError, match='paced source registration'):
        serving.prepare_serving_host_source(model, args)
    assert model.plan['host_expert_bytes'] < 40*GiB
    assert args.memory_policy_report['host_source_resolution']['initial_approved_source_bytes'] == 40*GiB


def test_inconsistent_approved_copies_fail_without_mutation(monkeypatch):
    patch_source_availability(monkeypatch, 50*GiB)
    model, args = source_model(), auto_source_args()
    model.weights.plan['host_expert_bytes'] -= MiB
    before = dict(model.plan), dict(model.weights.plan)
    with pytest.raises(RuntimeError, match='consistent approved plan copies'):
        serving.prepare_serving_host_source(model, args)
    assert (model.plan, model.weights.plan) == before
    model.prepare_host_experts.assert_not_called()
