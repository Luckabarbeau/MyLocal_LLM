"""CPU-only startup arithmetic; no payload access, backend imports or allocation."""
from numbers import Integral

GiB = 1024**3
MiB = 1024**2


def _bytes(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f'{name} must be a nonnegative integer')
    return int(value)


def max_resident_budget(headers, *, context, cpu_workers, expert_width,
                        device_total_bytes, device_free_bytes, host_available_bytes,
                        system_reserve_bytes=4*GiB, device_margin_bytes=512*MiB,
                        startup_margin_bytes=2*GiB, host_budget_bytes=None,
                        host_expert_bytes=None, resident_device_bytes=0):
    """Resolve budgets before model open; the existing planner still admits them.

    Host-backed QSA keeps only canonical K/V/index rows on the host. Recurrent,
    PLE, block summaries and selected-row staging remain on the device. Match
    the host terms in Qwen4ExpWeights.memory_plan, charging each exactly once.
    No global pool allocation is eligible for resident-device credit.
    """
    if context < 2 or context > headers.context or cpu_workers < 1 or expert_width < 1:
        raise ValueError('Invalid context, CPU workers or expert width')
    values = {name: _bytes(value, name) for name, value in dict(
        device_total_bytes=device_total_bytes, device_free_bytes=device_free_bytes,
        host_available_bytes=host_available_bytes, system_reserve_bytes=system_reserve_bytes,
        device_margin_bytes=device_margin_bytes, startup_margin_bytes=startup_margin_bytes,
        resident_device_bytes=resident_device_bytes).items()}
    if device_free_bytes > device_total_bytes or system_reserve_bytes < 4*GiB:
        raise ValueError('Invalid physical memory snapshot or system reserve below 4GiB')
    if device_margin_bytes < 512*MiB:
        raise ValueError('Device margin must be at least 512MiB')
    device_budget = min(device_total_bytes-device_margin_bytes,
                        device_free_bytes+resident_device_bytes)
    if device_budget <= 0:
        raise MemoryError('No usable device budget for max-resident')
    safe_host = host_available_bytes-system_reserve_bytes
    host_budget = safe_host if host_budget_bytes is None else _bytes(host_budget_bytes, 'host_budget_bytes')
    if host_budget <= 0 or host_budget > safe_host:
        raise MemoryError('Host budget exceeds MemAvailable minus the system reserve')
    a, r = headers.attention, headers.mixer
    na = len(headers.recurrent)-sum(headers.recurrent)
    host_state = 4*na*context*(2*a.n_kv_heads*a.head_dim+a.index_dim)
    recurrent = 4*sum(headers.recurrent)*((r.conv_kernel_size-1)*r.qkv_channels +
                                         r.n_value_heads*r.head_dim**2)
    staging = max(64*MiB, 4*cpu_workers*(8*headers.width+8*expert_width))
    overhead = headers.constructor_bytes+staging+device_margin_bytes
    capacity = host_budget-host_state-overhead-startup_margin_bytes
    source = capacity if host_expert_bytes is None else _bytes(host_expert_bytes, 'host_expert_bytes')
    if source <= 0 or source > capacity:
        raise MemoryError('Insufficient host budget for resident source, host state and startup allowance')
    return dict(policy='max-resident', condition='startup_no_request_route_profile',
                    context=context, cpu_workers=cpu_workers, qsa_state_storage='host',
                    host_state_dtype='float32',
                **values, device_budget_bytes=device_budget, static_device_budget_bytes=6*GiB,
                headroom_bytes=device_margin_bytes, host_budget_bytes=host_budget,
                host_state_bytes=host_state, recurrent_device_bytes=recurrent,
                constructor_temporary_bytes=headers.constructor_bytes, staging_bytes=staging,
                host_overhead_bytes=overhead, host_expert_bytes=source,
                                source_budget_auto=host_expert_bytes is None,
                host_source_capacity_bytes=capacity,
                host_reserved_with_startup_bytes=host_state+overhead+source+startup_margin_bytes,
                cache_bytes='auto')


def post_model_source_budget(*, approved_bytes, available_bytes, reserve_bytes,
                             minimum_bundle_bytes, page_bytes,
                             registration_margin_bytes=256*MiB):
    """Clamp AUTO admission downward before source construction, never the guard.

    The constructor registers at page-aligned bundle boundaries after at least
    32MiB: a registration can include another complete <=64MiB bundle. The
    explicit 256MiB margin covers this paced check with additional startup slack;
    concurrent pressure can still trigger the constructor's unchanged guards.
    """
    for name, value in dict(approved_bytes=approved_bytes, available_bytes=available_bytes,
                            reserve_bytes=reserve_bytes, minimum_bundle_bytes=minimum_bundle_bytes,
                            page_bytes=page_bytes,
                            registration_margin_bytes=registration_margin_bytes).items():
        _bytes(value, name)
    if not page_bytes or not minimum_bundle_bytes:
        raise MemoryError('Resident source budget cannot fit one complete bundle')
    minimum = (minimum_bundle_bytes+page_bytes-1)//page_bytes*page_bytes
    capacity = max(0, available_bytes-reserve_bytes-registration_margin_bytes)
    resolved = min(approved_bytes, capacity)//page_bytes*page_bytes
    if resolved < minimum:
        raise MemoryError('Resident source budget cannot fit one complete bundle after model load')
    return dict(initial_approved_source_bytes=approved_bytes,
                final_resolved_source_bytes=resolved,
                post_model_available_bytes=available_bytes, reserve_bytes=reserve_bytes,
                registration_margin_bytes=registration_margin_bytes,
                minimum_complete_bundle_bytes=minimum,
                reason=('post_model_available_ram_clamp' if resolved < approved_bytes
                        else 'approved_budget_fits_post_model_available_ram'))
