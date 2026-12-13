"""Explicit Model B → Model C model-weight conversion (no optimizer migration)."""

from dataclasses import asdict, replace
import json
from pathlib import Path
import shutil
import tempfile

from mini_llm.backend import xp


def upcycle_config(source, *, replicas=4):
    dual = source.dual_resolution
    if (source.is_model_c or source.ffn_mode != 'dense' or not source.tie_embeddings
            or source.n_q_heads != source.n_kv_heads or not dual.enabled
            or dual.compression_mode != 'matrix_pool' or not dual.global_enabled
            or dual.attention_branch_mode != 'parallel' or not dual.sparse_retrieval_stride
            or source.d_ff % 4 or replicas < 1):
        raise ValueError('Expected independent-KV parallel sparse matrix-pool Model B')
    return replace(source, block_order='convolution_first_alternating', ffn_mode='granular',
                   d_ff=source.d_ff // 4, n_experts=4 * replicas, top_k=4,
                   initialization_mode='model_b_expansion', grouped_migration_routing=True,
                   dual_resolution=replace(dual, global_heads=dual.global_heads * 2,
                                           summaries_per_block=dual.summaries_per_block * 2))


def upcycle_weights(source_config, source_arrays, target):
    """Populate a fresh grouped-routing decoder from named Model B arrays."""
    expected = upcycle_config(source_config, replicas=target.config.n_experts // 4)
    if target.config != expected:
        raise ValueError('Target must use the matching upcycle_config')
    inherited = dict(source_arrays)
    initialized = set()
    for index, pair in enumerate(target.blocks):
        initialized.update(p.name for module in (pair.conv_norm, pair.conv, pair.conv_moe_norm,
                                                 pair.conv_moe, pair.moe)
                           for p in module.parameters())
        a = pair.attention
        for p, axis in ((a.W_global_q, 1), (a.W_global_k, 1), (a.W_global_v, 1), (a.W_global_o, 0)):
            initialized.add(p.name)
            old = xp.asarray(inherited.pop(p.name))
            n = old.shape[axis]
            if axis == 1:
                p.data[:, :n] = old
            else:
                p.data[:n] = old
                p.data[n:] = 0
        for p in (a.W_pool_score, a.pool_position):
            if p is not None:
                initialized.add(p.name)
                old = xp.asarray(inherited.pop(p.name))
                p.data[...] = xp.concatenate((old, old), axis=-1)
        pair.conv.W_q.data.fill(0)
        for expert in pair.conv_moe.experts:
            expert.W_down.data.fill(0)
        dense = f'blocks.{index}.dense_ffn.expert.'
        gate, up, down = (inherited.pop(dense + name) for name in ('W_gate', 'W_up', 'W_down'))
        group_size = len(pair.moe.experts) // pair.moe.k
        for i, expert in enumerate(pair.moe.experts):
            start = (i // group_size) * expected.d_ff
            columns = slice(start, start + expected.d_ff)
            expert.W_gate.data[...] = gate[:, columns]
            expert.W_up.data[...] = up[:, columns]
            expert.W_down.data[...] = down[columns] * pair.moe.k
    for p in target.parameters():
        if p.name in inherited:
            old = inherited.pop(p.name)
            if old.shape != p.shape:
                raise ValueError(f'Incompatible inherited parameter: {p.name}')
            p.data[...] = xp.asarray(old)
        elif p.name not in initialized:
            raise ValueError(f'Missing inherited parameter: {p.name}')
    if inherited:
        raise ValueError(f'Unexpected source parameters: {sorted(inherited)}')
    target.refresh_compute_buffers()


def migrate_checkpoint(source, destination, *, seed=42):
    """Publish a new weights-only native Model C checkpoint on CPU."""
    from mini_llm.backend import BACKEND_NAME
    from mini_llm.checkpoint import load_checkpoint, save_checkpoint
    from mini_llm.model.decoder_lm import DecoderLanguageModel
    from mini_llm.model_loading import read_native_config
    from mini_llm.parameter import no_parameter_grad_allocation

    if BACKEND_NAME != 'numpy':
        raise ValueError('Run checkpoint migration with MINI_LLM_BACKEND=numpy')
    source = Path(source).resolve(strict=True)
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination = destination.resolve()
    if source == destination or source in destination.parents:
        raise ValueError('Publish to a new directory outside the source checkpoint')
    source_config = read_native_config(source)
    config = upcycle_config(source_config)
    arrays, _, state = load_checkpoint(source, skip_optimizer=True)
    state = state or {}
    with no_parameter_grad_allocation():
        target = DecoderLanguageModel(config, rng_seed=seed)
    upcycle_weights(source_config, arrays, target)
    del arrays
    config = replace(config, model_c_source_checkpoint=str(source),
                     model_c_inherited_supervised_tokens=state.get('supervised_tokens_total'))

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.model-c-migrate-', dir=destination.parent) as tmp:
        stage = Path(tmp) / 'checkpoint'
        save_checkpoint(stage, {p.name: p.data for p in target.parameters()})
        (stage / 'config.json').write_text(json.dumps(asdict(config), indent=2), encoding='utf-8')
        manifest = dict(version=1, source=str(source), source_step=state.get('step'), seed=seed,
                        inherited_supervised_tokens=config.model_c_inherited_supervised_tokens,
                        optimizer='reset', routing='uniform_within_partition_groups')
        (stage / 'model_c_migration.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        if (source / 'tokenizer.json').is_file():
            shutil.copyfile(source / 'tokenizer.json', stage / 'tokenizer.json')
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        stage.rename(destination)
    return config
