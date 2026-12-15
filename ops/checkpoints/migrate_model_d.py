"""Stage the one-way Model D temporal-filter migration from an idle AdamW checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from mini_llm.backend import BACKEND_NAME
from mini_llm.config import ModelConfig
from mini_llm.model.decoder_lm import DecoderLanguageModel
from mini_llm.parameter import no_parameter_grad_allocation


def signature(parameters):
    # ExtendedTrainer.training_resume_contract includes order and decay policy.
    text = '\n'.join(f'{p.name}|{tuple(p.shape)}|{int(p.decay)}' for p in parameters)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def migrate(source, destination):
    source, destination = Path(source).resolve(), Path(destination).absolute()
    if BACKEND_NAME != 'numpy':
        raise ValueError('Run offline with MINI_LLM_BACKEND=numpy')
    if destination.exists() or destination.is_symlink() or destination.resolve().is_relative_to(source):
        raise ValueError('Use a new destination outside the source checkpoint')
    config = json.loads((source / 'config.json').read_text())
    config.pop('convolution_residual_scale', None)
    cfg = ModelConfig(**config)
    state = json.loads((source / 'training_state.json').read_text())
    contract = state['training_resume_contract']
    optimizer = source / 'optimizer_state'
    step = json.loads((optimizer / 'scalars.json').read_text())['step']
    if not cfg.is_model_d or state['optimizer_kind'] != 'adamw' or step != state['step']:
        raise ValueError('Expected a synchronized Model D AdamW training checkpoint')
    with no_parameter_grad_allocation():
        model = DecoderLanguageModel(cfg, rng_seed=42, dtype='float32')
    params = model.parameters()
    old = [p for p in params if not p.name.endswith('.convolution.W_temporal')]
    new = [b.conv.W_temporal for b in model.blocks]
    births = state['optimizer_parameter_birth_steps']
    if signature(old) != contract['parameter_signature_sha256'] or set(births) != {p.name for p in old}:
        raise ValueError('Not an unmigrated Model D checkpoint with the expected optimizer layout')
    if cfg.dtype == 'bfloat16':
        from ml_dtypes import bfloat16 as dtype
    else:
        dtype = np.dtype(cfg.dtype)
    for folder in (source / 'model_params', optimizer / 'master_weights', optimizer / 'm', optimizer / 'v'):
        if {f.stem for f in folder.glob('*.npy')} != set(births):
            raise ValueError(f'Incomplete or unexpected parameters in {folder}')
        for p in old:
            a = np.load(folder / f'{p.name}.npy', mmap_mode='r')
            # NumPy stores ml_dtypes.bfloat16 as opaque two-byte records.
            storage = 'V2' if cfg.dtype == 'bfloat16' else dtype
            expected = storage if folder.name == 'model_params' else 'float32'
            if a.shape != p.shape or a.dtype != np.dtype(expected):
                raise ValueError(f'Unexpected shape or storage dtype for {p.name} in {folder}')
    contract['parameter_signature_sha256'] = signature(params)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix='.temporal-') as tmp:
        stage = Path(tmp) / 'checkpoint'
        # The original config can itself be hard-linked to .previous. Never edit
        # a source inode, including metadata, or share it with future saves.
        shutil.copytree(source, stage)
        for p in new:
            name = f'{p.name}.npy'
            np.save(stage / 'model_params' / name, p.data.astype(dtype))
            np.save(stage / 'optimizer_state' / 'master_weights' / name, p.data)
            for key in ('m', 'v'):
                np.save(stage / 'optimizer_state' / key / name, np.zeros_like(p.data))
            births[p.name] = step
        for name, payload in [('config', config), ('training_state', state)]:
            (stage / f'{name}.json').write_text(json.dumps(payload, indent=2) + '\n')
        stage.rename(destination)
    return step, sum(p.size for p in new)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    step, count = migrate(args.source, args.destination)
    print(f'Staged {args.destination} at AdamW step {step}: {count:,} new temporal weights')
