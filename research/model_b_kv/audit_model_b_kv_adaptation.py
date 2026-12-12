"""Audit frozen tensors, learning-rate clocks and accepted batches without loading a model."""

import argparse
import csv
import filecmp
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import ml_dtypes
import numpy as np

from mini_llm.checkpoint.model_b_kv import token_kv_names
from mini_llm.optim.schedule import WarmupCosineSchedule


GROUPS = ('model_params', 'optimizer_state/master_weights', 'optimizer_state/muon_m',
          'optimizer_state/m', 'optimizer_state/v')


def read_json(path):
    return json.loads(path.read_text())


def checkpoint(path):
    return read_json(path / 'training_state.json'), read_json(path / 'optimizer_state/scalars.json')


def audit(source, trial):
    old, old_opt = checkpoint(source)
    state, opt = checkpoint(trial)
    phase = state['kv_adaptation']
    updates = phase['updates']
    source_hash = hashlib.sha256((source / 'training_state.json').read_bytes()).hexdigest()
    checks = {
        'same_source': source_hash == phase['source_state_sha256'],
        'production_clock_paused': state['production_schedule_step'] == phase['start_step'] == old['step'],
        'trainer_updates': state['step'] - old['step'] == updates,
        'optimizer_updates': opt['step'] - old_opt['step'] == updates,
        'adam_clock_frozen': opt.get('adam_step', opt['step']) == old_opt.get('adam_step', old_opt['step']),
        'adam_birth_steps_frozen': state['optimizer_parameter_birth_steps'] == old['optimizer_parameter_birth_steps'],
        'supervised_token_accounting': state['supervised_tokens_total'] - old['supervised_tokens_total'] == phase['supervised_tokens'],
        'executed_token_accounting': (state['executed_tokens_total'] - old.get('executed_tokens_total', old['tokens_processed'])
                                      == phase['executed_tokens']),
    }
    config = read_json(source / 'config.json')
    active = set(token_kv_names(config['n_layers']))
    frozen, wrong, changed_kv = {}, {}, []
    for group in GROUPS:
        before = {f.stem: f for f in (source / group).glob('*.npy')}
        after = {f.stem: f for f in (trial / group).glob('*.npy')}
        different = set(before) ^ set(after)
        count = 0
        for name in before.keys() & after.keys():
            if name in active and group not in ('optimizer_state/m', 'optimizer_state/v'):
                if group == 'optimizer_state/master_weights' and not filecmp.cmp(before[name], after[name], shallow=False):
                    changed_kv.append(name)
                continue
            count += 1
            if not filecmp.cmp(before[name], after[name], shallow=False):
                different.add(name)
        frozen[group] = count
        wrong[group] = sorted(different)
    inconsistent = []
    for name in sorted(active):
        weight = np.load(trial / 'model_params' / f'{name}.npy', mmap_mode='r')
        master = np.load(trial / 'optimizer_state/master_weights' / f'{name}.npy', mmap_mode='r')
        expected = master.astype(ml_dtypes.bfloat16).view(np.uint16) if weight.dtype.kind == 'V' else master.astype(weight.dtype)
        actual = weight.view(np.uint16) if weight.dtype.kind == 'V' else weight
        if not np.array_equal(actual, expected) or not np.isfinite(master).all():
            inconsistent.append(name)
    checks.update(frozen_files_unchanged=not any(wrong.values()), all_kv_masters_changed=set(changed_kv) == active,
                  compute_matches_masters=not inconsistent)
    return dict(checkpoint=str(trial), phase=phase, step=state['step'], optimizer_step=opt['step'],
                frozen_files=frozen, mismatches=wrong, inconsistent_kv=inconsistent, checks=checks)


def read_log(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def stats(rows):
    def heads(row):
        groups = {}
        for item in row['heads'] or ():
            groups.setdefault((item['parameter'][-1].upper(), item['pattern']), []).append(item['relative_update'])
        return {'/'.join(key): median(v for v in values if v is not None) for key, values in sorted(groups.items())}

    wall = sum(r['wall_s'] for r in rows)
    supervised = sum(r['supervised_tokens'] for r in rows)
    return dict(updates=len(rows), supervised_tokens=supervised, mean_supervised_per_update=supervised / len(rows),
                wall_s=wall, supervised_tps=supervised / wall, executed_tps=sum(r['executed_tokens'] for r in rows) / wall,
                mean_optimizer_s=mean(r['optimizer_s'] for r in rows), mean_peer_reduce_s=mean(r['peer_reduce_s'] for r in rows),
                clipped_updates=sum(r['clip_scale'] < 1.0 for r in rows),
                maximum_relative_head_update=max(item['relative_update'] or 0 for r in rows for item in r['heads'] or ()),
                supervised_weighted_ce=sum(r['loss'] * r['supervised_tokens'] for r in rows) / supervised,
                first_gradient_norm=rows[0]['gradient_norm'], first_ce=rows[0]['loss'],
                first_update_by_pattern=heads(rows[0]), final_update_by_pattern=heads(rows[-1]))


def audit_return(source, adaptation, returned, log):
    old, _ = checkpoint(source)
    start, start_opt = checkpoint(adaptation)
    state, opt = checkpoint(returned)
    updates = state['step'] - start['step']
    options = old['training_resume_contract']['scheduler']
    scheduler = WarmupCosineSchedule(options['peak_lr'], options['warmup_steps'], options['total_steps'],
                                     options['min_lr'] / options['peak_lr'])
    with log.open() as handle:
        rates = [float(row['lr']) for row in csv.DictReader(handle)]
    expected = [scheduler(old['step'] + i) for i in range(updates)]
    active = set(token_kv_names(read_json(source / 'config.json')['n_layers']))
    reactivated = sum(not filecmp.cmp(f, returned / 'model_params' / f.name, shallow=False)
                      for f in (adaptation / 'model_params').glob('*.npy') if f.stem not in active)
    checks = dict(full_model_reactivated=reactivated > 0,
                  production_clock_resumed=state['production_schedule_step'] == old['step'] + updates,
                  optimizer_clock_continued=opt['step'] == start_opt['step'] + updates,
                  adam_clock_resumed=opt['adam_step'] == start_opt['adam_step'] + updates,
                  accumulation_restored=state['training_options']['grad_accum_steps'] == old['training_options']['grad_accum_steps'],
                  return_rates_match=rates == expected,
                  supervised_tokens_continued=state['supervised_tokens_total'] > start['supervised_tokens_total'],
                  executed_tokens_continued=state['executed_tokens_total'] > start['executed_tokens_total'])
    return dict(step=state['step'], optimizer_step=opt['step'], adam_step=opt['adam_step'],
                production_step=state['production_schedule_step'], policy=state['kv_adaptation']['return_momentum'],
                reactivated_weights_changed=reactivated, lr=rates, checks=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('trials', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--update-logs', nargs='+', type=Path)
    parser.add_argument('--return-checkpoint', type=Path)
    parser.add_argument('--return-log', type=Path)
    args = parser.parse_args()
    if bool(args.return_checkpoint) != bool(args.return_log) or args.output.exists():
        parser.error('Specify both return arguments together and a new output file')
    result = {'trials': [audit(args.source, path) for path in args.trials]}
    if args.update_logs:
        logs = [read_log(path) for path in args.update_logs]
        result['training'] = {str(path): stats(rows) for path, rows in zip(args.update_logs, logs)}
        if len(logs) > 1:
            identities = [[(row['step'], row['batches'], row['peer_batches']) for row in rows] for rows in logs]
            result['accepted_execution_batches_match'] = all(i == identities[0] for i in identities[1:])
    checked = list(result['trials'])
    if args.return_checkpoint:
        result['return'] = audit_return(args.source, args.trials[0], args.return_checkpoint, args.return_log)
        checked.append(result['return'])
    with args.output.open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
    if not all(all(trial['checks'].values()) for trial in checked):
        raise SystemExit(f'Checkpoint audit failed; inspect {args.output}')
    print(f'Checkpoint audit passed: {args.output}')


if __name__ == '__main__':
    main()
