"""CPU-only resident budget, fresh matrix and proof-bound policy contracts."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from test_strata_production_mmap import production, config, signed


class ResidentContractTests(unittest.TestCase):
    def test_resident_is_explicit_and_arena_guard_preserved(self):
        cfg = config()
        cfg['args'].remove('--mmap-experts')
        original = copy.deepcopy(cfg)
        resident = production.guarded_config(cfg, Path('/exe'), Path('/out'), 1, 'resident')
        self.assertEqual(cfg, original)
        self.assertEqual(resident['env']['STRATA_RESIDENT_HEADROOM_GIB'], '4')
        self.assertEqual(production.headroom_policy('arena')['minimum_available_gib'], 51.84)
        for flag in ('--resident-experts', '--resident-cpu-experts', '--resident-budget-gib',
                     '--shared-expert-arena', '--mmap-experts'):
            changed = copy.deepcopy(cfg)
            changed['args'].append(flag)
            for mode in ('arena', 'resident'):
                with self.subTest(flag=flag, mode=mode), self.assertRaises(ValueError):
                    production.guarded_config(changed, Path('/exe'), Path('/out'), 1, mode)

    def test_budget_subtracts_logical_kv_host_state_and_buffers(self):
        meta = {'general.architecture': 'qwen4exp', 'qwen4exp.expert_used_count': 10,
                'qwen4exp.attention.head_count_kv': 2, 'qwen4exp.attention.key_length': 256,
                'qwen4exp.attention.value_length': 256}
        model = types.SimpleNamespace(metadata=meta, tensors=[
            types.SimpleNamespace(name=f'blk.{i}.attn_k.weight') for i in range(12)])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'dense.bin').write_bytes(b'x' * 1024)
            cfg = dict(args=['--native', '/mock.gguf', '--pack', str(root), '--kv', 'int8',
                             '--max-context', '262144'])
            module = types.SimpleNamespace(GGUFFile=lambda path: model)
            with patch.dict(sys.modules, {'gguf_reader': module}), patch.object(sys, 'path', list(sys.path)):
                policy = production.resident_policy(cfg, 'auto', 52 * production.GIB)
                kv = 12 * (262144 * 2 * (512 + 16) + 4096)
                self.assertEqual(policy['logical_kv_bytes'], kv)
                self.assertLessEqual(policy['resolved_budget_bytes'],
                                     52 * production.GIB - kv - 1024 - 7 * production.GIB)
                self.assertFalse(policy['full_coverage_promised'])
                self.assertIsNone(policy['runtime_resident_source_bytes'])
                self.assertEqual(production.resident_policy(cfg, '40', 52 * production.GIB)
                                 ['resolved_budget_bytes'], 40 * production.GIB)
                for requested, available in (('48', 52), ('auto', 8), ('40', 45)):
                    with self.subTest(requested=requested, available=available), self.assertRaises(ValueError):
                        production.resident_policy(cfg, requested, available * production.GIB)
                meta['qwen4exp.expert_used_count'] = 8
                with self.assertRaisesRegex(ValueError, 'top-10'):
                    production.resident_policy(cfg, 'auto', 52 * production.GIB)

    def test_strict_policy_rejects_drafting_cache_and_route_overrides(self):
        cfg = config()
        self.assertTrue(production.production_policy(cfg)['full_top10_requested'])
        changes = []
        for flag in ('--suffix-draft', '--lookup-max-t', '--lookup-chain', '--prompt-cache',
                     '--conversation-cache-mib'):
            changed = copy.deepcopy(cfg)
            changed['args'][changed['args'].index(flag) + 1] = '1'
            changes.append(changed)
        for key in ('STRATA_ROUTE_TAIL_SKIP', 'STRATA_ROUTE_PRIOR', 'STRATA_ROUTE_RESIDENT'):
            changed = copy.deepcopy(cfg)
            changed['env'][key] = '1'
            changes.append(changed)
        changes += [dict(cfg, mtp=True), dict(cfg, drafting='auto'), dict(cfg, user_args=['--mtp']),
                    dict(cfg, env=dict(cfg['env'], STRATA_RESIDENT_PIN='0'))]
        for changed in changes:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                production.production_policy(changed)

    def test_fresh_4k_16k_repeat_matrix_and_exact_replay(self):
        class Tokenizer:
            def __init__(self, *args):
                pass
            def encode(self, text, parse_special):
                return [0] * len(text)
        class Template:
            def __init__(self, path):
                pass
            def render(self, messages, enable_thinking):
                return messages[0]['content']
        nonces = []
        def sized(sizer, target, nonce, source):
            nonces.append(nonce)
            return [{'role': 'user', 'content': nonce}], target
        modules = {'serve': types.ModuleType('serve'),
                   'serve.frontend': types.SimpleNamespace(ChatTemplate=Template),
                   'strata_tokenizer': types.SimpleNamespace(Tokenizer=Tokenizer)}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, value in {'vocab.json': {'x': 0}, 'tokenizer.json': {}, 'token_type.json': []}.items():
                (root / name).write_text(json.dumps(value))
            (root / 'merges.txt').write_text('')
            (root / 'chat_template.jinja').write_text('mock')
            cfg = config()
            cfg['tokenizer'] = str(root)
            cfg['args'][cfg['args'].index('--max-context') + 1] = '262144'
            with patch.dict(sys.modules, modules), patch.object(production.bench, 'sized_source', side_effect=sized), \
                 patch.object(sys, 'path', list(sys.path)):
                manifest = production.prepare(cfg, [], 'fresh', 256, False, (4096, 16384), 2)
                second = production.prepare(cfg, [], 'fresh', 256, False, (4096, 16384), 2)
            self.assertEqual([r['target_prompt_tokens'] for r in manifest['requests']], [4096, 4096, 16384, 16384])
            self.assertEqual([r['repeat'] for r in manifest['requests']], [1, 2, 1, 2])
            self.assertEqual(len(set(nonces)), 8)
            self.assertNotEqual(manifest['workload_sha256'], second['workload_sha256'])
            replay = json.loads(json.dumps(manifest))
            production.verify_manifest(replay, cfg, False)
            self.assertEqual(replay, manifest)
            bad = signed(dict(manifest, requests=[manifest['requests'][0]] * 2))
            with self.assertRaisesRegex(ValueError, 'repeat payloads'):
                production.verify_manifest(bad, cfg, False)

    def test_log_bytes_are_approximate_not_exact_or_full_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertFalse(production.source_resolution(root)['runtime_residency_verified'])
            (root / 'engine.log').write_text('FileExpertSource: mapped pinned cache complement ready: '
                                           'resident 39.99 GiB, pinned 24.00 GiB in 5 s\n')
            result = production.source_resolution(root)
            self.assertTrue(result['runtime_residency_verified'])
            self.assertIsNone(result['runtime_resident_source_bytes'])
            self.assertEqual(result['resident_source_bytes_approx'], int(39.99 * production.GIB))

    def test_cli_bounds_fail_before_output_or_subprocess(self):
        with patch.object(production.subprocess, 'Popen') as spawn:
            for options in (['--deadline', '601'], ['--repeat', '5'], ['--sizes', '128,128'],
                            ['--expert-source-mode', 'resident'], ['--resident-budget-gib', '40'],
                            ['--expert-source-mode', 'resident', '--resident-budget-gib', 'nan']):
                with self.subTest(options=options), self.assertRaises(SystemExit):
                    production.main(['--output', '/not-created', *options])
            spawn.assert_not_called()


if __name__ == '__main__':
    unittest.main()
