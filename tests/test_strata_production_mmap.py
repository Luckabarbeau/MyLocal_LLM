"""CPU-only mmap opt-in contracts; mocked HTTP is not runtime/performance evidence."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('production_mmap', SCRIPTS / 'run_strata_production_comparison.py')
production = importlib.util.module_from_spec(spec)
spec.loader.exec_module(production)


def config():
    return dict(args=['--mmap-experts', '--max-context', '17408', '--expert-cache', '1008',
                      '--prefill', '4096', '--pool-workers', '19', '--spec', '4', '--kv', 'int8',
                      '--suffix-draft', '0', '--lookup-max-t', '0', '--lookup-chain', '0',
                      '--prompt-cache', '0', '--conversation-cache-mib', '0'],
                model_name='mock', mtp=False, drafting='off',
                env={'STRATA_ROUTE_TAIL_SKIP': '0', 'STRATA_ROUTE_PRIOR': '0', 'STRATA_ROUTE_RESIDENT': '0'})


def signed(manifest):
    canonical = dict(manifest)
    canonical.pop('workload_sha256', None)
    return dict(canonical, workload_sha256=production.digest(json.dumps(
        canonical, ensure_ascii=False, sort_keys=True).encode('utf-8')))


def workload(thinking=False):
    payload = dict(model='mock', stream=True, max_tokens=256,
                   chat_template_kwargs={'enable_thinking': thinking})
    raw = json.dumps(payload)
    return signed(dict(context=17408, requests=[dict(size='128', sizing_prompt_tokens=128,
        request_utf8=raw, request_sha256=production.digest(raw.encode('utf-8')))]))


class MmapContractTests(unittest.TestCase):
    def test_explicit_mode_and_flag_must_agree_without_mutating_original(self):
        original = config()
        before = copy.deepcopy(original)
        with self.assertRaises(ValueError):
            production.guarded_config(original, Path('/exe'), Path('/out'), 1)
        guarded = production.guarded_config(original, Path('/exe'), Path('/out'), 1, 'mmap')
        self.assertEqual(original, before)
        self.assertEqual(guarded['env'], original['env'])
        self.assertFalse(guarded['mtp'])
        self.assertEqual(guarded['drafting'], 'off')
        self.assertIn('--ram-keep-gib', guarded['args'])
        for flag in ('--suffix-draft', '--lookup-max-t', '--lookup-chain'):
            self.assertEqual(guarded['args'][guarded['args'].index(flag) + 1], '0')
        for flags in ([], ['--mmap-experts', '--mmap-experts'],
                      ['--mmap-experts', '--resident-experts'],
                      ['--mmap-experts', '--resident-cpu-experts'],
                      ['--mmap-experts', '--resident-budget-gib', '20'],
                      ['--mmap-experts', '--shared-expert-arena', '/arena']):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                production.guarded_config(dict(args=flags), Path('/exe'), Path('/out'), 1, 'mmap')
        for override in (dict(user_args=['--resident-experts']), dict(before_load='hook')):
            with self.subTest(override=override), self.assertRaises(ValueError):
                production.guarded_config(dict(config(), **override), Path('/exe'), Path('/out'), 1, 'mmap')
        with self.assertRaises(ValueError):
            production.guarded_config(dict(args=['--mmap-experts', '--ram-keep-gib', '3']),
                                      Path('/exe'), Path('/out'), 1, 'mmap')

    def test_context_and_memory_policy(self):
        self.assertEqual(production.context_of(config()), 17408)
        self.assertEqual(production.context_of(dict(args=[])), 262144)
        for args in (['--max-context'], ['--max-context', '0'], ['--max-context', 'auto'],
                     ['--max-context', '17408', '--max-context', '262144']):
            with self.subTest(args=args), self.assertRaises(ValueError):
                production.context_of(dict(args=args))
        self.assertEqual(production.headroom_policy('arena')['minimum_available_gib'], 51.84)
        mmap = production.headroom_policy('mmap')
        self.assertIsNone(mmap['expected_arena_gib'])
        self.assertEqual(mmap['minimum_available_gib'], 5)
        self.assertEqual(mmap['reserve_gib'], 4)

    def test_prepare_uses_same_thinking_for_sizing_payload_and_hash(self):
        renders = []

        class Tokenizer:
            def __init__(self, *args):
                pass

            def encode(self, text, parse_special):
                return [0] * len(text)

        class ChatTemplate:
            def __init__(self, path):
                pass

            def render(self, messages, enable_thinking):
                renders.append(enable_thinking)
                return 'thinking' if enable_thinking else 'plain'

        def sized(sizer, target, nonce, source):
            messages = [{'role': 'user', 'content': nonce}]
            return messages, sizer.count(messages)

        modules = {'serve': types.ModuleType('serve'),
                   'serve.frontend': types.SimpleNamespace(ChatTemplate=ChatTemplate),
                   'strata_tokenizer': types.SimpleNamespace(Tokenizer=Tokenizer)}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, value in {'vocab.json': {'x': 0}, 'tokenizer.json': {}, 'token_type.json': []}.items():
                (root / name).write_text(json.dumps(value))
            (root / 'merges.txt').write_text('')
            (root / 'chat_template.jinja').write_text('mock')
            cfg = dict(config(), tokenizer=str(root))
            with patch.dict(sys.modules, modules), patch.object(production.bench, 'sized_source', side_effect=sized), \
                 patch.object(sys, 'path', list(sys.path)):
                for thinking in (True, False):
                    renders.clear()
                    manifest = production.prepare(cfg, [], 'mmap-test', 256, enable_thinking=thinking)
                    self.assertEqual(manifest['context'], 17408)
                    self.assertEqual(renders, [thinking] * 3)
                    for request in manifest['requests']:
                        payload = json.loads(request['request_utf8'])
                        self.assertIs(payload['chat_template_kwargs']['enable_thinking'], thinking)
                        self.assertEqual(request['sizing_prompt_tokens'], 8 if thinking else 5)
                        self.assertEqual(request['request_sha256'],
                                         production.digest(request['request_utf8'].encode('utf-8')))
                    production.verify_manifest(manifest, cfg, thinking)

    def test_replay_context_hash_and_thinking_must_match(self):
        manifest = workload()
        production.verify_manifest(manifest, config(), False)
        with self.assertRaisesRegex(ValueError, 'thinking'):
            production.verify_manifest(manifest, config(), True)
        with self.assertRaisesRegex(ValueError, 'context'):
            production.verify_manifest(signed(dict(manifest, context=262144)), config(), False)
        with self.assertRaisesRegex(ValueError, 'hash'):
            production.verify_manifest(dict(manifest, context=262144), config(), False)

    def run_mocked(self, available_gib, proof_mode='valid', fail_spawn=False, source_mode='mmap', launch_gib=None):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'serve').mkdir()
            (root / 'serve/server.py').write_text('mock identity')
            engine = root / 'engine'
            engine.write_text('mock identity')
            cfg = root / 'config.json'
            original_config = config()
            if source_mode == 'resident':
                original_config['args'].remove('--mmap-experts')
                original_config['args'][original_config['args'].index('--max-context') + 1] = '262144'
            cfg.write_text(json.dumps(original_config))
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps(signed(dict(workload(), context=production.context_of(original_config)))))
            logical_kv = 12 * (262144 * 2 * (2 * 256 + 4 * (256 // 64)) + 4096)
            host_state = 1538035200 + 2 * production.GIB
            overhead = logical_kv + host_state + 5 * production.GIB
            initial_budget = 40 * production.GIB
            resident_policy = dict(production.headroom_policy('resident'),
                logical_kv_bytes=logical_kv, host_state_allowance_bytes=host_state,
                minimum_available_gib=(initial_budget + overhead) / production.GIB,
                resolved_budget_bytes=initial_budget)
            launch_available = (launch_gib if launch_gib is not None else available_gib) * production.GIB
            quantum = production.GIB // 1024
            expected_budget = min(initial_budget, (max(0, launch_available - overhead) // quantum) * quantum)
            frozen_config = []
            server = MagicMock(pid=987654321, returncode=0)
            server.poll.return_value = None
            server.wait.return_value = 0
            http = MagicMock()
            telemetry = {}

            def probe(path):
                if path == '/v1/telemetry':
                    return dict(status=200, json=telemetry)
                return dict(status=200, json=dict(loaded=True))

            def launch(command, **kwargs):
                if fail_spawn:
                    raise OSError('mock spawn failure')
                if source_mode == 'resident':
                    self.assertEqual(read_memory.call_count, 2)
                    self.assertEqual(policy_mock.call_args.args[2], available_gib * production.GIB)
                    headroom = json.loads((root / 'out/launch_headroom.json').read_text())
                    self.assertEqual(headroom['MemAvailable'], launch_available)
                config_path = root / 'out/runconfig.json'
                writes = [call for call in save.call_args_list if call.args[0] == config_path]
                self.assertEqual(len(writes), 1)
                frozen_config.append(config_path.read_bytes())
                if source_mode == 'resident':
                    launch_config = json.loads(frozen_config[0])
                    self.assertEqual(float(production.flag_value(launch_config, '--resident-budget-gib')) * production.GIB,
                                     expected_budget)
                child_env = kwargs['env']
                key = child_env['STRATA_OWNER_ATTEST_KEY']
                self.assertEqual(len(bytes.fromhex(key)), 32)
                self.assertNotEqual(key, 'inherited-private-key')
                self.assertNotIn(key, command)
                owner_fd = int(command[command.index('--owner-fd') + 1])
                self.assertEqual(kwargs['pass_fds'], (owner_fd,))
                production.os.fstat(owner_fd)
                ready_path = Path(command[command.index('--ready-file') + 1])
                port = int(command[command.index('--port') + 1])
                record = dict(schema_version=1, instance_id='owned-instance', pid=server.pid,
                    bound_host='127.0.0.1', bound_port=port, api_url=f'http://127.0.0.1:{port}',
                    model_id='mock', model_state='ready', api_state='ready')
                ready_path.write_text(json.dumps(record))
                proof = production.launch_attestation(bytes.fromhex(key),
                    (root / 'out/runconfig.json').read_bytes(), command[3:])
                telemetry['instance'] = dict(id='owned-instance', state='ready')
                if proof_mode != 'missing':
                    telemetry['instance']['launch_attestation'] = proof if proof_mode == 'valid' else '0' * 64
                return server

            http.probe.side_effect = probe
            http.snapshot.return_value = {}
            pipes = []
            real_pipe = production.os.pipe

            def pipe():
                pair = real_pipe()
                pipes.extend(pair)
                return pair
            response = dict(ok=True, done=True, usage_available=True,
                tokens=dict(completion_tokens=150, prompt_tokens=128, reused_prompt_tokens=0),
                ttft_seconds=0.1, production_rates=dict(uncached_prompt_tokens_per_prefill_second=2500,
                                                       emitted_tokens_per_active_decode_second=45))
            with patch.object(production, 'TERMINAL', root), \
                 patch.object(production, 'memory', side_effect=iter(
                                      [{'MemAvailable': available_gib * production.GIB}] +
                                      [{'MemAvailable': launch_available}] * 20)) as read_memory, \
                 patch.object(production.subprocess, 'check_output', side_effect=[
                     '0, ' + production.GPU + ', NVIDIA GeForce RTX 5080\n', '']), \
                 patch.object(production.subprocess, 'Popen', side_effect=launch) as spawn, \
                 patch.dict(production.os.environ, {'STRATA_OWNER_ATTEST_KEY': 'inherited-private-key'}), \
                 patch.object(production.os, 'pipe', side_effect=pipe), \
                 patch.object(production.os, 'killpg') as kill, \
                 patch.object(production, 'resident_policy', return_value=resident_policy) as policy_mock, \
                 patch.object(production.bench, 'save_json', wraps=production.bench.save_json) as save, \
                 patch.object(production.bench, 'HTTP', return_value=http), \
                 patch.object(production.bench, 'verify_context') as verify, \
                 patch.object(production.bench, 'benchmark_request', return_value=response) as request:
                code = production.main(['--output', str(root / 'out'), '--config', str(cfg),
                    '--engine', str(engine), '--manifest', str(manifest), '--expert-source-mode', source_mode,
                    '--no-thinking', '--max-requests', '1', '--deadline', '450',
                    *(['--resident-budget-gib', 'auto'] if source_mode == 'resident' else [])])
            summary = json.loads((root / 'out/summary.json').read_text())
            preflight = json.loads((root / 'out/preflight.json').read_text())
            self.assertIsNone(preflight['expected_arena_gib'])
            self.assertEqual(preflight['minimum_available_gib'],
                             (initial_budget + overhead) / production.GIB if source_mode == 'resident' else 5)
            self.assertEqual(json.loads(cfg.read_text()), original_config)
            if source_mode == 'resident':
                runconfig = json.loads((root / 'out/runconfig.json').read_text())
                self.assertEqual(float(production.flag_value(runconfig, '--resident-budget-gib')) * production.GIB,
                                 expected_budget)
                self.assertEqual(runconfig['args_written'], runconfig['args'])
                self.assertEqual(runconfig['env']['STRATA_RESIDENT_HEADROOM_GIB'], '4')
            for fd in pipes:
                with self.assertRaises(OSError):
                    production.os.fstat(fd)
            if spawn.called:
                if frozen_config:
                    self.assertEqual((root / 'out/runconfig.json').read_bytes(), frozen_config[0])
                key = spawn.call_args.kwargs['env']['STRATA_OWNER_ATTEST_KEY']
                for path in (root / 'out').rglob('*'):
                    if path.is_file():
                        text = path.read_text()
                        self.assertNotIn(key, text)
                        self.assertNotIn('inherited-private-key', text)
                saved = json.loads((root / 'out/launch.json').read_text())
                self.assertEqual(saved['removed_experiment_environment']['STRATA_OWNER_ATTEST_KEY'], '<redacted>')
                if code == 0:
                    ready = json.loads((root / 'out/ready.json').read_text())
                    self.assertTrue(ready['launch_attestation_verified'])
                    self.assertEqual(ready['instance_id'], 'owned-instance')
            return code, summary, spawn, kill, verify, request

    def test_resident_auto_shrinks_before_attesting_when_available_ram_drops(self):
        code, summary, spawn, kill, verify, request = self.run_mocked(
            52, source_mode='resident', launch_gib=47)
        self.assertEqual(code, 0)
        policy = summary['memory_policy']
        overhead = policy['logical_kv_bytes'] + policy['host_state_allowance_bytes'] + 5 * production.GIB
        quantum = production.GIB // 1024
        expected = ((47 * production.GIB - overhead) // quantum) * quantum
        self.assertEqual(policy['resolved_budget_bytes'], expected)
        self.assertLess(policy['resolved_budget_bytes'], 40 * production.GIB)
        self.assertGreaterEqual(47 * production.GIB - expected, overhead)
        self.assertEqual(summary['context'], 262144)
        self.assertTrue(summary['policy_proof']['launch_attestation_verified'])

    def test_resident_attestation_and_launch_budget(self):
        code, summary, spawn, kill, verify, request = self.run_mocked(52, source_mode='resident')
        self.assertEqual(code, 0)
        spawn.assert_called_once()
        self.assertTrue(summary['policy_proof']['launch_attestation_verified'])
        self.assertFalse(summary['policy_proof']['runtime_top10_verified'])
        self.assertEqual(summary['memory_policy']['resolved_budget_bytes'], 40 * production.GIB)
        self.assertEqual(request.call_args.args[3]['expert_source_mode'], 'resident')
        code, summary, spawn, kill, verify, request = self.run_mocked(
            52, proof_mode='wrong', source_mode='resident')
        self.assertEqual(code, 1)
        request.assert_not_called()
        self.assertTrue(kill.called)

    def test_40_gib_mmap_passes_preflight_with_context_and_source_metadata(self):
        code, summary, spawn, kill, verify, request = self.run_mocked(40)
        self.assertEqual(code, 0)
        spawn.assert_called_once()
        self.assertTrue(kill.called)
        verify.assert_called_once_with({}, 'mock', 17408)
        metadata = request.call_args.args[3]
        self.assertEqual(metadata['context'], 17408)
        self.assertEqual(metadata['expert_source_mode'], 'mmap')
        self.assertFalse(metadata['enable_thinking'])
        self.assertEqual(summary['context'], 17408)
        self.assertEqual(summary['expert_source_mode'], 'mmap')
        self.assertFalse(summary['production_comparison_accepted'])
        self.assertIn('128: emitted decode target not established', summary['reasons'])

    def test_bad_or_missing_attestation_stops_before_requests_and_cleans_up(self):
        for mode in ('wrong', 'missing'):
            with self.subTest(mode=mode):
                code, summary, spawn, kill, verify, request = self.run_mocked(40, proof_mode=mode)
                self.assertEqual(code, 1)
                self.assertIn('attestation verification failed', summary['error'])
                self.assertTrue(kill.called)
                request.assert_not_called()
                verify.assert_not_called()

    def test_spawn_failure_closes_both_owner_pipe_ends(self):
        code, summary, spawn, kill, verify, request = self.run_mocked(40, fail_spawn=True)
        self.assertEqual(code, 1)
        self.assertIn('mock spawn failure', summary['error'])
        kill.assert_not_called()
        request.assert_not_called()

    def test_mmap_still_refuses_below_five_gib(self):
        code, summary, spawn, kill, verify, request = self.run_mocked(4.99)
        self.assertEqual(code, 1)
        self.assertIn('Insufficient MemAvailable for mmap', summary['error'])
        spawn.assert_not_called()
        kill.assert_not_called()
        request.assert_not_called()


if __name__ == '__main__':
    unittest.main()
